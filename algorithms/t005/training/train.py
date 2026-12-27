import argparse
import bisect
import contextlib
import hashlib
import json
import os
from pathlib import Path
import random
import re
import sys
import time

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset


HERE = Path(__file__).resolve().parent
SIDE, SAMPLES = 256, 640
S3FD_SHA = "619a31681264d3f7f7fc7a16a42cbbe8b23f31a256f75a366e5a1bcd59b33543"
WEIGHTS = {
    "paper": dict(watermark=10.0, audio=10.0, visual=0.1, contrastive=1.0),
    "released": dict(watermark=10.0, audio=0.1, visual=10.0, contrastive=1.0),
}


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="跨模态水印训练与掩码消融")
    p.add_argument("--name", required=True, help="训练目录名，保存在 training/runs 下")
    p.add_argument(
        "--root",
        type=Path,
        default=HERE / "local_data",
        help="数据与上游代码所在目录",
    )
    p.add_argument("--mask", choices=("none", "facial", "random"), required=True)
    p.add_argument("--channel-order", choices=("rgb", "bgr"), default="rgb")
    p.add_argument("--resize", choices=("area", "pil"), default="area")
    p.add_argument(
        "--audio-sampling", choices=("aligned", "clip", "video"), default="aligned"
    )
    p.add_argument(
        "--face-detector", choices=("author", "s3fd", "haar"), default="author"
    )
    p.add_argument(
        "--random-style", choices=("geometric", "legacy"), default="geometric"
    )
    p.add_argument("--reduction", choices=("mean", "sum"), default="mean")
    p.add_argument("--mapping", choices=tuple(WEIGHTS), default="paper")
    p.add_argument("--seed", type=int, default=10)
    p.add_argument("--feature-samples", type=int, choices=(160, 640), default=160)
    p.add_argument(
        "--video-augmentation",
        choices=("always", "half", "off"),
        default="always",
        help="训练时在遮挡前施加高斯噪声、JPEG 压缩或泊松噪声",
    )
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--steps", type=int, default=10000, help="总训练步数")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--save-every", type=int, default=500)
    p.add_argument("--stop-after", type=int, help="训练到指定步数后保存快照并停止")
    p.add_argument("--resume", action="store_true", help="从当前实验的 latest.pt 继续训练")
    p.add_argument(
        "--probe",
        action="store_true",
        help="在同一批样本上比较四种损失配置，不更新参数",
    )
    p.add_argument(
        "--probe-checkpoint",
        type=Path,
        help="损失对比使用的可信快照，仅用于 --probe",
    )
    a = p.parse_args(argv)
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]{0,79}", a.name):
        p.error("实验名须以字母或数字开头，不能包含路径")
    if a.batch < 2 or 65536 % a.batch or a.workers < 0 or a.save_every < 1:
        p.error("批量大小至少为 2 且须整除 65536，进程数不能为负，保存间隔必须大于零")
    if not 0 <= a.seed < 2**32 or a.steps < 1:
        p.error("随机种子超出无符号 32 位范围，或训练步数小于 1")
    if a.stop_after is not None and not 1 <= a.stop_after <= a.steps:
        p.error("--stop-after 应在 1 与总步数之间")
    if a.probe and (a.resume or a.stop_after is not None):
        p.error("--probe 不能和 --resume 或 --stop-after 同时使用")
    if a.probe_checkpoint and not a.probe:
        p.error("--probe-checkpoint 需要同时指定 --probe")
    a.root = a.root.resolve()
    return a


def read_index(root):
    path = root / "hdtf-source-lists/cmw_train_index.json"
    raw = path.read_bytes()
    rows, ids = [], set()
    for filename, frames in json.loads(raw):
        p = Path(filename)
        if not p.is_absolute():
            p = root / p
        if p.parent == Path("/dev/shm/t005-hdtf-98"):
            restored = root / "assets/t005-hdtf-98" / p.name
            if restored.is_file():
                p = restored
        if not p.is_file() or not p.with_suffix(".pcm").is_file():
            raise FileNotFoundError(f"训练视频或对应的 PCM 文件缺失：{p}")
        if frames < 1 or p.with_suffix(".pcm").stat().st_size < frames * SAMPLES * 2:
            raise ValueError(f"帧数无效或 PCM 采样点不足：{p}")
        rows.append((p, frames))
        ids.add(re.sub(r"_\d+_\d+\.mp4$", "", p.name))
    if len(ids) != 98:
        raise ValueError(f"HDTF 训练集应包含 98 个视频编号，实际为 {len(ids)} 个")
    test_ids = {
        r["id"] for r in json.loads((root / "T005_tables/test312.json").read_bytes())
    }
    if len(test_ids) != 312 or ids & test_ids:
        raise ValueError("测试集编号数不等于 312，或与训练集重叠")
    return rows, hashlib.sha256(raw).hexdigest()


def geometries(rng, style):
    if style == "legacy":
        w = rng.randint(64, 128)
        return [
            (
                "rectangle",
                rng.randrange(SIDE - w + 1),
                rng.randrange(SIDE - w + 1),
                w,
                w,
            )
        ]
    items = []
    for _ in range(rng.randint(1, 3)):
        kind = rng.choice(("rectangle", "ellipse", "triangle"))
        w, h = rng.randint(20, 150), rng.randint(20, 150)
        items.append(
            (kind, rng.randrange(SIDE - w + 1), rng.randrange(SIDE - h + 1), w, h)
        )
    return items


def rasterize(items):
    mask = np.zeros((1, SIDE, SIDE), np.float32)
    for kind, x, y, w, h in items:
        dst = mask[0, y : y + h, x : x + w]
        if kind == "rectangle":
            dst[:] = 1.0
        else:
            yy, xx = np.ogrid[:h, :w]
            u = 2 * (xx + 0.5) / w - 1
            v = (yy + 0.5) / h
            if kind == "ellipse":
                dst[u * u + (2 * v - 1) ** 2 <= 1] = 1.0
            elif kind == "triangle":
                dst[np.abs(u) <= v] = 1.0
            else:
                raise ValueError(kind)
    return mask


def face_masks(boxes):
    masks = np.zeros((len(boxes), 1, SIDE, SIDE), np.float32)
    for mask, detections in zip(masks, boxes):
        for box in detections:
            x, y, r, b = np.clip(box[:4], 0, SIDE).astype(int)
            mask[
                0,
                max(y - 10, 0) : min(b + 10, SIDE),
                max(x - 10, 0) : min(r + 10, SIDE),
            ] = 1.0
    return masks


def author_face_mask(bgr, locate):
    locations = locate(np.ascontiguousarray(bgr))
    return face_masks(
        [[(left, top, right, bottom) for top, right, bottom, left in locations]]
    )[0]


def author_detector():
    import face_recognition

    return face_recognition.face_locations


class PairedFrames(Dataset):
    def __init__(self, rows, args, begin, stop):
        self.rows = rows
        self.ends = np.cumsum([r[1] for r in rows])
        self.args = args
        self.offset = begin * args.batch
        self.count = (stop - begin) * args.batch
        self.haar = None
        self.locate = None
        self.sources = {}
        if args.audio_sampling == "video":
            for path, length in rows:
                key = path.stem.rsplit("_", 2)[0]
                self.sources.setdefault(key, []).append((path, length))
            for clips in self.sources.values():
                clips.sort(key=lambda r: int(r[0].stem.rsplit("_", 2)[1]))

    def __len__(self):
        return self.count

    def sample(self, index):
        # 按全局样本序号取种子，续训时保持抽帧顺序。
        rng = random.Random(self.args.seed + (self.offset + index) * 31337)
        number = rng.randrange(int(self.ends[-1]))
        row = bisect.bisect_right(self.ends, number)
        frame = number - (int(self.ends[row - 1]) if row else 0)
        return self.rows[row][0], frame, rng

    def audio_location(self, path, frame, index):
        if self.args.audio_sampling == "aligned":
            return path, frame * SAMPLES

        rng = random.Random(f"audio:{self.args.seed}:{self.offset+index}")
        if self.args.audio_sampling == "clip":
            return path, rng.randint(
                0, path.with_suffix(".pcm").stat().st_size // 2 - SAMPLES
            )
        clips = self.sources[path.stem.rsplit("_", 2)[0]]

        starts = [n * SAMPLES - SAMPLES + 1 for _, n in clips]
        pos = rng.randrange(sum(starts))
        for (clip, _), limit in zip(clips, starts):
            if pos < limit:
                return clip, pos
            pos -= limit
        raise RuntimeError("音频采样位置越界")

    def __getitem__(self, index):
        import cv2

        cv2.setNumThreads(0)
        path, frame, rng = self.sample(index)
        cap = cv2.VideoCapture(str(path), cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 1])
        try:
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame)
            ok, bgr = cap.read()
        finally:
            cap.release()
        if not ok:
            raise ValueError((path, frame))
        if self.args.resize == "pil":
            from PIL import Image

            rgb = np.asarray(Image.fromarray(bgr[:, :, ::-1]).resize((SIDE, SIDE)))
            bgr = rgb[:, :, ::-1].copy()
        else:
            bgr = cv2.resize(bgr, (SIDE, SIDE), interpolation=cv2.INTER_AREA)
        mask = np.zeros((1, SIDE, SIDE), np.float32)
        if self.args.mask == "random":
            mask = rasterize(geometries(rng, self.args.random_style))
        elif self.args.mask == "facial" and self.args.face_detector == "author":
            if self.locate is None:
                self.locate = author_detector()
            mask = author_face_mask(bgr, self.locate)
        elif self.args.mask == "facial" and self.args.face_detector == "haar":
            if self.haar is None:
                self.haar = cv2.CascadeClassifier(
                    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
                )
            boxes = self.haar.detectMultiScale(
                cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY), 1.1, 4, minSize=(36, 36)
            )
            mask = face_masks([[(x, y, x + w, y + h) for x, y, w, h in boxes]])[0]
        source, start = self.audio_location(path, frame, index)
        with source.with_suffix(".pcm").open("rb") as f:
            f.seek(start * 2)
            audio = (
                np.frombuffer(f.read(SAMPLES * 2), dtype="<i2").astype(np.float32)
                / 32768.0
            )
        if audio.shape != (SAMPLES,):
            raise ValueError((path, frame, audio.shape))
        return (
            bgr[:, :, ::-1].transpose(2, 0, 1).copy(),
            audio,
            mask,
            f"{path.name}@{frame}|{source.name}@{start}",
        )


def load_detector(args):
    if args.mask != "facial" or args.face_detector != "s3fd":
        return None
    weights = args.root / "assets/t005-table-weights/Wav2Lip/s3fd.pth"
    if hashlib.sha256(weights.read_bytes()).hexdigest() != S3FD_SHA:
        raise ValueError("S3FD 权重摘要不匹配")
    sys.path.append(str(args.root / "T005_tables/sources/Wav2Lip"))
    from face_detection.detection.sfd.sfd_detector import SFDDetector

    with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
        return SFDDetector(device="cuda", path_to_detector=str(weights))


def replace_mask(detector, image, mask):
    if detector is None:
        return mask

    rgb = image.permute(0, 2, 3, 1).contiguous().numpy()
    previous = torch.backends.cudnn.benchmark
    try:
        with torch.no_grad():
            boxes = detector.detect_from_batch(rgb)
    finally:
        torch.backends.cudnn.benchmark = previous
    if len(boxes) != image.shape[0]:
        raise ValueError("S3FD 检测结果数量与输入帧数不一致")
    return torch.from_numpy(face_masks(boxes))


def model_image(rgb, order):
    return rgb.flip(1) if order == "bgr" else rgb


def components(marked, visual, recovered, audio, restored, logits, labels):
    if (
        marked.shape != visual.shape
        or restored.shape != visual.shape
        or recovered.shape != audio.shape
    ):
        raise ValueError("各损失项的张量形状不一致")
    means = dict(
        watermark=F.mse_loss(marked, visual),
        audio=F.mse_loss(recovered, audio),
        visual=F.mse_loss(restored, visual),
        contrastive=F.cross_entropy(logits, labels),
    )
    counts = dict(
        watermark=visual.numel(),
        audio=audio.numel(),
        visual=visual.numel(),
        contrastive=1,
    )
    return means, counts


def factors(counts, reduction, mapping):
    return {
        k: w * (counts[k] if reduction == "sum" else 1)
        for k, w in WEIGHTS[mapping].items()
    }


def grad_norm(grads):
    norms = [g.detach().norm() for g in grads if g is not None]
    return torch.stack(norms).norm().item() if norms else 0.0


def diagnose(means, counts, generator, moco):
    g = [p for p in generator.parameters() if p.requires_grad]
    m = [p for p in moco.parameters() if p.requires_grad]
    norms = {}
    for key, val in means.items():
        grads = torch.autograd.grad(val, g + m, allow_unused=True, retain_graph=True)
        norms[key] = (grad_norm(grads[: len(g)]), grad_norm(grads[len(g) :]))
        del grads
    result = {}
    for reduction in ("mean", "sum"):
        for mapping in WEIGHTS:
            weights = factors(counts, reduction, mapping)
            terms = {
                k: dict(
                    weighted_loss=means[k].item() * f,
                    generator_grad_l2=norms[k][0] * f,
                    moco_grad_l2=norms[k][1] * f,
                )
                for k, f in weights.items()
            }
            result[f"{reduction}_{mapping}"] = dict(
                terms=terms, total=sum(t["weighted_loss"] for t in terms.values())
            )
    return result


def feature_windows(audio, length):
    if audio.ndim != 2 or audio.shape[1] != SAMPLES or length not in (160, 640):
        raise ValueError("每帧需要 640 个采样点，特征窗长度应为 160 或 640")
    return audio.reshape(-1, 1, length)


def perturbation_steps(policy, steps, seed):
    if policy == "always":
        return range(1, steps + 1)
    if policy == "off":
        return frozenset()
    if policy != "half" or steps % 2:
        raise ValueError("half 模式要求训练步数为偶数")
    rng = random.Random(f"cmw-video-augmentation/{seed}")
    return frozenset(rng.sample(range(1, steps + 1), steps // 2))


def apply_mask(marked, corrupted, original, mask, perturb):
    x = corrupted if perturb else marked
    return x * (1 - mask) + original * mask


def forward_batch(g, m, batch, dwt, iwt, quiet, feature_samples=640, perturb=True):
    from models.util import stft_to_128x128_batch, istft_from_128x128_batch
    from noise.video_noise.JPEG import DiffJPEG

    image, audio, mask = batch
    size = len(image)
    packed = dwt(image).reshape(size, 48, 64, 64)
    water, _ = g(packed, stft_to_128x128_batch(audio))
    marked = iwt(water.reshape(size, 12, 128, 128)).clamp(0, 1)
    branch = random.randrange(3)
    if branch == 0:
        level = random.randint(1, 15)
        corrupted = (marked + torch.randn_like(marked) * (level / 255)).clamp(0, 1)
    elif branch == 1:
        level = random.randint(70, 94)
        corrupted = DiffJPEG(True, level).cuda()(marked)
    else:
        level = 10000
        corrupted = marked + (
            torch.poisson(marked.detach() * level) / level - marked.detach()
        )

    corrupted = apply_mask(marked, corrupted, image, mask, perturb)
    restored, encoded, _ = g(dwt(corrupted).reshape_as(packed), rev=True)
    recovered = istft_from_128x128_batch(encoded)
    q = m.extract_features_q(feature_windows(audio, feature_samples))
    k = m.extract_features_k(feature_windows(recovered, feature_samples))
    with contextlib.redirect_stdout(quiet):
        logits, labels = m.contrastive_loss(q, k)
    means, counts = components(
        marked,
        image,
        recovered,
        audio,
        iwt(restored.reshape(size, 12, 128, 128)),
        logits,
        labels,
    )
    return (
        means,
        counts,
        dict(noise=("gaussian", "jpeg", "poisson")[branch], level=level),
    )


def configuration(a, index_sha):
    config = dict(
        version=2,
        mask=a.mask,
        seed=a.seed,
        batch=a.batch,
        steps=a.steps,
        channel_order=a.channel_order,
        resize=a.resize,
        audio_sampling=a.audio_sampling,
        index_sha256=index_sha,
        reduction=a.reduction,
        mapping=a.mapping,
        weights=WEIGHTS[a.mapping],
        blocks=6,
        lr=1e-4,
        adam_betas=[0.9, 0.5],
        frame_pixel_size=SIDE,
        segment_samples=SAMPLES,
        sample_rate=16000,
        fps=25,
        feature_samples=a.feature_samples,
        gradient_clip_generator=10.0,
        probe=a.probe,
    )
    if a.video_augmentation != "always":
        selected = perturbation_steps(a.video_augmentation, a.steps, a.seed)
        config["video_augmentation"] = a.video_augmentation
        config["perturbed_steps"] = len(selected)
        config["perturbation_sha256"] = hashlib.sha256(
            json.dumps(sorted(selected)).encode()
        ).hexdigest()
    if a.mask == "random":
        config["random_style"] = a.random_style
    if a.mask == "facial":
        config["face_detector"] = a.face_detector
        config["padding_px"] = 10
        if a.face_detector == "s3fd":
            config["detector_sha256"] = S3FD_SHA
        if a.face_detector == "author":
            author_detector()
            from importlib.metadata import version

            config["detector_packages"] = {
                k: version(k) for k in ("face-recognition", "dlib")
            }
    return config


def prepare_run(a, config, base=HERE / "runs"):
    out = base / a.name
    if out.is_symlink() or base.is_symlink():
        raise ValueError("训练目录及其父目录不能是符号链接")
    path = out / "config.json"
    if a.resume:
        if json.loads(path.read_bytes()) != config or not (out / "latest.pt").is_file():
            raise ValueError("续训需要已有的 latest.pt，且配置须与原实验一致")
    else:
        out.mkdir(parents=True, exist_ok=False)
        path.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    return out


def checkpoint(out, config, step, g, m, opt):
    tmp = out / "latest.pending"
    torch.save(
        dict(
            step=step,
            config=config,
            generator=g.state_dict(),
            moco=m.state_dict(),
            optimizer=opt.state_dict(),
            rng=random.getstate(),
            numpy_rng=np.random.get_state(),
            torch_rng=torch.get_rng_state(),
            cuda_rng=torch.cuda.get_rng_state(),
        ),
        tmp,
    )
    os.replace(tmp, out / "latest.pt")


def restore(path, g, m, config=None, opt=None):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    if config is not None and ck["config"] != config:
        raise ValueError("快照配置与训练配置不一致")
    g.load_state_dict(ck["generator"], strict=True)
    m.load_state_dict(ck["moco"], strict=True)
    if opt is not None:
        opt.load_state_dict(ck["optimizer"])
        random.setstate(ck["rng"])
        np.random.set_state(ck["numpy_rng"])
        torch.set_rng_state(ck["torch_rng"])
        torch.cuda.set_rng_state(ck["cuda_rng"])
    return ck["step"]


def main():
    a = parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("INN 和 MoCo 训练需要 CUDA")
    sys.path[:0] = [str(a.root / "CMW_SAVF"), str(a.root / "assets/t005-table-deps")]
    from models.modules.Inv_arch import VSN
    from models.modules.Subnet_constructor import subnet
    from models.modules.common import DWT, IWT
    from models.network.builder import MoCo

    rows, index_sha = read_index(a.root)
    config = configuration(a, index_sha)
    selected = perturbation_steps(a.video_augmentation, a.steps, a.seed)
    torch.set_num_threads(1)
    random.seed(a.seed)
    np.random.seed(a.seed)
    torch.manual_seed(a.seed)
    s = subnet("DBNet")
    g = VSN(
        {
            "network_G": {
                "in_hi_nc": 1,
                "in_ho_nc": 48,
                "block_num": [6],
                "block_num_rbm": 8,
            }
        },
        s,
        s,
    ).cuda()
    m = MoCo().cuda()
    detector = load_detector(a)
    dwt, iwt = DWT(), IWT()
    opt = torch.optim.Adam(
        [p for net in (g, m) for p in net.parameters() if p.requires_grad],
        lr=config["lr"],
        betas=tuple(config["adam_betas"]),
    )
    if a.probe_checkpoint:
        config.update(
            probe_checkpoint=str(a.probe_checkpoint.resolve()),
            checkpoint_step=restore(a.probe_checkpoint, g, m),
            checkpoint_sha256=hashlib.sha256(
                a.probe_checkpoint.read_bytes()
            ).hexdigest(),
        )
    out = prepare_run(a, config)
    begin = restore(out / "latest.pt", g, m, config, opt) if a.resume else 0
    stop = 1 if a.probe else (a.stop_after or a.steps)
    if not 0 <= begin < stop:
        raise ValueError(f"当前步数为 {begin}，停止步数为 {stop}")
    loader = DataLoader(
        PairedFrames(rows, a, begin, stop),
        batch_size=a.batch,
        num_workers=a.workers,
        pin_memory=True,
        generator=torch.Generator().manual_seed(a.seed),
    )
    print(
        json.dumps(dict(output=str(out), begin=begin, stop=stop, config=config)),
        flush=True,
    )
    start = time.monotonic()
    with open(os.devnull, "w") as quiet, (out / "events.jsonl").open(
        "a", encoding="utf-8"
    ) as log:
        for step, (image, audio, mask, frames) in enumerate(loader, begin + 1):
            mask = replace_mask(detector, image, mask)
            batch = (
                model_image(image.cuda(non_blocking=True), a.channel_order).float()
                / 255,
                audio.cuda(non_blocking=True),
                mask.cuda(non_blocking=True),
            )
            opt.zero_grad(set_to_none=True)
            means, counts, noise = forward_batch(
                g, m, batch, dwt, iwt, quiet, a.feature_samples, step in selected
            )
            if a.video_augmentation != "always":
                noise["applied"] = step in selected
            weights = factors(counts, a.reduction, a.mapping)
            loss = sum(x * weights[key] for key, x in means.items())
            if not torch.isfinite(loss):
                raise FloatingPointError(f"第 {step} 步的损失出现非有限值")
            if a.probe:
                policies = diagnose(means, counts, g, m)
            else:
                loss.backward()
                norm = torch.nn.utils.clip_grad_norm_(
                    g.parameters(), 10.0, error_if_nonfinite=True
                )
                opt.step()
            if step in (begin + 1, 10, 50, stop) or step % 100 == 0:
                record = dict(
                    step=0 if a.probe else step,
                    frames=list(frames),
                    noise=noise,
                    mean_losses={k: v.item() for k, v in means.items()},
                    total=loss.item(),
                    mask_coverage=mask.mean().item(),
                    zero_mask_count=int((mask.flatten(1).sum(1) == 0).sum()),
                    elapsed=time.monotonic() - start,
                )
                if a.probe:
                    record.update(policies=policies, reduction_factors=counts)
                    (out / "probe.json").write_text(
                        json.dumps(record, indent=2, allow_nan=False) + "\n"
                    )
                else:
                    record["pre_clip_generator_grad_l2"] = norm.item()
                line = json.dumps(record, allow_nan=False)
                print(line, file=log, flush=True)
                print(line, flush=True)
            if not a.probe and (step in (1, 100, stop) or step % a.save_every == 0):
                checkpoint(out, config, step, g, m, opt)


if __name__ == "__main__":
    main()
