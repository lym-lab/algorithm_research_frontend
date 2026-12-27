"""同一说话人的录音按参数顺序依次发布。"""
import argparse
import hashlib
import json
import random
import shutil
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from scipy.signal import resample_poly

from n019.audio import round_durations_with_residual
from n019.duration import load_duration_checkpoint
from n019.joint_selector import JointSelector
from n019.speaker import SpeakerEmbedder
from n019.units import HubertFrameExtractor, KMeansCodebook
from n019.vocoder import load_generator
from n019.wer_eval_vpc import trusted_checkpoint_loading


def seed(key, index):
    data = hashlib.sha256(f"core26/{index}/{key}".encode()).digest()
    return int.from_bytes(data[:8], "little")


@torch.inference_mode()
def render(args):
    dev = args.device
    hub = HubertFrameExtractor(args.base / "hubert", dev, layer=6)
    book = KMeansCodebook.load(args.base / "kmeans_k200.npz")
    dur, _ = load_duration_checkpoint(args.du / "pred_duration.pt", device=dev)
    gen, _ = load_generator(args.du / f"{args.voice}_vocoder.pt", dev)
    fixed = (
        json.loads(args.targets.read_text(encoding="utf-8")) if args.targets else None
    )

    def predict(x):
        frames = hub.extract([torch.from_numpy(x)])[0][0]
        codes = book.assign(frames, device=dev)
        u = torch.unique_consecutive(codes).to(dev)
        y = dur(u[None], None)[0].cpu().clamp_min(0).numpy()
        return u.cpu().numpy(), y

    records = []
    with np.load(args.du / f"{args.voice}_target_bank.npz") as bank:
        speakers = sorted(bank.files)
        for i, path in enumerate(args.input):
            key = path.stem
            x, sr = sf.read(path, dtype="float32")
            if sr != 16000 or x.ndim != 1 or not np.isfinite(x).all():
                raise ValueError(f"{path} 需要 16 kHz 单声道语音")
            ids = (
                fixed[key][:6]
                if fixed is not None
                else random.Random(seed(key, 101)).sample(speakers, 6)
            )
            if len(set(ids)) != 6 or any(t not in speakers for t in ids):
                raise ValueError(f"{key} 需要六个不同的目标说话人")
            base = predict(x)
            paths = [path]
            for h, target in enumerate(ids):
                u, y = (
                    base
                    if h < 4
                    else predict(
                        resample_poly(x, 90 if h == 4 else 110, 100).astype("float32")
                    )
                )
                if h >= 2:
                    rng = np.random.default_rng(seed(key, h))
                    knots = np.arange(0, len(u) + 16, 16)
                    curve = np.interp(
                        np.arange(len(u)), knots, rng.normal(0, 0.075, len(knots))
                    )
                    delta = (0, 0, 0.205, -0.205, 0.10, -0.10)[h]
                    y = y * np.exp(np.clip(delta + curve, -0.33, 0.33))
                dt = round_durations_with_residual(
                    torch.as_tensor(y), minimum_one=True
                ).numpy()
                seq = torch.as_tensor(np.repeat(u, dt), device=dev)
                emb = torch.as_tensor(bank[target], device=dev, dtype=torch.float32)
                wave = gen(seq[None], emb.view(1, -1))[0, 0].cpu().float().numpy()
                if not np.isfinite(wave).all():
                    raise ValueError(f"{key} 候选 {h} 合成异常")
                dest = args.out / f"{i:04d}-{h}.wav"
                sf.write(dest, wave, 16000, subtype="PCM_16")
                paths.append(dest)
            records.append((key, ids, paths))
    return records


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--voice", choices=("nt", "ecapa"), required=True)
    p.add_argument("--input", type=Path, nargs="+", required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--device", type=torch.device, default="cpu")
    p.add_argument("--targets", type=Path)
    p.add_argument("--render-only", action="store_true")
    for name, folder in dict(
        base="../../models/base",
        du="../../models/du",
        wpro="models/wpro",
        asv="models/vpc/exp/asv_orig",
    ).items():
        p.add_argument("--" + name, type=Path, default=folder)
    args = p.parse_args()
    if len({p.stem for p in args.input}) != len(args.input):
        p.error("同一批录音需使用不同的文件名")
    args.out.mkdir(parents=True, exist_ok=False)
    records = render(args)
    mapping = {k: t for k, t, _ in records}
    (args.out / "targets.json").write_text(
        json.dumps(mapping, indent=2), encoding="utf-8"
    )
    if args.render_only:
        return
    features = [{} for _ in records]
    for kind, model in (("nt", args.wpro), ("ecapa", args.asv)):
        with trusted_checkpoint_loading():
            enc = SpeakerEmbedder(kind, model, args.device)
        for feat, (_, _, paths) in zip(features, records):
            feat[kind] = np.stack([enc.embed_file(t).numpy() for t in paths])
        del enc
    selector = JointSelector.frozen()
    with (args.out / "choices.jsonl").open("w", encoding="utf-8") as log:
        for i, (key, ids, paths) in enumerate(records):
            pick = selector.select(features[i])
            j = pick["selected"]
            result = args.out / f"{i:04d}-selected.wav"
            shutil.copyfile(paths[j + 1], result)
            print(
                json.dumps(dict(id=key, target=ids[j], output=result.name, **pick)),
                file=log,
            )


if __name__ == "__main__":
    main()
