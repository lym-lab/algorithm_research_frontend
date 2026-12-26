"""Primary 73k evaluation worker (one GPU per process)."""
import json
import os
from pathlib import Path
import sys

import numpy as np
import torch

from .augmentations import EDIT_NAMES, Augmentations
from .common import ARCH, ORDER, QUALITY, digest, seal, valid, write
from .eval_utils import XAttnMarkAdapter, int_to_bits, roc_auc, youden_threshold
from .model import ModelConfig, XAttnMark
from .train import config
from .training import ValBank, _config_hash, evaluate_edit_accuracy

MAIN = "full"
SEED = 119
POOLS = (100, 1000, 10000)
assert set(ORDER) == set(EDIT_NAMES)
POPCOUNT = np.array([bin(i).count("1") for i in range(65536)], dtype=np.uint8)
TEST = Path("paper_eval/test_5s.npy")
VAL = Path("dataset/mixed_paper.npy")


def load(group, out, run):
    root = run / group
    ck = root / "checkpoint_last.pt"
    state = torch.load(ck, map_location="cpu", weights_only=False)
    cfg = state["config"]
    expected = config(run, group)
    if (
        state["step"] != 73000
        or state["config_hash"] != _config_hash(expected)
        or cfg != expected.to_dict()
    ):
        raise ValueError(f"Unexpected checkpoint or recipe: {ck}")
    model = XAttnMark(ModelConfig.from_dict(cfg["model"]))
    model.load_state_dict(state["ema"], strict=True)
    write(
        out / (group + ".json"),
        dict(
            checkpoint=str(ck),
            sha256=digest(ck),
            step=state["step"],
            weights="ema",
            config=cfg,
            gpu=os.getenv("CUDA_VISIBLE_DEVICES"),
            torch=torch.__version__,
        ),
    )
    print("Loaded", group, state["step"], flush=True)
    adapter = XAttnMarkAdapter(model, "cuda")
    ref = json.loads((root / "ema_probe.json").read_text(encoding="utf-8"))
    with torch.no_grad():
        x = audio(np.load(VAL)[384:386], adapter.device)
        bits = torch.tensor([[0, 1] * 8, [1, 0] * 8], device=adapter.device)
        w = model.generator.get_watermark(x, bits)[0]
        o = model.detector(x + w)
        for key, value in (
            ("logits", o["msg_logits"]),
            ("det", o["detection_prob"]),
            ("samples", w[:, 0, ::2000]),
        ):
            np.testing.assert_allclose(value.cpu().numpy(), ref[key], rtol=1e-4, atol=1e-4)
    return adapter, Augmentations(device=torch.device("cuda"))


def protocol(size):
    rng = np.random.default_rng(SEED + size)
    pool = np.arange(size, dtype=np.uint16)
    users = np.concatenate([rng.permutation(size) for _ in range(10000 // size)])
    pairs = np.random.default_rng(SEED).permutation(10000)
    return pool, pairs // 100, users[pairs]


def attribution(pred, pool, truth, positive):
    if not positive.any():
        return None
    pred, truth = pred[positive], truth[positive]
    total = 0.0
    for start in range(0, len(pred), 256):
        sl = slice(start, start + 256)
        dist = POPCOUNT[pred[sl, None] ^ pool[None, :]]
        best = dist.min(1)
        correct = POPCOUNT[pred[sl] ^ truth[sl]] == best
        total += (correct / (dist == best[:, None]).sum(1)).sum()
    return float(total / len(pred))


def audio(data, device):
    return torch.from_numpy(data.astype(np.float32)).unsqueeze(1).to(device) / 32768


def marked(adapter, clean, ids, batch=16):
    msgs = torch.from_numpy(int_to_bits(ids, 16)).to(adapter.device)
    return torch.cat([adapter.embed(x, m) for x, m in zip(clean.split(batch), msgs.split(batch))])


def scores(adapter, aug, edit, clean, wm, indices, seed):
    if edit in ("aac", "mp3"):
        from .supplement_runner import codec_scores

        return codec_scores(adapter, edit, clean, wm, indices, 128)
    positives, negatives, decoded = [], [], []
    for i in range(0, len(indices), 16):
        idx = indices[i : i + 16]
        torch.manual_seed(seed + i)
        x, w = clean[idx], wm[i : i + len(idx)]
        if edit == "crop":
            other = (idx + np.random.default_rng(seed + i).integers(1, len(clean), len(idx))) % len(
                clean
            )
            pairs = [
                aug.apply_pair(edit, a, b, crop_pool=c)[:2]
                for a, b, c in zip(x.split(1), w.split(1), clean[other].split(1))
            ]
            neg, pos = [torch.cat(col) for col in zip(*pairs)]
        else:
            neg, pos, _ = aug.apply_pair(edit, x, w)
        joined = torch.cat([neg, pos])
        cap = max(1, min(len(joined), 160 * 16000 // joined.shape[-1]))
        det, logits = (
            torch.cat(z) for z in zip(*(adapter.detect(part) for part in joined.split(cap)))
        )
        if not (torch.isfinite(det).all() and torch.isfinite(logits).all()):
            raise ValueError("Non-finite detector output: " + edit)
        n, p = det.chunk(2)
        negatives.append(n.cpu().numpy())
        positives.append(p.cpu().numpy())
        bits = (logits[len(idx) :] > 0).cpu().numpy()
        decoded.append(np.packbits(bits, axis=1).copy().view(">u2").ravel().astype(np.uint16))
    return tuple(np.concatenate(a) for a in (positives, negatives, decoded))


def table1(adapter, aug, edits, out):
    test = audio(np.load(TEST), adapter.device)
    val = audio(np.load(VAL)[448:], adapter.device)
    val_idx = np.arange(len(val))
    val_w = marked(adapter, val, np.random.default_rng(120).integers(65536, size=len(val)))
    for size in reversed(POOLS):
        remaining = [e for e in edits if not valid(out, f"{e}_N{size}")]
        if not remaining:
            continue
        pool, idx, truth = protocol(size)
        msgs = torch.from_numpy(int_to_bits(truth, 16)).to(adapter.device)
        wm = torch.cat(
            [adapter.embed(test[idx[i : i + 16]], msgs[i : i + 16]) for i in range(0, len(idx), 16)]
        )
        for edit in remaining:
            key = f"{edit}_N{size}"
            seed = SEED + 100000 * ORDER.index(edit)
            print("Evaluating", key, flush=True)
            if size == 10000:
                vp, vn, _ = scores(adapter, aug, edit, val, val_w, val_idx, seed)
            else:
                with np.load(out / (edit + "_N10000.npz")) as z:
                    vp, vn = z["val_pos"], z["val_neg"]
            t, _, _ = youden_threshold(vp, vn)
            p, n, bits = scores(adapter, aug, edit, test, wm, idx, seed + 20000)
            np.savez_compressed(
                out / (key + ".npz"),
                val_pos=vp,
                val_neg=vn,
                pos=p,
                neg=n,
                pred=bits,
                truth=truth,
                clip=idx,
                pool=pool,
            )
            hit = p >= t
            tpr, fpr = float(hit.mean()), float((n >= t).mean())
            att = attribution(bits, pool, truth, hit)
            write(
                out / (key + ".json"),
                dict(
                    threshold=t,
                    acc=(1 + tpr - fpr) / 2,
                    tpr=tpr,
                    fpr=fpr,
                    auc=roc_auc(p, n),
                    att=att,
                    joint=tpr * att if att is not None else 0.0,
                ),
            )
            seal(out, key, [key + ".json", key + ".npz"])
        del wm
    for edit in edits:
        result = json.loads((out / (edit + "_N10000.json")).read_text(encoding="utf-8"))
        rates = {
            f"N{n}": json.loads((out / f"{edit}_N{n}.json").read_text(encoding="utf-8"))["att"]
            for n in POOLS
        }
        result.pop("joint")
        result.update(rates, att=None if None in rates.values() else float(np.mean(list(rates.values()))))
        write(out / (edit + ".json"), result)
        seal(
            out,
            edit,
            [edit + ".json"] + [f"{edit}_N{n}.{ext}" for n in POOLS for ext in ("json", "npz")],
        )
        print(edit, result, flush=True)


def figure6(group, adapter, aug, out, run):
    path = run / group / "monitor_metrics.jsonl"
    curve = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        if set(r["accs"]) != set(ORDER):
            raise ValueError(str(path))
        if r["step"] % 1000:
            continue
        curve[r["step"]] = float(np.mean([r["accs"][e]["bit_acc"] for e in ORDER]))
    if sorted(curve) != list(range(1000, 73001, 1000)):
        raise ValueError(f"Expected all 73 monitor records in {path}")
    r = evaluate_edit_accuracy(
        adapter.model,
        ValBank(str(VAL)),
        16,
        256,
        adapter.device,
        aug,
        seed=SEED + 100000 + 73000,
        sample_offset=128,
    )
    adapter.model.eval()
    write(out / (group + "_curve.json"), dict(monitor=curve, ema73k={e: r[e]["bit_acc"] for e in ORDER}))


def quality_audio(group, adapter, out):
    x = audio(np.load(TEST), adapter.device)
    y = marked(adapter, x, np.random.default_rng(SEED).permutation(65536)[:100])
    np.save(out / (group + "_wm.npy"), y[:, 0].cpu().numpy())


@torch.no_grad()
def worker(run, group, out):
    torch.set_num_threads(2)
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    if torch.cuda.device_count() != 1:
        raise RuntimeError("Expected one visible GPU")
    adapter, aug = load(group, out, run)
    if group in ARCH and not valid(out, "curve"):
        figure6(group, adapter, aug, out, run)
        seal(out, "curve", [group + "_curve.json"])
    if group in QUALITY and not valid(out, "audio"):
        quality_audio(group, adapter, out)
        seal(out, "audio", [group + "_wm.npy"])
    if group == MAIN:
        edits = [e for e in ORDER if not valid(out, e)]
        print("Remaining edits", edits, flush=True)
        if edits:
            adapter.model.eval()
            table1(adapter, aug, edits, out)


if __name__ == "__main__":
    worker(Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3]))
