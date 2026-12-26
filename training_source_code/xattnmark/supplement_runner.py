"""MusicCaps supplement worker. Entries are committed atomically per unit."""
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch
import torchaudio.functional as AF

from . import evaluate as ev
from .audioseal_baseline import load_audioseal_baseline
from .augmentations import Augmentations, pink
from .codec import ffmpeg_compress
from .common import ORDER, seal, valid, write
from .eval_utils import AudioSealAdapter, int_to_bits
from .supplement_plan import GRID, finished, location

ASSETS = Path(__file__).parent / "assets"


def baseline(device="cuda"):
    return AudioSealAdapter(
        *load_audioseal_baseline(ASSETS / "generator_base.pth", ASSETS / "detector_base.pth", device),
        device,
    )


class Strength(Augmentations):
    value = None

    def apply_audio_edit(self, name, x):
        v = self.value
        if v is None:
            return super().apply_audio_edit(name, x)
        if name == "white_noise":
            return x + v * torch.randn_like(x)
        if name == "pink_noise":
            return pink(x, v)
        if name in ("boost", "duck"):
            return x * (1 + v / 100 if name == "boost" else 1 - v / 100)
        if name == "echo":
            d = round(v * 16000)
            return x + 0.3 * torch.nn.functional.pad(x[..., :-d], (d, 0))
        if name == "resample":
            return torch.cat([AF.resample(AF.resample(b, 16000, v), v, 16000) for b in x.split(2)])
        if name == "speed":
            return AF.resample(x, round(v * 100), 100)
        if name in ("highpass", "lowpass"):
            return getattr(AF, name + "_biquad")(x, 16000, float(v), Q=0.707)
        if name == "encodec":
            if self._encodec is None:
                super().encodec(x[:1])
            self._encodec.set_target_bandwidth(0.75 * v)
            self.expected_nq = int(v)
            return super().encodec(x)
        raise ValueError(name)


def codec_scores(adapter, edit, clean, wm, idx, bitrate):
    def encode(z):
        outputs = []
        queue = deque()

        def consume():
            inp, job = queue.popleft()
            y = inp + (job.result().to(adapter.device) - inp)
            outputs.append(adapter.detect(y))

        with ThreadPoolExecutor(max_workers=5) as executor:
            for block in z.split(16):
                queue.append(
                    (
                        block,
                        executor.submit(ffmpeg_compress, block.cpu(), 16000, edit, f"{bitrate}k", False),
                    )
                )
                if len(queue) >= 7:
                    consume()
            while queue:
                consume()
        p, l = [torch.cat(a) for a in zip(*outputs)]
        if not torch.isfinite(p).all() or not torch.isfinite(l).all():
            raise ValueError(edit)
        return p.cpu().numpy(), l

    neg, _ = encode(clean)
    pos, logits = encode(wm)
    bits = np.packbits((logits > 0).cpu().numpy(), axis=1).copy().view(">u2").ravel().astype(np.uint16)
    return pos, neg[idx], bits


def pairs(n):
    if n != 10:
        return ev.protocol(n)
    perm = np.random.default_rng(ev.SEED).permutation(1000)
    return np.arange(10, dtype=np.uint16), perm // 10, perm % 10


def embed(adapter, x, idx, truth, alpha=1.0, snr=None):
    messages = torch.as_tensor(int_to_bits(truth, 16), device=adapter.device)
    wm = x.new_empty((len(idx), 1, x.shape[-1]))
    gains = []
    for i in range(0, len(idx), 16):
        sl = slice(i, i + 16)
        a = x[idx[sl]]
        w = adapter.embed(a, messages[sl]) - a
        if snr is not None:
            ratio = a.norm(dim=-1, keepdim=True) / w.norm(dim=-1, keepdim=True).clamp_min(1e-12)
            g = ratio * 10 ** (-snr / 20)
            gains.append(g.flatten())
        else:
            g = alpha
        wm[sl] = a + g * w
    if not all(part.isfinite().all() for part in wm.split(512)):
        raise ValueError("Nonfinite marked audio")
    return wm, torch.cat(gains).cpu().numpy() if gains else None


def quality(x, wm, idx, gains, target, folder):
    from pesq import NoUtterancesError, pesq

    clips, ix = np.unique(idx, return_index=True)
    ref = x[clips, 0].cpu().numpy()
    y = wm[ix, 0].cpu().numpy()
    actual = 20 * np.log10(
        np.linalg.norm(ref, axis=-1) / np.maximum(1e-12, np.linalg.norm(y - ref, axis=-1))
    )
    scores = []
    for a, b in zip(ref, y):
        try:
            s = float(pesq(16000, a, b, "wb"))
        except NoUtterancesError:
            s = None
        scores.append(s if s is not None and np.isfinite(s) else None)
    write(
        folder / "quality.json",
        dict(
            target=target,
            indices=ix.tolist(),
            snr=actual.tolist(),
            pesq=scores,
            gain=gains[ix].tolist(),
            overload=float((np.abs(y) > 1).mean()),
        ),
    )
    seal(folder, "quality", ["quality.json"])


def sweep(folder, base, task, adapter, cache=None):
    fields = task.split("_") if not task.startswith("grid_") else ["grid", *task[5:].rsplit("_", 1)]
    kind = fields[0]
    edits = ORDER
    n = 10000
    snr = None
    alpha = 1.0
    aug = Strength(device=torch.device(adapter.device))
    if kind == "grid":
        edits = [fields[1]]
        aug.value = GRID[fields[1]][int(fields[2])]
    elif kind == "alpha":
        alpha = int(fields[1]) / 10
        n = int(fields[2])
    elif kind == "snr":
        snr = int(fields[2])
    else:
        n = int(fields[1])
    parts = list(edits) + (["quality"] if snr is not None else [])
    pool, idx, truth = pairs(n)
    x = ev.audio(np.load(ev.TEST), adapter.device)
    if cache is not None and kind == "grid":
        if "wm" not in cache:
            cache["wm"] = embed(adapter, x, idx, truth)[0]
            cache["idx"], cache["truth"] = idx.copy(), truth.copy()
        if not np.array_equal(idx, cache["idx"]) or not np.array_equal(truth, cache["truth"]):
            raise ValueError("Grid order mismatch")
        wm, gains = cache["wm"], None
    else:
        wm, gains = embed(adapter, x, idx, truth, alpha, snr)
    if snr is not None and not valid(folder, "quality"):
        quality(x, wm, idx, gains, snr, folder)

    def measure(edit, clean, marked, indices, seed):
        if edit in ("aac", "mp3"):
            return codec_scores(adapter, edit, clean, marked, indices, aug.value or 128)
        return ev.scores(adapter, aug, edit, clean, marked, indices, seed)

    if kind in ("as", "grid"):
        val = ev.audio(np.load(ev.VAL)[448:], adapter.device)
        vw = ev.marked(adapter, val, np.random.default_rng(120).integers(65536, size=len(val)))
    for edit in edits:
        if valid(folder, edit):
            continue
        seed = ev.SEED + 100000 * ORDER.index(edit)
        extra = {}
        if kind in ("as", "grid"):
            vp, vn, _ = measure(edit, val, vw, np.arange(len(val)), seed)
            threshold = float(ev.youden_threshold(vp, vn)[0])
            extra = dict(val_pos=vp, val_neg=vn)
        if kind == "grid":
            diagnostic = threshold
        if kind == "as":
            pass
        elif kind == "snr" and fields[1] == "as":
            threshold = json.loads((folder.parent / "as_10000" / (edit + ".json")).read_text(encoding="utf-8"))[
                "threshold"
            ]
        else:
            threshold = json.loads((base / (edit + "_N10000.json")).read_text(encoding="utf-8"))["threshold"]
        p, neg, bits = measure(edit, x, wm, idx, seed + 20000)
        hit = p >= threshold
        att = ev.attribution(bits, pool, truth, hit)
        tpr = float(hit.mean())
        fpr = float((neg >= threshold).mean())
        row = dict(
            edit=edit,
            n=n,
            samples=len(idx),
            threshold=threshold,
            tpr=tpr,
            fpr=fpr,
            acc=(1 + tpr - fpr) / 2,
            att=att,
            joint=att * tpr if att is not None else 0.0,
            hits=int(hit.sum()),
            value=aug.value,
            alpha=alpha,
            snr=snr,
        )
        if kind == "grid":
            row.update(
                auc=float(ev.roc_auc(p, neg)),
                validation_threshold=float(diagnostic),
                validation_acc=float(((p >= diagnostic).mean() + (neg < diagnostic).mean()) / 2),
                valid_negatives=len(neg),
                quantizers=int(aug.value) if edit == "encodec" else None,
            )
        np.savez_compressed(
            folder / (edit + ".npz"), pos=p, neg=neg, pred=bits, truth=truth, clip=idx, pool=pool, **extra
        )
        write(folder / (edit + ".json"), row)
        seal(folder, edit, [edit + ".json", edit + ".npz"])
        print(task, edit, row, flush=True)
    return parts


@torch.no_grad()
def run_unit(run, task, base, root, cache):
    folder = root / task
    folder.mkdir(parents=True, exist_ok=True)
    if finished(folder):
        return
    torch.set_num_threads(2)
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    if torch.cuda.device_count() != 1:
        raise RuntimeError("Expected one GPU")
    started = time.time()
    if task.startswith(("as_", "snr_as_")):
        adapter = baseline()
    elif "adapter" in cache:
        adapter = cache["adapter"]
        write(folder / "full.json", cache["meta"])
    else:
        adapter, _ = ev.load("full", folder, run)
        cache.update(adapter=adapter, meta=json.loads((folder / "full.json").read_text(encoding="utf-8")))
    if task == "examples":
        from .examples import examples

        parts = examples(run, folder, adapter, baseline())
    elif task == "search":
        from .speed_search import search

        parts = search(folder, base, adapter)
    else:
        parts = sweep(folder, base, task, adapter, cache)
    if not all(valid(folder, k) for k in parts):
        raise ValueError(task)
    write(
        folder / "index.json",
        dict(
            task=task,
            parts=parts,
            started=started,
            ended=time.time(),
            device=os.getenv("CUDA_VISIBLE_DEVICES"),
            gpu=torch.cuda.get_device_name(),
            torch=torch.__version__,
        ),
    )
    seal(folder, "unit", ["index.json"])


if __name__ == "__main__":
    run = Path(sys.argv[1])
    tasks = sys.argv[2:]
    if len(tasks) > 1 and not all(k.startswith("grid_") for k in tasks):
        raise ValueError(tasks)
    base, root = location(run)
    cache = {}
    for task in tasks:
        run_unit(run, task, base, root, cache)
