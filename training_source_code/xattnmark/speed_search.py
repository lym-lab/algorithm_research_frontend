"""Appendix C.3.1 speed-factor search benchmark (unbatched latency includes search + detection)."""
from fractions import Fraction
import json
import time

import numpy as np
import torch
import torchaudio.functional as AF

from . import evaluate as ev
from .common import seal, valid, write


def stretch(x, rate):
    f = Fraction(float(rate)).limit_denominator(1000)
    return AF.resample(x, f.numerator, f.denominator)


def evaluate(x, adapter, rate):
    z = stretch(x, rate)
    pad = (-z.size(-1)) % 16000
    frames = torch.nn.functional.pad(z, (0, pad)).reshape(-1, 1, 16000)
    out = adapter.model.detector(frames)
    scores = out["detection_prob"].clone()
    if pad:
        scores[-1] = out["det_probs_frame"][-1, 1, : 16000 - pad].mean()
    prob = scores.mean()
    logits = out["msg_logits"]
    score = prob + logits.sigmoid().std(dim=1, unbiased=False).mean()
    return score.item(), float(prob), logits.mean(0), z.shape[-1], pad


def decode(x, adapter, coarse, fine):
    torch.cuda.synchronize()
    start = time.perf_counter()
    best = (-float("inf"),)
    trace = []

    def scan(a, b, step, phase):
        nonlocal best
        for r in sorted(set(range(a, b + 1, step)) | {b}):
            score, prob, logits, length, pad = evaluate(x, adapter, r / 1000)
            trace.append([phase, r / 1000, length, pad, prob, score - prob, score])
            if score > best[0]:
                best = (score, prob, logits, r)

    if coarse:
        scan(800, 1250, coarse, 1)
        r = best[3]
        scan(max(800, r - coarse), min(1250, r + coarse), fine, 2)
    else:
        scan(1000, 1000, 1, 0)
    bits = np.packbits((best[2] > 0).cpu().numpy())
    pred = int.from_bytes(bits.tobytes(), "big")
    return best[1], pred, best[3] / 1000, time.perf_counter() - start, trace


def search(folder, base, adapter):
    threshold = json.loads((base / "speed_N10000.json").read_text(encoding="utf-8"))["threshold"]
    x = ev.audio(np.load(ev.TEST), adapter.device)
    evaluate(x[:1], adapter, 1)
    parts = []
    for n in (2, 10, 100, 1000):
        users = np.random.default_rng(ev.SEED + n).permutation(max(n, len(x)))[: len(x)] % n
        speeds = np.random.default_rng(ev.SEED).uniform(0.8, 1.25, len(x))
        wm = ev.marked(adapter, x, users)
        for coarse, fine in ((0, 0), (100, 10), (10, 1)):
            key = f"search_{n}_{coarse}"
            parts.append(key)
            if valid(folder, key):
                continue
            rows = []
            for i, g in enumerate(speeds):
                a = stretch(x[i : i + 1], g)
                b = stretch(wm[i : i + 1], g)
                pos, pred, rate, sec, positive = decode(b, adapter, coarse, fine)
                neg, _, _, _, negative = decode(a, adapter, coarse, fine)
                credit = ev.attribution(np.array([pred]), np.arange(n), users[i : i + 1], np.array([True]))
                rows.append(
                    dict(
                        clip=i,
                        user=int(users[i]),
                        speed=g,
                        rate=rate,
                        sec=sec,
                        pos=pos,
                        neg=neg,
                        pred=pred,
                        credit=credit,
                        positive=positive,
                        negative=negative,
                        hit=pos >= threshold,
                        fp=neg >= threshold,
                    )
                )
            write(
                folder / (key + ".json"),
                dict(
                    n=n,
                    coarse=coarse / 1000,
                    fine=fine / 1000,
                    threshold=threshold,
                    trace_fields=["round", "candidate", "samples", "pad", "p", "std", "score"],
                    rows=rows,
                ),
            )
            seal(folder, key, [key + ".json"])
            print(key, flush=True)
    return parts
