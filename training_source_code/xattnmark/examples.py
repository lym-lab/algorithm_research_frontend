"""Figures 11/12 and Table 12 (runtime, FLOPs, and early mel penalty visualization)."""
import base64
from itertools import islice
import json
import struct
import time
import zlib

import numpy as np
import torch
from torch import nn

from . import evaluate as ev
from .common import digest, seal, write
from .losses import TFMaskingLoss
from .train import config


def timed(module, call, extra):
    mac = [extra]
    more = [0]

    def count(layer, inputs, out):
        if isinstance(layer, nn.Conv1d):
            mac[0] += out.numel() * layer.weight[0].numel()
        elif isinstance(layer, nn.ConvTranspose1d):
            mac[0] += inputs[0].numel() * layer.weight[0].numel()
            more[0] += (out.shape[-1] - inputs[0].shape[-1]) * layer.weight.numel() * out.shape[0]
        elif isinstance(layer, nn.Linear):
            mac[0] += out.numel() * layer.in_features
        elif isinstance(layer, nn.LSTM):
            mac[0] += inputs[0].numel() // layer.input_size * sum(
                p.numel() for p in layer.parameters() if p.ndim == 2
            )

    hooks = [m.register_forward_hook(count) for m in module.modules()]
    try:
        call()
    finally:
        for hook in hooks:
            hook.remove()
    for _ in range(20):
        call()
    torch.cuda.synchronize()
    wall = time.perf_counter()
    events = [torch.cuda.Event(enable_timing=True) for _ in range(101)]
    events[0].record()
    for event in events[1:]:
        call()
        event.record()
    torch.cuda.synchronize()
    elapsed = (time.perf_counter() - wall) * 10
    ms = [a.elapsed_time(b) for a, b in zip(events, events[1:])]
    return dict(
        params=sum(p.numel() for p in module.parameters()),
        flops_est=2 * mac[0],
        dense_flops=2 * (mac[0] + more[0]),
        wall_ms=elapsed,
        MiB=sum(p.numel() * p.element_size() for p in module.parameters()) / 2 ** 20,
        ms=float(np.mean(ms)),
        std_ms=float(np.std(ms)),
    )


def stats(run, x, b, ours, other):
    with (run / "full/metrics.jsonl").open(encoding="utf-8") as f:
        records = [json.loads(s) for s in islice(f, 100)]
        secs = [r["sec"] for r in records]
    if len(secs) != 100:
        raise ValueError("Incomplete timing log")
    rows = []
    for name, gen, det in [
        ("XAttnMark", ours.model.generator, ours.model.detector),
        ("AudioSeal", other.gen, other.det),
    ]:
        for batch in [1, 16]:
            xx, bb = x.repeat(batch, 1, 1), b.repeat(batch, 1)
            g = timed(gen, lambda: gen.get_watermark(xx, bb), batch * 16 * 50 * 32 if name == "XAttnMark" else 0)
            d = timed(det, lambda: det(xx), batch * (16000 * 16 * 32 + 2 * 16 * 16 * 32) if name == "XAttnMark" else 0)
            ps = list(dict.fromkeys([*gen.parameters(), *det.parameters()]))
            both = timed(nn.ModuleList([gen, det]), lambda: det(xx + gen.get_watermark(xx, bb)[0]), 0)
            both.update(
                params=sum(p.numel() for p in ps),
                flops_est=g["flops_est"] + d["flops_est"],
                dense_flops=g["dense_flops"] + d["dense_flops"],
            )
            for component, v in zip(["Generator", "Detector", "Combined"], [g, d, both]):
                rows.append(
                    dict(
                        method=name,
                        component=component,
                        batch=batch,
                        samples=16000,
                        **v,
                        segments_s=batch * 1000 / v["ms"],
                        gpu=torch.cuda.get_device_name(),
                        train_wall_sec=float(np.mean([r["wall_sec"] for r in records]))
                        if name == "XAttnMark" and component == "Combined"
                        else None,
                        train_sec=float(np.mean(secs))
                        if name == "XAttnMark" and component == "Combined"
                        else None,
                    )
                )
    return rows


def penalty(loss, x, y):
    a = loss.mel(x)[:, 0]
    b = loss.mel(y)[:, 0]
    energy = torch.where(a > loss.alpha_s * a.amax(-1, keepdim=True), 20 * a.clamp_min(loss.eps).log10(), -1e4)
    peak = torch.full_like(a, -1e4)
    for delta, cost in enumerate(loss.costs, start=-loss.r_b):
        shifted = energy.roll(delta, dims=-1)
        if delta > 0:
            shifted[..., :delta] = -1e4
        if delta < 0:
            shifted[..., delta:] = -1e4
        peak = torch.maximum(peak, (shifted[:, None] - cost[..., None]).amax(2))
    masked = peak > 20 * b.clamp_min(loss.eps).log10()
    weight = (1 + masked.float() * 10 ** (peak.clamp(-120, 120) / 20)).reciprocal()
    err = (a - b).square() * weight
    torch.testing.assert_close(err.sum((-1, -2)).mean(), loss(y, x), rtol=2e-5, atol=1e-7)
    return a, weight, err


def heat(array, lo, hi):
    v = np.clip((array[::-1] - lo) / max(hi - lo, 1e-10), 0, 1)
    colors = np.array(
        [[26, 45, 103], [29, 101, 162], [83, 180, 181], [245, 226, 135], [229, 103, 60], [147, 29, 48]]
    )
    ramp = np.linspace(0, 1, len(colors))
    data = np.stack([np.interp(v, ramp, p) for p in colors.T], -1).astype("uint8")

    def chunk(tag, body):
        return struct.pack(">I", len(body)) + tag + body + struct.pack(">I", zlib.crc32(tag + body))

    h, w = v.shape
    raw = b"".join(b"\0" + row.tobytes() for row in data)
    png = (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", struct.pack(">2I5B", w, h, 8, 2, 0, 0, 0))
        + chunk(b"IDAT", zlib.compress(raw))
        + chunk(b"IEND", b"")
    )
    return "data:image/png;base64," + base64.b64encode(png).decode()


def plot(folder, arr, meta):
    def start(title, h):
        return [
            f'<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" '
            f'viewBox="0 0 1220 {h}" font-family="Arial,sans-serif" fill="#17314b">'
            f'<rect width="100%" height="100%" fill="white"/>'
            f'<text x="28" y="35" font-size="21" font-weight="bold">{title}</text>'
        ]

    def img(x, y, v, lo, hi, w=350, h=144):
        s.append(f'<image x="{x}" y="{y}" width="{w}" height="{h}" preserveAspectRatio="none" xlink:href="{heat(v, lo, hi)}"/>')

    def txt(x, y, t):
        s.append(f'<text x="{x}" y="{y}" font-size="14">{t}</text>')

    s = start("Figure 11    /    MusicCaps    /    Original signal and watermark residuals", 688)
    for x, t in zip((110, 485, 860), ("Waveform   /   row peak normalized", "STFT   /   0 to 8 kHz", "Mel   /   80 bands")):
        txt(x, 70, t)
    for i, label in enumerate(("Original", "XAttnMark", "AudioSeal")):
        y = 85 + 184 * i
        txt(12, y + 63, label)
        signal = arr["wave"][i]
        peak = max(1e-9, np.abs(signal).max())
        txt(12, y + 84, f"±{peak:.4f}")
        a = signal.reshape(400, -1) * (70 / peak)
        path = " ".join(f"M{110 + j * 0.865:.1f} {y + 72 - lo:.2f}V{y + 72 - hi:.2f}" for j, (lo, hi) in enumerate(zip(a.min(1), a.max(1))))
        s.append(f'<path d="{path}" stroke="#17668e" stroke-width="1"/>')
        for x, k in [(485, "stft"), (860, "mel")]:
            db = 20 * np.log10(arr[k][i].clip(1e-9))
            img(x, y, db - db.max(), -80, 0, w=340)
    txt(110, 645, "Time   0 to 5 s in each panel. Frequency increases upward. Spectra relative to each panel peak.")
    img(870, 630, np.linspace(0, 1, 128)[None, :], 0, 1, 240, 10)
    txt(868, 660, "−80 dB")
    txt(1080, 660, "0 dB")
    (folder / "Figure11.svg").write_text("".join(s) + "</svg>", encoding="utf-8")

    s = start(f'Figure 12    /    Early XAttnMark EMA at {meta["step"]} steps    /    Mel penalty', 378)
    for x, label, key in [
        (42, "Original mel amplitude (dB)", "ref"),
        (433, "Penalty coefficient 1 / lambda", "weight"),
        (824, "Weighted squared error (dB)", "error"),
    ]:
        a = arr[key]
        if key == "weight":
            lo, hi = 0, 1
        else:
            a = (10 if key == "error" else 20) * np.log10(a.clip(1e-12))
            hi = float(a.max())
            lo = hi - 70
        txt(x, 75, label)
        img(x, 91, a, lo, hi, 350, 192)
        img(x, 296, np.linspace(0, 1, 128)[None, :], 0, 1, 350, 9)
        txt(x, 325, f"{lo:.1f}")
        txt(x + 317, 325, f"{hi:.1f}")
    txt(42, 357, "Time   0 to 1 s    /    80 mel bands, low to high from bottom to top    /    Blue indicates lower values")
    (folder / "Figure12.svg").write_text("".join(s) + "</svg>", encoding="utf-8")


def examples(run, folder, ours, other):
    rng = np.random.default_rng(119)
    clip = int(rng.integers(100))
    user = int(rng.integers(10000))
    x = ev.audio(np.load(ev.TEST)[[clip]], ours.device)
    b = torch.as_tensor(ev.int_to_bits(np.array([user]), 16), device=ours.device)
    cfg = config(run, "full")
    write(folder / "stats.json", stats(run, x[..., :16000], b, ours, other))
    loss = TFMaskingLoss(**cfg.tf_params).to(ours.device)
    wav = torch.cat([x, ours.embed(x, b) - x, other.embed(x, b) - x])[:, 0]
    stft = torch.stft(wav, 1024, 256, 1024, torch.hann_window(1024, device=ours.device), return_complex=True).abs()
    arr = dict(wave=wav, mel=loss.mel(wav), stft=stft)
    step = 1000
    path = run / "full/checkpoint_0001000.pt"
    ck = torch.load(path, map_location="cpu", weights_only=False)
    if ck["step"] != step or ck["config"]["quality_policy"] != "paper_final_v1":
        raise ValueError(path)
    ours.model.load_state_dict(ck["ema"], strict=True)
    a = x[..., :16000]
    ref, weight, err = penalty(loss, a, ours.embed(a, b))
    arr.update(ref=ref[0], weight=weight[0], error=err[0])
    arr = {k: v.cpu().numpy() for k, v in arr.items()}
    np.savez_compressed(folder / "tiles.npz", **arr)
    meta = dict(step=step, early=str(path), sha256=digest(path), clip=clip, user=user)
    write(folder / "sample.json", meta)
    plot(folder, arr, meta)
    seal(folder, "examples", ["stats.json", "sample.json", "tiles.npz", "Figure11.svg", "Figure12.svg"])
    return ["examples"]
