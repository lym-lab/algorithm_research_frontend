"""Phase 2 收官冒烟:真实模块(BSRNN 代理 + ResNetSE)接入 protect()。

输入:experiments/baseline/clips/ 的两个真实音乐片段(x 与 proxy x_r);
输出:experiments/smoke/protect/ 下受保护音频 + 指标(损失曲线/SNR/分离人声 SIS/耗时/显存)。
运行:python scripts/run_protect_smoke.py [--T 300]
"""
import argparse
import json
import sys
import time
from pathlib import Path

import soundfile as sf
import torch
import torchaudio.functional as AF

sys.path.insert(0, ".")
from src.surrogates import BSRNNSurrogate  # noqa: E402
from src.metrics import SISMetric  # noqa: E402
from src.optimize import protect, OrpheusConfig, LossLogger  # noqa: E402

SR = 44100


def load(path: Path) -> torch.Tensor:
    wav, s = sf.read(path, dtype="float32")
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    t = torch.from_numpy(wav)
    if s != SR:
        t = AF.resample(t, s, SR)
    return t.unsqueeze(0).cuda()


class GradEncoder(torch.nn.Module):
    """把 ResNetSE 包成 protect() 需要的可微编码器(不带 no_grad)。"""

    def __init__(self, metric: SISMetric):
        super().__init__()
        self.enc = metric.encoder

    def forward(self, wav: torch.Tensor) -> torch.Tensor:
        w = AF.resample(wav, SR, 16000)
        emb = self.enc.encode_batch(w)
        if emb.dim() == 3:
            emb = emb.squeeze(1)
        return emb


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--T", type=int, default=300)
    ap.add_argument("--clips", default="experiments/baseline/clips")
    ap.add_argument("--out", default="experiments/smoke/protect")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    clips = sorted(Path(args.clips).glob("*_mix.wav"))
    assert len(clips) >= 2, "至少需要 2 个片段(x 与 proxy)"
    x = load(clips[0])
    x_r = load(clips[1])
    print(f"x = {clips[0].name}, x_r = {clips[1].name}, T = {args.T}")

    sur = BSRNNSurrogate(device="cuda")
    sis = SISMetric(backend="resnetse", device="cuda")
    encs = [GradEncoder(sis)]

    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    cfg = OrpheusConfig(T=args.T, log_every=max(1, args.T // 6))
    log = LossLogger()
    x_adv = protect(x, x_r, sur, encs, cfg, log)
    dt = time.time() - t0

    delta = x_adv - x
    snr = 10 * torch.log10((x ** 2).mean() / ((delta ** 2).mean() + 1e-12)).item()
    # 分离人声的身份相似度(保护前后)——闭环的核心指标
    with torch.no_grad():
        voc_x = sur(x)[1][0]
        voc_adv = sur(x_adv)[1][0]
        sis_sep = sis.sis(voc_x.cpu(), voc_adv.cpu(), SR).item()
        sis_mix = sis.sis(x.cpu(), x_adv.cpu(), SR).item()

    sf.write(out / "x_adv.wav", x_adv.cpu().numpy()[0], SR)
    sf.write(out / "delta.wav", delta.cpu().numpy()[0], SR)
    result = {
        "T": args.T, "seconds": round(dt, 1),
        "sec_per_iter": round(dt / args.T, 3),
        "peak_vram_GB": round(torch.cuda.max_memory_allocated() / 2 ** 30, 2),
        "SNR_dB": round(snr, 2),
        "SIS_separated_vocals(raw vs adv)": round(sis_sep, 4),
        "SIS_mixture(raw vs adv)": round(sis_mix, 4),
        "loss_curve": log.history,
    }
    (out / "result.json").write_text(json.dumps(result, indent=2, ensure_ascii=False))
    print(json.dumps({k: v for k, v in result.items() if k != "loss_curve"},
                     indent=2, ensure_ascii=False))
    print("损失曲线(首中尾):", log.history[0], log.history[len(log.history) // 2], log.history[-1])


if __name__ == "__main__":
    main()
