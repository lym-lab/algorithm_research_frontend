"""从 purification 实验中间产物恢复指标(绕开远程编码问题)。"""
import json
import statistics as st
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch  # noqa: E402
import soundfile as sf  # noqa: E402
import torchaudio.functional as AF  # noqa: E402

from src.metrics import SISMetric  # noqa: E402
from scripts.run_protected_eval import ROOT, SR  # noqa: E402


def load_mono(p):
    w, s = sf.read(p, dtype="float32")
    if w.ndim > 1:
        w = w.mean(axis=1)
    t = torch.from_numpy(w).unsqueeze(0)
    return AF.resample(t, s, SR) if s != SR else t


def main():
    tag = sys.argv[1] if len(sys.argv) > 1 else "r12final"
    exp = ROOT / "experiments/main" / tag
    res = json.loads((exp / "result.json").read_text())
    ref = ROOT / "experiments/baseline/clips" / res["ref"]
    t_ref = load_mono(ref)
    pu = ROOT / "experiments/purification" / tag
    sis = SISMetric(backend="resnetse", device="cuda" if torch.cuda.is_available() else "cpu")

    def clone_sis(chain_dir):
        conv = sorted((chain_dir / "converted").glob("*.wav"))
        return round(sis.sis(load_mono(conv[0]), t_ref, SR).item(), 4)

    rows = {
        "clone_raw": res["SIS_cloneRaw_vs_target"],
        "clone_adv": res["SIS_cloneAdv_vs_target"],
        "clone_purified": clone_sis(pu / "chain_purified"),
        "clone_clean_purified": clone_sis(pu / "chain_clean_purified"),
    }
    # 净化对扰动的洗除率(波形)
    x_orig = load_mono(ROOT / "experiments/baseline/clips" / res["clip"]).cuda()
    xp = load_mono(pu / "x_adv_purified.wav").cuda()
    xa = load_mono(exp / "x_adv.wav").cuda()
    snr_before = 10 * torch.log10((x_orig ** 2).mean() / (((xa - x_orig) ** 2).mean() + 1e-12)).item()
    snr_after = 10 * torch.log10((x_orig ** 2).mean() / (((xp - x_orig) ** 2).mean() + 1e-12)).item()
    rows["SNR_before_dB"] = round(snr_before, 2)
    rows["SNR_after_purification_dB"] = round(snr_after, 2)
    out = pu / "results_fixed.json"
    out.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(rows, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
