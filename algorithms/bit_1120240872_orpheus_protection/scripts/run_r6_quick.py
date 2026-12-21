"""R6 快验:protect(EOT/全块mask)后直接检查 Demucs 侧迁移指标(不过完整攻击链)。

指标:SNR、代理侧人声SIS、Demucs侧人声SIS(目标 <0.7 视为迁移突破)。
用法:python scripts/run_r6_quick.py --tag r6a --T 300 [--eot] [--lam-SEP 10]
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, ".")
import torch  # noqa: E402
import soundfile as sf  # noqa: E402

from src.surrogates import BSRNNSurrogate  # noqa: E402
from src.metrics import SISMetric  # noqa: E402
from src.optimize import protect, OrpheusConfig  # noqa: E402
from scripts.run_protect_smoke import GradEncoder, load  # noqa: E402
from scripts.run_protected_eval import ROOT, SR  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--T", type=int, default=300)
    ap.add_argument("--eot", action="store_true")
    ap.add_argument("--lr", type=float, default=0.003)
    ap.add_argument("--lam-SEP", type=float, default=10.0)
    ap.add_argument("--lam-VS", type=float, default=0.0)
    ap.add_argument("--lam-CONT", type=float, default=0.0)
    ap.add_argument("--lam-SWAP", type=float, default=0.0,
                    help="J:干细胞监督跨轨交换权重(自动读取同名 _voc/_acc)")
    ap.add_argument("--lam-F0", type=float, default=0.0,
                    help="A:F0 后验熵攻击权重(torchcrepe,作用于分离人声)")
    ap.add_argument("--umx", action="store_true",
                    help="E:附加 UMX-L 第二代理隔步交替")
    ap.add_argument("--enc", choices=["ens2", "ens3"], default="ens2",
                    help="ens3 = ResNetSE + HuBERT + Whisper(内容)")
    args = ap.parse_args()

    clip = ROOT / "experiments/baseline/clips/Al_James_-_Schoolboy_Facination.stem.mp4_000_mix.wav"
    ref = ROOT / "experiments/baseline/clips/farref_voc.wav"
    out = ROOT / "experiments/r6" / args.tag
    out.mkdir(parents=True, exist_ok=True)

    x, x_r = load(clip), load(ref)
    stems = None
    if args.lam_SWAP > 0:
        v_p = clip.with_name(clip.name.replace("_mix.wav", "_voc.wav"))
        a_p = clip.with_name(clip.name.replace("_mix.wav", "_acc.wav"))
        stems = (load(v_p).cuda(), load(a_p).cuda())
        print(f"[J] 干细胞监督: {v_p.name} / {a_p.name}", flush=True)
    sur = BSRNNSurrogate(device="cuda")
    sis = SISMetric(backend="resnetse", device="cuda")
    from src.encoders import TorchaudioSSLEncoder
    encs = [GradEncoder(sis), TorchaudioSSLEncoder("hubert_base", device="cuda")]
    if args.enc == "ens3":
        from src.encoders.whisper_enc import WhisperContentEncoder
        encs.append(WhisperContentEncoder(device="cuda"))
    cfg = OrpheusConfig(T=args.T, lr=args.lr, lam_SEP=args.lam_SEP,
                        lam_VS=args.lam_VS, lam_CONT=args.lam_CONT,
                        lam_SWAP=args.lam_SWAP, lam_F0=args.lam_F0,
                        alt_surrogate=args.umx,
                        id_on_vocals=True, eot=args.eot)
    f0_head = None
    if args.lam_F0 > 0:
        from src.encoders.crepe_enc import CrepeF0AttackHead
        f0_head = CrepeF0AttackHead(device="cuda")
    sur2 = None
    if args.umx:
        from src.surrogates.umx_wrapper import UMXSurrogate
        sur2 = UMXSurrogate(device="cuda")
    print(f"[r6] {args.tag} T={args.T} eot={args.eot} lr={args.lr} sep={args.lam_SEP} "
          f"vs={args.lam_VS} cont={args.lam_CONT} swap={args.lam_SWAP} f0={args.lam_F0} "
          f"umx={args.umx}", flush=True)
    x_adv = protect(x, x_r, sur, encs, cfg, stems=stems, f0_head=f0_head,
                    surrogate2=sur2)
    delta = x_adv - x
    snr = 10 * torch.log10((x ** 2).mean() / ((delta ** 2).mean() + 1e-12)).item()
    adv_p = out / "x_adv.wav"
    sf.write(adv_p, x_adv.cpu().numpy()[0], SR)

    with torch.no_grad():
        _, (v0, _) = sur(x)
        _, (va, _) = sur(x_adv)
    s_sur = sis.sis(v0.cpu(), va.cpu(), SR).item()
    del sur, encs
    torch.cuda.empty_cache()

    sep_dir = out / "sep"
    for src in (clip, adv_p):
        subprocess.run([sys.executable, "-m", "demucs", "--two-stems=vocals",
                        "-n", "htdemucs", "-j", "2", "-o", sep_dir, str(src)],
                       check=True, stdout=subprocess.DEVNULL)
    voc_raw = next((sep_dir / "htdemucs" / clip.stem).glob("vocals.wav"))
    voc_adv = next((sep_dir / "htdemucs" / adv_p.stem).glob("vocals.wav"))

    def ld(p):
        w, s = sf.read(p, dtype="float32")
        if w.ndim > 1:
            w = w.mean(axis=1)
        return torch.from_numpy(w).unsqueeze(0)

    a, b = ld(voc_raw), ld(voc_adv)
    s_dem = sis.sis(a, b, SR).item()
    wav_snr = 10 * torch.log10((a ** 2).mean() / (((a - b) ** 2).mean() + 1e-12)).item()
    # F0 偏离一律计算(与是否启用 F0 攻击无关,作为独立中间指标)
    extra = {}
    from src.encoders.crepe_enc import CrepeF0AttackHead
    _ev = CrepeF0AttackHead(device="cuda")
    c_raw, p_raw = _ev.f0_cents(a.cuda(), SR)
    c_adv, p_adv = _ev.f0_cents(b.cuda(), SR)
    m = (p_raw > 0.4) & (p_adv > 0.4)
    extra["F0_dev_cents_median"] = round(
        (c_adv[m] - c_raw[m]).abs().median().item(), 1) if int(m.sum()) > 5 else None
    del _ev
    torch.cuda.empty_cache()
    # J 的直接证据:Demucs"人声"与真伴奏/真人声的相似度对比(交换是否发生)
    if stems is not None:
        vt, at = stems[0].cpu(), stems[1].cpu()
        n2 = min(len(b.squeeze()), len(at.squeeze()))
        bb = b[:, :n2]
        extra["SIS_demucsVoc_vs_trueAcc"] = round(
            sis.sis(bb, at[:, :n2].cpu(), SR).item(), 4)
        extra["SIS_demucsVoc_vs_trueVoc"] = round(
            sis.sis(bb, vt[:, :n2].cpu(), SR).item(), 4)

    row = {"tag": args.tag, "T": args.T, "eot": args.eot, "lr": args.lr,
           "lam_SEP": args.lam_SEP, "lam_SWAP": args.lam_SWAP, "lam_F0": args.lam_F0,
           "SNR_dB": round(snr, 2),
           "SIS_vocals_surrogate": round(s_sur, 4),
           "SIS_vocals_demucs": round(s_dem, 4),
           "waveSNR_vocals_demucs": round(wav_snr, 2), **extra}
    (out / "result.json").write_text(json.dumps(row, indent=2))
    with (ROOT / "experiments/r6/results.ndjson").open("a") as f:
        f.write(json.dumps(row) + "\n")
    print(json.dumps(row, indent=2))


if __name__ == "__main__":
    main()
