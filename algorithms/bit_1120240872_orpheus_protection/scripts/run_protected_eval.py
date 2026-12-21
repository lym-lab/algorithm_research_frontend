"""端到端保护效果验证(ORPHEUS 复现的核心实验)。

流程:
  x --protect(BSRNN代理+ResNetSE, T迭代)--> x_adv
  x  --Demucs→Seed-VC--> clone_raw
  x_adv --Demucs→Seed-VC--> clone_adv
指标(论文 Eq.15 与 Table 4 语义):
  SIS(clone_raw, clone_adv)   保护前后克隆的相似度 —— 越低破坏越强
  SIS(clone_raw, target) / SIS(clone_adv, target) —— 克隆向目标的成功度,保护后应明显下降
  SNR(x, x_adv)
输出:experiments/main/<tag>/ 音频 + result.json;汇总行追加 experiments/main/results.ndjson
用法:python scripts/run_protected_eval.py --clip <mix.wav> --ref <目标参考voc.wav> \
     [--T 1000] [--tag main001] [--lam-ID 1.0] [--lam-SEP 1.0] [--lam-PQ 1.0]
"""
import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

import soundfile as sf
import torch
import torchaudio.functional as AF

sys.path.insert(0, ".")
from src.surrogates import BSRNNSurrogate  # noqa: E402
from src.metrics import SISMetric  # noqa: E402
from src.optimize import protect, OrpheusConfig  # noqa: E402
from scripts.run_protect_smoke import GradEncoder, load  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
SR = 44100


def attack_chain(mix_wav: Path, ref: Path, workdir: Path, role: str = "target") -> Path:
    """Demucs→Seed-VC，返回克隆音频路径。

    role="target"（ORPHEUS 主威胁模型）：攻击者分离受保护混音作为目标歌手音色参考(--target)，
      另取一首源歌(--source)进行音色克隆。
    role="source"（内容/翻唱迁移视角）：受保护分离人声作为源旋律/歌词(--source)，ref 作为目标音色(--target)。
    """
    workdir.mkdir(parents=True, exist_ok=True)
    subprocess.run([sys.executable, "-m", "demucs", "--two-stems=vocals",
                    "-n", "htdemucs", "-j", "2", "--out", workdir / "sep",
                    str(mix_wav)], check=True,
                   env={**os.environ})
    sep_voc = next((workdir / "sep" / "htdemucs").glob("*/vocals.wav"))
    out = workdir / "converted"
    src_arg, tgt_arg = (str(ref), str(sep_voc)) if role == "target" else (str(sep_voc), str(ref))
    subprocess.run([sys.executable, "inference.py",
                    "--source", src_arg, "--target", tgt_arg,
                    "--output", str(out),
                    "--checkpoint", str(ROOT / "checkpoints/seed-vc/"
                                        "DiT_seed_v2_uvit_whisper_base_f0_44k_bigvgan_pruned_ft_ema_v2.pth"),
                    "--config", str(ROOT / "checkpoints/seed-vc/"
                                    "config_dit_mel_seed_uvit_whisper_base_f0_44k.yml"),
                    "--f0-condition", "true", "--auto-f0-adjust", "true",
                    "--fp16", "true"],
                   check=True, cwd=ROOT / "repos" / "seed-vc",
                   env={**os.environ})
    return sorted(out.glob("*.wav"))[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clip", required=True)
    ap.add_argument("--ref", required=True)
    ap.add_argument("--T", type=int, default=1000)
    ap.add_argument("--tag", default="main001")
    ap.add_argument("--lam-ID", type=float, default=1.0)
    ap.add_argument("--lam-SEP", type=float, default=1.0)
    ap.add_argument("--lam-PQ", type=float, default=1.0)
    ap.add_argument("--lam-id-in", type=float, default=1.0,
                    help="L_ID 内部 targeted/untargeted 权重(论文 Eq.9 λid)")
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--enc", choices=["resnetse", "ens2", "ens3"], default="resnetse",
                    help="ens2 = ResNetSE+HuBERT;ens3 = 再加 Whisper 内容编码器")
    ap.add_argument("--id-on-vocals", action="store_true",
                    help="L_ID 作用于分离人声(论文 Fig.2 设定)")
    ap.add_argument("--eot", action="store_true", help="R6:变换期望抗迁移")
    ap.add_argument("--lam-VS", type=float, default=0.0, help="R7:人声能量抑制权重")
    ap.add_argument("--lam-CONT", type=float, default=0.0, help="R9:人声←伴奏污染权重")
    ap.add_argument("--lam-SWAP", type=float, default=0.0,
                    help="J:干细胞监督跨轨交换(自动读取同名 _voc/_acc)")
    ap.add_argument("--lam-F0", type=float, default=0.0,
                    help="A:F0 后验熵攻击权重(torchcrepe)")
    ap.add_argument("--umx", action="store_true",
                    help="E:UMX-L 第二代理隔步交替")
    ap.add_argument("--eps", type=float, default=0.015,
                    help="H:扰动幅度预算(论文 0.015)")
    ap.add_argument("--role", choices=["target", "source"], default="target",
                    help="target=ORPHEUS主威胁模型(窃取受保护歌手音色); source=源端内容迁移视角")
    args = ap.parse_args()

    out_dir = ROOT / "experiments" / "main" / args.tag
    out_dir.mkdir(parents=True, exist_ok=True)
    clip, ref = Path(args.clip).resolve(), Path(args.ref).resolve()

    # 1) 保护
    x, x_r = load(clip), load(ref)
    sur = BSRNNSurrogate(device="cuda")
    sis = SISMetric(backend="resnetse", device="cuda")
    encs = [GradEncoder(sis)]
    if args.enc in ("ens2", "ens3"):
        from src.encoders import TorchaudioSSLEncoder
        encs.append(TorchaudioSSLEncoder("hubert_base", device="cuda"))
    if args.enc == "ens3":
        from src.encoders.whisper_enc import WhisperContentEncoder
        encs.append(WhisperContentEncoder(device="cuda"))
    cfg = OrpheusConfig(T=args.T, lam_ID=args.lam_ID, lam_SEP=args.lam_SEP,
                        lam_PQ=args.lam_PQ, lam_id=args.lam_id_in, lr=args.lr,
                        eps=args.eps,
                        id_on_vocals=args.id_on_vocals, eot=args.eot,
                        lam_VS=args.lam_VS, lam_CONT=args.lam_CONT,
                        lam_SWAP=args.lam_SWAP, lam_F0=args.lam_F0,
                        alt_surrogate=args.umx,
                        log_every=max(1, args.T // 10))
    stems = None
    if args.lam_SWAP > 0:
        v_p = clip.with_name(clip.name.replace("_mix.wav", "_voc.wav"))
        a_p = clip.with_name(clip.name.replace("_mix.wav", "_acc.wav"))
        if v_p.exists() and a_p.exists():
            stems = (load(v_p), load(a_p))
            print(f"[J] stems: {v_p.name} / {a_p.name}", flush=True)
        else:
            print("[J] 警告:未找到同名干细胞,SWAP 损失禁用", flush=True)
    f0_head = None
    if args.lam_F0 > 0:
        from src.encoders.crepe_enc import CrepeF0AttackHead
        f0_head = CrepeF0AttackHead(device="cuda")
    sur2 = None
    if args.umx:
        from src.surrogates.umx_wrapper import UMXSurrogate
        sur2 = UMXSurrogate(device="cuda")
    print(f"[protect] T={args.T} lr={args.lr} enc={args.enc} idv={args.id_on_vocals} "
          f"eot={args.eot} vs={args.lam_VS} cont={args.lam_CONT} swap={args.lam_SWAP} "
          f"f0={args.lam_F0} umx={args.umx} "
          f"λ=({args.lam_SEP},{args.lam_ID},{args.lam_PQ}) inner_id={args.lam_id_in}",
          flush=True)
    x_adv = protect(x, x_r, sur, encs, cfg, stems=stems, f0_head=f0_head,
                    surrogate2=sur2)  # 修复:此前误传单编码器
    delta = x_adv - x
    snr = 10 * torch.log10((x ** 2).mean() / ((delta ** 2).mean() + 1e-12)).item()
    adv_path = out_dir / "x_adv.wav"
    sf.write(adv_path, x_adv.cpu().numpy()[0], SR)
    del sur, encs, sur2, f0_head
    torch.cuda.empty_cache()

    # 2) 双攻击链
    print(f"[chain] raw (role={args.role})...", flush=True)
    clone_raw = attack_chain(clip, ref, out_dir / "chain_raw", role=args.role)
    print(f"[chain] adv (role={args.role})...", flush=True)
    clone_adv = attack_chain(adv_path, ref, out_dir / "chain_adv", role=args.role)

    # 3) 指标：role="target" 对受害歌手真实人声计算相似度；role="source" 对 ref 计算
    c_raw, c_adv = load(clone_raw), load(clone_adv)
    victim_voc = clip.with_name(clip.name.replace("_mix.wav", "_voc.wav"))
    eval_ref_path = victim_voc if (args.role == "target" and victim_voc.exists()) else ref
    t_ref = load(eval_ref_path)
    row = {
        "tag": args.tag, "clip": clip.name, "ref": ref.name, "role": args.role,
        "T": args.T, "lr": args.lr, "enc": args.enc,
        "lam": [args.lam_SEP, args.lam_ID, args.lam_PQ],
        "SNR_dB": round(snr, 2),
        "SIS_cloneRaw_vs_cloneAdv": round(sis.sis(c_raw, c_adv, SR).item(), 4),
        "SIS_cloneRaw_vs_target": round(sis.sis(c_raw, t_ref, SR).item(), 4),
        "SIS_cloneAdv_vs_target": round(sis.sis(c_adv, t_ref, SR).item(), 4),
    }
    (out_dir / "result.json").write_text(json.dumps(row, indent=2, ensure_ascii=False))
    nd = ROOT / "experiments/main/results.ndjson"
    with nd.open("a") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(json.dumps(row, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
