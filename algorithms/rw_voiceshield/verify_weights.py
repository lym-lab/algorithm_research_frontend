"""Verify that all required model weights downloaded from cloud storage exist in ./weights/."""

import hashlib
from pathlib import Path

BASE = Path(__file__).resolve().parent
WEIGHTS = BASE / "weights"

REQUIRED = [
    ("pretrained_bak_5805000.pt", "FreeVC 说话人编码器权重"),
    ("freevc.pth", "FreeVC 语音转换解码器权重"),
    ("WavLM-Large.pt", "WavLM-Large 内容编码器权重"),
    ("pcs_w_best.pt", "RW-VoiceShield 白盒 CS (100k 步)"),
    ("pmse_w_best.pt", "RW-VoiceShield 白盒 MSE (100k 步)"),
    ("pcs_b_best.pt", "RW-VoiceShield 黑盒 CS (30k 步)"),
    ("proxy_vctk_log_best.pt", "VCTK 独立黑盒代理编码器"),
    ("eot_pcs_w_best.pt", "改进信道鲁棒版 EoT-VoiceShield"),
    ("ecapa_source/hyperparams.yaml", "SpeechBrain ECAPA-TDNN 配置"),
    ("ecapa_source/embedding_model.ckpt", "SpeechBrain ECAPA-TDNN 权重"),
]


def main():
    missing = []
    for rel, desc in REQUIRED:
        p = WEIGHTS / rel
        if p.is_file():
            size_mb = p.stat().st_size / (1024 * 1024)
            print(f"[OK] {rel:38s} ({size_mb:6.1f} MB) - {desc}")
        else:
            print(f"[MISSING] {rel:33s} - {desc}")
            missing.append(rel)
    if missing:
        print(f"\n缺少 {len(missing)} 个权重文件，请按 README 中的百度网盘链接下载后放入 {WEIGHTS}")
        raise SystemExit(1)
    print("\n全部权重校验通过，可立即启动 python app.py！")


if __name__ == "__main__":
    main()
