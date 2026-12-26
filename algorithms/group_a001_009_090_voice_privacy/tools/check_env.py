"""环境自检（doctor）：一条命令看清"这台机器能跑哪几篇、缺什么"。

    python tools/check_env.py
    python tools/check_env.py --json

检查项：python/torch/cuda、ffmpeg、PESQ、espeak-ng（a090）、上游仓库与 junction、
数据集（LibriTTS/LibriSpeech/ARCTIC/THCHS30）、manifest、关键权重、磁盘。

只做检查，不下载、不加载大模型。
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import shutil
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

OK, WARN, FAIL = "PASS", "WARN", "FAIL"
results: list[dict] = []


def add(item: str, status: str, detail: str = "") -> None:
    results.append({"item": item, "status": status, "detail": detail})


def check_python() -> None:
    add("python", OK if sys.version_info[:2] == (3, 10) else WARN, sys.version.split()[0])
    try:
        import torch

        add("torch", OK, torch.__version__)
        if torch.cuda.is_available():
            add("cuda", OK, f"{torch.cuda.get_device_name(0)} / {torch.cuda.get_device_properties(0).total_memory / 1e9:.0f} GB")
        else:
            add("cuda", WARN, "不可用：a001 会很慢，a009/a090 仍可跑")
    except Exception as e:  # noqa: BLE001
        add("torch", FAIL, f"{type(e).__name__}: {e}")


def check_ffmpeg() -> None:
    exe = shutil.which("ffmpeg")
    if not exe:
        try:
            import imageio_ffmpeg

            exe = imageio_ffmpeg.get_ffmpeg_exe()
        except Exception:  # noqa: BLE001
            exe = None
    add("ffmpeg", OK if exe else FAIL, exe or "未找到（MP3/AAC 攻击与 Whisper 都需要）")


def check_pesq() -> None:
    if importlib.util.find_spec("pesq") is None:
        add("PESQ", WARN, "未安装（PyPI 只有 sdist，Windows 需 MSVC；Linux 上 `pip install pesq` 即可）")
        return
    try:
        import numpy as np
        from pesq import pesq

        rng = np.random.default_rng(0)
        x = (rng.standard_normal(16000) * 0.1).astype(np.float32)
        v = pesq(16000, x.astype(np.float64), (x + 1e-3).astype(np.float64), "wb")
        add("PESQ", OK, f"可用（示例 {v:.3f}）")
    except Exception as e:  # noqa: BLE001
        add("PESQ", WARN, f"已安装但调用失败：{type(e).__name__}: {e}")


def check_espeak() -> None:
    exe = shutil.which("espeak-ng") or shutil.which("espeak")
    if exe:
        add("espeak-ng (a090)", OK, exe)
        return
    try:
        import espeakng_loader
        from phonemizer.backend.espeak.wrapper import EspeakWrapper

        EspeakWrapper.set_library(str(espeakng_loader.get_library_path()))
        add("espeak-ng (a090)", OK, "espeakng-loader 自带 DLL")
    except Exception:  # noqa: BLE001
        add("espeak-ng (a090)", WARN, "未找到：a090 的中文/英文前端需要它（Linux 装 espeak-ng 或 pip install espeakng-loader）")


def check_upstream() -> None:
    for name in ("E2E-VGuard", "Enkidu", "speaker-anonymization"):
        p = os.path.join(ROOT, "third_party", name)
        add(f"upstream/{name}", OK if os.path.isdir(p) else FAIL, p if os.path.isdir(p) else "缺：python tasks.py upstream")
    link = os.path.join(ROOT, "third_party", "E2E-VGuard", "checkpoints")
    add("junction checkpoints", OK if os.path.exists(link) else FAIL,
        link if os.path.exists(link) else "缺：python tasks.py link（a001 会 FileNotFoundError）")
    toucan = os.path.join(ROOT, "third_party", "speaker-anonymization", "anonymization",
                          "modules", "tts", "IMSToucan", "Preprocessing", "TextFrontend.py")
    add("IMS-Toucan", OK if os.path.exists(toucan) else WARN,
        "已就位" if os.path.exists(toucan) else "缺：python tools/fetch_toucan.py")


def check_data() -> None:
    data = os.path.join(ROOT, "data", "src")
    want = {
        "LibriTTS/train-clean-100": "a001 全量 80/20（24 kHz）",
        "LibriTTS/test-clean": "a001 Table 1（24 kHz，可选）",
        "LibriSpeech/test-clean": "a009 单说话人 spk4446",
        "LibriSpeech/train-clean-100": "a009 说话人池 / a090 Libri 对照",
        "commonvoice_fr/fr-FR": "a009 Table 7（法语 CommonVoice）",
        "vctk": "a090 Table 2（VCTK 22/48 kHz）",
        "miami/transcripts": "a090 Table 3（Bangor MIAMI 西英混说）",
        "arctic": "a001 Figure 4a（6 说话人）",
        "data_thchs30/data": "a001 Figure 4b（中文）",
    }
    for rel, why in want.items():
        p = os.path.join(data, rel)
        add(f"data/{rel}", OK if os.path.exists(p) else WARN, why)
    mdir = os.path.join(ROOT, "data", "manifests")
    n = len([f for f in os.listdir(mdir) if f.endswith(".jsonl")]) if os.path.isdir(mdir) else 0
    add("manifests", OK if n else WARN, f"{n} 个 .jsonl")


def check_weights() -> None:
    req = ["checkpoints/VITS/pretrained_ljs.pth",
           "checkpoints/GSV/base_models/gsv-v2final-pretrained/s2G2333k.pth",
           "checkpoints/StyleTTS2/base_models/epochs_2nd_00020.pth",
           "checkpoints/CosyVoice/base_models/CosyVoice-300M/campplus.onnx",
           "checkpoints/wavlm/pytorch_model.bin",
           "checkpoints/wav2vec2-base-960h/pytorch_model.bin",
           "checkpoints/ecapa/embedding_model.ckpt",
           "checkpoints/a090/Vocoder.pt"]
    miss = [r for r in req if not os.path.exists(os.path.join(ROOT, r))]
    # ToucanTTS v3 用 ToucanTTS_Meta.pt，旧版用 ToucanTTS.pt，二者任一存在即可
    if not any(os.path.exists(os.path.join(ROOT, "checkpoints", "a090", fn))
               for fn in ("ToucanTTS_Meta.pt", "ToucanTTS.pt")):
        miss.append("checkpoints/a090/ToucanTTS_Meta.pt")
    add("weights", OK if not miss else FAIL,
        "全部就位" if not miss else f"缺 {len(miss)} 个：{miss[:3]}…（python tasks.py pull-weights）")
    dnsmos = os.path.join(ROOT, "checkpoints", "dnsmos", "sig_bak_ovr.onnx")
    add("DNSMOS (a009/a001)", OK if os.path.exists(dnsmos) else WARN,
        "就位" if os.path.exists(dnsmos) else "缺 checkpoints/dnsmos/sig_bak_ovr.onnx")
    asv_orig = os.path.join(ROOT, "checkpoints", "a090", "asv_orig", "exp", "asv_orig")
    add("a090 asv_orig", OK if os.path.isdir(asv_orig) else WARN,
        "就位" if os.path.isdir(asv_orig) else "缺 checkpoints/a090/asv_orig/exp/asv_orig")


def check_gsv() -> None:
    """a001 Table 2 的 GSV 克隆后端：cnhubert + BERT + nltk 数据。"""
    base = os.path.join(ROOT, "third_party", "E2E-VGuard", "tts_models", "gsv",
                        "GPT_SoVITS", "pretrained_models")
    need = {
        "chinese-hubert-base/pytorch_model.bin": "cnhubert",
        "chinese-hubert-base/config.json": "cnhubert cfg",
        "chinese-hubert-base/preprocessor_config.json": "cnhubert preproc",
        "chinese-roberta-wwm-ext-large/pytorch_model.bin": "BERT",
        "chinese-roberta-wwm-ext-large/vocab.txt": "BERT vocab",
    }
    miss = [v for k, v in need.items() if not os.path.exists(os.path.join(base, k))]
    add("GSV 克隆依赖", OK if not miss else WARN,
        "就位" if not miss else f"缺 {miss}（python tools/download_data.py --only gsv_hubert,gsv_bert…）")
    nltk_cands = [
        os.path.join(ROOT, ".cache", "nltk", "corpora", "cmudict"),
        os.path.expanduser("~/nltk_data/corpora/cmudict"),
        "/usr/share/nltk_data/corpora/cmudict",
    ]
    nltk_hit = next((p for p in nltk_cands if os.path.exists(p)), None)
    add("nltk 数据（g2p_en）", OK if nltk_hit else WARN,
        f"就位 ({nltk_hit})" if nltk_hit else "缺：见 docs/data_inventory.md §5")
    for k in ("HTTP_PROXY", "HTTPS_PROXY"):
        v = os.environ.get(k, "")
        if v and "127.0.0.1" in v:
            add(k, WARN, f"指向本机代理 {v}：没有该代理时 HF 下载会失败，跑克隆前先清空")


def check_disk() -> None:
    try:
        free = shutil.disk_usage(ROOT).free / 1e9
        add("disk", OK if free > 20 else WARN, f"{free:.0f} GB 可用")
    except Exception as e:  # noqa: BLE001
        add("disk", WARN, str(e))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()
    check_python()
    check_ffmpeg()
    check_pesq()
    check_espeak()
    check_upstream()
    check_data()
    check_gsv()
    check_weights()
    check_disk()

    if args.json:
        print(json.dumps(results, ensure_ascii=False, indent=2))
    else:
        width = max(len(r["item"]) for r in results)
        for r in results:
            print(f"{r['status']:4s}  {r['item']:{width}s}  {r['detail']}")
        bad = sum(1 for r in results if r["status"] == FAIL)
        warn = sum(1 for r in results if r["status"] == WARN)
        print(f"\n{bad} FAIL / {warn} WARN / {len(results) - bad - warn} PASS")
    return 1 if any(r["status"] == FAIL for r in results) else 0


if __name__ == "__main__":
    sys.exit(main())
