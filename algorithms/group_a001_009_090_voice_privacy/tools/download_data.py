"""一键下载论文复现所需的数据集与权重（多连接分片，对限速 CDN 有效）。

用法：
    python tools/download_data.py --list                 # 打印清单（含大小与链接）
    python tools/download_data.py --only libritts_test    # 下载单项
    python tools/download_data.py --group data           # 全部数据集（除训练用大件）
    python tools/download_data.py --group data --all      # 含 train-clean-100 等大件
    python tools/download_data.py --group weights         # 权重（a001 + a090 + 额外 ASV + whisper-large-v3）

说明：
- 走 **多连接分片**（默认 8），实测 OpenSLR 单连接 0.7 MB/s → 8 连接 11 MB/s；
- HF 走 `HF_ENDPOINT`（默认 hf-mirror.com，国内直连 11 MB/s）；
- 断点续传：分片文件 `<dest>.p<i>`，重跑会接着下；
- 大小用 HEAD 取准确值（手工填 MB 差几百字节就会让 tar 报 truncated）。
"""
from __future__ import annotations

import argparse
import os
import sys
import threading
import time

try:
    import requests
except ImportError:
    print("需要 requests：pip install requests")
    sys.exit(1)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data", "src")
CKPT = os.path.join(ROOT, "checkpoints")
HF = os.environ.get("HF_ENDPOINT", "https://hf-mirror.com").rstrip("/")
PROXY = os.environ.get("E2E_PROXY", "")

# key: (说明, url, 本地路径, 组, 是否大件)
ITEMS = {
    # ---------------- 数据集 ----------------
    "librispeech_test": ("LibriSpeech test-clean（a009 的 2600 条，346 MB）",
                         "https://www.openslr.org/resources/12/test-clean.tar.gz",
                         os.path.join(DATA, "librispeech_test_clean.tar.gz"), "data", False),
    "librispeech_dev": ("LibriSpeech dev-clean（约 337 MB）",
                        "https://www.openslr.org/resources/12/dev-clean.tar.gz",
                        os.path.join(DATA, "librispeech_dev_clean.tar.gz"), "data", False),
    "librispeech_train100": ("LibriSpeech train-clean-100（6.4 GB，VPC/ASV 训练用）",
                             "https://www.openslr.org/resources/12/train-clean-100.tar.gz",
                             os.path.join(DATA, "librispeech_train_clean_100.tar.gz"), "data", True),
    "libritts_test": ("LibriTTS test-clean（a001 主数据集，24 kHz，1.23 GB）",
                      "https://www.openslr.org/resources/60/test-clean.tar.gz",
                      os.path.join(DATA, "libritts_test_clean.tar.gz"), "data", False),
    "libritts_dev": ("LibriTTS dev-clean（1.29 GB）",
                     "https://www.openslr.org/resources/60/dev-clean.tar.gz",
                     os.path.join(DATA, "libritts_dev_clean.tar.gz"), "data", False),
    "libritts_train100": ("LibriTTS train-clean-100（7.7 GB，微调 TTS 用，课程不做训练）",
                          "https://www.openslr.org/resources/60/train-clean-100.tar.gz",
                          os.path.join(DATA, "libritts_train_clean_100.tar.gz"), "data", True),
    "thchs30": ("THCHS30（中文多说话人，6.45 GB）",
                "https://www.openslr.org/resources/18/data_thchs30.tgz",
                os.path.join(DATA, "data_thchs30.tgz"), "data", True),
    # ---------------- 权重 ----------------
    "vits": ("VITS pretrained_ljs.pth（145.6 MB，Google Drive 需手动）",
             "https://drive.usercontent.google.com/download?id=1q86w74Ygw2hNzYP9cWkeClGT5X25PvBT&export=download&confirm=t",
             os.path.join(CKPT, "VITS", "pretrained_ljs.pth"), "weights", False),
    "gsv_g": ("GPT-SoVITS s2G2333k.pth（106 MB）",
              f"{HF}/lj1995/GPT-SoVITS/resolve/main/gsv-v2final-pretrained/s2G2333k.pth",
              os.path.join(CKPT, "GSV", "base_models", "gsv-v2final-pretrained", "s2G2333k.pth"), "weights", False),
    "gsv_s1": ("GPT-SoVITS s1bert…ckpt（155 MB）",
               f"{HF}/lj1995/GPT-SoVITS/resolve/main/gsv-v2final-pretrained/s1bert25hz-5kh-longer-epoch=12-step=369668.ckpt",
               os.path.join(CKPT, "GSV", "base_models", "gsv-v2final-pretrained",
                            "s1bert25hz-5kh-longer-epoch=12-step=369668.ckpt"), "weights", False),
    "styletts2": ("StyleTTS2 epochs_2nd_00020.pth（771 MB）",
                  f"{HF}/yl4579/StyleTTS2-LibriTTS/resolve/main/Models/LibriTTS/epochs_2nd_00020.pth",
                  os.path.join(CKPT, "StyleTTS2", "base_models", "epochs_2nd_00020.pth"), "weights", False),
    "campplus": ("CosyVoice CAM++ campplus.onnx（27 MB）",
                 f"{HF}/FunAudioLLM/CosyVoice-300M/resolve/main/campplus.onnx",
                 os.path.join(CKPT, "CosyVoice", "base_models", "CosyVoice-300M", "campplus.onnx"), "weights", False),
    "wavlm": ("WavLM-base-plus（378 MB）",
              f"{HF}/microsoft/wavlm-base-plus/resolve/main/pytorch_model.bin",
              os.path.join(CKPT, "wavlm", "pytorch_model.bin"), "weights", False),
    "wav2vec2": ("wav2vec2-base-960h（361 MB）",
                 f"{HF}/facebook/wav2vec2-base-960h/resolve/main/pytorch_model.bin",
                 os.path.join(CKPT, "wav2vec2-base-960h", "pytorch_model.bin"), "weights", False),
    "ecapa": ("ECAPA-TDNN（声纹，17 MB）",
              f"{HF}/speechbrain/spkrec-ecapa-voxceleb/resolve/main/embedding_model.ckpt",
              os.path.join(CKPT, "ecapa", "embedding_model.ckpt"), "weights", False),
    "asv_xvect": ("X-Vector ASV（a009 Table 2 第二个 ASV，17 MB）",
                  f"{HF}/speechbrain/spkrec-xvect-voxceleb/resolve/main/embedding_model.ckpt",
                  os.path.join(CKPT, "asv", "xvect", "embedding_model.ckpt"), "weights", False),
    "asv_resnet": ("ResNet ASV（62 MB）",
                   f"{HF}/speechbrain/spkrec-resnet-voxceleb/resolve/main/embedding_model.ckpt",
                   os.path.join(CKPT, "asv", "resnet", "embedding_model.ckpt"), "weights", False),
    "whisper_base": ("Whisper base（139 MB）",
                     "https://openaipublic.azureedge.net/main/whisper/models/ed3a0b6b1c0edf879ad9b11b1af5a0e6ab5db9205f891f668f8b0e6c6326e34e/base.pt",
                     os.path.join(CKPT, "whisper", "base.pt"), "weights", False),
    "whisper_lv3": ("Whisper large-v3（3.09 GB，a090 用）",
                    "https://openaipublic.azureedge.net/main/whisper/models/e5b1a55b89c1367dacf97e3e19bfd829a01529dbfdeefa8caeb59b3f1b81dadb/large-v3.pt",
                    os.path.join(CKPT, "whisper", "large-v3.pt"), "weights", True),
    "whisper_medium": ("Whisper medium（论文 a001 的 WER 口径，1.5 GB）",
                       "https://openaipublic.azureedge.net/main/whisper/models/345ae4da62f9b3d59415adc60127b97c714f32e89e936602e85993674d08dcb1/medium.pt",
                       os.path.join(CKPT, "whisper", "medium.pt"), "weights", True),
    "toucan": ("ToucanTTS.pt（a090 TTS，200.8 MB）",
               f"{HF}/Flux9665/ToucanTTS/resolve/main/ToucanTTS.pt",
               os.path.join(CKPT, "a090", "ToucanTTS.pt"), "weights", False),
    "toucan_vocoder": ("Vocoder.pt（124.8 MB）",
                       f"{HF}/Flux9665/ToucanTTS/resolve/main/Vocoder.pt",
                       os.path.join(CKPT, "a090", "Vocoder.pt"), "weights", False),
    "toucan_aligner": ("Aligner.pt（170.3 MB）",
                       f"{HF}/Flux9665/ToucanTTS/resolve/main/Aligner.pt",
                       os.path.join(CKPT, "a090", "Aligner.pt"), "weights", False),
    "toucan_gan": ("embedding_gan.pt（1.3 MB）",
                   f"{HF}/Flux9665/ToucanTTS/resolve/main/embedding_gan.pt",
                   os.path.join(CKPT, "a090", "embedding_gan.pt"), "weights", False),
    # ---- XTTS-v2（a001 Table 2 的零样本单列；HF 单连接只有 ~0.6 MB/s，必须分片）----
    "xtts_model": ("XTTS-v2 model.pth（1.87 GB）",
                   f"{HF}/coqui/XTTS-v2/resolve/main/model.pth",
                   os.path.join(CKPT, "xtts", "model.pth"), "weights", True),
    "xtts_config": ("XTTS-v2 config.json",
                    f"{HF}/coqui/XTTS-v2/resolve/main/config.json",
                    os.path.join(CKPT, "xtts", "config.json"), "weights", False),
    "xtts_vocab": ("XTTS-v2 vocab.json",
                   f"{HF}/coqui/XTTS-v2/resolve/main/vocab.json",
                   os.path.join(CKPT, "xtts", "vocab.json"), "weights", False),
    "xtts_speakers": ("XTTS-v2 speakers_xtts.pth",
                      f"{HF}/coqui/XTTS-v2/resolve/main/speakers_xtts.pth",
                      os.path.join(CKPT, "xtts", "speakers_xtts.pth"), "weights", False),
    # ---- GSV 全量推理所需（Table 2 克隆后端；cnhubert + BERT）----
    "gsv_hubert": ("chinese-hubert-base 权重（a001 GSV 克隆用）",
                   f"{HF}/TencentGameMate/chinese-hubert-base/resolve/main/pytorch_model.bin",
                   os.path.join(ROOT, "third_party", "E2E-VGuard", "tts_models", "gsv", "GPT_SoVITS",
                                "pretrained_models", "chinese-hubert-base", "pytorch_model.bin"),
                   "weights", False),
    "gsv_hubert_cfg": ("chinese-hubert-base config",
                       f"{HF}/TencentGameMate/chinese-hubert-base/resolve/main/config.json",
                       os.path.join(ROOT, "third_party", "E2E-VGuard", "tts_models", "gsv", "GPT_SoVITS",
                                    "pretrained_models", "chinese-hubert-base", "config.json"),
                       "weights", False),
    "gsv_bert": ("chinese-roberta-wwm-ext-large（a001 GSV 克隆用，1.3 GB）",
                 f"{HF}/hfl/chinese-roberta-wwm-ext-large/resolve/main/pytorch_model.bin",
                 os.path.join(ROOT, "third_party", "E2E-VGuard", "tts_models", "gsv", "GPT_SoVITS",
                              "pretrained_models", "chinese-roberta-wwm-ext-large", "pytorch_model.bin"),
                 "weights", True),
    "gsv_bert_cfg": ("chinese-roberta config",
                     f"{HF}/hfl/chinese-roberta-wwm-ext-large/resolve/main/config.json",
                     os.path.join(ROOT, "third_party", "E2E-VGuard", "tts_models", "gsv", "GPT_SoVITS",
                                  "pretrained_models", "chinese-roberta-wwm-ext-large", "config.json"),
                     "weights", False),
    "gsv_bert_vocab": ("chinese-roberta vocab",
                       f"{HF}/hfl/chinese-roberta-wwm-ext-large/resolve/main/vocab.txt",
                       os.path.join(ROOT, "third_party", "E2E-VGuard", "tts_models", "gsv", "GPT_SoVITS",
                                    "pretrained_models", "chinese-roberta-wwm-ext-large", "vocab.txt"),
                       "weights", False),
}


def session() -> requests.Session:
    s = requests.Session()
    if PROXY:
        s.proxies = {"http": PROXY, "https": PROXY}
    s.headers.update({"User-Agent": "Mozilla/5.0"})
    return s


def head_size(url: str) -> int:
    r = session().head(url, timeout=60, allow_redirects=True)
    return int(r.headers.get("content-length") or 0)


def worker(url: str, path: str, start: int, end: int, flag: list, idx: int) -> None:
    want = end - start + 1
    for _ in range(8):
        have = os.path.getsize(path) if os.path.exists(path) else 0
        if have >= want:
            flag[idx] = True
            return
        try:
            r = session().get(url, headers={"Range": f"bytes={start + have}-{end}"}, timeout=90, stream=True)
            if r.status_code not in (200, 206):
                time.sleep(2)
                continue
            with open(path, "ab") as f:
                for c in r.iter_content(1 << 20):
                    f.write(c)
        except Exception:  # noqa: BLE001
            time.sleep(2)
    flag[idx] = os.path.exists(path) and os.path.getsize(path) >= want * 0.999


def fetch(key: str, conn: int = 8) -> bool:
    desc, url, dest, _grp, _big = ITEMS[key]
    os.makedirs(os.path.dirname(dest) or ".", exist_ok=True)
    total = head_size(url)
    if not total:
        print(f"[{key}] 拿不到大小（可能被墙/需授权）：{url}")
        return False
    if os.path.exists(dest) and abs(os.path.getsize(dest) - total) < total * 0.005:
        print(f"[skip] {key} 已完整 {os.path.getsize(dest)/1e6:.1f} MB")
        return True

    step = total // conn
    rng = [(i * step, total - 1 if i == conn - 1 else (i + 1) * step - 1) for i in range(conn)]
    parts = [f"{dest}.p{i}" for i in range(conn)]
    flags = [False] * conn
    th = [threading.Thread(target=worker, args=(url, parts[i], s, e, flags, i))
          for i, (s, e) in enumerate(rng)]
    t0 = time.time()
    for t in th:
        t.start()
    while any(t.is_alive() for t in th):
        time.sleep(8)
        got = sum(os.path.getsize(p) for p in parts if os.path.exists(p))
        print(f"  {key}: {got/1e6:8.1f}/{total/1e6:8.1f} MB  {got/1e6/(time.time()-t0):5.2f} MB/s", flush=True)
    for t in th:
        t.join()
    if not all(flags):
        print(f"[{key}] 有分片未完成，保留 .p* 可续传")
        return False
    with open(dest, "wb") as out:
        for p in parts:
            with open(p, "rb") as f:
                while True:
                    b = f.read(8 << 20)
                    if not b:
                        break
                    out.write(b)
    for p in parts:
        os.remove(p)
    print(f"[ok] {key} -> {dest} ({os.path.getsize(dest)/1e6:.1f} MB, {time.time()-t0:.0f}s)")
    return True


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--only", default="")
    ap.add_argument("--group", choices=["data", "weights", ""], default="")
    ap.add_argument("--all", action="store_true", help="含大件（train-clean-100 / THCHS30 / whisper-large-v3）")
    ap.add_argument("--conn", type=int, default=8)
    a = ap.parse_args()

    if a.list:
        for k, (desc, url, dest, grp, big) in ITEMS.items():
            size = head_size(url)
            print(f"{k:20s} {size/1e6:8.1f} MB {'(大件)' if big else '      '} {grp:8s} {desc}\n{'':20s} {url}")
        return 0

    keys = [k.strip() for k in a.only.split(",") if k.strip()] if a.only else [
        k for k, v in ITEMS.items()
        if (not a.group or v[3] == a.group) and (a.all or not v[4])
    ]
    bad = [k for k in keys if not fetch(k, a.conn)]
    print("==> 失败：" + (", ".join(bad) if bad else "无"))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
