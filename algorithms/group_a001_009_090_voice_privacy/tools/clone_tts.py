"""Table 2 协议的"克隆"工具：用一条（受保护）音频当参考，克隆出语音并量 WER / SIM。

论文 a001 Table 2 的口径：
    攻击者拿到公开发布的音频 x' → 零样本 TTS 克隆 G(x') → 用 Whisper 转写克隆音算 WER（越高越好），
    用 ECAPA 算原说话人与克隆音的相似度 SIM（越低越好）。

本工具把"TTS"做成可替换后端：
  --tts toucan   （默认）用 a090 引擎里的 IMS-Toucan：ECAPA(x') → 说话人 embedding → 合成。
                 纯 CPU 可跑，约 1–2 分钟/条；这是目前唯一**本地可运行**的零样本 TTS。
  --tts gsv      GSV 零样本克隆（需要 chinese-hubert + chinese-roberta-wwm-ext-large，
                 见 tools/fetch_gsv_extra.py；代码路径已留，未在本机验证）。
  --tts styletts2 预留（StyleTTS2 权重与代码都在 third_party/E2E-VGuard/tts_models/styletts2）。

用法：
    python tools/clone_tts.py --orig x.wav --protected x_protected.wav --out clone.wav
    python tools/clone_tts.py --orig x.wav --protected x_protected.wav --text "the text" --json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from src.core.config import CONFIG  # noqa: E402  （最先 import：设置 HF_HOME）
from src.core.io import load_audio, save_audio  # noqa: E402
from src.core.metrics import SpeakerEmbedder, wer  # noqa: E402


def _engine():
    """整个进程复用一个 A090Engine（加载 Toucan/Whisper 要 20 s）。"""
    global _ENG
    if _ENG is None:
        from src.plugins.a090.engine import A090Engine

        _ENG = A090Engine()
        _ENG.load()
    return _ENG


_ENG = None


def _embedder():
    return SpeakerEmbedder.get(device="cpu", savedir=os.path.join(ROOT, "checkpoints", "ecapa"))


def clone_toucan(protected, text: str | None, eng=None):
    """用 IMS-Toucan 做零样本克隆：参考音频的 ECAPA → 合成。返回 (wav, 文本, 引擎)。"""
    eng = eng or _engine()
    text = text or eng.transcribe(protected)
    emb = eng.embed(protected.wav)
    wav = eng.synthesize(text, emb)
    return np.asarray(wav, dtype=np.float32).reshape(-1), text, eng


_WHISPER = None
_WHISPER_NAME = None


def _transcribe_light(audio, model_name: str = "medium") -> str:
    """不加载 A090Engine（Toucan+Vocoder），只按需用本地 Whisper 权重转写，避免与 GSV 同时常驻 OOM。"""
    global _WHISPER, _WHISPER_NAME
    import tempfile

    import whisper

    if _WHISPER is None or _WHISPER_NAME != model_name:
        shipped = os.path.join(ROOT, "checkpoints", "whisper")
        pt = os.path.join(shipped, f"{model_name}.pt")
        if os.path.exists(pt):
            _WHISPER = whisper.load_model(pt, device="cpu")
        else:
            _WHISPER = whisper.load_model(model_name, device="cpu", download_root=shipped)
        _WHISPER_NAME = model_name
    with tempfile.TemporaryDirectory() as td:
        p = os.path.join(td, "x.wav")
        save_audio(p, audio)
        return _WHISPER.transcribe(p)["text"].strip()


def _release_whisper() -> None:
    global _WHISPER, _WHISPER_NAME
    import gc

    _WHISPER = None
    _WHISPER_NAME = None
    gc.collect()


def _release_gsv() -> None:
    global _GSV
    import gc

    _GSV = None
    gc.collect()


def _transcript_for_row(row: dict) -> str:
    """尝试读取 manifest 行的参考文本（LibriTTS *.normalized.txt / LibriSpeech *.trans.txt）。"""
    import glob

    if row.get("text"):
        return str(row["text"]).strip()
    full = row["path"] if os.path.isabs(row["path"]) else os.path.join(ROOT, row["path"])
    base = os.path.splitext(full)[0]
    for suf in (".normalized.txt", ".original.txt", ".txt"):
        if os.path.exists(base + suf):
            return open(base + suf, encoding="utf-8", errors="ignore").read().strip()
    chap = os.path.dirname(full)
    stem = os.path.basename(base)
    for tf in glob.glob(os.path.join(chap, "*.trans.txt")):
        for line in open(tf, encoding="utf-8", errors="ignore"):
            p = line.strip().split(" ", 1)
            if len(p) == 2 and p[0] == stem:
                return p[1].strip()
    return ""


def batch(args) -> int:
    """对一个已存在的 run 目录做 Table 2 口径评估：逐条克隆 + WER/SIM。

    只读该 run 的 `audio/*_protected.wav` 与配套 manifest，不重新跑保护。
    15 GB 服务器内存保护：当 `--tts gsv` 时绝不加载 Toucan/A090Engine，且先批处理完 GSV
    释放后再用 Whisper 转写克隆音算 WER（两段式，避免 OOM）。
    """
    import re

    from src.core.io import read_manifest

    run_dir = args.run if os.path.isabs(args.run) else os.path.join(ROOT, args.run)
    audio_dir = os.path.join(run_dir, "audio")
    files = sorted(f for f in os.listdir(audio_dir) if f.endswith("_protected.wav")) if os.path.isdir(audio_dir) else []
    if not files:
        print(f"{audio_dir} 里没有 *_protected.wav")
        return 2
    if args.limit:
        files = files[: args.limit]

    rows = []
    if args.manifest:
        mp = args.manifest if os.path.isabs(args.manifest) else os.path.join(ROOT, "data", "manifests", f"{args.manifest}.jsonl")
        rows = read_manifest(mp)

    out_dir = os.path.join(run_dir, "clones" if args.tts == "toucan" else f"clones_{args.tts}")
    os.makedirs(out_dir, exist_ok=True)

    if args.dry_run:
        print(f"[dry-run] tts={args.tts} run={run_dir} files={len(files)} out_dir={out_dir}")
        if args.tts == "gsv":
            from tools.gsv_backend import GPT, PRETRAINED, SOVITS

            for label, p in (
                ("SOVITS", SOVITS),
                ("GPT", GPT),
                ("cnhubert", os.path.join(PRETRAINED, "chinese-hubert-base", "pytorch_model.bin")),
                ("bert", os.path.join(PRETRAINED, "chinese-roberta-wwm-ext-large", "pytorch_model.bin")),
            ):
                print(f"  {label:10s}: {'OK' if os.path.exists(p) else 'MISSING'} ({p})")
        return 0

    if args.tts == "gsv":
        # 阶段 1：优先用 manifest 原文当 prompt/text；缺失的才用轻量 Whisper 转写后立即释放
        prompts: dict[int, str] = {}
        need_asr = []
        for f in files:
            idx = int(re.match(r"(\d+)_protected", f).group(1))
            t = _transcript_for_row(rows[idx]) if idx < len(rows) else ""
            if t:
                prompts[idx] = t
            else:
                need_asr.append((idx, f))
        for idx, f in need_asr:
            prot = load_audio(os.path.join(audio_dir, f), sr=16000)
            prompts[idx] = _transcribe_light(prot, args.whisper_model)
        _release_whisper()

        # 阶段 2：只常驻 GSV 生成全部克隆音
        staged = []
        for f in files:
            idx = int(re.match(r"(\d+)_protected", f).group(1))
            prot = load_audio(os.path.join(audio_dir, f), sr=16000)
            wav, text = clone_gsv(prot, prompts[idx], whisper_model=args.whisper_model)
            clone_path = os.path.join(out_dir, f)
            save_audio(clone_path, type(prot)(wav=wav, sr=16000))
            staged.append((idx, f, clone_path, text))
        _release_gsv()

        # 阶段 3：释放 GSV 后再加载 Whisper + ECAPA 计算 WER 与 SIM
        emb_model = _embedder()
        results = []
        for idx, f, clone_path, text in staged:
            prot = load_audio(os.path.join(audio_dir, f), sr=16000)
            cl = load_audio(clone_path, sr=16000)
            hyp = _transcribe_light(cl, args.whisper_model)
            rec = {
                "id": idx,
                "protected": os.path.relpath(os.path.join(audio_dir, f), ROOT).replace("\\", "/"),
                "clone": os.path.relpath(clone_path, ROOT).replace("\\", "/"),
                "dur_clone": round(cl.duration, 3),
                "wer_clone": round(wer(text, hyp), 4),
                "sim_protected_clone": round(emb_model.similarity(
                    prot.wav[: min(len(prot.wav), len(cl.wav))],
                    cl.wav[: min(len(prot.wav), len(cl.wav))], sr=16000), 4),
            }
            if idx < len(rows):
                orig = load_audio(os.path.join(ROOT, rows[idx]["path"]), sr=16000)
                n = min(len(orig.wav), len(cl.wav))
                rec["sim_orig_clone"] = round(emb_model.similarity(orig.wav[:n], cl.wav[:n], sr=16000), 4)
            results.append(rec)
            print(f"[{idx}] gsv clone {rec['dur_clone']}s WER={rec['wer_clone']} "
                  f"SIM(prot,clone)={rec['sim_protected_clone']} SIM(orig,clone)={rec.get('sim_orig_clone')}")
        _release_whisper()
    else:
        eng = _engine()
        emb_model = _embedder()
        results = []
        for f in files:
            idx = int(re.match(r"(\d+)_protected", f).group(1))
            prot = load_audio(os.path.join(audio_dir, f), sr=16000)
            wav, text, _ = clone_toucan(prot, None, eng)
            clone_path = os.path.join(out_dir, f)
            save_audio(clone_path, type(prot)(wav=wav, sr=16000))
            hyp = eng.transcribe(type(prot)(wav=wav, sr=16000))
            rec = {"id": idx, "protected": os.path.relpath(os.path.join(audio_dir, f), ROOT).replace("\\", "/"),
                   "dur_clone": round(len(wav) / 16000, 3),
                   "wer_clone": round(wer(text, hyp), 4),
                   "sim_protected_clone": round(emb_model.similarity(prot.wav[: min(len(prot.wav), len(wav))],
                                                                     wav[: min(len(prot.wav), len(wav))], sr=16000), 4)}
            if idx < len(rows):
                orig = load_audio(os.path.join(ROOT, rows[idx]["path"]), sr=16000)
                n = min(len(orig.wav), len(wav))
                rec["sim_orig_clone"] = round(emb_model.similarity(orig.wav[:n], wav[:n], sr=16000), 4)
            results.append(rec)
            print(f"[{idx}] clone {rec['dur_clone']}s WER={rec['wer_clone']} "
                  f"SIM(prot,clone)={rec['sim_protected_clone']} SIM(orig,clone)={rec.get('sim_orig_clone')}")

    summary = {
        "tts": args.tts,
        "run": os.path.relpath(run_dir, ROOT).replace("\\", "/"),
        "n": len(results),
        "wer_clone": round(float(np.mean([r["wer_clone"] for r in results])), 4),
        "sim_orig_clone": round(float(np.mean([r["sim_orig_clone"] for r in results if "sim_orig_clone" in r])), 4)
        if any("sim_orig_clone" in r for r in results) else None,
        "samples": results,
    }
    path = os.path.join(run_dir, f"table2_{args.tts}.json")
    json.dump(summary, open(path, "w", encoding="utf-8"), indent=2, ensure_ascii=False)
    print(json.dumps({k: v for k, v in summary.items() if k != "samples"}, ensure_ascii=False, indent=2))
    print("->", path)
    return 0


_GSV = None


def clone_gsv(protected, text: str | None, whisper_model: str = "medium"):
    """GSV 零样本克隆：上游 api.get_tts_wav(ref=受保护音频, prompt_text=它的转写, text)。

    与论文 Table 2 的"攻击者拿到公开音频后克隆"一致：参考音频是**受保护**的那条。
    不再加载 A090Engine（Toucan），防止 15 GB 服务器 OOM。
    """
    global _GSV
    import tempfile

    from src.core.io import Audio, resample, save_audio
    from tools.gsv_backend import GSVCloner

    prompt = (text or "").strip()
    if not prompt:
        prompt = _transcribe_light(protected, whisper_model)
        _release_whisper()
    text = (text or prompt).strip()
    lang = "zh" if any("\u4e00" <= c <= "\u9fff" for c in text) else "en"
    if _GSV is None:
        dev = "cuda" if CONFIG.resolve_device() == "cuda" else "cpu"
        _GSV = GSVCloner(device=dev, half=(dev == "cuda"))
    with tempfile.TemporaryDirectory() as td:
        ref = os.path.join(td, "ref.wav")
        save_audio(ref, protected)
        sr, wav = _GSV.clone(ref, prompt, text, language=lang)
    wav = np.asarray(wav)
    if wav.dtype == np.int16:
        wav = wav.astype(np.float32) / 32768.0
    else:
        wav = wav.astype(np.float32)
    # GSV v2 输出是 32 kHz，必须按真实 sr 重采样回 16 kHz（否则时长/相似度全错）
    wav = resample(Audio(wav=wav.reshape(-1), sr=int(sr)), 16000).wav
    return wav, text


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--orig", default="", help="原始（未保护）音频，用于算 SIM")
    ap.add_argument("--protected", default="", help="受保护音频，作为克隆参考")
    ap.add_argument("--run", default="", help="批量模式：从已有 run 目录读 audio/*_protected.wav")
    ap.add_argument("--manifest", default="", help="批量模式配套的 manifest（提供原始 path）")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", default="", help="克隆音输出（批量模式为目录）")
    ap.add_argument("--text", default="", help="要合成的文本（默认用 Whisper 转写受保护音频）")
    ap.add_argument("--tts", default="toucan", choices=["toucan", "gsv"])
    ap.add_argument("--whisper-model", default=os.environ.get("E2E_WHISPER", "medium"))
    ap.add_argument("--dry-run", action="store_true", help="仅检查权重与输入文件，不加载模型")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()

    if args.run:
        return batch(args)
    if not (args.orig and args.protected):
        print("需要 --orig 与 --protected（或用 --run 批量）")
        return 2

    orig = load_audio(args.orig, sr=16000)
    prot = load_audio(args.protected, sr=16000)
    t0 = time.time()
    eng = None
    if args.tts == "toucan":
        wav, text, eng = clone_toucan(prot, args.text or None)
    else:
        wav, text = clone_gsv(prot, args.text or None, whisper_model=args.whisper_model)
        _release_gsv()
    elapsed = time.time() - t0

    out = args.out or os.path.join(ROOT, "results", "cases", f"{os.path.splitext(os.path.basename(args.orig))[0]}_clone.wav")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    save_audio(out, type(prot)(wav=wav, sr=16000))

    emb = _embedder()
    n1 = min(len(orig.wav), len(prot.wav))
    n2 = min(len(orig.wav), len(wav))
    hyp = ""
    try:
        if eng is not None:
            hyp = eng.transcribe(type(prot)(wav=wav, sr=16000))
        else:
            hyp = _transcribe_light(type(prot)(wav=wav, sr=16000), args.whisper_model)
            _release_whisper()
    except Exception as e:  # noqa: BLE001
        hyp = f"<transcribe failed: {type(e).__name__}>"
    res = {
        "tts": args.tts,
        "text": text,
        "out": os.path.relpath(out, ROOT).replace("\\", "/"),
        "dur_orig": round(orig.duration, 3),
        "dur_protected": round(prot.duration, 3),
        "dur_clone": round(len(wav) / 16000, 3),
        "sim_orig_clone": round(emb.similarity(orig.wav[:n2], wav[:n2], sr=16000), 4),
        "sim_orig_protected": round(emb.similarity(orig.wav[:n1], prot.wav[:n1], sr=16000), 4),
        "wer_clone_vs_text": round(wer(text, hyp), 4) if hyp else None,
        "clone_transcript": hyp,
        "elapsed_s": round(elapsed, 1),
    }
    print(json.dumps(res, ensure_ascii=False, indent=2) if args.json else
          f"clone -> {res['out']}  SIM(orig,clone)={res['sim_orig_clone']}  {res['elapsed_s']}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
