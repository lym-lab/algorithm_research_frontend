"""六个 TTS 的克隆封装（a009 Table 2 的攻击链：先用 TTS 合成，再用 ASV 验证）。

论文用的是 Coqui-ai 的 6 个模型（Table 2/3）：
    Speedy-Speech / FastPitch / YourTTS / Glow-TTS / Tacotron2-DDC / Tacotron2-DCA

重要区分：
- **YourTTS** 是零样本多说话人模型，可以直接用 `speaker_wav=受保护音频` 克隆任意说话人；
- 其余 5 个是 **LJSpeech 单说话人**模型，不能零样本克隆。论文能得到它们的"克隆音"，
  只可能是**先在受害者说话人上微调**（100 条里 70 条训练），再合成测试文本。
  本工具对这两类分别走不同路径，并在 meta 里如实标注 `zero_shot` / `finetuned`。

用法（准备阶段只做"能否加载"的检查）：
    python tools/tts_clone.py --check            # 逐个加载并合成一句，验证环境
    python tools/tts_clone.py --tts your_tts --text "hello" --ref x.wav --out y.wav
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

# key: (Coqui model id, 是否零样本)
MODELS = {
    "speedy_speech": ("tts_models/en/ljspeech/speedy-speech", False),
    "fast_pitch": ("tts_models/en/ljspeech/fast_pitch", False),
    "your_tts": ("tts_models/multilingual/multi-dataset/your_tts", True),
    "glow_tts": ("tts_models/en/ljspeech/glow-tts", False),
    "tacotron2_ddc": ("tts_models/en/ljspeech/tacotron2-DDC", False),
    "tacotron2_dca": ("tts_models/en/ljspeech/tacotron2-DCA", False),
}


def _models_dir() -> str:
    return os.environ.get("E2E_TTS_MODELS", os.path.join(ROOT, ".cache", "tts_models"))


_CACHE: dict[str, object] = {}


def _override_paths(key: str) -> tuple[str, str] | None:
    """微调后的权重覆盖：E2E_TTS_FINETUNED 指向 {"<key>": {"model_path","config_path"}}。"""
    p = os.environ.get("E2E_TTS_FINETUNED", "")
    if not p or not os.path.exists(p):
        return None
    try:
        m = json.load(open(p, encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return None
    it = m.get(key)
    if not it:
        return None
    mp, cp = it.get("model_path"), it.get("config_path")
    if mp and cp and os.path.exists(mp) and os.path.exists(cp):
        return mp, cp
    return None


def load(key: str):
    """加载（并缓存）一个 Coqui TTS；有微调权重时优先用微调权重。"""
    if key not in MODELS:
        raise KeyError(f"unknown tts: {key}; 可选 {list(MODELS)}")
    if key in _CACHE:
        return _CACHE[key]
    # 模型已随仓库交付（.cache/tts_models）；必须离线，否则 coqui 会去 HF 查元数据而卡住
    os.environ.setdefault("TTS_HOME", _models_dir())
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    from TTS.api import TTS  # noqa: PLC0415  （只有这个工具需要 coqui-tts）

    model_id, _ = MODELS[key]
    ov = _override_paths(key)
    # 始终先按 model_name 初始化，以自动挂载配套神经声码器（HiFi-GAN/MelGAN）并初始化
    # is_multi_lingual 等属性；若有微调权重再热替换声学模型 checkpoint（避免退化到 Griffin-Lim）
    tts = TTS(model_name=model_id, progress_bar=False, gpu=False)
    if ov:
        try:
            tts.synthesizer.tts_model.load_checkpoint(tts.synthesizer.tts_config, ov[0], eval=True)
        except RuntimeError:
            # GlowTTS 等模型在初始化 eval=True 时会移除 weight_norm，直接用配套神经声码器重建 Synthesizer
            from TTS.utils.synthesizer import Synthesizer  # noqa: PLC0415

            syn = tts.synthesizer
            tts.synthesizer = Synthesizer(
                tts_checkpoint=ov[0],
                tts_config_path=ov[1],
                vocoder_checkpoint=getattr(syn, "vocoder_path", None) or None,
                vocoder_config=getattr(syn, "vocoder_config_path", None) or None,
                use_cuda=False,
            )
    _CACHE[key] = tts
    return tts


def clone(key: str, text: str, ref_wav: str | None = None, language: str = "en") -> tuple[np.ndarray, int, dict]:
    """合成一条克隆音，返回 (wav_float32, sr, meta)。"""
    model_id, zero_shot = MODELS[key]
    tts = load(key)
    kwargs = {"text": text}
    if zero_shot:
        if not ref_wav:
            raise ValueError(f"{key} 是零样本模型，必须给 ref_wav")
        kwargs["speaker_wav"] = ref_wav
        # YourTTS 语言码为 en / fr-fr / pt-br
        lang_map = {"en": "en", "fr": "fr-fr", "fr-fr": "fr-fr", "pt": "pt-br", "pt-br": "pt-br"}
        kwargs["language"] = lang_map.get(language.lower(), "en")
    out = tts.tts(**kwargs)
    wav = np.asarray(out, dtype=np.float32).reshape(-1)
    sr = int(tts.synthesizer.output_sample_rate)
    meta = {"tts": key, "model_id": model_id, "zero_shot": zero_shot,
            "ref_wav": ref_wav if zero_shot else None, "sr": sr,
            "dur": round(len(wav) / sr, 3)}
    return wav, sr, meta


def _default_ref() -> str | None:
    """给零样本模型（YourTTS）找一个参考音频。"""
    import glob

    for pat in ("data/src/LibriSpeech/test-clean/**/*.flac",
                "third_party/E2E-VGuard/data/speakers_database/*.wav"):
        hits = sorted(glob.glob(os.path.join(ROOT, pat), recursive=True))
        if hits:
            return hits[0]
    return None


def check() -> int:
    """准备阶段的环境自检：逐个加载 + 合成一句。"""
    ok = 0
    ref = _default_ref()
    phrase = "hello world, this is a longer sentence used to validate the text to speech model."
    for key in MODELS:
        try:
            wav, sr, meta = clone(key, phrase, ref_wav=ref)
            print(f"OK   {key:14s} sr={sr} dur={meta['dur']}s zero_shot={meta['zero_shot']}")
            ok += 1
        except Exception as e:  # noqa: BLE001
            print(f"FAIL {key:14s} {type(e).__name__}: {e}")
    print(f"\n{ok}/{len(MODELS)} TTS 可用")
    return 0 if ok else 1


def _transcript_from_disk(audio_rel_or_abs: str) -> str:
    """当 --texts 未提供或不含该条时，自动从 LibriSpeech *.trans.txt / 同名 .txt 读取参考文本。"""
    import glob

    full = audio_rel_or_abs if os.path.isabs(audio_rel_or_abs) else os.path.join(ROOT, audio_rel_or_abs)
    chap = os.path.dirname(full)
    base = os.path.splitext(os.path.basename(full))[0]
    for tf in glob.glob(os.path.join(chap, "*.trans.txt")):
        for line in open(tf, encoding="utf-8"):
            parts = line.strip().split(" ", 1)
            if len(parts) == 2 and parts[0] == base:
                return parts[1].strip()
    txt_sibling = os.path.splitext(full)[0] + ".txt"
    if os.path.exists(txt_sibling):
        return open(txt_sibling, encoding="utf-8").read().strip()
    return ""


def batch(args) -> int:
    """批量生成克隆音频：输出 <outdir>/<tts>/<idx>.wav（供主 venv 的 spr_dpr.py 读）。"""
    import soundfile as sf
    from src.core.io import read_manifest  # noqa: PLC0415

    path = args.manifest if os.path.isabs(args.manifest) else os.path.join(
        ROOT, "data", "manifests", f"{args.manifest}.jsonl")
    rows = [r for r in read_manifest(path) if r.get("split", "test") == "test"]
    if args.limit:
        rows = rows[: args.limit]
    texts = json.load(open(args.texts, encoding="utf-8")) if args.texts else {}
    refs = {}
    if args.ref_dir and os.path.isdir(args.ref_dir):
        refs = {i: os.path.join(args.ref_dir, f"{i:02d}_protected.wav") for i in range(len(rows))}
    keys = [k.strip() for k in args.tts.split(",") if k.strip()]
    n = 0
    for i, r in enumerate(rows):
        base = os.path.splitext(os.path.basename(r["path"]))[0]
        # 优先按 utterance id（避免不同 manifest 排序导致下标错位），其次按行号，最后自动读盘上 trans.txt
        text = texts.get(base) or texts.get(str(i)) or r.get("text") or _transcript_from_disk(r["path"])
        if not text:
            print(f"[skip] {i} 没有文本 ({r['path']})")
            continue
        ref = refs.get(i)
        for k in keys:
            try:
                wav, sr, _meta = clone(k, text, ref_wav=ref if MODELS[k][1] else None, language=args.lang)
            except Exception as e:  # noqa: BLE001
                print(f"[fail] {k} #{i}: {type(e).__name__}: {e}")
                continue
            out = os.path.join(args.outdir, k, f"{i:02d}.wav")
            os.makedirs(os.path.dirname(out), exist_ok=True)
            sf.write(out, wav, sr)
            n += 1
        print(f"[{i + 1}/{len(rows)}] {os.path.basename(r['path'])}")
    print(f"generated {n} clones -> {args.outdir}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--tts", default="your_tts")
    ap.add_argument("--text", default="hello world")
    ap.add_argument("--ref", default="")
    ap.add_argument("--out", default="")
    ap.add_argument("--batch", action="store_true")
    ap.add_argument("--manifest", default="")
    ap.add_argument("--texts", default="", help="JSON：{行号: 文本}")
    ap.add_argument("--outdir", default="")
    ap.add_argument("--ref-dir", default="", help="受保护音频目录（<idx>_protected.wav）")
    ap.add_argument("--lang", default="en", help="YourTTS 语种（en / fr-fr）")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    if args.list:
        for k, (mid, zs) in MODELS.items():
            print(f"{k:14s} {mid:52s} zero_shot={zs}")
        return 0
    if args.check:
        return check()
    if args.batch:
        return batch(args)

    wav, sr, meta = clone(args.tts, args.text, args.ref or None, language=args.lang)
    out = args.out or os.path.join(ROOT, "results", "cases", f"clone_{args.tts}.wav")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    import soundfile as sf

    sf.write(out, wav, sr)
    print(json.dumps({**meta, "out": os.path.relpath(out, ROOT)}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
