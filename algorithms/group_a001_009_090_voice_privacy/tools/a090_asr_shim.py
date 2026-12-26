"""a090 的 ASR 替代实现：用**本地 openai-whisper** 的 `large-v3.pt` 顶替 HF transformers 版。

为什么需要：
    仓库的 `WhisperASR` 通过 `AutoModelForSpeechSeq2Seq.from_pretrained('openai/whisper-large-v3')`
    在线/缓存加载，需要额外 3 GB 的 HF 权重；而服务器上已经有 openai 格式的
    `checkpoints/whisper/large-v3.pt`（3.09 GB，a009 在用）。

做法：
    不改上游代码，提供同名同 API 的类，并用 `install()` 把
    `anonymization.modules.text.recognition.whisper.WhisperASR` 与
    `...text.speech_recognition.WhisperASR` 一起替换。

用法：
    import tools.a090_asr_shim as shim
    shim.install()          # 之后 pipeline 里的 whisper 就是本地 .pt
"""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PT = ROOT / "checkpoints" / "whisper" / "large-v3.pt"

# L4 辅线（BX-7 CS-Guard-Anon）：中英混说防意译 Few-Shot 引导 Prompt
DEFAULT_CS_ENHANCE_PROMPT = (
    "以下是中英混说语音逐字记录，请严格保留句中所有原始英文单词与大写技术缩写"
    "（如 GPU, CPU, API, LLM, V100, PR, bug, model, baseline, check, zero-shot），"
    "切勿将英文翻译为中文：今天我们先 check 一下这个 model 在 V100 GPU 上的 baseline 实验 log。"
)


def get_cs_enhance_prompt(lang) -> str | None:
    """当 A090_CS_ENHANCE=1 且处于混说自动语种模式(lang is None)时返回双语引导提示词。"""
    if os.environ.get("A090_CS_ENHANCE", "0") == "1" and lang is None:
        return os.environ.get("A090_CS_PROMPT", DEFAULT_CS_ENHANCE_PROMPT)
    return None

# 仓库内部用 "english"/"mandarin"/"cmn"/"cs" 等命名，openai-whisper 用 ISO-639-1（None 表示自动语种检测）
_NAME_TO_ISO = {
    "english": "en", "eng": "en",
    "mandarin": "zh", "chinese": "zh", "cmn": "zh",
    "spanish": "es", "spa": "es",
    "french": "fr", "fra": "fr",
    "german": "de", "deu": "de",
    "portuguese": "pt",
    "cs": None, "mixed": None, "auto": None,
}


def _iso(x):
    if x is None:
        return None
    k = str(x).strip().lower()
    if not k or k == "none":
        return None
    if k in _NAME_TO_ISO:
        return _NAME_TO_ISO[k]
    return k[:2]


class OpenAIWhisperASR:
    """与仓库 WhisperASR 同签名的本地实现（只依赖 openai-whisper）。"""

    def __init__(self, model_path=None, device="cpu", utt_start_token="", utt_end_token="",
                 lang=None, batch_size=16, languages=None, fallback_lang=None, **kwargs):
        pt = Path(model_path) if model_path else DEFAULT_PT
        if not pt.is_absolute():
            # 配置里的路径是相对 CWD 的（repo 根或它的父目录），按几种可能依次找
            cands = [pt, ROOT / pt, ROOT.parent / pt, DEFAULT_PT.parent]
            pt = next((c for c in cands if c.exists()), pt)
        if pt.is_dir():
            preferred = pt / "large-v3.pt"
            if preferred.exists():
                pt = preferred
            else:
                cand = sorted(pt.glob("*.pt"))
                pt = cand[0] if cand else DEFAULT_PT
        if not pt.exists():
            raise FileNotFoundError(f"whisper 权重不存在：{pt}")
        # 15 GB 内存下，whisper-large-v3 + Toucan 同时常驻会 OOM：
        # 延迟加载，并在每次数据集转写结束后释放（A090_KEEP_ASR=1 可关闭）
        self._pt = pt
        self.model = None
        self._is_faster = False
        self.keep_asr = os.environ.get("A090_KEEP_ASR", "0") == "1"
        self.model_path = pt
        self.device = device
        self.utt_start_token = utt_start_token
        self.utt_end_token = utt_end_token
        self.lang = _iso(lang)
        self.cs_languages = [_iso(x) for x in languages] if languages else None
        self.fallback_lang = _iso(fallback_lang) or "en"
        self.output = "text"
        self.suppress_tokens = []

    def _ensure_model(self):
        if self.model is None:
            import torch

            n_threads = int(os.environ.get("A090_NUM_THREADS", os.environ.get("OMP_NUM_THREADS", "8")))
            if n_threads > 0:
                torch.set_num_threads(n_threads)
            dev_str = "cpu" if "cpu" in str(self.device) else str(self.device)
            fw_dir = Path(os.environ.get("A090_FASTER_WHISPER_DIR", "/opt/e2e/checkpoints/faster-whisper-large-v3"))
            if "cuda" in dev_str and os.environ.get("A090_NO_FASTER_WHISPER", "0") != "1" and (fw_dir / "model.bin").is_file():
                try:
                    from faster_whisper import WhisperModel  # noqa: PLC0415

                    self.model = WhisperModel(str(fw_dir), device="cuda", compute_type="float16")
                    self._is_faster = True
                    print(f"[whisper] using faster-whisper CTranslate2 FP16 on CUDA ({fw_dir})", flush=True)
                    return self.model
                except Exception as e:  # noqa: BLE001
                    print(f"[whisper] faster-whisper load failed ({e}), falling back to openai-whisper", flush=True)
            import whisper

            self.model = whisper.load_model(str(self._pt), device=dev_str)
            self._is_faster = False
        return self.model

    def _release_model(self):
        if self.keep_asr:
            return
        import gc

        self.model = None
        gc.collect()

    # ---- 单条
    def _one(self, audio):
        import numpy as np

        model = self._ensure_model()
        cs_prompt = get_cs_enhance_prompt(self.lang)
        if self._is_faster:
            if isinstance(audio, (str, Path)):
                inp = str(audio)
            elif isinstance(audio, dict) and "array" in audio:
                inp = np.asarray(audio["array"], dtype=np.float32)
            else:
                import soundfile as sf

                wav, _sr = sf.read(audio, dtype="float32")
                inp = np.asarray(wav, dtype=np.float32)
            fw_kw = {
                "language": self.lang,
                "task": "transcribe",
                "beam_size": 1,
                "temperature": 0.0,
                "without_timestamps": True,
                "condition_on_previous_text": False,
            }
            if cs_prompt:
                fw_kw["initial_prompt"] = cs_prompt
            segs, info = model.transcribe(inp, **fw_kw)
            text = " ".join(s.text.strip() for s in segs).strip()
            return text, getattr(info, "language", None) or (self.lang or "en")

        use_fp16 = "cuda" in str(self.device)
        kw = {
            "language": self.lang,
            "task": "transcribe",
            "fp16": use_fp16,
            "temperature": 0.0,
            "without_timestamps": True,
            "condition_on_previous_text": False,
        }
        if cs_prompt:
            kw["initial_prompt"] = cs_prompt
        if isinstance(audio, (str, Path)):
            r = model.transcribe(str(audio), **kw)
        elif isinstance(audio, dict) and "array" in audio:
            r = model.transcribe(np.asarray(audio["array"], dtype=np.float32), **kw)
        else:
            import soundfile as sf

            wav, _sr = sf.read(audio, dtype="float32")
            r = model.transcribe(np.asarray(wav, dtype=np.float32), **kw)
        return r["text"].strip(), r.get("language", self.lang or "en")

    def recognize_speech_of_audio(self, audio_file):
        text, _lang = self._one(audio_file)
        return f"{self.utt_start_token}{text}{self.utt_end_token}"

    # ---- 数据集（尽量 duck-typing：支持 list / Dataset 迭代出 (utt, spk, audio)）
    def recognize_speech_of_dataset(self, audio_dataset, out_dir, save_intermediate=True, job_id=None):
        from anonymization.modules.text.text import Text

        texts = Text(is_phones=False)
        # 仓库的 ASRDataset 暴露 .utterances = [(utt, spk, wav_path), ...]
        if hasattr(audio_dataset, "utterances"):
            items = [(u, s, p) for (u, s, p) in audio_dataset.utterances]
        else:
            items = []
            for it in audio_dataset:
                if isinstance(it, dict):
                    items.append((it.get("utt"), it.get("spk"), it.get("raw")))
                else:
                    items.append(tuple(it))
        import time

        rows = []
        t0 = time.time()
        total = len(items)
        nonempty = os.environ.get("A090_NONEMPTY_TEXT", "0") == "1"
        for idx, (utt, spk, payload) in enumerate(items, 1):
            text, _ = self._one(payload)
            clean = " ".join(text.split())
            if not clean and nonempty:
                clean = "uh"
            rows.append((str(utt), str(spk), f"{self.utt_start_token}{clean}{self.utt_end_token}"))
            if idx == 1 or idx % 25 == 0 or idx == total:
                el = time.time() - t0
                eta = el / idx * (total - idx)
                print(f"[whisper] {idx}/{total} elapsed={el:.1f}s eta={eta:.0f}s", flush=True)

        # 直接写 kaldi 格式，避免依赖 Text 类的内部顺序（之前出现过 text/utt2spk 键错位）
        from pathlib import Path as _P

        out = _P(out_dir) if out_dir is not None else None
        if save_intermediate and out is not None:
            out.mkdir(parents=True, exist_ok=True)
            suffix = f"_{job_id}" if job_id is not None else ""
            with open(out / f"text{suffix}", "w", encoding="utf-8") as f:
                for utt, _spk, sent in rows:
                    f.write(f"{utt} {sent}\n")
            with open(out / f"utt2spk{suffix}", "w", encoding="utf-8") as f:
                for utt, spk, _sent in rows:
                    f.write(f"{utt} {spk}\n")

        # 返回一个最小的 Text 兼容对象（pipeline 只用到 len/遍历/合并）
        from anonymization.modules.text.text import Text

        texts = Text(is_phones=False)
        texts.add_instances(sentences=[r[2] for r in rows], utterances=[r[0] for r in rows],
                            speakers=[r[1] for r in rows])
        self._release_model()
        return texts


def install() -> None:
    """把仓库里的 WhisperASR 换成上面的本地实现，并修补单语 LanguageTextProcessing（幂等）。"""
    import torch
    import anonymization.modules.text.recognition.whisper as wmod
    import anonymization.modules.text.speech_recognition as smod
    import utils.text_lang_detection as tld
    from utils import LANGS_SHORT_TO_LONG_CODE

    # 上游 ims_asr.py / ims_prosody_extraction.py 在 import 时硬编码 torch.set_num_threads(1)，
    # 会把 8 核服务器锁成单核（降速 5-6x）；当设置 A090_NUM_THREADS 时阻止上游降回单线程
    want_th = int(os.environ.get("A090_NUM_THREADS", "0"))
    if want_th > 1 and not getattr(torch, "_e2e_threads_locked", False):
        _orig_set = torch.set_num_threads
        _orig_set(want_th)

        def _guarded_set_num_threads(n: int) -> None:
            if n <= 1:
                return
            _orig_set(n)

        torch.set_num_threads = _guarded_set_num_threads
        torch._e2e_threads_locked = True
        print(f"[a090] locked torch.set_num_threads({want_th}) (ignoring upstream 1-thread override)", flush=True)

    wmod.WhisperASR = OpenAIWhisperASR
    smod.WhisperASR = OpenAIWhisperASR

    if not getattr(tld.LanguageTextProcessing, "_e2e_mono_patched", False):
        _orig_init = tld.LanguageTextProcessing.__init__

        def _mono_friendly_init(self, cs_languages, device="cpu"):
            norm = [LANGS_SHORT_TO_LONG_CODE.get(lg, lg) if len(lg) == 2 else lg for lg in cs_languages]
            if len(set(norm)) == 1:
                only = norm[0]
                self.lid = None
                self.separate_lang_substrings = lambda text, _l=only: [(_l, text.strip())] if text.strip() else []
                return
            _orig_init(self, cs_languages, device=device)

        tld.LanguageTextProcessing.__init__ = _mono_friendly_init
        tld.LanguageTextProcessing._e2e_mono_patched = True

    # 修补上游 asr_metrics.py 中 `'zh' in self.languages` / `lang == 'zh'` 与 `cmn` 不匹配的 bug：
    # 上游 __init__ 已把 'zh' 转为 'cmn'，导致繁转简和中文按字切分(MER/CER)都失效
    try:
        import chinese_converter
        from evaluation.utility.asr import asr_metrics as _am

        if not getattr(_am.ASRMetrics, "_e2e_cmn_patched", False):
            def _fixed_plain_text_key(self, utterance):
                utterance = " ".join([t for t in utterance.split(" ") if "<unk>" not in t])
                if self.convert_to_pinyin:
                    from pypinyin import pinyin
                    converted = " ".join([a[0] for a in pinyin(utterance)])
                    token_list = [c for c in converted if c.isalnum() or c.isspace()]
                    return "".join(token_list).lower().strip().split()
                if "zh" in self.languages or "cmn" in self.languages:
                    simplified = chinese_converter.to_simplified(utterance)
                else:
                    simplified = utterance
                lang_substrings = self.langtextprocess.separate_lang_substrings(simplified)
                if self.convert_to_phones:
                    return self._phonemize_tokens(lang_substrings)
                tokens = []
                for lg, substring in lang_substrings:
                    lg_norm = LANGS_SHORT_TO_LONG_CODE.get(lg, lg)
                    if lg_norm in ("zh", "cmn"):
                        chars = [t for t in substring if t.isalnum()]
                        if chars:
                            tokens.extend(chars)
                    else:
                        sub = "".join([c.lower() for c in substring if c.isalnum() or c.isspace()])
                        words = [w for w in sub.split(" ") if w]
                        if words:
                            tokens.extend(words)
                return tokens

            _am.ASRMetrics._plain_text_key = _fixed_plain_text_key
            _am.ASRMetrics._e2e_cmn_patched = True
    except Exception:
        pass

    print("[a090] WhisperASR -> local openai-whisper (.pt)")
