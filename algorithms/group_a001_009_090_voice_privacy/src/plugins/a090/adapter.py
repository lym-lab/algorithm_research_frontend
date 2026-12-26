"""a090 适配器：Code-Switching Voice Anonymization（Interspeech 2025，GANmulti）。

与 a001/a009 的根本区别：a090 是**整段重合成**（ASR → 伪声纹 → TTS），

- 输出与原音**波形不对齐** ⇒ SNR / PESQ / STOI 没有意义（`app/backend/main.py` 的
  `_metrics` 按 slug 分支，对 a090 只报 ECAPA 余弦与 WER）；
- 但内容保留 ⇒ 用 WER 衡量效用，用 ECAPA 余弦衡量隐私代理（不是论文的 EER）。

对外接口与 a001/a009 对齐：`load/fingerprint/describe/protect/transcribe`。
额外的 `similarity()` / `wer()` 供后端指标使用（避免后端直接摸 engine 内部）。

**CPU only**：任务书硬约束（GPU 被别的评测占着）。`load(device)` 会忽略 cuda 请求。
"""
from __future__ import annotations

import hashlib
import os
import time
from dataclasses import asdict

import numpy as np

from src.core.config import CONFIG, Config
from src.core.io import Audio, resample


def _sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class A090Adapter:
    slug = "a090"
    title = "a090 混说语音匿名化（Whisper + GAN 伪声纹 + ToucanTTS 重合成）"
    supports = {"protect"}
    sample_rate = 16000

    def __init__(self, cfg: Config | None = None):
        self.cfg = cfg or CONFIG
        self.device = None
        self.engine = None
        # 论文 config（configs/anon/*.yaml）: num_sampled=5000、sim_threshold=0.7。
        # 5000 条 GAN 采样在 CPU 上没必要（1.3 MB 的小 GAN，200 条已足够覆盖），
        # demo 默认 200，可用环境变量回到论文值。
        self.num_sampled = int(os.environ.get("E2E_A090_GAN_SAMPLES", "200"))
        self.sim_threshold = float(os.environ.get("E2E_A090_SIM_THRESHOLD", "0.7"))
        self.seed = int(os.environ.get("E2E_A090_SEED", str(self.cfg.seed)))
        self.whisper_model = os.environ.get("E2E_WHISPER_A090", "large-v3")
        # 'en' = AnonFastSpeech2（快、已验证）；'cs' = AnonCSFastSpeech2（逐词语言，论文改动点，
        # 目前只支持 en+zh 离线；en+es 要联网拉 HF LID 模型）
        self.lang = os.environ.get("E2E_A090_LANG", "en")
        self.cs_languages = [x.strip() for x in
                             os.environ.get("E2E_A090_CS_LANGUAGES", "en,zh").split(",") if x.strip()]

    # ------------------------------------------------------------ 生命周期
    def load(self, device: str | None = None) -> None:
        """只构一次。a090 强制 CPU（任务书：GPU 被别的任务占着）。"""
        if self.engine is not None:
            return
        from src.plugins.a090.engine import A090Engine

        self.device = "cpu"
        self.engine = A090Engine(
            root=self.cfg.root,
            device="cpu",
            num_sampled=self.num_sampled,
            sim_threshold=self.sim_threshold,
            seed=self.seed,
            whisper_model=self.whisper_model,
            lang=self.lang,
            cs_languages=self.cs_languages,
        )
        self.engine.load()

    def fingerprint(self) -> str:
        parts = [
            self.slug,
            str(self.num_sampled),
            f"{self.sim_threshold}",
            str(self.seed),
            self.whisper_model,
            self.lang,
            ",".join(self.cs_languages),
            self.device or "cpu",
        ]
        ck = os.path.join(self.cfg.checkpoints, "a090")
        for name in ("ToucanTTS.pt", "Vocoder.pt", "embedding_gan.pt"):
            p = os.path.join(ck, name)
            parts.append(_sha256(p)[:12] if os.path.exists(p) else f"missing:{name}")
        ecapa = os.path.join(self.cfg.checkpoints, "ecapa", "embedding_model.ckpt")
        parts.append(_sha256(ecapa)[:12] if os.path.exists(ecapa) else "ecapa:missing")
        here = os.path.dirname(os.path.abspath(__file__))
        for name in ("bootstrap.py", "engine.py", "adapter.py"):
            p = os.path.join(here, name)
            parts.append(_sha256(p)[:12] if os.path.exists(p) else f"missing:{name}")
        return hashlib.sha256("|".join(parts).encode()).hexdigest()[:16]

    # ------------------------------------------------------------ 核心动作
    def protect(self, audio: Audio, tag: str = "", text: str | None = None,
                language: str | None = None, verbose: bool = False, **kw) -> tuple[Audio, dict]:
        """整段重合成换声。`text` 不给就用 Whisper 转写。返回 (16 kHz Audio, meta)。"""
        self.load()
        t0 = time.time()
        out, meta = self.engine.run(audio, text=text, language=language)
        meta = dict(meta)
        meta.update({
            "slug": self.slug,
            "model": "a090",
            "tag": tag,
            "sr": out.sr,
            "duration_s": out.duration,
            "elapsed_s": round(time.time() - t0, 2),
            "rtf": round((time.time() - t0) / max(audio.duration, 1e-6), 3),
        })
        return out, meta

    def transcribe(self, audio: Audio, engine: str = "whisper") -> str:
        """Whisper-large-v3 转写。a090 不用上游 transformers 版（要联网下 HF 模型）。"""
        self.load()
        return self.engine.transcribe(resample(audio, 16000))

    # ------------------------------------------------------------ 指标辅助
    def similarity(self, a: Audio, b: Audio) -> float:
        """ECAPA 余弦（原音 vs 输出）。16 kHz。"""
        self.load()
        va = self.engine.embed(resample(a, 16000).wav)
        vb = self.engine.embed(resample(b, 16000).wav)
        return float(np.dot(va, vb) / (np.linalg.norm(va) * np.linalg.norm(vb) + 1e-12))

    def wer(self, ref_text: str | None, other: Audio) -> float:
        """输出音频的 WER（参考 = 输入音频的转写）。"""
        from src.core.metrics import wer as _wer

        self.load()
        hyp = self.transcribe(other)
        if ref_text is None:
            return float("nan")
        return float(_wer(ref_text, hyp))

    def describe(self) -> dict:
        return {
            "slug": self.slug,
            "title": self.title,
            "supports": sorted(self.supports),
            "sample_rate": self.sample_rate,
            "fingerprint": self.fingerprint(),
            "num_sampled": self.num_sampled,
            "sim_threshold": self.sim_threshold,
            "whisper": self.whisper_model,
            "lang": self.lang,
            "cs_languages": self.cs_languages,
            "device": self.device or "cpu",
        }


__all__ = ["A090Adapter"]
