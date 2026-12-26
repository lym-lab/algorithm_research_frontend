"""a090（Code-Switching Voice Anonymization）单文件推理引擎。

链路（与上游 `run_anonymization.py` 的 STTTS pipeline 等价，只是砍到单条 wav）：

    wav ──Whisper-large-v3──> 文本 ──┐
        └─ECAPA──> GAN 采样伪声纹 ──> ToucanTTS(IMS) ──> 匿名化 wav (16 kHz)

设计约束（见 papers/a090/card.md、本轮任务书）：
- **CPU only**：所有 `device` 都被强制成 `"cpu"`，不调用任何 CUDA API；
- **不改 third_party**：espeak/dotwiz/imageio/DataParallel 的坑全部在
  `src/plugins/a090/bootstrap.py` 里用 monkeypatch 处理；
- 上游 `GANAnonymizer` 的 `save_intermediate` / `vectors_file` / `gan_model_path`
  必须显式传（configs 里没有 `save_intermediate`，直接读会 KeyError）。

对外只有 `A090Engine.run(audio, text=None) -> (Audio, meta)`。
"""
from __future__ import annotations

import os
import random
import re
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]

# Whisper 偶尔会在词边界吐出孤立引号（`"'Stuff it into you,' ...`），TTS 读它没意义、
# WER 还会把它算成一个词。只删**词边界**的引号，词内撇号（don't / it's）保留。
_EDGE_QUOTES = re.compile(r"(?<![A-Za-z])['\"\u2018\u2019\u201c\u201d]+|['\"\u2018\u2019\u201c\u201d]+(?![A-Za-z])")

DEFAULT_CS_ENHANCE_PROMPT = (
    "以下是中英混说语音逐字记录，请严格保留句中所有原始英文单词与大写技术缩写"
    "（如 GPU, CPU, API, LLM, V100, PR, bug, model, baseline, check, zero-shot），"
    "切勿将英文翻译为中文：今天我们先 check 一下这个 model 在 V100 GPU 上的 baseline 实验 log。"
)


def clean_text(text: str) -> str:
    return re.sub(r"\s+", " ", _EDGE_QUOTES.sub("", text or "")).strip()


def _seed_everything(seed: int) -> None:
    """本地播种（不调 src.core.seeds：它会 `torch.cuda.manual_seed_all`，本插件禁止碰 GPU）。"""
    random.seed(seed)
    np.random.seed(seed % (2**32))
    import torch

    torch.manual_seed(seed)


def _cos(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=np.float64).reshape(-1)
    b = np.asarray(b, dtype=np.float64).reshape(-1)
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


class A090Engine:
    """单文件推理：ASR → 声纹匿名化 → 重合成。所有重模型懒加载且进程内复用。"""

    def __init__(
        self,
        root: str | os.PathLike | None = None,
        device: str = "cpu",
        num_sampled: int = 200,
        sim_threshold: float = 0.7,
        seed: int = 42,
        whisper_model: str = "large-v3",
        lang: str = "en",
        cs_languages: list[str] | None = None,
        output_sr: int = 16000,
        cpu_threads: int | None = None,
    ):
        self.root = Path(root) if root is not None else ROOT
        # 硬约束：CPU only。传 cuda 也降级，避免和别人的 GPU 任务抢显存。
        self.device = "cpu"
        self.requested_device = device
        self.cpu_threads = cpu_threads
        self.num_sampled = int(num_sampled)
        self.sim_threshold = float(sim_threshold)
        self.seed = int(seed)
        self.whisper_model = whisper_model
        self.lang = lang
        # lang='cs' 走 AnonCSFastSpeech2：逐词判语言 → 逐 phone 选语言 embedding（论文 §2.2）。
        # 只支持 (eng, cmn) 与 (eng, spa) 两对；后者会联网拉 HF 的 LID 模型，本机只能 en+zh。
        self.cs_languages = cs_languages or ["en", "zh"]
        self.output_sr = int(output_sr)

        self.tts = None
        self.gan = None
        self.embedder = None
        self._whisper = None
        self.load_seconds = 0.0

    # ---------------------------------------------------------------- 路径
    @property
    def ckpt_a090(self) -> Path:
        return self.root / "checkpoints" / "a090"

    @property
    def ckpt_ecapa(self) -> Path:
        return self.root / "checkpoints" / "ecapa"

    @property
    def cache_dir(self) -> Path:
        return self.root / ".cache" / "a090"

    def vectors_file(self) -> Path:
        # 文件名带 n/seed：换采样数或换种子不会误用别的缓存
        return self.cache_dir / f"gan_vectors_ecapa_n{self.num_sampled}_s{self.seed}.pt"

    # ---------------------------------------------------------------- 生命周期
    def load(self) -> None:
        """加载 ECAPA / ToucanTTS / GAN（幂等）。"""
        if self.tts is not None:
            return
        t0 = time.time()
        from src.plugins.a090 import bootstrap

        bootstrap.setup()

        import torch

        # 只在 CLI 显式要求时改线程数：web 进程里 a001/a009 共用同一个 torch 运行时，
        # 全局 set_num_threads 会连带把它们拖慢。
        if self.cpu_threads:
            torch.set_num_threads(max(1, int(self.cpu_threads)))
        self.cache_dir.mkdir(parents=True, exist_ok=True)

        # 1) ECAPA：**不要**用 SpeakerEmbedder.get() 单例——a001/a009 共用那个单例，
        #    a090 强行 CPU 会把它们的 device 污染掉。这里用独立实例。
        from src.core.metrics import SpeakerEmbedder

        # speechbrain 的 from_hparams 会去 HF 找 custom.py / label_encoder.txt，
        # 这里先 materialize 一个纯本地目录（见 bootstrap.prepare_ecapa_dir）
        ecapa_dir = bootstrap.prepare_ecapa_dir(self.ckpt_ecapa, self.cache_dir / "ecapa")
        self.embedder = SpeakerEmbedder(device="cpu", savedir=str(ecapa_dir))

        # 2) ImsTTS（lang='en' → AnonFastSpeech2；lang='cs' → AnonCSFastSpeech2，
        #    逐词判语言、逐 phone 选语言 embedding——论文的 codeswitching 改动点）
        #    隔离顶层 Modules 缓存，防止先加载 a001 (StyleTTS2/Modules) 时遮蔽 IMSToucan/Modules
        import sys as _sys

        _tdir = str(bootstrap.toucan_dir())
        _saved_mods = {
            k: _sys.modules.pop(k)
            for k in list(_sys.modules)
            if (k == "Modules" or k.startswith("Modules."))
            and _tdir not in str(getattr(_sys.modules[k], "__file__", "") or "")
        }
        if _tdir in _sys.path:
            _sys.path.remove(_tdir)
        _sys.path.insert(0, _tdir)
        try:
            from anonymization.modules.tts.ims_tts import ImsTTS

            tts_kwargs = {}
            if self.lang == "cs":
                tts_kwargs["cs_languages"] = self.cs_languages
            self.tts = ImsTTS(
                hifigan_path=str(self.ckpt_a090 / "Vocoder.pt"),
                fastspeech_path=str(self.ckpt_a090 / "ToucanTTS.pt"),
                device="cpu",
                embedding_path=str(ecapa_dir),  # 不给就会去 HF 下 spkrec-ecapa
                output_sr=self.output_sr,
                lang=self.lang,
                **tts_kwargs,
            )
        finally:
            for k, v in _saved_mods.items():
                if k not in _sys.modules:
                    _sys.modules[k] = v

        # 3) GAN 匿名器：显式传 save_intermediate/vectors_file/gan_model_path
        from anonymization.modules.speaker_embeddings.anonymization.gan_anon import GANAnonymizer

        with bootstrap.cpu_data_parallel():  # 上游在 CPU 上构造 DataParallel 会崩
            self.gan = GANAnonymizer(
                device="cpu",
                vec_type="ecapa",
                vectors_file=str(self.vectors_file()),
                gan_model_path=str(self.ckpt_a090 / "embedding_gan.pt"),
                sim_threshold=self.sim_threshold,
                num_sampled=self.num_sampled,
                save_intermediate=True,
            )
        self.load_seconds = time.time() - t0

    # ---------------------------------------------------------------- 三个原子步
    def embed(self, wav16: np.ndarray) -> np.ndarray:
        self.load()
        return self.embedder.embed(np.asarray(wav16, dtype=np.float32), sr=16000)

    def anonymize_embedding(self, vec: np.ndarray) -> tuple[np.ndarray, float]:
        """用上游 GAN 采样一个相似度 < sim_threshold 的伪说话人 embedding。"""
        self.load()
        import torch

        _seed_everything(self.seed)
        anon = self.gan._select_gan_vector(torch.from_numpy(np.asarray(vec, dtype=np.float32)))
        anon = anon.detach().cpu().numpy().astype(np.float32).reshape(-1)
        return anon, _cos(vec, anon)

    def transcribe(self, audio, language: str | None = None, cs_enhance: bool | None = None) -> str:
        """openai-whisper large-v3（checkpoints/whisper 随权重交付，不联网）。

        当 `cs_enhance=True`（或环境变量 `A090_CS_ENHANCE=1`）且 `language is None` 时，
        启用 L4 CS-Guard-Anon 双语混说防意译引导解码（initial_prompt + temperature=0.0）。
        """
        import whisper

        if self._whisper is None:
            shipped = self.root / "checkpoints" / "whisper"
            name = self.whisper_model
            if not (shipped / f"{name}.pt").exists():
                raise FileNotFoundError(f"缺 Whisper 权重: {shipped / f'{name}.pt'}")
            self._whisper = whisper.load_model(name, device="cpu", download_root=str(shipped))

        from src.core.io import resample

        wav = resample(audio, 16000).wav if hasattr(audio, "wav") else np.asarray(audio, dtype=np.float32)
        enhance = (os.environ.get("A090_CS_ENHANCE", "0") == "1") if cs_enhance is None else bool(cs_enhance)
        kw: dict = {
            "language": language,
            "task": "transcribe",
            "temperature": 0.0,
            "condition_on_previous_text": False,
        }
        if enhance and language is None:
            kw["initial_prompt"] = os.environ.get("A090_CS_PROMPT", DEFAULT_CS_ENHANCE_PROMPT)
        # 直接传 16 kHz float32 数组：绕开 whisper 的 ffmpeg 依赖
        text = self._whisper.transcribe(wav.astype(np.float32), **kw)["text"]
        return clean_text(str(text))

    def synthesize(self, text: str, embedding: np.ndarray) -> np.ndarray:
        self.load()
        import torch

        emb = torch.from_numpy(np.asarray(embedding, dtype=np.float32).reshape(-1))
        wav = self.tts.read_text(text, emb, text_is_phones=False)
        if wav is None:
            raise RuntimeError(f"ToucanTTS 合成失败（text={text!r}）")
        return np.asarray(wav, dtype=np.float32).reshape(-1)

    # ---------------------------------------------------------------- 端到端
    def run(self, audio, text: str | None = None, language: str | None = None) -> tuple[object, dict]:
        """输入 `src.core.io.Audio`，返回 (匿名化 Audio@16k, meta)。"""
        from src.core.io import Audio, resample

        t0 = time.time()
        a16 = resample(audio, 16000) if getattr(audio, "sr", 16000) != 16000 else audio
        times: dict[str, float] = {}

        # 模型加载单独计时（web 服务在 lifespan 里已经 load 过，这里就是 0）
        t = time.time()
        already = self.tts is not None
        self.load()
        times["load_s"] = round(0.0 if already else time.time() - t, 2)

        t = time.time()
        if not text:
            text = self.transcribe(a16, language=language or None)
        text = str(text).strip()
        if not text:
            raise ValueError("a090: ASR 没有得到任何文本（输入是静音或太短？）")
        times["asr_s"] = round(time.time() - t, 2)

        t = time.time()
        spk = self.embed(a16.wav)
        times["embed_s"] = round(time.time() - t, 2)

        t = time.time()
        anon_vec, sim_vec = self.anonymize_embedding(spk)
        times["gan_s"] = round(time.time() - t, 2)

        t = time.time()
        wav = self.synthesize(text, anon_vec)
        times["tts_s"] = round(time.time() - t, 2)

        out = Audio(wav=np.clip(wav, -1.0, 1.0).astype(np.float32), sr=self.output_sr)

        t = time.time()
        sim_wave = _cos(self.embed(a16.wav), self.embed(out.wav))
        times["sim_s"] = round(time.time() - t, 2)

        meta = {
            "slug": "a090",
            "model": "a090",
            "device": self.device,
            "text": text,
            "input_text": text,
            "secs_before_after": round(sim_wave, 4),  # 原音 vs 匿名音的 ECAPA 余弦
            "embedding_cosine": round(sim_vec, 4),    # 原 embedding vs 采样 embedding
            "sim_threshold": self.sim_threshold,
            "num_sampled": self.num_sampled,
            "seed": self.seed,
            "lang": self.lang,
            "sr": self.output_sr,
            "duration_in_s": round(a16.duration, 3),
            "duration_out_s": round(out.duration, 3),
            "duration_ratio": round(out.duration / max(a16.duration, 1e-9), 3),
            **times,
            "elapsed_s": round(time.time() - t0, 2),
        }
        return out, meta
