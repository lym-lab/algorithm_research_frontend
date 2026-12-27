"""a001（E2E-VGuard）适配器：把上游类包装成本项目的统一接口。

对外只暴露 3 个动作：
- `protect(audio)`  → 受保护音频 + 元信息（SNR、耗时、目标文本、损失项）
- `transcribe(audio)` → 目标 ASR / Whisper 的转写（发音保护的直接证据）
- `fingerprint()` → 权重 + 兼容层 + 超参的联合指纹（results 里必带）

所有"论文没规定"的量都从 src/core/config.py 取，插件内不硬编码。
"""
from __future__ import annotations

import hashlib
import os
import tempfile
import time
from dataclasses import asdict

import numpy as np

from src.core.config import CONFIG, Config
from src.core.io import Audio, load_audio, save_audio
from src.core.seeds import seed_everything


def _sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _ensure_whisper_weights(model_name: str, download_root: str, retries: int = 4) -> str:
    """稳妥下载 whisper 权重：带 sha256 校验 + 重试。

    openai-whisper 自带的 `_download` 在代理环境下常出现"下载完但 sha256 不匹配"
    （连接被截断），这里自己下、自己验、原子改名。
    """
    import shutil
    import time as _time
    import urllib.request

    import whisper

    url = whisper._MODELS[model_name]
    # whisper 的 URL 形如 .../models/<sha256>/<name>.pt：目录名才是校验和
    expected = url.split("/")[-2]
    dest = os.path.join(download_root, os.path.basename(url))
    os.makedirs(download_root, exist_ok=True)
    if os.path.exists(dest) and _sha256(dest) == expected:
        return dest

    proxies = [None, "http://127.0.0.1:7890"]
    for attempt in range(retries):
        for proxy in proxies:
            try:
                opener = (
                    urllib.request.build_opener(
                        urllib.request.ProxyHandler({"http": proxy, "https": proxy})
                    )
                    if proxy else urllib.request.build_opener()
                )
                req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
                tmp = dest + ".part"
                with opener.open(req, timeout=120) as r, open(tmp, "wb") as f:
                    shutil.copyfileobj(r, f, length=1 << 20)
                if _sha256(tmp) == expected:
                    os.replace(tmp, dest)
                    return dest
                os.remove(tmp)
            except Exception as e:  # noqa: BLE001
                print(f"[whisper] attempt {attempt + 1} proxy={proxy} failed: {e}")
        _time.sleep(2)
    raise RuntimeError(f"whisper 权重下载失败（{model_name}），请手动放到 {download_root}")


class A001Adapter:
    slug = "a001"
    title = "E2E-VGuard（对抗扰动：音色 + 发音双重保护）"
    supports = {"protect", "transcribe"}
    sample_rate = 24000

    _defender = None

    def __init__(self, cfg: Config | None = None):
        self.cfg = cfg or CONFIG
        self.device = None

    # ------------------------------------------------------------ 生命周期
    def load(self, device: str | None = None) -> None:
        if self._defender is not None and device in (None, self.device):
            return
        from src.plugins.a001.compat import import_upstream

        self.device = device or self.cfg.resolve_device()
        # VITS 的 16 层 speaker-conditioning 在官方 ckpt 里缺失、会被随机初始化
        # （E2E_VGuard.py:53-56 用 LibriTTS_VITS.json 构造，pretrained_ljs 是单说话人）。
        # 它们在构造期就抽了随机数，所以**必须在构造前播种**，否则同一音频两次运行的
        # 特征损失都不同（实测嵌入余弦 0.14），"同命令同结果"不成立。
        import torch

        torch.manual_seed(self.cfg.seed)
        E2E_VGuard = import_upstream(self.cfg.upstream, self.device)
        cwd = os.getcwd()
        try:
            os.chdir(self.cfg.upstream)
            self._defender = E2E_VGuard(
                asr_name=self.cfg.asr_name,
                epsilon=self.cfg.epsilon(),
                max_items=self.cfg.epochs,
                device=self.device,
            )
        finally:
            os.chdir(cwd)

    def fingerprint(self) -> str:
        parts = [
            self.cfg.asr_name,
            str(self.cfg.epsilon_raw),
            str(self.cfg.epochs),
            f"{self.cfg.alpha_feature}",
            f"{self.cfg.beta_psy}",
            self.cfg.device,
        ]
        weights = [
            "checkpoints/VITS/pretrained_ljs.pth",
            "checkpoints/GSV/base_models/gsv-v2final-pretrained/s2G2333k.pth",
            "checkpoints/StyleTTS2/base_models/epochs_2nd_00020.pth",
            "checkpoints/CosyVoice/base_models/CosyVoice-300M/campplus.onnx",
            "checkpoints/wavlm/pytorch_model.bin",
        ]
        for w in weights:
            p = os.path.join(self.cfg.root, w)
            parts.append(_sha256(p)[:12] if os.path.exists(p) else f"missing:{w}")
        adapter_py = os.path.join(self.cfg.root, "src", "plugins", "a001", "adapter.py")
        parts.append(_sha256(adapter_py)[:12])
        return hashlib.sha256("|".join(parts).encode()).hexdigest()[:16]

    # ------------------------------------------------------------ 核心动作
    def protect(self, audio: Audio, tag: str = "", target_text: str | None = None,
                timbre_mode: str | None = None, verbose: bool = False) -> tuple[Audio, dict]:
        """对一段音频做保护。返回 (受保护音频, 元信息)。"""
        self.load()
        timbre_mode = timbre_mode or self.cfg.timbre_mode
        # 官方 protect.py 是"一条音频一个进程"，等价于每条样本都从 lr=max_lr、last_ls=[]
        # 重新开始；本适配器复用同一个 defender 连跑整批，不重置就会把上一条的
        # 学习率衰减状态带进下一条（E2E_VGuard.py:78-84, 536-542）。
        if hasattr(self._defender, "initialize"):
            self._defender.initialize()
        # 迭代数是构造时传进上游类的：改了 config 必须同步到实例，否则前端设 epochs 无效
        if self._defender is not None and getattr(self._defender, "max_items", None) != self.cfg.epochs:
            self._defender.max_items = self.cfg.epochs
        seed = seed_everything(self.cfg.seed, tag, str(len(audio.wav)))

        t0 = time.time()
        with tempfile.TemporaryDirectory() as td:
            in_path = os.path.join(td, "in.wav")
            save_audio(in_path, audio)
            cwd = os.getcwd()
            try:
                os.chdir(self.cfg.upstream)  # 上游用相对路径读 checkpoints
                if target_text is None and self.cfg.target_text_policy == "random_slice" \
                        and timbre_mode != "targeted":
                    # targeted 模式必须让上游自己走 439-449 行：它要先选目标说话人、
                    # 再用目标说话人的转写当 y_t；这里预生成会把那条分支短路掉。
                    # 与上游 E2E_VGuard.py:438-445 完全相同的策略，只是把随机截取显式化，
                    # 以便把 target_text 写进 metrics.json（D004）。
                    import random

                    ori_text = self._defender._transcribe(in_path)
                    script = self._defender.long_script
                    max_index = max(0, len(script) - len(ori_text) - 1)
                    start_index = random.randint(0, max_index)
                    target_text = script[start_index:start_index + len(ori_text)]
                adv, loss_items = self._defender.start_protect(
                    in_path, target_text=target_text, timbre_mode=timbre_mode, verbose=verbose
                )
            finally:
                os.chdir(cwd)
        elapsed = time.time() - t0

        adv = np.asarray(adv, dtype=np.float32).reshape(-1)
        out = Audio(wav=adv, sr=audio.sr)
        from src.core.metrics import snr_db

        n = min(len(adv), len(audio.wav))
        meta = {
            "slug": self.slug,
            "device": self.device,
            "seed": seed,
            "epochs": self.cfg.epochs,
            "epsilon": self.cfg.epsilon(),
            "alpha": self.cfg.alpha_feature,
            "beta": self.cfg.beta_psy,
            "timbre_mode": timbre_mode,
            "asr_name": self.cfg.asr_name,
            "target_text": target_text,
            "loss_items": loss_items,
            "snr_db": snr_db(audio.wav[:n], adv[:n]),
            "duration_s": audio.duration,
            "elapsed_s": elapsed,
            "rtf": elapsed / max(audio.duration, 1e-6),
        }
        return out, meta

    def protect_long(self, audio: Audio, chunk_s: float | None = None, **kw) -> tuple[Audio, dict]:
        """长音频按固定窗切片保护后拼接（D006）。chunk_s<=0 时等价于整段。"""
        chunk_s = self.cfg.chunk_seconds if chunk_s is None else chunk_s
        if chunk_s <= 0 or audio.duration <= chunk_s * 1.5:
            return self.protect(audio, **kw)

        win = int(chunk_s * audio.sr)
        hop = win  # 不重叠：重叠会让同一段被两次扰动，破坏 l∞ 约束
        pieces, metas = [], []
        tail_s = 0.0
        for i, start in enumerate(range(0, len(audio.wav), hop)):
            seg = Audio(wav=audio.wav[start:start + win].copy(), sr=audio.sr)
            if seg.duration < 0.5:  # 尾巴太短，直接保留原样
                pieces.append(seg.wav)
                tail_s += seg.duration
                continue
            adv, m = self.protect(seg, tag=f"chunk{i}", **kw)
            pieces.append(adv.wav)
            metas.append(m)
        wav = np.concatenate(pieces)[: len(audio.wav)]
        from src.core.metrics import snr_db

        return Audio(wav=wav, sr=audio.sr), {
            "slug": self.slug,
            "chunked": True,
            "chunk_s": chunk_s,
            "n_chunks": len(metas),
            "unprotected_tail_s": round(tail_s, 3),
            "snr_db": snr_db(audio.wav, wav),
            "duration_s": audio.duration,
            "elapsed_s": sum(m["elapsed_s"] for m in metas),
            "chunks": metas,
        }

    def transcribe(self, audio: Audio, engine: str = "target") -> str:
        """目标 ASR（wav2vec2）/ whisper 转写。engine ∈ {target, whisper}。"""
        self.load()
        with tempfile.TemporaryDirectory() as td:
            p = os.path.join(td, "in.wav")
            save_audio(p, audio)
            cwd = os.getcwd()
            try:
                os.chdir(self.cfg.upstream)
                if engine == "target":
                    return self._defender._transcribe(p)
                import whisper

                model = getattr(self, "_whisper", None)
                if model is None:
                    name = self.cfg.whisper_model
                    # checkpoints/whisper 是"随权重交付"的位置（medium / large-v3 都在这里）；
                    # 只有缺文件时才走 .cache 自下载（1.4 GB，服务器上会卡很久）
                    shipped = os.path.join(self.cfg.checkpoints, "whisper")
                    if os.path.exists(os.path.join(shipped, f"{name}.pt")):
                        root = shipped
                    else:
                        root = os.path.join(self.cfg.cache, "whisper")
                        _ensure_whisper_weights(name, root)
                    model = whisper.load_model(name, device=self.device, download_root=root)
                    self._whisper = model
                return model.transcribe(p)["text"]
            finally:
                os.chdir(cwd)

    def describe(self) -> dict:
        return {
            "slug": self.slug,
            "title": self.title,
            "supports": sorted(self.supports),
            "sample_rate": self.sample_rate,
            "fingerprint": self.fingerprint(),
            "config": asdict(self.cfg),
        }
