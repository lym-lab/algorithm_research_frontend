"""GSV（GPT-SoVITS）零样本克隆后端 —— 给 a001 的 Table 2 协议用。

为什么要这一层：上游 `tts_models/gsv/api.py` 是一个 FastAPI 服务脚本，
- 顶层就 `parser.parse_args()`（会吃掉我们的命令行参数）；
- 顶层 `import LangSegment`（PyPI 包会拉 numpy 2.x，破坏 torch 2.3 环境）；
- 顶层就加载 BERT/cnhubert 并 `change_gpt_sovits_weights(...)`。
所以这里做三件事：**临时改 sys.argv / 注入桩 / 在 gsv 目录下 import**，之后直接调
`api.get_tts_wav()` —— 不 fork 一份推理实现，保证"与上游同一份代码"。

用法：
    from tools.gsv_backend import GSVCloner
    g = GSVCloner(device="cuda")
    sr, wav = g.clone("protected.wav", prompt_text="...", text="...", language="en")
"""
from __future__ import annotations

import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from src.core.config import CONFIG  # noqa: E402,F401  （设 HF_HOME 到工作区，避免 C:\Users 写缓存报错）
# g2p_en 需要 nltk 的 cmudict / tagger；优先复用已有目录（工作区 .cache/nltk 或系统 ~/nltk_data）
if not os.environ.get("NLTK_DATA"):
    _local_nltk = os.path.join(ROOT, ".cache", "nltk")
    if os.path.isdir(os.path.join(_local_nltk, "corpora", "cmudict")):
        os.environ["NLTK_DATA"] = _local_nltk

UPSTREAM = os.path.join(ROOT, "third_party", "E2E-VGuard")
GSV_DIR = os.path.join(UPSTREAM, "tts_models", "gsv")
SOVITS = os.path.join(ROOT, "checkpoints", "GSV", "base_models", "gsv-v2final-pretrained", "s2G2333k.pth")
GPT = os.path.join(ROOT, "checkpoints", "GSV", "base_models", "gsv-v2final-pretrained",
                   "s1bert25hz-5kh-longer-epoch=12-step=369668.ckpt")
PRETRAINED = os.path.join(GSV_DIR, "GPT_SoVITS", "pretrained_models")


class GSVCloner:
    def __init__(self, device: str = "cuda", half: bool = True):
        self.device = device
        self.half = half
        self.api = None

    def load(self):
        if self.api is not None:
            return self.api
        for p in (os.path.join(ROOT, "src", "plugins", "a001", "shims"),
                  UPSTREAM,  # GSV 内部用 `from tts_models.gsv.GPT_SoVITS...` 绝对导入
                  GSV_DIR,
                  os.path.join(GSV_DIR, "GPT_SoVITS")):
            if p not in sys.path:
                sys.path.insert(0, p)

        old_cwd = os.getcwd()
        old_argv = sys.argv
        # GPT-SoVITS 自带一个 `tools` 包（tools.my_utils）；本仓库也有 `tools/`。
        # 先把它从 sys.modules 里摘掉，导入完再还回去，避免 `from tools.my_utils import ...` 落到我们这边。
        saved = {k: v for k, v in sys.modules.items() if k == "tools" or k.startswith("tools.")}
        for k in saved:
            del sys.modules[k]
        sys.argv = (["api.py", "-s", SOVITS, "-g", GPT, "-d", self.device,
                     "-hp" if self.half else "-fp", "-hb", os.path.join(PRETRAINED, "chinese-hubert-base"),
                     "-b", os.path.join(PRETRAINED, "chinese-roberta-wwm-ext-large")])
        try:
            os.chdir(GSV_DIR)
            import api as gsv_api  # noqa: PLC0415

            self.api = gsv_api
        finally:
            os.chdir(old_cwd)
            sys.argv = old_argv
            sys.modules.update(saved)
        return self.api

    def clone(self, ref_wav_path: str, prompt_text: str, text: str, language: str = "en"):
        """返回 (sr, float32 ndarray)。ref_wav_path 就是"攻击者拿到的音频"（通常是受保护音频）。

        上游 `get_tts_wav` 在 `stream_mode="close"` 下只 yield 一次，内容是**整段 wav 的字节**；
        `normal` 模式才会 yield ndarray chunk。两种都兼容。
        """
        import io

        import numpy as np
        import soundfile as sf

        api = self.load()
        out = list(api.get_tts_wav(ref_wav_path, prompt_text, language, text, language,
                                   top_k=15, top_p=0.6, temperature=0.6, speed=1.0))
        if not out:
            raise RuntimeError("GSV 没有返回音频")
        last = out[-1]
        if isinstance(last, (bytes, bytearray)):
            wav, sr = sf.read(io.BytesIO(last), dtype="float32")
            return int(sr), wav.astype(np.float32)
        chunks = [np.asarray(x, dtype=np.float32) for x in out if not isinstance(x, (bytes, bytearray))]
        wav = np.concatenate(chunks) if len(chunks) > 1 else chunks[0]
        return int(api.hps.data.sampling_rate), wav
