"""多 ASV 后端（a009 Table 2/3 需要 5 个 ASV）。

论文 Table 3 的阈值（余弦相似度在 EER 点的取值）：
    ECAPA 0.2922 | X-Vector 0.9379 | ResNet 0.3136 | Cam++ 0.3770 | ERes2Net 0.3950

已实现（SpeechBrain，本地目录，离线可加载）：
    ecapa   checkpoints/ecapa
    xvector checkpoints/asv/xvect
    resnet  checkpoints/asv/resnet

已有权重、**尚未接推理**（需要 ModelScope/FunASR 的模型类）：
    campplus checkpoints/asv/campplus/campplus_cn_common.bin
    eres2net checkpoints/asv/eres2net/pretrained_eres2net_aug.ckpt

注意：这些是"打分模型"，不是论文 Eq.4/5 的 SPR/DPR——SPR/DPR 还要先用 TTS 克隆。
"""
from __future__ import annotations

import os

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

THRESHOLDS = {
    "ecapa": 0.2922,
    "xvector": 0.9379,
    "resnet": 0.3136,
    "campplus": 0.3770,
    "eres2net": 0.3950,
    "campplus_zh": 0.3770,
    "eres2net_zh": 0.3950,
}

# name -> (speechbrain repo id, 本地目录)
SPEECHBRAIN = {
    "ecapa": ("speechbrain/spkrec-ecapa-voxceleb", "checkpoints/ecapa"),
    "xvector": ("speechbrain/spkrec-xvect-voxceleb", "checkpoints/asv/xvect"),
    "resnet": ("speechbrain/spkrec-resnet-voxceleb", "checkpoints/asv/resnet"),
}

# name -> ModelScope 模型 id（3D-Speaker 系）
# 论文 Table 3 的 Train Set 是 **VoxCeleb**，所以用 3D-Speaker 官方发布的 VoxCeleb 版；
# 早期误用了 200k 中文版（阈值在英文上失效），保留为 *_zh 别名以便对照。
MODELSCOPE = {
    "campplus": "damo/speech_campplus_sv_en_voxceleb_16k",
    "eres2net": "damo/speech_eres2net_sv_en_voxceleb_16k",
    "campplus_zh": "iic/speech_campplus_sv_zh-cn_16k-common",
    "eres2net_zh": "iic/speech_eres2net_sv_zh-cn_16k-common",
}


class ASVModel:
    """统一的"取 embedding + 余弦相似度"接口。"""

    def __init__(self, name: str, device: str = "cpu"):
        if name not in THRESHOLDS:
            raise KeyError(f"unknown ASV: {name}; 可选 {list(THRESHOLDS)}")
        self.name = name
        self.device = device
        self.model = None
        self.threshold = THRESHOLDS[name]

    def load(self) -> "ASVModel":
        if self.model is not None:
            return self
        if self.name in MODELSCOPE:
            from modelscope.pipelines import pipeline

            self.model = pipeline(task="speaker-verification", model=MODELSCOPE[self.name])
            return self
        if self.name not in SPEECHBRAIN:
            raise NotImplementedError(
                f"{self.name} 没有可用后端；speechbrain={list(SPEECHBRAIN)} modelscope={list(MODELSCOPE)}"
            )
        import torch
        from speechbrain.inference.speaker import EncoderClassifier

        repo, rel = SPEECHBRAIN[self.name]
        local = os.path.join(ROOT, rel)
        # 优先用本地目录当 source：避免 SpeechBrain 去 HF 找缺失文件（xvect 缺 normalizer.ckpt 时会报
        # LocalEntryNotFoundError）。本地目录里的 hyperparams.yaml 足够构造模型。
        source = local if os.path.isdir(local) else repo
        self.model = EncoderClassifier.from_hparams(
            source=source,
            savedir=local,
            run_opts={"device": self.device},
        )
        return self

    def embed(self, wav16: np.ndarray) -> np.ndarray:
        if self.name in MODELSCOPE:
            raise NotImplementedError(f"{self.name} 只提供 similarity()（ModelScope 管道）")
        import torch

        self.load()
        t = torch.from_numpy(np.asarray(wav16, dtype=np.float32)).unsqueeze(0)
        with torch.no_grad():
            emb = self.model.encode_batch(t.to(self.device))
        return emb.squeeze().detach().cpu().numpy()

    def similarity(self, wav_a: np.ndarray, wav_b: np.ndarray) -> float:
        if self.name in MODELSCOPE:
            import tempfile

            import soundfile as sf

            self.load()
            with tempfile.TemporaryDirectory() as td:
                pa, pb = os.path.join(td, "a.wav"), os.path.join(td, "b.wav")
                sf.write(pa, np.asarray(wav_a, dtype=np.float32), 16000)
                sf.write(pb, np.asarray(wav_b, dtype=np.float32), 16000)
                out = self.model([pa, pb])
            return float(out["score"] if isinstance(out, dict) else out)
        a, b = self.embed(wav_a), self.embed(wav_b)
        denom = (np.linalg.norm(a) * np.linalg.norm(b)) + 1e-8
        return float(np.dot(a, b) / denom)


_CACHE: dict[str, ASVModel] = {}


def get(name: str, device: str = "cpu") -> ASVModel:
    key = f"{name}:{device}"
    if key not in _CACHE:
        _CACHE[key] = ASVModel(name, device).load()
    return _CACHE[key]


def available(device: str = "cpu") -> list[str]:
    """当前环境真正能加载的 ASV（用于评测脚本自检）。"""
    out = []
    for name in THRESHOLDS:
        if name not in SPEECHBRAIN:
            continue
        try:
            get(name, device)
            out.append(name)
        except Exception:  # noqa: BLE001
            continue
    try:
        import modelscope  # noqa: F401

        out.extend(MODELSCOPE)  # 需要联网/缓存的模型，这里只声明可用性
    except Exception:  # noqa: BLE001
        pass
    return out
