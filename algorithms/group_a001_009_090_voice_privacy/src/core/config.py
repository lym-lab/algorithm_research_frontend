"""全局配置：所有"论文没规定、我们必须拍"的量只在这里定义一次。

修改任何值都必须新增 papers/a001/repro.md 的 §决策记录条目，并在 metrics.json 中
用 config_hash 指回。
"""
from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass, field, asdict

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
THIRD_PARTY = os.path.join(ROOT, "third_party", "E2E-VGuard")

# 三类路径分开：
#   checkpoints/  权重（可能被软链到 D 盘，运行时只读）
#   .cache/       会被【写入】的缓存（HF hub / whisper / UFP），必须在可写卷上
#   data/src/     数据集（可能被软链到 D 盘）
# 之所以把缓存单独拆出来：Windows 上目录联接（junction）指向工作区之外时，
# 沙箱/权限模型常常只允许读、不允许写，把可写缓存放回工作区内最稳。
CACHE = os.environ.get("E2E_CACHE", os.path.join(ROOT, ".cache"))
os.makedirs(os.path.join(CACHE, "hf"), exist_ok=True)
os.environ.setdefault("HF_HOME", os.path.join(CACHE, "hf"))
os.environ.setdefault("HUGGINGFACE_HUB_CACHE", os.path.join(CACHE, "hf", "hub"))
os.environ.setdefault("TORCH_HOME", os.path.join(CACHE, "torch"))
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")


def ensure_ffmpeg() -> str | None:
    """把 ffmpeg 放到 PATH 上（openai-whisper 只认命令名 `ffmpeg`）。

    优先用系统 ffmpeg；否则用 imageio-ffmpeg 自带的二进制，复制成 tools/bin/ffmpeg.exe。
    """
    import shutil

    found = shutil.which("ffmpeg")
    if found:
        return found
    bindir = os.path.join(ROOT, "tools", "bin")
    target = os.path.join(bindir, "ffmpeg.exe" if os.name == "nt" else "ffmpeg")
    try:
        if not os.path.exists(target):
            import imageio_ffmpeg

            src = imageio_ffmpeg.get_ffmpeg_exe()
            os.makedirs(bindir, exist_ok=True)
            shutil.copy2(src, target)
            os.chmod(target, 0o755)
        if bindir not in os.environ.get("PATH", "").split(os.pathsep):
            os.environ["PATH"] = bindir + os.pathsep + os.environ.get("PATH", "")
        os.environ.setdefault("FFMPEG_BIN", target)
        return target
    except Exception:  # noqa: BLE001
        return None


FFMPEG = ensure_ffmpeg()
os.environ.setdefault("HF_ENDPOINT", os.environ.get("HF_ENDPOINT", "https://huggingface.co"))



def _env_path(name: str, default: str) -> str:
    return os.environ.get(name, default)


@dataclass
class Config:
    # ---- 路径 ----
    root: str = ROOT
    upstream: str = THIRD_PARTY
    checkpoints: str = field(default_factory=lambda: os.path.join(ROOT, "checkpoints"))
    data: str = field(default_factory=lambda: os.path.join(ROOT, "data"))
    results: str = field(default_factory=lambda: os.path.join(ROOT, "results"))
    cache: str = field(default_factory=lambda: CACHE)

    # ---- 论文 §4.1 明确给出的超参（不得改动）----
    epsilon_raw: int = 8          # ε = 8/255
    epochs: int = 500             # 优化迭代数
    alpha_feature: float = 500.0  # α（论文 §4.1）
    beta_psy: float = 5e-3        # β（论文 §4.1）
    weight_asr: float = 1.0       # 代码 E2E_VGuard.py:503
    weight_l2: float = 0.1        # 代码 E2E_VGuard.py:507
    lr: float = 1e-3              # SGD lr（代码 1e-3）
    weight_decay: float = 0.95    # SGD wd（代码 0.95）
    lr_min: float = 1e-6
    lr_drop: float = 2.0
    plateau_length: int = 5

    # ---- 采样率 ----
    out_sr: int = 24000           # protect.py TARGET_SR
    asr_sr: int = 16000

    # ---- 本组决策（论文未规定，见 repro.md D00x）----
    device: str = field(default_factory=lambda: os.environ.get("E2E_DEVICE", "auto"))  # D001
    seed: int = 20251209          # D003：替论文的裸随机
    target_text_policy: str = "random_slice"  # D004：与代码一致
    pesq_mode: str = "wb"         # D005
    metric_sr: int = 16000        # D005
    chunk_seconds: float = field(
        default_factory=lambda: float(os.environ.get("E2E_CHUNK_SECONDS", "0"))
    )  # D006：0=不切片；>0 时按窗口切片保护
    whisper_model: str = field(
        default_factory=lambda: os.environ.get("E2E_WHISPER", "base")
    )  # D007 评测用 Whisper（论文 medium）
    asr_name: str = "wav2vec2-base"  # 目标 ASR（论文默认）
    timbre_mode: str = "untargeted"

    # ---- 攻击/信道模拟（加分项）----
    mp3_bitrates: tuple = (128, 64, 32)
    resample_rates: tuple = (16000, 8000)

    # ---- a009 Enkidu（论文 §5.1：noise_level=0.4、frame_length=120）----
    enkidu_steps: int = 40
    enkidu_alpha: float = 0.1
    enkidu_mask_ratio: float = 0.3
    enkidu_frame_length: int = 120
    enkidu_noise_level: float = 0.4
    enkidu_noise_smooth: bool = True
    enkidu_train_samples: int = 20
    # UFP 缓存键的数据标签（通常由评测脚本设为 manifest_sha256 前 8 位）：
    # 不加它就会拿别的说话人/数据集训出来的 UFP 直接跑
    enkidu_ufp_tag: str = ""
    # 上游 add_noise 只覆盖 floor(T/120)*120 帧，尾部 (T mod 120)*32 ms 与原始逐比特相同
    # （5.6 s 样本漏 1.8 s）。论文 Eq.10 是 δ[:, m mod L_u] 全覆盖 → 默认补齐尾部。
    # 置 False 可回到"与上游逐行等价"的行为（报告里要写明是哪种）。
    enkidu_full_coverage: bool = True
    # "upstream" = 与上游逐行一致；"paper" = 论文对齐版（U(0,1) 初始化、时序增广、
    # L=Lfea+λLper、‖δ‖∞≤ε 投影、FreqSmoother）。见 src/plugins/a009/paper_align.py
    enkidu_align: str = field(default_factory=lambda: os.environ.get("E2E_A009_ALIGN", "upstream"))
    enkidu_eps: float | None = field(default_factory=lambda: (
        float(os.environ["E2E_A009_EPS"]) if os.environ.get("E2E_A009_EPS") else None))
    # 论文 Table 2/4 的 WER 用 Whisper-large-v3（base 会把 0% 抬到 ~30%）
    enkidu_whisper: str = field(default_factory=lambda: os.environ.get("E2E_WHISPER_A009", "large-v3"))
    asv_threshold: float = 0.2922   # 论文 Table 3：ECAPA-TDNN 的 EER 阈值

    def epsilon(self) -> float:
        return self.epsilon_raw / 255.0

    def resolve_device(self) -> str:
        if self.device != "auto":
            return self.device
        try:
            import torch

            return "cuda" if torch.cuda.is_available() else "cpu"
        except Exception:  # noqa: BLE001
            return "cpu"

    def hash(self) -> str:
        payload = json.dumps(asdict(self), sort_keys=True, ensure_ascii=False)
        return hashlib.sha256(payload.encode()).hexdigest()[:12]

    def to_json(self) -> dict:
        return asdict(self)


CONFIG = Config()
