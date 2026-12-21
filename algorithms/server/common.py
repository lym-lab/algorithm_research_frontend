"""公共工具：音频读写、结果落盘、统一错误、输出清理。

设计要点（对应前端《算法接入规范》）：
  * artifacts 的 url 一律用相对地址 /files/xxx，相对地址按**接口 URL** 解析，
    所以换机器、换公网 IP 都不用改返回体。
  * 上传文件名只当元数据，绝不拼进任何命令；落盘名用 uuid。
  * 失败时抛 ServiceError，由 main.py 统一转成 {"error": "..."} + 非 200。
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
import time
import uuid
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np
import torch
import torchaudio

# 论文仓库的 codec 权重（SNAC / EnCodec 等）首次运行时从 HuggingFace 自动下载。
# 直连 huggingface.co 在部分网络下不通，这里默认走镜像；已设置 HF_ENDPOINT 时不覆盖。
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

BASE_DIR = Path(__file__).resolve().parent
OUT_DIR = BASE_DIR / "outputs"
STATE_DIR = BASE_DIR / "state"
OUT_DIR.mkdir(parents=True, exist_ok=True)
STATE_DIR.mkdir(parents=True, exist_ok=True)

# 允许的输入扩展名（白名单，不信任上传文件名）
ALLOWED_SUFFIX = {".wav", ".flac", ".mp3", ".ogg", ".m4a", ".aac"}
MAX_UPLOAD_BYTES = 25 * 1024 * 1024
MAX_SECONDS = 30.0          # 超过就截断，防止单次请求算力失控
MIN_SECONDS = 1.0


class ServiceError(Exception):
    """用户能看懂的原因。status 决定 HTTP 状态码。"""

    def __init__(self, message: str, status: int = 400):
        super().__init__(message)
        self.message = message
        self.status = status


def safe_suffix(filename: Optional[str]) -> str:
    suffix = Path(filename or "").suffix.lower()
    return suffix if suffix in ALLOWED_SUFFIX else ".wav"


def save_upload(data: bytes, filename: Optional[str]) -> Path:
    if not data:
        raise ServiceError("上传的文件是空的。")
    if len(data) > MAX_UPLOAD_BYTES:
        raise ServiceError(f"文件超过 {MAX_UPLOAD_BYTES // (1024 * 1024)} MB 上限。")
    fd, path = tempfile.mkstemp(suffix=safe_suffix(filename), dir=str(STATE_DIR))
    with os.fdopen(fd, "wb") as f:
        f.write(data)
    return Path(path)


def load_audio_any(path: Path) -> Tuple[torch.Tensor, int]:
    """读成单声道 (1, T) float32。

    三级回退：torchaudio → PyAV（自带 ffmpeg 库，能解 m4a/aac/amr 等）→ 系统 ffmpeg。
    微信语音导出常见 .m4a，纯 torchaudio 读不了，所以必须有 PyAV 这一级。
    """
    try:
        wav, sr = torchaudio.load(str(path))
    except Exception:
        try:
            wav, sr = _av_load(path)
        except Exception:
            wav, sr = _ffmpeg_load(path)
    if wav.dim() == 1:
        wav = wav.unsqueeze(0)
    if wav.shape[0] > 1:
        wav = wav.mean(dim=0, keepdim=True)
    return wav.float(), int(sr)


def _av_load(path: Path) -> Tuple[torch.Tensor, int]:
    """用 PyAV 解码任意容器/编码，统一重采样成单声道 float。"""
    import av

    with av.open(str(path)) as container:
        stream = container.streams.audio[0]
        sr = int(stream.rate)
        resampler = av.AudioResampler(format="flt", layout="mono", rate=sr)
        chunks = []
        for frame in container.decode(stream):
            for out in resampler.resample(frame):
                chunks.append(out.to_ndarray().reshape(-1))
        for out in resampler.resample(None):   # 冲刷缓冲
            chunks.append(out.to_ndarray().reshape(-1))
    if not chunks:
        raise ServiceError("音频解码失败，文件里没有可用的音频流。")
    data = np.concatenate(chunks).astype(np.float32)
    return torch.from_numpy(data).unsqueeze(0), sr


def _ffmpeg_load(path: Path) -> Tuple[torch.Tensor, int]:
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise ServiceError("无法解码该音频格式，请上传 WAV 或 FLAC。")
    tmp = Path(tempfile.mkdtemp(dir=str(STATE_DIR))) / "decoded.wav"
    proc = subprocess.run(
        [ffmpeg, "-v", "error", "-y", "-i", str(path), "-ac", "1", "-ar", "44100", str(tmp)],
        capture_output=True, text=True, timeout=120,
    )
    if proc.returncode != 0 or not tmp.exists():
        raise ServiceError("音频解码失败，请确认文件没有损坏。")
    wav, sr = torchaudio.load(str(tmp))
    return wav, sr


def clamp_duration(wav: torch.Tensor, sr: int) -> Tuple[torch.Tensor, bool]:
    """限制时长。返回 (音频, 是否被截断)。"""
    seconds = wav.shape[-1] / sr
    if seconds < MIN_SECONDS:
        raise ServiceError(f"音频太短，至少需要 {MIN_SECONDS:.0f} 秒。")
    if seconds > MAX_SECONDS:
        return wav[:, : int(sr * MAX_SECONDS)], True
    return wav, False


def new_run_dir() -> Path:
    run = OUT_DIR / uuid.uuid4().hex[:12]
    run.mkdir(parents=True, exist_ok=True)
    return run


def save_wav(path: Path, wav: torch.Tensor, sr: int) -> None:
    if wav.dim() == 1:
        wav = wav.unsqueeze(0)
    torchaudio.save(str(path), wav.detach().cpu().float(), sr)


def write_json(path: Path, payload: Dict[str, Any]) -> None:
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def artifact(kind: str, label: str, path: Path) -> Dict[str, str]:
    """相对地址：按接口 URL 解析，不是按前端地址。"""
    return {"kind": kind, "label": label, "filename": path.name, "url": f"/files/{path.parent.name}/{path.name}"}


def snr_db(reference: torch.Tensor, degraded: torch.Tensor) -> Optional[float]:
    """信噪比，用来衡量水印扰动有多小。长度不一致时按较短的对齐。"""
    n = min(reference.shape[-1], degraded.shape[-1])
    if n == 0:
        return None
    ref = reference[..., :n].float()
    deg = degraded[..., :n].float()
    noise = deg - ref
    p_ref = float(ref.pow(2).mean())
    p_noise = float(noise.pow(2).mean())
    if p_noise <= 1e-20 or p_ref <= 0:
        return None
    return float(10 * np.log10(p_ref / p_noise))


def cleanup_outputs(max_age_hours: float = 24.0) -> int:
    """删除超时的结果目录，返回删除数量。启动时调用一次。"""
    removed = 0
    cutoff = time.time() - max_age_hours * 3600
    for item in OUT_DIR.iterdir():
        try:
            if item.is_dir() and item.stat().st_mtime < cutoff:
                shutil.rmtree(item, ignore_errors=True)
                removed += 1
        except OSError:
            continue
    return removed
