"""对接队友 A 真实引擎 (backend/watermark/) 的适配层 (分工 B)

解决两个工程细节：
1. 自动将 backend/watermark 加入 sys.path，兼容 A 的平级导入 (from config / engine / framing)。
2. 使用 threading.Lock 串行保护 embed_watermark，避免 A 内部 redirect_stdout 在 FastAPI 并发请求下互相干扰。
"""
from __future__ import annotations

import sys
import threading
from pathlib import Path
from typing import Any

import numpy as np

# 自动定位 backend/watermark 并加入 sys.path
_WATERMARK_DIR = (Path(__file__).resolve().parents[1] / "watermark").resolve()
if str(_WATERMARK_DIR) not in sys.path:
    sys.path.insert(0, str(_WATERMARK_DIR))

from config import WatermarkConfig  # type: ignore  # noqa: E402
from engine import EmbedResult, ExtractResult, embed_watermark as _a_embed, extract_watermark as _a_extract  # type: ignore  # noqa: E402
from framing import ReframeContext  # type: ignore  # noqa: E402

_EMBED_LOCK = threading.Lock()


class ServiceError(Exception):
    """带标准 error_code 与 HTTP 状态码的服务层异常。"""

    def __init__(self, error_code: str, message: str, http_status: int = 400, diagnostics: dict[str, Any] | None = None):
        super().__init__(message)
        self.error_code = error_code
        self.message = message
        self.http_status = http_status
        self.diagnostics = diagnostics or {}


def make_config(
    embed_rate_bps: int = 10,
    t1: float = 0.80,
    pn_seed: int = 42,
    gamma: float = 0.136,
    t0: float = 0.99,
    alpha_step: float = 0.10,
    sync_code: str = "1101010110100011",
    payload_bits: int = 32,
) -> WatermarkConfig:
    try:
        return WatermarkConfig(
            embed_rate_bps=int(embed_rate_bps),
            gamma=float(gamma),
            t0=float(t0),
            t1=float(t1),
            alpha_step=float(alpha_step),
            pn_seed=int(pn_seed),
            sync_code=str(sync_code),
            payload_bits=int(payload_bits),
        )
    except ValueError as exc:
        raise ServiceError("INVALID_ARGUMENT", str(exc), 400) from exc


def make_reframe_context(
    original_sample_count: int | None = None,
    length_scale: float | None = None,
) -> ReframeContext | None:
    if original_sample_count is None and length_scale is None:
        return None
    if original_sample_count is not None and length_scale is not None:
        raise ServiceError(
            "INVALID_ARGUMENT",
            "original_sample_count 与 length_scale 最多只能提供一个",
            400,
        )
    try:
        if original_sample_count is not None:
            return ReframeContext(original_sample_count=int(original_sample_count))
        return ReframeContext(length_scale=float(length_scale))  # type: ignore[arg-type]
    except (TypeError, ValueError) as exc:
        raise ServiceError("INVALID_ARGUMENT", f"重分帧参数非法: {exc}", 400) from exc


def embed_audio(audio: np.ndarray, sample_rate: int, payload_hex: str, config: WatermarkConfig) -> EmbedResult:
    """线程安全调用 A 的 embed_watermark。"""
    with _EMBED_LOCK:
        return _a_embed(audio, int(sample_rate), str(payload_hex), config)


def extract_audio(
    audio: np.ndarray,
    sample_rate: int,
    config: WatermarkConfig,
    reframe: ReframeContext | None = None,
) -> ExtractResult:
    """调用 A 的 extract_watermark（支持固定分帧与受控重分帧）。"""
    return _a_extract(audio, int(sample_rate), config, reframe=reframe)


def hex_to_bits(payload_hex: str, expected_bits: int = 32) -> np.ndarray:
    """8 位十六进制版权 ID -> MSB-first uint8(0/1) 数组（与 A 的 payload.py 一致）。"""
    cleaned = payload_hex.strip().upper()
    expected_chars = expected_bits // 4
    if len(cleaned) != expected_chars:
        raise ServiceError("INVALID_ARGUMENT", f"payload_hex 必须为 {expected_chars} 位十六进制字符", 400)
    try:
        val = int(cleaned, 16)
    except ValueError as exc:
        raise ServiceError("INVALID_ARGUMENT", f"payload_hex 包含非法十六进制字符: {payload_hex}", 400) from exc
    bit_str = format(val, f"0{expected_bits}b")
    return np.fromiter((int(ch) for ch in bit_str), dtype=np.uint8, count=expected_bits)
