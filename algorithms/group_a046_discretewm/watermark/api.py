"""A046 file-based API and explicit backends."""

from __future__ import annotations

from collections.abc import Mapping
from importlib import import_module
import math
import os
from pathlib import Path
import re
import tempfile

from . import baseline

BACKENDS = ("baseline", "discretewm_lite")


class ModelUnavailableError(ImportError):
    """The model API or one of its runtime dependencies cannot be imported."""


class ModelCheckpointError(FileNotFoundError):
    """A real model checkpoint was requested but is unavailable."""


class ModelContractError(RuntimeError):
    """The loaded model returned data that does not meet the A046 API."""


def _validate_options(seed, position_mode):
    if type(seed) is not int:
        raise ValueError("seed 须为整数。")
    if not isinstance(position_mode, str) or not position_mode:
        raise ValueError("position_mode 须为非空字符串。")


def _wav_path(value):
    if isinstance(value, str) and not value:
        raise ValueError("WAV 路径不能为空。")
    try:
        return Path(value)
    except TypeError as exc:
        raise ValueError("WAV 路径须为字符串或路径对象。") from exc


def _load_model(checkpoint_path):
    if checkpoint_path is None:
        raise ModelCheckpointError("discretewm_lite 未配置本地权重，请提供 checkpoint_path。")
    try:
        checkpoint = Path(checkpoint_path)
    except TypeError as exc:
        raise ValueError("checkpoint_path 须为文件路径或 None。") from exc
    if not checkpoint.is_file():
        raise ModelCheckpointError(f"discretewm_lite 权重文件不存在：{checkpoint}")
    try:
        api = import_module("discretewm_lite.api")
    except ImportError as exc:
        raise ModelUnavailableError(f"无法导入 discretewm_lite.api 或其依赖：{exc}") from exc
    if not callable(getattr(api, "embed", None)) or not callable(getattr(api, "extract", None)):
        raise ModelContractError("discretewm_lite.api 须提供 embed 和 extract。")
    return api, str(checkpoint.resolve())


def _embed_metadata(output, count, length, mode):
    return {
        "output_path": str(output), "sample_rate": baseline.SAMPLE_RATE,
        "bit_length": length, "duration_sec": count / baseline.SAMPLE_RATE, "position_mode": mode,
    }


def _baseline_report(report, seed):
    return {
        **report, "backend": "baseline", "seed": seed, "seed_applied": False,
        "position_strategy": "repeating_sequential", "detected": None,
        "verified_watermark": report["watermark"],
        "watermark": report["decoded_bits"],
    }


def _model_decode(api, source, bit_length, options):
    report = api.extract(str(source), bit_length, **options)
    if not isinstance(report, Mapping):
        raise ModelContractError("模型提取须返回字典。")
    watermark, length = report.get("watermark"), report.get("bit_length")
    confidence = report.get("confidence")
    if (type(length) is not int or length != bit_length
            or report.get("position_mode") != options["position_mode"]
            or not isinstance(watermark, str) or not re.fullmatch(rf"[01?]{{{bit_length}}}", watermark)):
        raise ModelContractError("模型提取结果的水印、长度或位置模式与协议不符。")
    if ("confidence" not in report or
            (confidence is not None and
             (type(confidence) not in (int, float) or not 0 <= confidence <= 1))):
        raise ModelContractError("模型 confidence 必须是 0 至 1 的数值或 None。")
    return {
        "watermark": watermark, "bit_length": bit_length, "position_mode": options["position_mode"],
        "confidence": None if confidence is None else float(confidence),
        "backend": "discretewm_lite", "algorithm": "discretewm_lite",
        "valid": None, "verified_watermark": None, "detected": None,
    }


def _check_model_embed(report, candidate, length, mode):
    if not isinstance(report, Mapping):
        raise ModelContractError("模型嵌入须返回字典。")
    path, sample_rate, bits, duration = (
        report.get(field) for field in ("output_path", "sample_rate", "bit_length", "duration_sec")
    )
    if (not isinstance(path, str) or Path(path).resolve() != candidate.resolve()
            or type(sample_rate) is not int or sample_rate != baseline.SAMPLE_RATE
            or type(bits) is not int or bits != length or report.get("position_mode") != mode
            or type(duration) not in (int, float) or not math.isfinite(duration) or duration <= 0):
        raise ModelContractError("模型嵌入报告的路径、采样率、长度、时长或位置模式与协议不符。")


class WatermarkPipeline:
    """Select an A046 backend while keeping the common method signatures."""

    def __init__(self, backend="baseline", *, strength=None):
        if backend not in BACKENDS:
            raise ValueError(f"backend 须为 {' 或 '.join(BACKENDS)}。")
        if backend != "baseline" and strength is not None:
            raise ValueError("strength 是 DCT-QIM 基线的量化步长。")
        self.backend = backend
        self.strength = baseline.DEFAULT_STRENGTH if strength is None else baseline._validate_strength(strength)

    def _check_mode(self, seed, mode):
        _validate_options(seed, mode)
        modes = ("fixed",) if self.backend == "baseline" else ("fixed", "localized")
        if mode not in modes:
            raise NotImplementedError(f"{self.backend} 不支持 position_mode={mode}。")

    def embed(
        self, input_path: str, output_path: str, watermark: str, *,
        seed: int = 42, position_mode: str = "fixed", checkpoint_path: str | None = None,
    ) -> dict:
        self._check_mode(seed, position_mode)
        if not isinstance(watermark, str) or not re.fullmatch(r"[01]+", watermark):
            raise ValueError("水印须为非空二进制字符串。")
        source, destination = _wav_path(input_path), _wav_path(output_path)
        if source.resolve() == destination.resolve():
            raise ValueError("输入和输出必须使用不同的路径。")
        if self.backend == "baseline":
            if len(watermark) not in baseline.BIT_LENGTHS:
                raise ValueError("DCT-QIM 基线支持 8 或 32 位载荷。")
            report = baseline.embed(source, destination, watermark, strength=self.strength)
            return {
                **_baseline_report(report, seed),
                **_embed_metadata(output_path, report["sample_count"], len(watermark), position_mode),
            }

        original = baseline._read_wav(source)
        api, checkpoint = _load_model(checkpoint_path)
        if Path(checkpoint).resolve() == destination.resolve():
            raise ValueError("输出音频不能覆盖模型权重。")
        destination.parent.mkdir(parents=True, exist_ok=True)
        options = {"seed": seed, "position_mode": position_mode, "checkpoint_path": checkpoint}
        with tempfile.TemporaryDirectory(dir=destination.parent.resolve(), prefix=".a046-model-") as directory:
            candidate = Path(directory) / "candidate.wav"
            report = api.embed(str(source), str(candidate), watermark, **options)
            _check_model_embed(report, candidate, len(watermark), position_mode)
            if not candidate.is_file():
                raise ModelContractError("模型未写出水印 WAV 文件。")
            try:
                saved = baseline._read_wav(candidate)
            except ValueError as exc:
                raise ModelContractError(f"模型输出 WAV 格式错误：{exc}") from exc
            if len(saved) != len(original):
                raise ModelContractError("模型输出 WAV 的采样点数与输入不一致。")
            verification = _model_decode(api, candidate, len(watermark), options)
            if verification["watermark"] != watermark:
                raise ValueError("模型输出 WAV 重新读取后未恢复预期水印。")
            os.replace(candidate, destination)
        return {
            **verification, **_embed_metadata(output_path, len(original), len(watermark), position_mode),
            "valid": True, "verified_watermark": watermark, "pcm16_verified": True,
        }

    def extract(
        self, input_path: str, bit_length: int, *, seed: int = 42,
        position_mode: str = "fixed", checkpoint_path: str | None = None,
    ) -> dict:
        self._check_mode(seed, position_mode)
        if type(bit_length) is not int or bit_length < 1:
            raise ValueError("bit_length 须为正整数。")
        source = _wav_path(input_path)
        if self.backend == "baseline":
            report = baseline.extract(source, bit_length, strength=self.strength)
            return {**_baseline_report(report, seed), "position_mode": position_mode, "confidence": None}
        baseline._read_wav(source)
        api, checkpoint = _load_model(checkpoint_path)
        options = {"seed": seed, "position_mode": position_mode, "checkpoint_path": checkpoint}
        return _model_decode(api, source, bit_length, options)


_default = WatermarkPipeline()


def embed(
    input_path: str, output_path: str, watermark: str, *, seed: int = 42,
    position_mode: str = "fixed", checkpoint_path: str | None = None,
) -> dict:
    """Embed with the default DCT-QIM baseline and verify the saved WAV."""
    return _default.embed(input_path, output_path, watermark, seed=seed,
                          position_mode=position_mode, checkpoint_path=checkpoint_path)


def extract(
    input_path: str, bit_length: int, *, seed: int = 42,
    position_mode: str = "fixed", checkpoint_path: str | None = None,
) -> dict:
    """Read the WAV and return recovered bits, uncertainty and packet checks."""
    return _default.extract(input_path, bit_length, seed=seed,
                            position_mode=position_mode, checkpoint_path=checkpoint_path)
