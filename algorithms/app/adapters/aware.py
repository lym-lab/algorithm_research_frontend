"""AWARE adapter: adversarial time-frequency watermark with a frozen random detector."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any, Dict

import numpy as np
import torch
from pesq import pesq
from pystoi import stoi

from adapters.base import Adapter, AdapterBusy, AdapterError, MethodInfo
from adapters.audio_io import load_mono, resample, write_wav
from adapters.gpu_lock import GPU_LOCK

AWARE_SR = 16000
AWARE_BITS = 20
_MAX_SECONDS = 30.0
_AWARE_ROOT = Path(__file__).resolve().parents[2] / "aware"
if str(_AWARE_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_AWARE_ROOT / "src"))


def _load_models(seed: int):
    try:
        from aware.utils.models import load
    except Exception as exc:  # pragma: no cover - environment diagnostics
        raise AdapterError(f"AWARE 未安装：{exc}（请在平台环境中 pip install -e aware）")
    torch.manual_seed(seed)
    np.random.seed(seed)
    embedder, detector = load(name="AWARE")
    if embedder is None or detector is None:
        raise AdapterError("AWARE 模型初始化失败，请检查日志")
    return embedder, detector


def _parse_params(params: Dict[str, Any]) -> Dict[str, Any]:
    try:
        seed = int(params.get("seed", 1234))
    except (TypeError, ValueError):
        raise AdapterError("参数 seed 必须是整数")
    if seed < 0:
        raise AdapterError("seed 必须是非负整数")

    bits = str(params.get("bits") or "").strip()
    if bits:
        if any(ch not in "01" for ch in bits):
            raise AdapterError("载荷只能是 0/1 字符串")
        if len(bits) != AWARE_BITS:
            raise AdapterError(f"AWARE 固定 20 bit 载荷，当前长度 {len(bits)}")
    else:
        rng = np.random.default_rng(seed)
        bits = "".join(str(x) for x in rng.integers(0, 2, AWARE_BITS))
    return dict(seed=seed, bits=bits)


def _quality(original: np.ndarray, protected: np.ndarray) -> Dict[str, Any]:
    n = min(len(original), len(protected))
    try:
        return {
            "pesq": round(float(pesq(AWARE_SR, original[:n], protected[:n], "wb")), 3),
            "stoi": round(float(stoi(original[:n], protected[:n], AWARE_SR)), 4),
            "reference": "原始输入音频（16 kHz）",
        }
    except Exception as exc:  # very short clips can fail PESQ
        return {"pesq": None, "stoi": None, "reference": "原始输入音频", "error": str(exc)}


class AwareAdapter(Adapter):
    info = MethodInfo(
        id="aware",
        name="AWARE",
        subtitle="对抗水印 · 时频域优化 + 冻结随机检测器",
        status="ready",
        description="在 1–4 kHz 频带内逐样本优化 STFT 幅度，写入 20 bit 水印；检测器为冻结的随机卷积网络，对幅度编辑、MP3 与重采样有较强鲁棒性。验证使用任务内保存的检测器权重。",
        fields=[
            {"name": "bits", "label": "20 bit 载荷", "type": "text", "default": "",
             "placeholder": "留空随机生成", "help": "固定 20 位，仅接受 0/1"},
            {"name": "seed", "label": "随机种子", "type": "number", "default": 1234, "min": 0, "step": 1},
        ],
    )

    def busy(self) -> bool:
        return GPU_LOCK.locked()

    def protect(self, input_path: Path, params: Dict[str, Any], job_dir: Path) -> Dict[str, Any]:
        cfg = _parse_params(params)
        started = time.perf_counter()
        if not GPU_LOCK.acquire(timeout=300):
            raise AdapterBusy("推理队列繁忙，请稍后重试")
        try:
            audio, sr = load_mono(input_path)
            audio = resample(audio, sr, AWARE_SR)
            duration = len(audio) / AWARE_SR
            if duration < 0.5:
                raise AdapterError("音频过短，至少 0.5 秒")
            if duration > _MAX_SECONDS:
                raise AdapterError(f"音频过长，限制 {_MAX_SECONDS:.0f} 秒")

            embedder, detector = _load_models(cfg["seed"])
            from aware.service import embed_watermark

            original_wav = job_dir / "original.wav"
            write_wav(original_wav, audio, AWARE_SR)
            bits = np.array([int(c) for c in cfg["bits"]], dtype=np.int32)
            marked = embed_watermark(audio.astype(np.float32), AWARE_SR, bits, embedder)
            watermarked_wav = job_dir / "watermarked.wav"
            write_wav(watermarked_wav, marked, AWARE_SR)

            torch.save(detector.detection_net.state_dict(), job_dir / "detector.pt")
            meta = {"bits": cfg["bits"], "seed": cfg["seed"], "mode": "AWARE",
                    "sample_rate": AWARE_SR, "watermark_length": AWARE_BITS}
            (job_dir / "metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

            from aware.service import detect_watermark
            decoded, confidence = detect_watermark(marked.astype(np.float32), AWARE_SR, detector)
        finally:
            GPU_LOCK.release()

        decoded_bits = "".join(str(int(b)) for b in np.asarray(decoded).reshape(-1))
        expected = cfg["bits"]
        errors = sum(a != b for a, b in zip(expected, decoded_bits)) + abs(len(expected) - len(decoded_bits))
        return {
            "method": self.info.id,
            "simulated": False,
            "bits_expected": expected,
            "bits_decoded": decoded_bits,
            "bit_errors": errors,
            "bit_accuracy": round(1 - errors / len(expected), 4),
            "confidence": round(float(confidence), 4),
            "metrics": _quality(audio, marked),
            "duration_s": round(duration, 2),
            "elapsed_s": round(time.perf_counter() - started, 2),
            "sample_rate": AWARE_SR,
            "params": {"seed": cfg["seed"]},
            "notes": "检测器为冻结的随机卷积网络；任务目录内保存了 detector.pt，验证时复用同一检测器。",
        }

    def verify(self, input_path: Path, job_dir: Path, job_result: Dict[str, Any]) -> Dict[str, Any]:
        meta_path = job_dir / "metadata.json"
        detector_path = job_dir / "detector.pt"
        if not meta_path.is_file() or not detector_path.is_file():
            raise AdapterError("任务缺少验证所需文件")
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if not GPU_LOCK.acquire(timeout=120):
            raise AdapterBusy("推理队列繁忙，请稍后重试")
        try:
            audio, sr = load_mono(input_path)
            audio = resample(audio, sr, AWARE_SR)
            if len(audio) / AWARE_SR > _MAX_SECONDS:
                raise AdapterError(f"音频过长，限制 {_MAX_SECONDS:.0f} 秒")
            _, detector = _load_models(int(meta.get("seed", 1234)))
            state = torch.load(detector_path, map_location="cpu", weights_only=True)
            detector.detection_net.load_state_dict(state)
            detector.detection_net.eval()
            from aware.service import detect_watermark
            decoded, confidence = detect_watermark(audio.astype(np.float32), AWARE_SR, detector)
        finally:
            GPU_LOCK.release()

        decoded_bits = "".join(str(int(b)) for b in np.asarray(decoded).reshape(-1))
        expected = str(job_result.get("bits_expected") or meta.get("bits", ""))
        errors = sum(a != b for a, b in zip(expected, decoded_bits)) + abs(len(expected) - len(decoded_bits))
        return {
            "method": self.info.id,
            "simulated": False,
            "bits_expected": expected,
            "bits_decoded": decoded_bits,
            "bit_errors": errors,
            "bit_accuracy": round(1 - errors / max(len(expected), 1), 4),
            "confidence": round(float(confidence), 4),
            "notes": "使用任务保存的检测器权重与随机种子进行盲检测（无需原始音频）。",
        }