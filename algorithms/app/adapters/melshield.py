"""MelShield adapter: real embedding, DiffWave vocoding and non-blind decoding."""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict

import numpy as np
import torch
import torchaudio.functional as AF
from pesq import pesq
from pystoi import stoi

from adapters.base import Adapter, AdapterBusy, AdapterError, MethodInfo
from adapters.audio_io import TARGET_SR, load_mono, to_22k, write_wav
from adapters.gpu_lock import GPU_LOCK

_DEFAULT_ROOT = Path(__file__).resolve().parents[2] / "Mel_Shield" / "Mel_shield1.0" / "MelShield"
MELSHIELD_ROOT = Path(os.environ.get("MELSHIELD_ROOT", str(_DEFAULT_ROOT))).resolve()
MODEL_PATH = Path(os.environ.get(
    "DIFFWAVE_MODEL", str(MELSHIELD_ROOT / "models" / "diffwave-ljspeech-22kHz-1000578.pt")
)).resolve()

if str(MELSHIELD_ROOT) not in sys.path:
    sys.path.insert(0, str(MELSHIELD_ROOT))

from diffwave.inference import predict  # noqa: E402
from diffwave.params import AttrDict, params as base_params  # noqa: E402
from main.melshield import mel_shield_decode, mel_shield_embed  # noqa: E402
from utils.audio import extract_diffwave_mel_from_wav  # noqa: E402

_LOCK = GPU_LOCK
_DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
_MAX_SECONDS = 30.0


def _parse_params(params: Dict[str, Any]) -> Dict[str, Any]:
    def as_int(name: str, default: int) -> int:
        try:
            return int(params.get(name, default))
        except (TypeError, ValueError):
            raise AdapterError(f"参数 {name} 必须是整数")

    def as_float(name: str, default: float) -> float:
        try:
            return float(params.get(name, default))
        except (TypeError, ValueError):
            raise AdapterError(f"参数 {name} 必须是数字")

    alpha = as_float("alpha", 0.02)
    key = as_int("key", 1234)
    seed = as_int("seed", 1234)
    freq_start = as_int("freq_start", 20)
    freq_end = as_int("freq_end", 55)

    if not 0.0 < alpha <= 0.5:
        raise AdapterError("alpha 需在 (0, 0.5] 区间")
    if key < 0:
        raise AdapterError("key 必须是非负整数")
    if not 0 <= freq_start < freq_end <= 80:
        raise AdapterError("频段需满足 0 ≤ start < end ≤ 80")

    bits = str(params.get("bits") or "").strip()
    if bits:
        if any(ch not in "01" for ch in bits):
            raise AdapterError("载荷只能是 0/1 字符串")
        if not 4 <= len(bits) <= 256:
            raise AdapterError("载荷长度需在 4–256 bit")
    else:
        rng = np.random.default_rng(seed)
        bits = "".join(str(x) for x in rng.integers(0, 2, 32))

    return dict(alpha=alpha, key=key, seed=seed, freq_start=freq_start,
                freq_end=freq_end, bits=bits)


def _quality(original: np.ndarray, protected: np.ndarray) -> Dict[str, Any]:
    n = min(len(original), len(protected))
    try:
        a16 = AF.resample(torch.from_numpy(original[:n]), TARGET_SR, 16000).numpy()
        b16 = AF.resample(torch.from_numpy(protected[:n]), TARGET_SR, 16000).numpy()
        n16 = min(len(a16), len(b16))
        return {
            "pesq": round(float(pesq(16000, a16[:n16], b16[:n16], "wb")), 3),
            "stoi": round(float(stoi(a16[:n16], b16[:n16], 16000)), 4),
            "reference": "原始输入音频（含 DiffWave 声码器失真）",
        }
    except Exception as exc:  # very short clips can fail PESQ
        return {"pesq": None, "stoi": None, "reference": "原始输入音频", "error": str(exc)}


class MelShieldAdapter(Adapter):
    info = MethodInfo(
        id="melshield",
        name="MelShield",
        subtitle="Mel 域扩频水印 · 声码器内嵌入",
        status="ready",
        description="在生成过程的 Mel 频谱上叠加密钥驱动的扩频序列，再由 DiffWave 合成语音；验证需要原始 Mel 与同一密钥。",
        fields=[
            {"name": "alpha", "label": "水印强度 alpha", "type": "range",
             "min": 0.005, "max": 0.1, "step": 0.005, "default": 0.02,
             "help": "越大越抗噪，音质损失越大"},
            {"name": "bits", "label": "32 bit 载荷", "type": "text", "default": "",
             "placeholder": "留空随机生成", "help": "仅接受 0/1，长度 4–256"},
            {"name": "key", "label": "密钥 key", "type": "number", "default": 1234, "min": 0, "step": 1},
            {"name": "freq_start", "label": "频段起点（Mel bin）", "type": "number", "default": 20, "min": 0, "max": 79},
            {"name": "freq_end", "label": "频段终点（Mel bin）", "type": "number", "default": 55, "min": 1, "max": 80},
        ],
    )

    def busy(self) -> bool:
        return _LOCK.locked()

    def missing_weights(self) -> str:
        if MODEL_PATH.is_file():
            return ""
        return f"缺少 DiffWave 权重：{MODEL_PATH}"

    def protect(self, input_path: Path, params: Dict[str, Any], job_dir: Path) -> Dict[str, Any]:
        cfg = _parse_params(params)
        if not MODEL_PATH.is_file():
            raise AdapterError(f"缺少 DiffWave 权重：{MODEL_PATH}")

        started = time.perf_counter()
        if not _LOCK.acquire(timeout=180):
            raise AdapterBusy("推理队列繁忙，请稍后重试")
        try:
            audio, sr = load_mono(input_path)
            audio = to_22k(audio, sr)
            duration = len(audio) / TARGET_SR
            if duration < 0.3:
                raise AdapterError("音频过短，至少 0.3 秒")
            if duration > _MAX_SECONDS:
                raise AdapterError(f"音频过长，限制 {_MAX_SECONDS:.0f} 秒")

            original_wav = job_dir / "original.wav"
            write_wav(original_wav, audio)
            clean = extract_diffwave_mel_from_wav(original_wav)

            marked, meta = mel_shield_embed(
                clean, cfg["bits"], alpha=cfg["alpha"], key=cfg["key"],
                freq_range=(cfg["freq_start"], cfg["freq_end"]),
            )
            meta.pop("bits_str", None)
            np.save(job_dir / "clean_mel.npy", clean)
            np.save(job_dir / "watermarked_mel.npy", marked)
            (job_dir / "metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

            direct_bits, _ = mel_shield_decode(marked, clean, meta)

            torch.manual_seed(cfg["seed"])
            p = AttrDict(base_params)
            p.unconditional = False
            audio_out, out_sr = predict(
                spectrogram=torch.from_numpy(marked).float(),
                model_dir=str(MODEL_PATH),
                params=p,
                device=_DEVICE,
                fast_sampling=True,
            )
            wave = audio_out.squeeze().detach().cpu().numpy()
            watermarked_wav = job_dir / "watermarked.wav"
            write_wav(watermarked_wav, wave, out_sr)

            detected = extract_diffwave_mel_from_wav(watermarked_wav)
            decoded, _ = mel_shield_decode(detected, clean, meta)
        finally:
            _LOCK.release()

        expected = cfg["bits"]
        errors = sum(a != b for a, b in zip(expected, decoded)) + abs(len(expected) - len(decoded))
        metrics = _quality(audio, wave)
        elapsed = round(time.perf_counter() - started, 2)
        return {
            "method": self.info.id,
            "simulated": False,
            "bits_expected": expected,
            "bits_decoded": decoded,
            "direct_mel_decoded": direct_bits,
            "bit_errors": errors,
            "bit_accuracy": round(1 - errors / len(expected), 4),
            "metrics": metrics,
            "duration_s": round(duration, 2),
            "elapsed_s": elapsed,
            "sample_rate": out_sr,
            "params": {k: v for k, v in cfg.items() if k != "bits"},
            "notes": "解码使用任务内保存的原始 Mel（非盲水印）。",
        }

    def verify(self, input_path: Path, job_dir: Path, job_result: Dict[str, Any]) -> Dict[str, Any]:
        meta_path = job_dir / "metadata.json"
        clean_path = job_dir / "clean_mel.npy"
        if not meta_path.is_file() or not clean_path.is_file():
            raise AdapterError("任务缺少验证所需文件")
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        clean = np.load(clean_path, allow_pickle=False)

        if _LOCK.locked():
            raise AdapterBusy("推理队列繁忙，请稍后重试")
        audio, sr = load_mono(input_path)
        audio = to_22k(audio, sr)
        if len(audio) / TARGET_SR > _MAX_SECONDS:
            raise AdapterError(f"音频过长，限制 {_MAX_SECONDS:.0f} 秒")
        tmp = job_dir / "verify_upload.wav"
        write_wav(tmp, audio)
        try:
            detected = extract_diffwave_mel_from_wav(tmp)
        finally:
            tmp.unlink(missing_ok=True)

        decoded, _ = mel_shield_decode(detected, clean, meta)
        expected = str(job_result.get("bits_expected", ""))
        errors = sum(a != b for a, b in zip(expected, decoded)) + abs(len(expected) - len(decoded))
        return {
            "method": self.info.id,
            "simulated": False,
            "bits_expected": expected,
            "bits_decoded": decoded,
            "bit_errors": errors,
            "bit_accuracy": round(1 - errors / max(len(expected), 1), 4),
            "notes": "使用任务保存的原始 Mel 与 metadata 中的密钥进行非盲解码。",
        }