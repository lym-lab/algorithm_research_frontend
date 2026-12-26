"""WAV validation, Firefly embedding and measurement from the serialized output."""

import io
import json
from pathlib import Path
import struct
import wave

import numpy as np
from PIL import Image
from scipy.io import wavfile

from . import bch, watermark as wm
from .speech import CALIBRATION, optimize

ROOT = Path(__file__).resolve().parents[1]
PAYLOAD = tuple(map(int, "".join((ROOT / "assets/watermark.txt").read_text().split())))
MAX_BYTES = 4 * 1024 * 1024
MAX_SECONDS = 30


class InputError(ValueError):
    """Invalid file or parameters, safe to display in the browser."""


def validate_parameters(params):
    if not isinstance(params, dict) or set(params) != {"seed", "selection"}:
        raise InputError("请提供 seed 和 selection 两项参数。")
    if type(params["seed"]) is not int or not 0 <= params["seed"] <= 2147483647:
        raise InputError("随机种子必须是 0 至 2147483647 之间的整数。")
    if params["selection"] not in ("stored", "reselect"):
        raise InputError("提取方式仅支持 stored 或 reselect。")


def read_pcm(data):
    if len(data) > MAX_BYTES:
        raise InputError("WAV 文件不能超过 4 MB。")
    if data[:4] != b"RIFF" or data[8:12] != b"WAVE" or int.from_bytes(data[4:8], "little") + 8 > len(data):
        raise InputError("无效或不完整的 WAV 文件，请选择未压缩的 PCM WAV。")
    try:
        with wave.open(io.BytesIO(data), "rb") as source:
            rate, width, length = source.getframerate(), source.getsampwidth(), source.getnframes()
            if source.getnchannels() != 1 or rate not in (8000, 16000):
                raise InputError("请使用采样率为 8 或 16 kHz 的单声道 WAV。")
            if width not in (1, 2, 3, 4):
                raise InputError("请使用 8、16、24 或 32 位整数 PCM WAV。")
            if not 0 < length <= MAX_SECONDS * rate:
                raise InputError("音频不能为空，最长支持 30 秒。")
            raw = source.readframes(length + 1)
            if len(raw) != length * width:
                raise InputError("音频数据长度异常，请重新导出 WAV。")
    except (EOFError, wave.Error, OSError, struct.error, RuntimeError, OverflowError) as exc:
        raise InputError("无法解码，请使用完整的单声道整数 PCM WAV 文件。") from exc

    if width == 1:
        values = np.frombuffer(raw, np.uint8).astype(np.float32) - 128
    elif width == 3:
        octets = np.frombuffer(raw, np.uint8).reshape(-1, 3).astype(np.int32)
        packed = octets @ np.array([1, 256, 65536], dtype=np.int32)
        values = ((packed ^ 0x800000) - 0x800000).astype(np.float32)
    else:
        values = np.frombuffer(raw, f"<i{width}").astype(np.float32)
    return rate, values / float(1 << (8 * width - 1))


def bit_rows(bits):
    return ["".join(map(str, bits[i:i + 15])) for i in range(0, len(bits), 15)]


def comparison_png(recovered):
    """Rasterize the actual binary matrices. Red marks erroneous cells on the right."""
    canvas = np.full((14, 36, 3), [246, 248, 251], dtype=np.uint8)
    for start, bits, ink in [(2, PAYLOAD, [34, 57, 100]), (19, recovered, [0, 119, 111])]:
        region = canvas[2:12, start:start + 15]
        region[np.array(bits, dtype=bool).reshape(10, 15)] = ink
    mismatch = np.not_equal(PAYLOAD, recovered).reshape(10, 15)
    canvas[2:12, 19:34][mismatch] = [209, 66, 43]
    buf = io.BytesIO()
    Image.fromarray(canvas).resize((1080, 420), Image.Resampling.NEAREST).save(buf, "PNG")
    return buf.getvalue()


def process_wav(data, *, seed=37032, selection="stored"):
    validate_parameters({"seed": seed, "selection": selection})
    rate, cover = read_pcm(data)
    try:
        plan = wm.prepare(cover, rate, "speech", PAYLOAD)
        alpha, history = optimize(plan, PAYLOAD, seed)
    except ValueError as exc:
        raise InputError("有效语音不足或音量过低。请使用包含清晰发声的录音，至少需要 43 个有效子帧。") from exc
    marked, key = wm.embed(plan, alpha)
    # Preserve the low-amplitude perturbations exactly; verify the bytes delivered to the client.
    buf = io.BytesIO()
    wavfile.write(buf, rate, marked.astype(np.float32))
    buf.seek(0)
    _, replay = wavfile.read(buf)
    detection = wm.extract(replay, key, selection=selection, threshold="block")
    changed = int(np.count_nonzero(cover != replay))
    if not changed:
        raise InputError("未产生可测的嵌入变化，请更换一段音频。")
    errors = sum(a != b for a, b in zip(PAYLOAD, detection.payload, strict=True))
    report = {
        "sample_rate_hz": rate, "channels": 1, "duration_seconds": len(cover) / rate,
        "total_samples": len(cover), "changed_samples": changed,
        "mode": "firefly", "seed": seed, "stream_index": 0, "population": 10, "generations": 20,
        "calibration": CALIBRATION, "calibration_selection": "stored", "alpha": alpha,
        "selection": selection, "threshold": "block", "payload_bits": bch.PAYLOAD,
        "correct_bits": bch.PAYLOAD - errors, "snr_db": round(wm.snr(cover, replay), 6),
        "ber_percent": round(100 * wm.ber(PAYLOAD, detection.payload), 6),
        "nc": round(wm.correlation(PAYLOAD, detection.payload), 6),
        "bch_success": detection.corrected is not None, "bch_corrected_bits": detection.corrected,
        "matched_slots": detection.matched_slots, "original_bits": bit_rows(PAYLOAD),
        "recovered_bits": bit_rows(detection.payload), "optimization_history": history,
        "note": "指标来自对输出 WAV 的无攻击回读。提取存在假阳性，不能据此证明版权归属。",
    }
    files = {
        "watermarked.wav": buf.getvalue(),
        "watermark.png": comparison_png(detection.payload),
        "report.json": (json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode(),
    }
    return files, report
