"""CPU inference for the HTTP demo. All audio processing stays in memory."""

import os
from functools import lru_cache
from io import BytesIO
from math import gcd
from pathlib import Path
from threading import Lock

import numpy as np
import soundfile as sf
import torch
from pesq import PesqError, pesq
from scipy.signal import resample_poly

import attacks
from model import N_BITS, SEG_LEN, SR, WMSystem

MODELS = ("A0", "A0PQ", "A10", "A10PQ", "A20", "A20PQ")
MAX_WAV_BYTES = 12 * 1024 * 1024
CHECKPOINT_DIR = Path(os.environ.get("WM_CHECKPOINT_DIR") or Path(__file__).with_name("checkpoints"))
_inference_lock = Lock()


@lru_cache(maxsize=2)
def _model(name: str) -> WMSystem:
    """Cache only recently used models. Only allow known checkpoint filenames."""
    if name not in MODELS:
        raise ValueError("模型名称不在可选范围内。")
    path = CHECKPOINT_DIR / f"{name}.pt"
    if not path.is_file():
        raise FileNotFoundError(f"缺少模型权重 {name}.pt，请按 README 安装。")
    net = WMSystem()
    net.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return net.eval()


def _read_input(data: bytes) -> np.ndarray:
    if not isinstance(data, bytes) or not data or len(data) > MAX_WAV_BYTES:
        raise ValueError("请上传不超过 12 MiB 的 WAV 文件。")
    if data[:4] != b"RIFF" or data[8:12] != b"WAVE":
        raise ValueError("请上传 PCM 编码的 WAV 文件。")
    if int.from_bytes(data[4:8], "little") + 8 > len(data):
        raise ValueError("WAV 文件不完整，请重新导出。")
    try:
        with sf.SoundFile(BytesIO(data)) as f:
            if f.format not in ("WAV", "WAVEX") or f.subtype not in (
                "PCM_U8", "PCM_16", "PCM_24", "PCM_32"
            ):
                raise ValueError("仅支持 8、16、24 或 32 位整数 PCM WAV。")
            rate = f.samplerate
            if f.channels not in (1, 2) or not 8000 <= rate <= 48000:
                raise ValueError("请使用 8–48 kHz 的单声道或双声道录音。")
            if not 2.02 <= f.frames / rate <= 30:
                raise ValueError("语音时长须为 2.02 至 30 秒。")
            x = f.read(frames=f.frames, dtype="float32", always_2d=True).mean(axis=1)
            if len(x) != f.frames:
                raise ValueError("WAV 采样数据不完整。")
    except sf.SoundFileError as exc:
        raise ValueError("无法解码 WAV 文件，请检查文件内容。") from exc
    if rate != SR:
        divisor = gcd(SR, rate)
        x = resample_poly(x, SR // divisor, rate // divisor).astype(np.float32)
    if not np.isfinite(x).all() or np.std(x) < 1e-5:
        raise ValueError("语音为静音或电平过低，请换一段清晰的录音。")
    return x


def _wav_roundtrip(x: np.ndarray) -> tuple[bytes, np.ndarray]:
    """Perform all subsequent measurements on exactly the downloadable audio."""
    if not np.isfinite(x).all():
        raise RuntimeError("模型输出包含无效采样值。")
    buf = BytesIO()
    pcm = np.clip(np.rint(x * 32768), -32768, 32767).astype(np.int16)
    sf.write(buf, pcm, SR, format="WAV", subtype="PCM_16")
    buf.seek(0)
    samples, _ = sf.read(buf, dtype="float32")
    return buf.getvalue(), samples


def _embed(net: WMSystem, x: np.ndarray, bits: np.ndarray) -> np.ndarray:
    # Match the Gradio demo: a partial final block uses the last full window.
    count, tail = divmod(len(x), SEG_LEN)
    signal = torch.from_numpy(x)
    blocks = signal[:count * SEG_LEN].reshape(count, SEG_LEN)
    if tail:
        blocks = torch.cat((blocks, signal[-SEG_LEN:][None]))
    msg = torch.from_numpy(bits).float()[None].expand(len(blocks), -1)
    marked, _, _ = net.embed(blocks, msg)
    result = marked[:count].flatten()
    if tail:
        result = torch.cat((result, marked[-1, -tail:]))
    return result.numpy()


def _distort(y: np.ndarray, attack: str) -> np.ndarray:
    samples = torch.from_numpy(y)[None]
    if attack == "drop":
        # The UI specifies 1000 samples per SEG_LEN, scaled for this recording.
        out = attacks.drop_samples(samples, 1000 * len(y) // SEG_LEN)
    else:
        # The offline low-pass filter caches a gain vector per input length.
        # Bound that cache for a service receiving many different durations.
        if attack == "lowpass" and len(attacks._lp_cache) >= 4:
            attacks._lp_cache.clear()
        out = attacks.ATTACKS[attack](samples)
    return out[0].numpy()


def _quality(x: np.ndarray, marked: np.ndarray) -> tuple[float | None, float | None]:
    signal = np.sum(x ** 2, dtype=np.float64)
    error = np.sum((x - marked) ** 2, dtype=np.float64)
    snr = float(10 * np.log10(signal / error)) if error > 0 else None
    try:
        score = float(pesq(SR, x, marked, "nb"))
    except PesqError:
        # A valid WAV can contain too little speech for the PESQ estimator.
        score = None
    if score is not None and not np.isfinite(score):
        score = None
    return snr, score


@torch.inference_mode()
def process_audio(
    wav_bytes: bytes, text: str, model: str, attack: str
) -> tuple[bytes, bytes | None, dict]:
    """Embed, optionally distort and read back a message from a user WAV."""
    if not isinstance(text, str) or not text.strip() or "\x00" in text:
        raise ValueError("水印文本不能为空或含有空字符。")
    msg = text.encode("utf-8")
    if len(msg) > N_BITS // 8:
        raise ValueError("水印文本最多 64 个 UTF-8 字节。")
    if model not in MODELS or attack not in ("none", "noise", "lowpass", "drop"):
        raise ValueError("请选择有效的模型和干扰方式。")
    bits = np.unpackbits(np.frombuffer(msg.ljust(N_BITS // 8, b"\x00"), dtype=np.uint8))

    # Limit CPU/memory use and serialize the native PESQ implementation.
    with _inference_lock:
        x = _read_input(wav_bytes)
        net = _model(model)
        marked_wav, marked = _wav_roundtrip(_embed(net, x, bits))
        snr, score = _quality(x, marked)
        attacked_wav, observed = None, marked
        if attack != "none":
            attacked_wav, observed = _wav_roundtrip(_distort(marked, attack))
        count = len(observed) // SEG_LEN
        blocks = torch.from_numpy(observed[:count * SEG_LEN].reshape(count, SEG_LEN))
        logits = net.detect(blocks)
        if not torch.isfinite(logits).all():
            raise RuntimeError("模型未能生成有效的水印预测。")
        predicted = (logits.mean(0) > 0).numpy()
        per_block = ((logits > 0).numpy() != bits).mean(axis=1) * 100

    recovered = np.packbits(predicted).tobytes().rstrip(b"\x00")
    errors = int(np.count_nonzero(predicted != bits))
    report = {
        "model": model,
        "attack": attack,
        "sample_rate_hz": SR,
        "duration_seconds": len(x) / SR,
        "block_count": count,
        "message_bits": N_BITS,
        "extracted_text": recovered.decode("utf-8", errors="replace"),
        "error_bits": errors,
        "ber_percent": 100 * errors / N_BITS,
        "block_ber_percent": per_block.tolist(),
        "snr_db": snr,
        "pesq": score,
        "pesq_mode": "nb",
    }
    return marked_wav, attacked_wav, report
