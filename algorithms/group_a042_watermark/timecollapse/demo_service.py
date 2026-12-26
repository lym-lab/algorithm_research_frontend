"""Validated, CPU-only demo orchestration; no UI or user data caches."""
import hashlib
import io
import logging
import os
import random
import tempfile
import threading
import time
from functools import lru_cache
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from scipy.io import wavfile

from .attacks import apply_chain
from .audio import SAMPLE_RATE, fit_length, load_audio
from .config import ATTACKS
from .engine import decode_audio, load_decoder
from .watermarkers import make_watermarker

LOGGER = logging.getLogger(__name__)
INFERENCE_LOCK = threading.RLock()
MAX_BYTES = 25 * 1024 * 1024
DURATIONS = {"single": 5, "multiplex": 8}
EXPECTED_SHA = {
    "wavmark.pkl": "7a3d873d115c2c644685fb4cf109bdb299718296b88c871d3cf1c8e4cbc13144",
    "single.pt": "884887168aef23607ab3b9fad8f4588c7d386bf16e2114268f20736197fec803",
    "multiplex.pt": "96d1e050a1709179222f0338d553379350790629594cef3ae1d602225b54f5dd",
}


class DemoError(ValueError):
    """Safe, Chinese error text which can be displayed to users."""


def model_paths(task):
    if task not in DURATIONS:
        raise DemoError("请选择单消息或双消息任务。")
    root = Path(os.environ.get("NTC_MODEL_DIR", Path(__file__).resolve().parents[1] / "models"))
    decoder = os.environ.get(
        "NTC_SINGLE_CHECKPOINT" if task == "single" else "NTC_MULTIPLEX_CHECKPOINT",
        str(root / f"{task}.pt"),
    )
    base = os.environ.get("WAVMARK_CHECKPOINT", str(root / "wavmark.pkl"))
    return Path(decoder), Path(base)


def missing_models(task):
    decoder, base = model_paths(task)
    return [name for name, path in ((f"{task}.pt", decoder), ("wavmark.pkl", base))
            if not path.is_file()]


def file_sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def waveform_sha(audio):
    return hashlib.sha256(np.asarray(audio, dtype="<f4").tobytes()).hexdigest()


@lru_cache(maxsize=2)
def _load_verified(task, decoder_path, base_path, decoder_sha, base_sha):
    # Caller verifies both files before deserializing. Cache only immutable model resources.
    model, config, saved = load_decoder(decoder_path, device="cpu")
    if (config.backend != "wavmark" or config.task != task
            or config.duration != DURATIONS[task] or config.slot_seconds != 2):
        raise DemoError("模型类型或时长与任务不匹配，须使用指定的真实课程模型。")
    config.checkpoint = base_path
    marker = make_watermarker(config)
    if marker.provenance() != saved["provenance"]["base_model"]:
        raise DemoError("基础水印权重与解码器训练记录不一致。")
    model.eval()
    LOGGER.info("Demo strict load OK: task=%s decoder_sha=%s base_sha=%s",
                task, decoder_sha, base_sha)
    return model, config, marker


def load_registered(task):
    decoder, base = model_paths(task)
    if missing_models(task):
        raise DemoError("缺少已注册模型，请联系管理员配置课程权重后再运行。")
    decoder_sha, base_sha = file_sha(decoder), file_sha(base)
    if decoder_sha != EXPECTED_SHA[f"{task}.pt"]:
        raise DemoError("解码器 SHA-256 校验失败，请核对模型包。")
    if base_sha != EXPECTED_SHA["wavmark.pkl"]:
        raise DemoError("基础模型 SHA-256 校验失败，请核对模型包。")
    resources = _load_verified(task, str(decoder.resolve()), str(base.resolve()),
                               decoder_sha, base_sha)
    return resources, decoder_sha, base_sha


def validate_request(request):
    task, mode = request.get("task"), request.get("mode")
    if task not in DURATIONS or mode not in ("embed", "detect"):
        raise DemoError("实验任务或模式无效。")
    seed = request.get("seed")
    if type(seed) is not int or not 0 <= seed < 2**32:
        raise DemoError("随机种子必须是 0 到 4294967295 的整数。")
    attacks = request.get("attack_names", [])
    if (not isinstance(attacks, (list, tuple)) or len(attacks) > 3
            or any(name not in ATTACKS for name in attacks)
            or len(set(attacks)) != len(attacks)):
        raise DemoError("请选择最多三种不同攻击，并明确执行顺序。")
    coverage = request.get("coverage", "full")
    if coverage not in ("full", "partial"):
        raise DemoError("覆盖方式无效。")
    if mode == "detect":
        if attacks or coverage != "full" or request.get("messages"):
            raise DemoError("直接检测不重新嵌入、不施加攻击，也不接收已知消息。")
        return None
    messages = request.get("messages", [])
    if (not isinstance(messages, (list, tuple))
            or len(messages) != (1 if task == "single" else 2)
            or any(not isinstance(word, str) or len(word) != 16
                   or set(word) - {"0", "1"} for word in messages)):
        raise DemoError("每条消息必须严格为 16 个 0 或 1；双消息需要 A、B 两条。")
    if coverage == "partial":
        interval = request.get("partial_interval")
        if (not isinstance(interval, (list, tuple)) or len(interval) != 2
                or any(not isinstance(v, (int, float)) or not np.isfinite(v)
                       for v in interval)
                or not 0 <= interval[0] < interval[1] <= DURATIONS[task]
                or int(interval[0] * SAMPLE_RATE) >= int(interval[1] * SAMPLE_RATE)):
            raise DemoError("部分覆盖区间必须在处理时长内，且起点小于终点。")
    return np.asarray([[int(bit) for bit in word] for word in messages], dtype=np.float32)


def prepare_audio(data, filename, task):
    if task not in DURATIONS:
        raise DemoError("音频任务无效。")
    if not data:
        raise DemoError("音频文件为空，请重新上传。")
    if len(data) > MAX_BYTES:
        raise DemoError("音频不能超过 25 MiB。")
    suffix = Path(filename).suffix.lower()
    if suffix not in (".wav", ".flac", ".ogg"):
        raise DemoError("仅支持 WAV、FLAC、OGG 音频。")
    try:
        info = sf.info(io.BytesIO(data))
        if info.frames < 1 or info.samplerate < 1:
            raise DemoError("音频不包含有效采样。")
        with tempfile.TemporaryDirectory(prefix="ntc-demo-") as directory:
            path = Path(directory) / ("input" + suffix)
            path.write_bytes(data)
            audio = load_audio(path)
    except DemoError:
        raise
    except (OSError, ValueError, RuntimeError) as error:
        raise DemoError("无法读取音频：文件损坏、格式不支持或包含 NaN/Inf。") from error
    length = DURATIONS[task] * SAMPLE_RATE
    adjustment = ("从开头裁切" if len(audio) > length
                  else "末尾补零" if len(audio) < length else "无需裁切或补零")
    fitted = fit_length(audio, length)
    metadata = {
        "original_sample_rate": info.samplerate, "original_channels": info.channels,
        "original_duration_seconds": info.frames / info.samplerate,
        "processed_duration_seconds": DURATIONS[task], "adjustment": adjustment,
        "input_file_sha256": hashlib.sha256(data).hexdigest(),
        "original_sha256": waveform_sha(fitted),
    }
    return fitted, metadata


def wav_bytes(audio):
    buffer = io.BytesIO()
    wavfile.write(buffer, SAMPLE_RATE, np.asarray(audio, dtype=np.float32))
    return buffer.getvalue()


def _bits(value, allow_missing=False):
    values = np.asarray(value)
    if values.shape != (16,):
        raise DemoError("模型输出的消息长度不符合 16 位约定。")
    if allow_missing and np.all(values == -1):
        return None
    if not np.isin(values, [0, 1]).all():
        raise DemoError("模型输出包含无效消息位。")
    return values.astype(int).tolist()


def compare_messages(truth, native, grid, learned, count):
    if any(len(values) != count for values in (native, grid, learned)):
        raise DemoError("模型输出的消息数量不匹配。")
    rows = []
    for i in range(count):
        expected = None if truth is None else truth[i].astype(int).tolist()
        row = {"name": "M" if count == 1 else ("A" if i == 0 else "B"), "truth": expected}
        for method, values in (("native", native), ("grid", grid), ("learned", learned)):
            bits = _bits(values[i], allow_missing=method != "learned")
            row[method] = bits
            row[f"{method}_exact"] = None if expected is None else bits == expected
            row[f"{method}_ber"] = (
                None if expected is None or bits is None
                else sum(a != b for a, b in zip(bits, expected)) / 16
            )
        rows.append(row)
    joint = {method: None if truth is None else all(row[f"{method}_exact"] for row in rows)
             for method in ("native", "grid", "learned")}
    return rows, joint


def run_demo(request, audio):
    """Audio must be the validated 16 kHz mono waveform from prepare_audio."""
    truth = validate_request(request)
    task, seed = request["task"], request["seed"]
    audio = np.asarray(audio, dtype=np.float32)
    if audio.shape != (DURATIONS[task] * SAMPLE_RATE,) or not np.isfinite(audio).all():
        raise DemoError("音频必须是指定时长的 16 kHz 单声道有效波形。")
    started = time.perf_counter()
    with INFERENCE_LOCK:
        queue_seconds = time.perf_counter() - started
        numpy_state, python_state = np.random.get_state(), random.getstate()
        try:
            # Isolate RNG state across sessions, including third-party native decoder calls.
            with torch.random.fork_rng(devices=[]), torch.inference_mode():
                (model, config, marker), model_sha, base_sha = load_registered(task)
                torch.manual_seed(seed)
                np.random.seed(seed)
                random.seed(seed)
                marked = audio.copy()
                interval = None
                if truth is not None:
                    fully_marked = marker.embed(audio.copy(), truth, config.slot_seconds)
                    if request.get("coverage", "full") == "partial":
                        start, end = (int(v * SAMPLE_RATE) for v in request["partial_interval"])
                        marked[start:end] = fully_marked[start:end]
                        interval = [start / SAMPLE_RATE, end / SAMPLE_RATE]
                    else:
                        marked = np.asarray(fully_marked, dtype=np.float32).copy()
                        interval = [0.0, float(DURATIONS[task])]
                attacked, parameters = apply_chain(
                    marked, request.get("attack_names", []), np.random.default_rng(seed)
                )
                attacked_sha = waveform_sha(attacked)
                decoded = decode_audio(attacked, model, config, marker)
                if waveform_sha(attacked) != attacked_sha:
                    raise DemoError("解码过程修改了对照音频，已停止本次实验。")
                native = marker.native_decode(attacked, config.messages, config.slot_seconds)
                if waveform_sha(attacked) != attacked_sha:
                    raise DemoError("原生解码过程修改了对照音频，已停止本次实验。")
        finally:
            np.random.set_state(numpy_state)
            random.setstate(python_state)
    rows, joint = compare_messages(
        truth, native, decoded["grid_messages"], decoded["messages"], config.messages
    )
    if not all(np.isfinite(np.asarray(decoded[key])).all()
               for key in ("presence_score", "window_scores", "attention")):
        raise DemoError("模型输出包含非有限分数，已停止展示结果。")
    response = {
        "task": task, "mode": request["mode"], "backend": config.backend,
        "duration_seconds": DURATIONS[task], "sample_rate": SAMPLE_RATE,
        "audio_sha256": attacked_sha, "model_sha256": model_sha, "base_sha256": base_sha,
        "attacks": parameters, "seed": seed, "elapsed_seconds": time.perf_counter() - started,
        "queue_seconds": queue_seconds, "messages": rows, "joint_exact": joint,
        "presence_score": float(decoded["presence_score"]), "presence_threshold": None,
        "window_scores": decoded["window_scores"], "attention": decoded["attention"],
        "coverage_interval": interval, "request": request,
        "audios": {"original": wav_bytes(audio), "watermarked": wav_bytes(marked),
                   "attacked": wav_bytes(attacked)},
    }
    LOGGER.info("Demo inference OK: task=%s audio_sha=%s elapsed=%.3f",
                task, attacked_sha, response["elapsed_seconds"])
    return response
