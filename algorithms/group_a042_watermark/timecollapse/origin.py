"""In-memory upload entry point for the paired origin replay."""

import io
import random
from math import gcd

import numpy as np
import soundfile as sf
import torch
from scipy.signal import resample_poly

from timecollapse import demo_service as service

from .scenes import RATE, N, payload, streams
from .sync_guard_receiver import ArmDecoder

MAX_UPLOAD_BYTES = 20 * 1024 * 1024
ALLOWED_DELAYS_MS = (80, 160, 320)


def _decode_upload(raw: bytes) -> np.ndarray:
    if not isinstance(raw, bytes):
        raise service.DemoError("请上传 WAV、FLAC 或 OGG 音频文件。")
    if not raw:
        raise service.DemoError("音频文件为空，请重新上传。")
    if len(raw) > MAX_UPLOAD_BYTES:
        raise service.DemoError("音频不能超过 20 MiB。")
    try:
        with sf.SoundFile(io.BytesIO(raw)) as source:
            if source.format not in ("WAV", "WAVEX", "RF64", "FLAC", "OGG"):
                raise service.DemoError("仅支持 WAV、FLAC、OGG 音频。")
            source_rate = source.samplerate
            if source_rate <= 0:
                raise service.DemoError("音频采样率无效。")
            frames = (N // RATE) * source_rate
            if source.frames < frames:
                raise service.DemoError("原始音频须至少 8 秒，短音频不会补零。")
            samples = source.read(frames, dtype="float32", always_2d=True)
    except service.DemoError:
        raise
    except (OSError, RuntimeError, ValueError) as error:
        raise service.DemoError("无法读取音频：文件损坏或格式不支持。") from error
    if len(samples) != frames:
        raise service.DemoError("无法读取前 8 秒音频：文件可能已损坏或被截断。")
    if not np.isfinite(samples).all():
        raise service.DemoError("音频包含 NaN/Inf。")
    audio = samples.mean(axis=1)
    if source_rate != RATE:
        divisor = gcd(source_rate, RATE)
        audio = resample_poly(audio, RATE // divisor, source_rate // divisor)
    audio = np.ascontiguousarray(audio, dtype=np.float32)
    if not np.isfinite(audio).all():
        raise service.DemoError("音频转换后包含 NaN/Inf。")
    return audio


def run_origin(raw: bytes, *, delay_ms: int = 160, seed: int = 42) -> dict[str, dict]:
    if type(delay_ms) is not int or delay_ms not in ALLOWED_DELAYS_MS:
        raise service.DemoError("片头长度必须是 80、160 或 320 毫秒。")
    if type(seed) is not int or not 0 <= seed < 2**32:
        raise service.DemoError("随机种子必须是 0 到 4294967295 的整数。")
    audio = _decode_upload(raw)
    with service.INFERENCE_LOCK:
        numpy_state, python_state = np.random.get_state(), random.getstate()
        threads = torch.get_num_threads()
        try:
            if threads > 4:
                torch.set_num_threads(4)
            with torch.random.fork_rng(devices=[]), torch.inference_mode():
                (model, config, marker), _, _ = service.load_registered("multiplex")
                torch.default_generator.manual_seed(seed)
                np.random.seed(seed)
                random.seed(seed)
                return replay(audio, marker, ArmDecoder(model, config, marker), seed, delay_ms)
        finally:
            np.random.set_state(numpy_state)
            random.setstate(python_state)
            if threads > 4:
                torch.set_num_threads(threads)


def replay(audio, marker, receiver, seed, delay_ms):
    if len(audio) < N:
        raise ValueError('Provide at least 8 seconds of audio; no artificial padding of short input.')
    truth = payload(seed)
    positive, scenes = next(streams(audio[:N], truth, RATE * delay_ms // 1000, seed, marker))
    assert positive
    result = {}
    for name, observed in scenes.items():
        decoded = receiver.decode(observed)
        arms = {}
        for arm, prediction in decoded['arms'].items():
            correct = int(np.count_nonzero(np.array(prediction['messages']) == truth))
            arms[arm] = {'correct_bits_out_of_32': correct, 'joint_exact': correct == 32,
                         'presence_score': prediction['presence_score']}
        result[name] = {key: decoded[key] for key in ('candidate_samples', 'selected_samples', 'K_0', 'K_t')}
        result[name]['arms'] = arms
    return result
