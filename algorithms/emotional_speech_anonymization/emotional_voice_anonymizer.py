from __future__ import annotations

import json
import random
import re
import shutil
import subprocess
import tempfile
from datetime import datetime
from pathlib import Path

import ChatTTS
import gradio as gr
import librosa
import numpy as np
import parselmouth
import soundfile as sf
import torch
from parselmouth.praat import call as praat_call
from scipy.ndimage import gaussian_filter1d


BASE_DIR = Path(__file__).resolve().parent
CHATTTS_MODEL_DIR = BASE_DIR / "ChatTTS"
OUTPUT_ROOT = BASE_DIR / "anonymizer_outputs"
SAMPLE_RATE = 24000

EMOTION_MAP = {
    "平静": "neutral",
    "开心": "happy",
    "悲伤": "sad",
    "生气": "angry",
}

_chat = None
_asr_backend = None
_asr_model = None
_ser_model = None
_ser_load_failed = False
SER_MODEL_ID = "iic/emotion2vec_base_finetuned"
SER_CACHE_DIR = (
    Path.home() / ".cache" / "modelscope" / "models"
    / "iic--emotion2vec_base_finetuned" / "snapshots" / "master"
)


# ----------------------------- 文本处理 -----------------------------

_CN_DIGITS = "零一二三四五六七八九"
_CN_UNITS = ("", "十", "百", "千")


def integer_to_chinese(value: int) -> str:
    if value == 0:
        return "零"
    if value >= 10000:
        return "".join(_CN_DIGITS[int(ch)] for ch in str(value))

    result = []
    pending_zero = False

    for position in range(3, -1, -1):
        digit = (value // (10 ** position)) % 10
        if digit:
            if pending_zero and result:
                result.append("零")
            result.append(_CN_DIGITS[digit] + _CN_UNITS[position])
            pending_zero = False
        elif result and position > 0:
            pending_zero = True

    spoken = "".join(result)
    if 10 <= value < 20 and spoken.startswith("一十"):
        spoken = spoken[1:]
    return spoken


def normalize_text_for_tts(text: str) -> str:
    """Convert tokens that ChatTTS commonly skips into spoken Chinese."""
    text = text.strip()
    text = text.replace(",", "，")
    text = text.replace(";", "；")

    text = re.sub(r"(日)\s+(?=星期|周)", r"\1，", text)
    text = re.sub(r"[ \t\r\n]+", "", text)

    # 2026年 -> 二零二六年
    text = re.sub(
        r"(\d{4})年",
        lambda m: "".join(
            _CN_DIGITS[int(ch)] for ch in m.group(1)
        ) + "年",
        text,
    )

    text = re.sub(
        r"(\d{1,2})月",
        lambda m: integer_to_chinese(int(m.group(1))) + "月",
        text,
    )
    text = re.sub(
        r"(\d{1,2})日",
        lambda m: integer_to_chinese(int(m.group(1))) + "日",
        text,
    )

    # 12:30 -> 十二点三十分
    text = re.sub(
        r"(\d{1,2}):(\d{2})",
        lambda m: (
            integer_to_chinese(int(m.group(1)))
            + "点"
            + integer_to_chinese(int(m.group(2)))
            + "分"
        ),
        text,
    )

    # 20% -> 百分之二十
    text = re.sub(
        r"(\d+(?:\.\d+)?)%",
        lambda m: "百分之" + m.group(1),
        text,
    )

    # 其他阿拉伯数字
    text = re.sub(
        r"\d+",
        lambda m: integer_to_chinese(int(m.group())),
        text,
    )

    if text and text[-1] not in "。！？!?":
        text += "。"

    return text


def split_text_for_tts(text: str, max_chars: int = 32) -> list[str]:
    """Split at sentence and comma boundaries, then split long fragments."""
    text = text.strip()
    if not text:
        return []

    # Keep comma clauses inside one chunk so ChatTTS plans sentence-level
    # intonation across the whole sentence instead of restarting per clause.
    sentences = re.split(r"(?<=[。！？!?；;])", text)
    chunks = []

    for sentence in sentences:
        sentence = sentence.strip()
        if not sentence:
            continue

        if len(sentence) <= max_chars:
            chunks.append(sentence)
            continue

        # Only split long sentences at secondary punctuation.
        clauses = re.split(r"(?<=[，；：])", sentence)
        current = ""

        for clause in clauses:
            if not clause:
                continue

            if len(current) + len(clause) <= max_chars:
                current += clause
            else:
                if current:
                    chunks.append(current)
                current = clause

        if current:
            chunks.append(current)

    return [chunk for chunk in chunks if chunk]


def pause_after_chunk(chunk: str) -> float:
    """Use a short pause inside a sentence and a longer pause after it."""
    if re.search(r"[。！？!?]$", chunk):
        return 0.24
    if re.search(r"[，,；：]$", chunk):
        return 0.09
    return 0.07


# ----------------------------- 音频处理 -----------------------------

def normalize_audio(source: str | Path, destination: str | Path) -> Path:
    source = Path(source)
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)

    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg:
        command = [
            ffmpeg,
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-i",
            str(source),
            "-ac",
            "1",
            "-ar",
            str(SAMPLE_RATE),
            "-c:a",
            "pcm_s16le",
            str(destination),
        ]
        result = subprocess.run(
            command,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        if result.returncode == 0 and destination.exists():
            return destination

    audio, sample_rate = librosa.load(
        str(source),
        sr=SAMPLE_RATE,
        mono=True,
    )
    sf.write(str(destination), audio, sample_rate)
    return destination


def read_audio(path: str | Path) -> tuple[np.ndarray, int]:
    audio, sample_rate = librosa.load(
        str(path),
        sr=SAMPLE_RATE,
        mono=True,
    )
    return np.asarray(audio, dtype=np.float32), sample_rate


def stabilize_chunk_loudness(
    audio: np.ndarray,
    target_rms: float = 0.06,
    max_gain_db: float = 12.0,
) -> np.ndarray:
    """Reduce loudness jumps between independently generated TTS chunks."""
    audio = np.asarray(audio, dtype=np.float32).reshape(-1)
    audio = np.nan_to_num(audio)

    if not audio.size:
        return audio

    peak = float(np.max(np.abs(audio)))
    if peak <= 1e-8:
        return audio

    active = np.abs(audio) >= max(peak * 0.02, 1e-5)
    minimum_active = max(16, int(audio.size * 0.02))
    if np.count_nonzero(active) < minimum_active:
        return audio

    active_rms = float(np.sqrt(np.mean(np.square(audio[active]))))
    if active_rms <= 1e-7:
        return audio

    min_gain = 10.0 ** (-max_gain_db / 20.0)
    max_gain = 10.0 ** (max_gain_db / 20.0)
    gain = float(np.clip(target_rms / active_rms, min_gain, max_gain))
    audio = audio * gain

    output_peak = float(np.max(np.abs(audio)))
    if output_peak > 0.98:
        audio = audio / output_peak * 0.98

    return audio


def write_audio(
    path: str | Path,
    audio: np.ndarray,
    sample_rate: int = SAMPLE_RATE,
) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    audio = np.asarray(audio, dtype=np.float32).reshape(-1)
    audio = np.nan_to_num(audio)
    peak = float(np.max(np.abs(audio))) if audio.size else 0.0
    if peak > 0:
        audio = audio / peak * 0.97

    sf.write(str(path), audio, sample_rate)
    return path


# ----------------------------- 语音识别 -----------------------------

def load_asr():
    global _asr_backend, _asr_model

    if _asr_model is not None:
        return _asr_backend, _asr_model

    errors = []

    try:
        from faster_whisper import WhisperModel

        _asr_backend = "faster_whisper"
        _asr_model = WhisperModel(
            "small",
            device="cpu",
            compute_type="int8",
        )
        return _asr_backend, _asr_model
    except Exception as error:
        errors.append(f"faster-whisper: {error}")

    try:
        import whisper

        _asr_backend = "whisper"
        _asr_model = whisper.load_model("small", device="cpu")
        return _asr_backend, _asr_model
    except Exception as error:
        errors.append(f"openai-whisper: {error}")

    raise RuntimeError(
        "没有可用的 Whisper 后端：\n" + "\n".join(errors)
    )


def transcribe_audio(audio_path: str | None) -> str:
    if not audio_path:
        raise gr.Error("请先上传或录制一段语音。")

    initial_prompt = (
        "请输出带自然中文标点和分句的识别文本。"
    )

    with tempfile.TemporaryDirectory() as temp_dir:
        wav_path = Path(temp_dir) / "input.wav"
        normalize_audio(audio_path, wav_path)

        backend, model = load_asr()

        if backend == "faster_whisper":
            segments, _ = model.transcribe(
                str(wav_path),
                language="zh",
                beam_size=5,
                vad_filter=True,
                initial_prompt=initial_prompt,
            )
            text = "".join(segment.text for segment in segments).strip()
        else:
            result = model.transcribe(
                str(wav_path),
                language="zh",
                fp16=False,
                initial_prompt=initial_prompt,
            )
            text = result.get("text", "").strip()

    if not text:
        raise gr.Error("没有识别出文字，请更换清晰的单人语音。")

    return text


# ----------------------------- ChatTTS -----------------------------

def load_chattts():
    global _chat

    if _chat is None:
        if not CHATTTS_MODEL_DIR.exists():
            raise RuntimeError(
                f"没有找到 ChatTTS 模型文件夹：{CHATTTS_MODEL_DIR}"
            )

        chat = ChatTTS.Chat()
        chat.load(
            source="local",
            custom_path=str(CHATTTS_MODEL_DIR),
            compile=False,
        )
        _chat = chat

    return _chat


def synthesize(text: str, seed: int) -> tuple[np.ndarray, int]:
    text = normalize_text_for_tts(text)
    chunks = split_text_for_tts(text, max_chars=32)

    if not chunks:
        raise ValueError("ChatTTS 输入文本为空。")

    chat = load_chattts()

    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)

    speaker = chat.sample_random_speaker()
    params_infer_code = ChatTTS.Chat.InferCodeParams(
        spk_emb=speaker,
        temperature=0.2,
        top_P=0.7,
        top_K=20,
    )

    parts = []

    for index, chunk in enumerate(chunks):
        wavs = chat.infer(
            [chunk],
            skip_refine_text=True,
            params_infer_code=params_infer_code,
        )
        wav = np.asarray(wavs[0], dtype=np.float32).reshape(-1)

        if not wav.size:
            continue

        wav = stabilize_chunk_loudness(wav)
        parts.append(wav)

        if index < len(chunks) - 1:
            pause = pause_after_chunk(chunk)
            parts.append(
                np.zeros(
                    max(1, int(SAMPLE_RATE * pause)),
                    dtype=np.float32,
                )
            )

    if not parts:
        raise RuntimeError("ChatTTS 没有生成有效音频。")

    audio = np.concatenate(parts)
    return audio, SAMPLE_RATE


# ----------------------------- 韵律迁移 -----------------------------

def _mfcc_alignment(
    source_audio: np.ndarray,
    generated_audio: np.ndarray,
    sample_rate: int,
) -> tuple[np.ndarray, np.ndarray]:
    """DTW-align two readings of the same text on MFCC frames."""
    hop_length = 256
    kwargs = dict(
        sr=sample_rate,
        n_mfcc=13,
        n_fft=1024,
        hop_length=hop_length,
    )
    source_mfcc = librosa.feature.mfcc(y=source_audio, **kwargs)
    generated_mfcc = librosa.feature.mfcc(y=generated_audio, **kwargs)
    source_mfcc = source_mfcc[1:]
    generated_mfcc = generated_mfcc[1:]
    source_mfcc = (
        source_mfcc - source_mfcc.mean(axis=1, keepdims=True)
    ) / (source_mfcc.std(axis=1, keepdims=True) + 1e-8)
    generated_mfcc = (
        generated_mfcc - generated_mfcc.mean(axis=1, keepdims=True)
    ) / (generated_mfcc.std(axis=1, keepdims=True) + 1e-8)

    _, warp = librosa.sequence.dtw(
        X=source_mfcc,
        Y=generated_mfcc,
        metric="cosine",
    )
    warp = warp[::-1]
    source_frames = warp[:, 0].astype(np.float64)
    generated_frames = warp[:, 1].astype(np.float64)
    keep = np.concatenate(
        ([True], np.diff(generated_frames) > 0)
    )
    return (
        generated_frames[keep] * hop_length / sample_rate,
        source_frames[keep] * hop_length / sample_rate,
    )


def _voiced_timeline(path: str | Path) -> tuple[np.ndarray, np.ndarray, float]:
    """Speech/silence timeline from frame energy (30 dB below peak).

    Pitch-based voicing alone mistakes quiet background noise for speech
    (pyin/Praat hallucinate f0 in silence), which corrupts rate matching
    and pause placement for soft or breathy recordings.
    """
    audio, sample_rate = read_audio(path)
    hop_length = 256
    rms = librosa.feature.rms(
        y=audio, frame_length=1024, hop_length=hop_length
    )[0]
    db = 20.0 * np.log10(rms + 1e-8)
    gate = float(np.percentile(db, 95)) - 30.0
    active = db > gate
    times = librosa.frames_to_time(
        np.arange(db.size), sr=sample_rate, hop_length=hop_length
    )
    return times, active, len(audio) / sample_rate


def _energy_gate_db(path: str | Path) -> float:
    """Frame-dB threshold separating speech from silence/noise."""
    audio, _ = read_audio(path)
    rms = librosa.feature.rms(
        y=audio, frame_length=1024, hop_length=256
    )[0]
    db = 20.0 * np.log10(rms + 1e-8)
    return float(np.percentile(db, 95)) - 30.0


def _speech_duration(times: np.ndarray, voiced: np.ndarray) -> float:
    if times.size < 2:
        return 0.0
    step = float(times[1] - times[0])
    return float(np.count_nonzero(voiced) * step)


def _redistribute_pauses(
    audio: np.ndarray,
    sample_rate: int,
    voiced: np.ndarray,
    times: np.ndarray,
    extra_sec: float,
) -> np.ndarray:
    """Insert (or trim) silence inside existing pauses, proportionally."""
    if abs(extra_sec) < 0.05 or times.size < 2:
        return audio
    step = float(times[1] - times[0])
    # Locate contiguous non-voiced runs >= 120 ms as pause slots.
    gaps = []
    start = None
    for index, is_voiced in enumerate(voiced):
        if not is_voiced and start is None:
            start = index
        elif is_voiced and start is not None:
            if (index - start) * step >= 0.12:
                gaps.append((start, index))
            start = None
    if start is not None and (len(voiced) - start) * step >= 0.12:
        gaps.append((start, len(voiced)))
    if not gaps:
        if extra_sec > 0:
            pad = np.zeros(int(extra_sec * sample_rate), dtype=np.float32)
            return np.concatenate([audio, pad])
        return audio

    weights = np.array([end - begin for begin, end in gaps], dtype=np.float64)
    weights /= weights.sum()
    pieces = []
    cursor = 0
    for (begin, end), weight in zip(gaps, weights):
        center_time = float(times[(begin + end) // 2])
        center = int(np.clip(center_time * sample_rate, cursor, len(audio)))
        delta = int(extra_sec * weight * sample_rate)
        if delta >= 0:
            pieces.append(audio[cursor:center])
            if delta > 0:
                pieces.append(np.zeros(delta, dtype=np.float32))
            cursor = center
        else:
            # Trim silence around the gap center, keep at least 40 ms.
            gap_samples = int((end - begin) * step * sample_rate)
            removable = min(
                -delta, max(0, gap_samples - int(0.04 * sample_rate))
            )
            left = max(cursor, center - removable // 2)
            right = min(len(audio), left + removable)
            pieces.append(audio[cursor:left])
            cursor = right
    pieces.append(audio[cursor:])
    return np.concatenate(pieces)


def _pause_intervals(
    times: np.ndarray,
    active: np.ndarray,
    min_dur: float = 0.12,
) -> list[tuple[float, float, float]]:
    """Internal silence runs (start, end, duration) between speech."""
    idx = np.where(active)[0]
    if idx.size < 2 or times.size < 2:
        return []
    step = float(times[1] - times[0])
    first, last = int(idx[0]), int(idx[-1])
    gaps = []
    start = None
    for i in range(first, last + 1):
        if not active[i] and start is None:
            start = i
        elif active[i] and start is not None:
            dur = float(times[i - 1] - times[start]) + step
            if dur >= min_dur:
                gaps.append((float(times[start]), float(times[i - 1]), dur))
            start = None
    return gaps


def _pause_cut_point(
    audio: np.ndarray,
    sample_rate: int,
    center: float,
    window: float = 0.12,
) -> float:
    """Pick a cut point in the gap BETWEEN two syllables.

    The quietest single frame near a boundary can be a syllable's
    decaying tail rather than the inter-word gap, which slices the
    syllable in half. Instead locate the nearest energy nucleus on
    each side of the estimate (fine 20ms frames, 25ms smoothing) and
    cut at the energy minimum between them.
    """
    from scipy.ndimage import uniform_filter1d
    from scipy.signal import find_peaks

    frame = max(64, int(0.02 * sample_rate))
    hop = max(32, int(0.005 * sample_rate))
    rms = librosa.feature.rms(
        y=audio, frame_length=frame, hop_length=hop
    )[0]
    db = 20.0 * np.log10(rms + 1e-8)
    rt = librosa.frames_to_time(
        np.arange(db.size), sr=sample_rate, hop_length=hop
    )
    sm = uniform_filter1d(db, size=5)
    near = np.where(
        (rt >= center - window) & (rt <= center + window)
    )[0]
    if not near.size:
        return center
    gate = float(np.percentile(sm, 95)) - 30.0
    cores, _ = find_peaks(
        sm,
        distance=max(1, int(0.09 * sample_rate / hop)),
        prominence=3.0,
    )
    cores = cores[sm[cores] > gate]
    # Bracket the estimate itself; nuclei inside the snap window
    # must take part, otherwise the cut jumps a whole syllable.
    left = cores[rt[cores] <= center][-3:]
    right = cores[rt[cores] > center][:3]
    best = None
    for a in left[::-1]:
        for b in right:
            a, b = int(a), int(b)
            if b <= a + 1 or rt[b] - rt[a] > 0.65:
                continue
            seg = sm[a + 1:b]
            v = int(np.argmin(seg))
            vt = float(rt[a + 1 + v])
            depth = min(sm[a], sm[b]) - seg[v]
            # Soft syllables make shallow gaps; a fricative dip
            # INSIDE a syllable can be deeper than the true gap.
            # Trust the estimate: take the nearest plausible
            # valley inside the window, not the deepest one.
            if depth < 2.5 or abs(vt - center) > window:
                continue
            key = abs(vt - center)
            if best is None or key < best[0]:
                best = (key, vt)
    if best is not None:
        return best[1]
    tight = np.where(
        (rt >= center - 0.06) & (rt <= center + 0.06)
    )[0]
    if tight.size:
        return float(rt[tight[np.argmin(sm[tight])]])
    return float(rt[near[np.argmin(sm[near])]])


def _insert_source_pauses(
    source_path: str | Path,
    audio: np.ndarray,
    sample_rate: int,
    strength: float,
    text: str | None = None,
) -> np.ndarray:
    """Recreate the source's mid-utterance pauses in the generated speech.

    Padding only the pauses ChatTTS happened to produce puts silence in
    the wrong places when it reads through a source pause. Instead map
    each source pause center onto the generated timeline by content
    (DTW), snap to a nearby energy minimum and insert silence there.
    """
    source_audio, _ = read_audio(source_path)
    s_times, s_active, _ = _voiced_timeline(source_path)
    pauses = _pause_intervals(s_times, s_active)
    if not pauses or strength <= 0.01:
        return audio

    def _linear_map(t: float) -> float:
        src_dur = len(source_audio) / sample_rate
        gen_dur = len(audio) / sample_rate
        return t / max(src_dur, 1e-6) * gen_dur

    # Global DTW maps a long source pause onto quiet frames inside a
    # generated word, inserting the comma pause mid-word. Align
    # phrase-by-phrase instead: split the source at its pauses, split
    # the generated speech by transcript character count (or phrase
    # duration as fallback), DTW each phrase pair; pause centers fall
    # on generated phrase boundaries.
    map_time = _linear_map
    try:
        s_idx = np.where(s_active)[0]
        bounds = [float(s_times[s_idx[0]])]
        for start, end, dur in pauses:
            bounds.extend([float(start), float(end)])
        bounds.append(float(s_times[s_idx[-1]]))
        phrases = [
            (bounds[k], bounds[k + 1])
            for k in range(0, len(bounds) - 1, 2)
            if bounds[k + 1] > bounds[k]
        ]
        g_rms = librosa.feature.rms(
            y=audio, frame_length=1024, hop_length=256
        )[0]
        g_db = 20.0 * np.log10(g_rms + 1e-8)
        g_gate = float(np.percentile(g_db, 95)) - 30.0
        g_idx = np.where(g_db > g_gate)[0]
        if len(phrases) >= 2 and g_idx.size >= 2:
            g_start = float(g_idx[0] * 256 / sample_rate)
            g_end = float(g_idx[-1] * 256 / sample_rate)
            total = sum(b - a for a, b in phrases)
            # Duration-proportional boundaries drift when the source
            # draws out a syllable before the pause, pushing the cut
            # past the next word. ChatTTS paces fairly evenly per
            # character, so prefer a character-count split when the
            # transcript clauses line up with the source phrases.
            fracs = [(b - a) / total for a, b in phrases]
            if text:
                clauses = [
                    c
                    for c in re.split(r"[，,、；;：:。．.！!？?]+", text)
                    if c.strip()
                ]
                counts = [
                    len(re.findall(r"[\u4e00-\u9fffA-Za-z0-9]", c))
                    for c in clauses
                ]
                if len(clauses) == len(phrases) and all(
                    n > 0 for n in counts
                ):
                    csum = float(sum(counts))
                    fracs = [n / csum for n in counts]
            g_bounds = [g_start]
            for f in fracs:
                g_bounds.append(g_bounds[-1] + f * (g_end - g_start))
            g_bounds[-1] = g_end
            anchor_src = []
            anchor_gen = []
            for k, (a, b) in enumerate(phrases):
                ga, gb = g_bounds[k], g_bounds[k + 1]
                s_seg = source_audio[
                    int(a * sample_rate):int(b * sample_rate)
                ]
                g_seg = audio[
                    int(ga * sample_rate):int(gb * sample_rate)
                ]
                try:
                    gt, st = _mfcc_alignment(s_seg, g_seg, sample_rate)
                    uniq = np.concatenate(([True], np.diff(st) > 0))
                    anchor_src.append(st[uniq] + a)
                    anchor_gen.append(gt[uniq] + ga)
                except Exception:
                    anchor_src.append(np.array([a, b]))
                    anchor_gen.append(np.array([ga, gb]))
            all_src = np.concatenate(anchor_src)
            all_gen = np.concatenate(anchor_gen)
            if np.all(np.diff(all_src) > 0):
                def map_time(t: float) -> float:
                    return float(np.interp(t, all_src, all_gen))
    except Exception:
        map_time = _linear_map

    rms = librosa.feature.rms(
        y=audio, frame_length=1024, hop_length=256
    )[0]
    db = 20.0 * np.log10(rms + 1e-8)
    rt = librosa.frames_to_time(
        np.arange(db.size), sr=sample_rate, hop_length=256
    )
    gate = float(np.percentile(db, 95)) - 30.0
    below = db <= gate

    inserts = []
    for start, end, dur in pauses:
        center = map_time((start + end) / 2.0)
        # Cut between syllable nuclei, never inside a syllable tail.
        center = _pause_cut_point(audio, sample_rate, center)
        # Fragment guard: if less than one syllable of speech
        # remains after the cut, the cut is inside the final
        # syllable. Move it past the whole syllable so no fragment
        # is stranded after the pause.
        voiced = np.where((rt > center) & (~below))[0]
        if voiced.size:
            tail_span = float(rt[voiced[-1]] - center)
            tail_speech = float(voiced.size) * 256 / sample_rate
            if tail_span < 0.30 or tail_speech < 0.20:
                center = float(rt[voiced[-1]]) + 0.02
        pos = int(np.clip(center * sample_rate, 0, len(audio)))

        existing = 0.0
        ci = int(np.argmin(np.abs(rt - center)))
        if below[ci]:
            a = ci
            while a > 0 and below[a - 1]:
                a -= 1
            b = ci
            while b < below.size - 1 and below[b + 1]:
                b += 1
            existing = float(rt[b] - rt[a])
        need = dur * strength - existing
        if need >= 0.06:
            inserts.append((pos, int(need * sample_rate)))

    if not inserts:
        return audio

    fade_len = int(0.005 * sample_rate)
    pieces = []
    cursor = 0
    prev_insert = False
    for pos, n in sorted(inserts):
        pos = max(pos, cursor)
        seg = audio[cursor:pos].copy()
        fade = min(fade_len, seg.size)
        if fade > 0:
            if prev_insert:
                seg[:fade] *= np.linspace(0.0, 1.0, fade)
            seg[-fade:] *= np.linspace(1.0, 0.0, fade)
        pieces.append(seg)
        pieces.append(np.zeros(n, dtype=np.float32))
        cursor = pos
        prev_insert = True
    tail = audio[cursor:].copy()
    fade = min(fade_len, tail.size)
    if fade > 0:
        tail[:fade] *= np.linspace(0.0, 1.0, fade)
    pieces.append(tail)
    return np.concatenate(pieces)


def transfer_rate(
    source_path: str | Path,
    input_path: str | Path,
    output_path: str | Path,
    strength: float,
    text: str | None = None,
) -> Path:
    audio, sample_rate = read_audio(input_path)
    source_duration = librosa.get_duration(path=str(source_path))
    generated_duration = len(audio) / sample_rate

    if strength <= 0.01 or source_duration <= 0 or generated_duration <= 0:
        shutil.copy2(input_path, output_path)
        return Path(output_path)

    # Match speaking rate on net speech time only. Emotional (e.g. sad)
    # recordings carry long pauses; stretching speech to match total
    # duration would slow phonation unnaturally and still fall short.
    source_times, source_voiced, _ = _voiced_timeline(source_path)
    generated_times, generated_voiced, _ = _voiced_timeline(input_path)
    source_speech = _speech_duration(source_times, source_voiced)
    generated_speech = _speech_duration(generated_times, generated_voiced)

    if source_speech >= 0.2 and generated_speech >= 0.2:
        target_speech = (
            generated_speech * (1.0 - strength)
            + source_speech * strength
        )
        rate = generated_speech / max(target_speech, 1e-6)
    else:
        target_duration = (
            generated_duration * (1.0 - strength)
            + source_duration * strength
        )
        rate = generated_duration / max(target_duration, 1e-6)
    rate = float(np.clip(rate, 0.7, 1.4))

    stretched = audio
    if abs(rate - 1.0) > 0.01:
        # Praat PSOLA keeps pitch and timbre intact, unlike a phase vocoder.
        try:
            sound = parselmouth.Sound(str(input_path))
            manipulation = praat_call(
                sound, "To Manipulation", 0.01, 60.0, 600.0
            )
            duration_tier = praat_call(
                manipulation, "Extract duration tier"
            )
            praat_call(duration_tier, "Add point", 0.0, 1.0 / rate)
            praat_call(
                [manipulation, duration_tier], "Replace duration tier"
            )
            result = praat_call(
                manipulation, "Get resynthesis (overlap-add)"
            )
            stretched = np.asarray(result.values, dtype=np.float32).reshape(-1)
        except Exception:
            stretched = librosa.effects.time_stretch(
                np.ascontiguousarray(audio),
                rate=rate,
            )

    # Recreate the source's mid-utterance pauses at the aligned positions
    # (ChatTTS may read straight through them).
    stretched = _insert_source_pauses(
        source_path, stretched, sample_rate, strength, text
    )

    # Restore overall duration/rhythm without distorting phonation.
    stretched_duration = len(stretched) / sample_rate
    target_total = (
        generated_duration * (1.0 - strength)
        + source_duration * strength
    )
    extra_sec = target_total - stretched_duration
    if abs(extra_sec) >= 0.05:
        source_pauses = _pause_intervals(source_times, source_voiced)
        if extra_sec > 0 and source_pauses:
            # Internal pauses already mirror the source; the leftover
            # time is the source's leading/trailing silence. Pad the
            # edges instead of inflating the mid-utterance pause.
            s_idx = np.where(source_voiced)[0]
            lead_s = float(source_times[s_idx[0]]) if s_idx.size else 0.0
            trail_s = (
                float(source_duration - source_times[s_idx[-1]])
                if s_idx.size else 0.0
            )
            edge_total = lead_s + trail_s
            weight = lead_s / edge_total if edge_total > 1e-6 else 0.5
            front = int(extra_sec * weight * sample_rate)
            back = int(extra_sec * sample_rate) - front
            stretched = np.concatenate([
                np.zeros(front, dtype=np.float32),
                stretched,
                np.zeros(back, dtype=np.float32),
            ])
        else:
            temp_path = Path(output_path).with_name("_rate_tmp.wav")
            write_audio(temp_path, stretched, sample_rate)
            try:
                pause_times, pause_voiced, _ = _voiced_timeline(temp_path)
                stretched = _redistribute_pauses(
                    stretched, sample_rate, pause_voiced, pause_times, extra_sec
                )
            finally:
                temp_path.unlink(missing_ok=True)

    return write_audio(output_path, stretched, sample_rate)

def _fix_octave_jumps(hz: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Repair octave tracking errors on voiced frames.

    Breathy or creaky phonation makes Praat/pyin jump down an octave
    (or up), producing >9-semitone steps that destroy PSOLA resynthesis
    and fake huge intonation excursions. Snap each point to the octave
    closest to a running median of recent reliable pitches.
    """
    hz = hz.copy()
    idx = np.where(valid)[0]
    if idx.size < 8:
        return hz
    recent: list[float] = []
    for i in idx:
        value = hz[i]
        recent_len = len(recent)
        if recent:
            # 200 ms window: a 60 ms window gets dragged down by
            # sustained creak, hiding the octave error it should fix.
            ref = float(np.median(recent[-40:]))
            best = value
            best_dist = abs(12.0 * np.log2(value / ref))
            # Only repair downward octave drops (breathy phonation).
            # Upward jumps may be genuine expressive peaks; leave them.
            cand = value * 2.0
            dist = abs(12.0 * np.log2(cand / ref))
            step = 12.0 * np.log2(value / ref)
            if step < -7.0 and dist < best_dist - 3.0:
                best = cand
                best_dist = dist
            # Sustained creak can drag even the wide-window median
            # down; an isolated point far below the longer-term
            # median is still an octave/tracking outlier.
            if best_dist > 9.0 and recent_len >= 40:
                long_ref = float(np.median(recent[-80:]))
                for mult in (2.0, 4.0):
                    cand2 = value * mult
                    dist2 = abs(12.0 * np.log2(cand2 / long_ref))
                    if dist2 < best_dist - 4.0:
                        best = cand2
                        best_dist = dist2
            hz[i] = best
            value = best
        recent.append(value)
    return hz


def _interpolate_voiced(
    times: np.ndarray,
    semitones: np.ndarray,
    valid: np.ndarray,
    query: np.ndarray,
) -> np.ndarray:
    """Interpolate semitone contour across unvoiced gaps, clamp at edges."""
    if not np.any(valid):
        return np.zeros_like(query)
    return np.interp(query, times[valid], semitones[valid])


def _voiced_energy_db(
    audio: np.ndarray,
    sample_rate: int,
    voiced_mask: np.ndarray,
    frame_times: np.ndarray,
    frame_length: int = 1024,
    hop_length: int = 256,
) -> tuple[np.ndarray, np.ndarray]:
    """Per-frame dB energy plus a mask of frames that contain voiced audio."""
    rms = librosa.feature.rms(
        y=audio,
        frame_length=frame_length,
        hop_length=hop_length,
    )[0]
    energy_db = 20.0 * np.log10(rms + 1e-8)
    rms_times = librosa.frames_to_time(
        np.arange(rms.size),
        sr=sample_rate,
        hop_length=hop_length,
    )
    frame_voiced = np.interp(
        rms_times, frame_times, voiced_mask.astype(np.float64)
    ) > 0.5
    return energy_db, frame_voiced


def transfer_pitch(
    source_path: str | Path,
    input_path: str | Path,
    output_path: str | Path,
    strength: float,
) -> tuple[Path, str | None]:
    if strength <= 0.01:
        shutil.copy2(input_path, output_path)
        return Path(output_path), None

    try:
        source_audio, _ = read_audio(source_path)
        source_sound = parselmouth.Sound(str(source_path))
        generated_sound = parselmouth.Sound(str(input_path))

        # 5 ms frames keep Mandarin tone detail that 20 ms frames blur away.
        time_step = 0.005
        source_pitch = source_sound.to_pitch(
            time_step=time_step,
            pitch_floor=60.0,
            pitch_ceiling=600.0,
        )
        generated_pitch = generated_sound.to_pitch(
            time_step=time_step,
            pitch_floor=60.0,
            pitch_ceiling=600.0,
        )

        source_hz = np.asarray(
            source_pitch.selected_array["frequency"],
            dtype=np.float64,
        )
        generated_hz = np.asarray(
            generated_pitch.selected_array["frequency"],
            dtype=np.float64,
        )

        source_times = np.asarray(source_pitch.xs())
        generated_times = np.asarray(generated_pitch.xs())

        # Gate pitch points by frame energy: breathy/quiet recordings get
        # hallucinated f0 (often octave errors) in silence, which would
        # otherwise inflate the contour and inject bogus intonation.
        source_gate = _energy_gate_db(source_path)
        generated_gate = _energy_gate_db(input_path)
        source_rms_db = 20.0 * np.log10(
            librosa.feature.rms(
                y=source_audio, frame_length=1024, hop_length=256
            )[0] + 1e-8
        )
        source_rms_times = librosa.frames_to_time(
            np.arange(source_rms_db.size), sr=SAMPLE_RATE, hop_length=256
        )
        generated_audio_arr = np.asarray(
            generated_sound.values
        ).reshape(-1)
        generated_rms_db = 20.0 * np.log10(
            librosa.feature.rms(
                y=generated_audio_arr, frame_length=1024, hop_length=256
            )[0] + 1e-8
        )
        generated_rms_times = librosa.frames_to_time(
            np.arange(generated_rms_db.size), sr=SAMPLE_RATE, hop_length=256
        )
        source_valid = (source_hz > 0) & (
            np.interp(source_times, source_rms_times, source_rms_db)
            > source_gate
        )
        generated_valid = (generated_hz > 0) & (
            np.interp(generated_times, generated_rms_times, generated_rms_db)
            > generated_gate
        )

        # Faint syllables fall below the energy gate but carry real
        # voicing. Excluding them leaves whole words on the pseudo
        # speaker's flat default pitch ("音调很怪"). Bridge short
        # (<120 ms) below-gate dips that still have tracked f0; long
        # silences stay excluded so breath noise gets no pitch points.
        min_gap = max(2, int(0.12 / time_step))
        n_gv = generated_valid.size
        run_start = None
        for i in range(n_gv + 1):
            flag = bool(generated_valid[i]) if i < n_gv else True
            if not flag and run_start is None:
                run_start = i
            elif flag and run_start is not None:
                if i - run_start < min_gap:
                    seg = slice(run_start, i)
                    generated_valid[seg] = generated_hz[seg] > 0
                run_start = None

        if (
            np.count_nonzero(source_valid) < 5
            or np.count_nonzero(generated_valid) < 5
        ):
            raise ValueError("有效音高点不足。")

        source_hz = _fix_octave_jumps(source_hz, source_valid)

        source_baseline = np.median(source_hz[source_valid])
        source_semitones = np.zeros_like(source_hz)
        source_semitones[source_valid] = 12.0 * np.log2(
            source_hz[source_valid] / source_baseline
        )

        # Align by content (same transcript) instead of linear time scaling,
        # so intonation events land on the matching syllables.
        try:
            aligned_generated, aligned_source = _mfcc_alignment(
                source_audio,
                np.asarray(generated_sound.values).reshape(-1),
                SAMPLE_RATE,
            )
            mapping_times = aligned_generated
            mapped_source_times = aligned_source
            alignment_used = "dtw"
        except Exception:
            mapping_times = (
                source_times / source_sound.duration
                * generated_sound.duration
            )
            mapped_source_times = source_times
            alignment_used = "linear"

        # Anchor the contour on voiced frames only: interpolating across
        # long silences would dilute the transferred intonation range.
        anchor_generated = np.interp(
            source_times[source_valid], mapped_source_times, mapping_times
        )
        raw_voiced_semitones = source_semitones[source_valid]
        # Kill single-point tracking glitches (one-frame octave slips)
        # before they get baked into the transferred contour.
        if raw_voiced_semitones.size >= 5:
            from scipy.ndimage import median_filter
            raw_voiced_semitones = median_filter(
                raw_voiced_semitones, size=3, mode="nearest"
            )
        smoothed = gaussian_filter1d(raw_voiced_semitones, sigma=1.0)
        # Re-inject part of the smoothed-away detail: Mandarin tone
        # corners live in the 20-50 ms range that heavy smoothing erases.
        detail = raw_voiced_semitones - smoothed
        anchor_semitones = smoothed + 0.6 * np.clip(detail, -4.0, 4.0)
        contour_at_generated = np.interp(
            generated_times,
            anchor_generated,
            anchor_semitones,
        )

        # Alignment and interpolation dilute the contour dynamics; rescale
        # so the voiced-frame semitone spread matches the source recording.
        # Apply strength first, then restore the dilution caused by
        # alignment/interpolation so the final spread reaches
        # strength * source spread instead of falling far below it.
        requested_strength = float(np.clip(strength, 0.0, 1.0))
        contour_at_generated = contour_at_generated * requested_strength
        # Target the raw (unsmoothed) source spread: gaussian smoothing
        # removes real tone detail, so calibrating against the smoothed
        # std would systematically under-deliver intonation dynamics.
        source_std = (
            float(np.std(source_semitones[source_valid])) * requested_strength
        )
        mapped_std = float(np.std(contour_at_generated[generated_valid]))
        if mapped_std > 0.3 and source_std > 0.3:
            restore_gain = float(np.clip(source_std / mapped_std, 1.0, 3.0))
            contour_at_generated = contour_at_generated * restore_gain

        def _slew_limit(contour: np.ndarray) -> np.ndarray:
            # Cap pitch velocity at 150 st/s on voiced frames; alignment
            # glitches otherwise make PSOLA yelp on a single syllable.
            # Forward-backward passes keep genuine tone peaks in place.
            v_idx = np.where(generated_valid)[0]
            if v_idx.size < 3:
                return contour
            cv = contour[v_idx].copy()
            max_step = 0.75  # semitones per 5 ms frame
            for i in range(1, cv.size):
                cv[i] = np.clip(
                    cv[i], cv[i - 1] - max_step, cv[i - 1] + max_step
                )
            for i in range(cv.size - 2, -1, -1):
                cv[i] = np.clip(
                    cv[i], cv[i + 1] - max_step, cv[i + 1] + max_step
                )
            contour = contour.copy()
            contour[v_idx] = cv
            return contour

        contour_at_generated = np.clip(
            _slew_limit(contour_at_generated),
            -14.0,
            14.0,
        )

        # Keep the pseudo speaker's own register; only transfer the contour.
        generated_baseline = np.median(generated_hz[generated_valid])
        target_std = source_std  # already includes requested_strength

        def _resynthesize(contour: np.ndarray) -> parselmouth.Sound:
            hz = generated_baseline * (2.0 ** (contour / 12.0))
            hz = np.clip(hz, 60.0, 600.0)
            tier = praat_call(
                "Create PitchTier",
                "empty",
                0.0,
                float(generated_sound.duration),
            )
            for index in range(len(generated_hz)):
                if not generated_valid[index]:
                    continue
                praat_call(
                    tier,
                    "Add point",
                    float(generated_times[index]),
                    float(hz[index]),
                )
            manipulation = praat_call(
                generated_sound,
                "To Manipulation",
                0.005,
                60.0,
                600.0,
            )
            praat_call([manipulation, tier], "Replace pitch tier")
            return praat_call(
                manipulation, "Get resynthesis (overlap-add)"
            )

        def _achieved_std(sound: parselmouth.Sound) -> float:
            pitch = sound.to_pitch(
                time_step=time_step, pitch_floor=60.0, pitch_ceiling=600.0
            )
            hz = np.asarray(
                pitch.selected_array["frequency"], dtype=np.float64
            )
            times = np.asarray(pitch.xs())
            audio_arr = np.asarray(sound.values).reshape(-1)
            rms_db = 20.0 * np.log10(
                librosa.feature.rms(
                    y=audio_arr, frame_length=1024, hop_length=256
                )[0] + 1e-8
            )
            rms_times = librosa.frames_to_time(
                np.arange(rms_db.size), sr=SAMPLE_RATE, hop_length=256
            )
            gate = float(np.percentile(rms_db, 95)) - 30.0
            valid = (hz > 0) & (
                np.interp(times, rms_times, rms_db) > gate
            )
            if np.count_nonzero(valid) < 5:
                return 0.0
            semitones = 12.0 * np.log2(hz[valid] / np.median(hz[valid]))
            return float(np.std(semitones))

        result = _resynthesize(contour_at_generated)

        # Closed-loop calibration: PSOLA compresses or expands contour
        # dynamics unpredictably; measure what was actually achieved and
        # rescale once so the output spread matches strength * source.
        if target_std > 0.5:
            achieved = _achieved_std(result)
            if achieved > 0.3:
                ratio = target_std / achieved
                if ratio < 0.85 or ratio > 1.15:
                    correction = float(np.clip(ratio, 0.5, 2.0))
                    adjusted = np.clip(
                        _slew_limit(contour_at_generated * correction),
                        -14.0,
                        14.0,
                    )
                    result = _resynthesize(adjusted)

        result.save(str(output_path), "WAV")
        return Path(output_path), alignment_used

    except Exception as error:
        shutil.copy2(input_path, output_path)
        return Path(output_path), f"failed: {error}"


def transfer_energy(
    source_path: str | Path,
    input_path: str | Path,
    output_path: str | Path,
    strength: float,
) -> Path:
    if strength <= 0.01:
        shutil.copy2(input_path, output_path)
        return Path(output_path)

    source_audio, _ = read_audio(source_path)
    generated_audio, sample_rate = read_audio(input_path)

    frame_length = 1024
    hop_length = 256

    source_rms = librosa.feature.rms(
        y=source_audio,
        frame_length=frame_length,
        hop_length=hop_length,
    )[0]
    generated_rms = librosa.feature.rms(
        y=generated_audio,
        frame_length=frame_length,
        hop_length=hop_length,
    )[0]

    if source_rms.size < 3 or generated_rms.size < 3:
        shutil.copy2(input_path, output_path)
        return Path(output_path)

    source_db = 20.0 * np.log10(source_rms + 1e-8)
    generated_db = 20.0 * np.log10(generated_rms + 1e-8)

    # Compare dynamics only on speech frames, gated by energy: Praat
    # hallucinates voicing in silence/breath, which would skew the
    # medians and the transferred contour.
    source_gate = float(np.percentile(source_db, 95)) - 30.0
    generated_gate = float(np.percentile(generated_db, 95)) - 30.0
    source_voiced = source_db > source_gate
    generated_voiced = generated_db > generated_gate

    sigma = max(
        1.0,
        0.15 / (hop_length / sample_rate),
    )

    # Smooth energy over speech only, and only across real pauses
    # (below-gate runs >= 120 ms). A short dip inside a word is a faint
    # syllable, not silence: keep it so the audibility lift can act.
    # Smoothing never crosses a pause, so a fade-out tail cannot drag
    # down the loud syllable that starts the next phrase.
    def _speech_segments(voiced: np.ndarray) -> list[tuple[int, int]]:
        min_gap = max(2, int(0.12 * sample_rate / hop_length))
        runs = []
        start = None
        for i, flag in enumerate(voiced):
            if not flag and start is None:
                start = i
            elif flag and start is not None:
                if i - start >= min_gap:
                    runs.append((start, i))
                start = None
        if start is not None and len(voiced) - start >= min_gap:
            runs.append((start, len(voiced)))
        bounds = [0]
        for a, b in runs:
            bounds.extend([a, b])
        bounds.append(len(voiced))
        return [
            (bounds[k], bounds[k + 1])
            for k in range(0, len(bounds) - 1, 2)
            if bounds[k + 1] > bounds[k]
        ]

    def _speech_contour(
        db: np.ndarray, voiced: np.ndarray
    ) -> tuple[np.ndarray, list[tuple[int, int]]]:
        # Raw contour; bridge only real pauses (>=120 ms below gate)
        # between their voiced edges. Short dips are faint syllables
        # and must survive for the audibility lift.
        contour = db.copy()
        segments = _speech_segments(voiced)
        in_pause = np.ones(db.size, dtype=bool)
        for a, b in segments:
            in_pause[a:b] = False
        pause_idx = np.where(in_pause)[0]
        speech_idx = np.where(~in_pause)[0]
        if pause_idx.size and speech_idx.size >= 2:
            contour[pause_idx] = np.interp(
                pause_idx, speech_idx, db[speech_idx]
            )
        return contour, segments

    def _smooth_segments(
        contour: np.ndarray,
        segments: list[tuple[int, int]],
        smooth_sigma: float,
    ) -> np.ndarray:
        out = contour.copy()
        for a, b in segments:
            if b - a >= 2:
                out[a:b] = gaussian_filter1d(
                    contour[a:b], sigma=smooth_sigma, mode="reflect"
                )
        return out

    generated_raw_db = generated_db.copy()
    src_contour, src_segments = _speech_contour(source_db, source_voiced)
    source_db = _smooth_segments(src_contour, src_segments, sigma)
    gen_contour, gen_segments = _speech_contour(
        generated_db, generated_voiced
    )
    generated_db = _smooth_segments(gen_contour, gen_segments, sigma)
    # Lightly smoothed (~50 ms) contour keeps syllable-scale dips visible.
    generated_light = _smooth_segments(gen_contour, gen_segments, 5.0)

    # In-speech = outside real pauses. The faintest syllables fall below
    # the energy gate; excluding them would zero the lift exactly where
    # it is needed most.
    def _in_speech(
        size: int, segments: list[tuple[int, int]]
    ) -> np.ndarray:
        mask = np.zeros(size, dtype=bool)
        for a, b in segments:
            mask[a:b] = True
        return mask

    source_speech = _in_speech(source_db.size, src_segments)
    generated_speech = _in_speech(generated_db.size, gen_segments)

    # Align energy by content (DTW), not linear time: the two readings
    # place pauses and syllables at different times, and a linear warp
    # maps the source's silence onto generated speech, crushing whole
    # words to near-inaudibility (and vice versa).
    frame_times_src = (
        np.arange(source_db.size) * hop_length + frame_length / 2.0
    ) / sample_rate
    frame_times_gen = (
        np.arange(generated_db.size) * hop_length + frame_length / 2.0
    ) / sample_rate
    try:
        align_gen, align_src = _mfcc_alignment(
            source_audio, generated_audio, sample_rate
        )
        src_db_on_gen = np.interp(align_src, frame_times_src, source_db)
        src_voiced_on_gen = np.interp(
            align_src, frame_times_src, source_voiced.astype(np.float64)
        )
        warped_source_db = np.interp(
            frame_times_gen, align_gen, src_db_on_gen
        )
        warped_voiced = (
            np.interp(frame_times_gen, align_gen, src_voiced_on_gen) > 0.5
        )
        # include source in-speech dips, not just above-gate frames
        src_speech_on_gen = np.interp(
            align_src, frame_times_src,
            _in_speech(source_db.size, _speech_segments(source_voiced))
            .astype(np.float64),
        )
        warped_voiced |= (
            np.interp(frame_times_gen, align_gen, src_speech_on_gen) > 0.5
        )
    except Exception:
        warped_source_db = np.interp(
            np.linspace(0.0, 1.0, generated_db.size),
            np.linspace(0.0, 1.0, source_db.size),
            source_db,
        )
        warped_voiced = np.interp(
            np.linspace(0.0, 1.0, generated_db.size),
            np.linspace(0.0, 1.0, source_voiced.size),
            source_voiced.astype(np.float64),
        ) > 0.5

    # Where the source is silent but the pseudo speaker speaks, borrow
    # the neighbouring source speech level instead of attenuating the
    # word with silence energy.
    borrow = generated_speech & ~warped_voiced
    if np.any(borrow) and np.any(warped_voiced):
        idx = np.arange(warped_source_db.size)
        warped_source_db[borrow] = np.interp(
            idx[borrow], idx[warped_voiced], warped_source_db[warped_voiced]
        )
        warped_voiced = warped_voiced | borrow
    both_voiced = warped_voiced & generated_speech
    if np.count_nonzero(both_voiced) < 5:
        both_voiced = generated_speech
    if np.count_nonzero(both_voiced) < 5:
        both_voiced = generated_rms > max(
            float(np.max(generated_rms)) * 0.05, 1e-8
        )

    # Local syllable context (running median over ~160 ms of voiced
    # frames). ChatTTS sometimes drops individual syllables 15-20 dB
    # below their neighbours; lift them toward the local level so the
    # word stays audible, before applying the emotional delta.
    def _local_voiced_level(db: np.ndarray, voiced: np.ndarray) -> np.ndarray:
        out = db.copy()
        v_idx = np.where(voiced)[0]
        if v_idx.size < 3:
            return out
        win = 30  # frames (~320 ms): median ignores the dip itself
        vals = db[v_idx]
        for k, i in enumerate(v_idx):
            lo = max(0, k - win)
            hi = min(v_idx.size, k + win + 1)
            out[i] = float(np.median(vals[lo:hi]))
        return out

    # Detect on the raw contour: any smoothing halves a 60 ms dip and
    # hides exactly the syllables that need the lift.
    gen_local = _local_voiced_level(generated_raw_db, generated_speech)
    pre_lift = np.zeros_like(generated_db)
    faint = generated_speech & (generated_raw_db < gen_local - 10.0)
    pre_lift[faint] = np.clip(
        (gen_local[faint] - 6.0) - generated_raw_db[faint], 0.0, 20.0
    )
    # Spread the lift a little so syllable edges ramp, not click.
    pre_lift = gaussian_filter1d(pre_lift, sigma=1.0)

    source_median = np.median(warped_source_db[both_voiced])
    generated_median = np.median(generated_db[both_voiced])
    source_centered = warped_source_db - source_median
    generated_centered = generated_db - generated_median
    # fix29b: A/B/C on 100 ESD clips showed +-9 dB gave no gain over
    # +-6 dB (keep 21 vs 24); keep the conservative clamp. The real
    # dynamics win came from the higher default strengths.
    delta_db = np.clip(
        float(strength) * (source_centered - generated_centered),
        -6.0,
        6.0,
    )
    # Near a lifted faint syllable, cap attenuation at 3 dB: dimming
    # its neighbours would just create new inaudible words.
    if np.any(faint):
        from scipy.ndimage import binary_dilation
        near_faint = binary_dilation(faint, iterations=8)
        cap_mask = near_faint & (delta_db < -3.0)
        delta_db[cap_mask] = -3.0
        # The faint syllable itself must not be dimmed any further.
        faint_cap = faint & (delta_db < -1.0)
        delta_db[faint_cap] = -1.0
    # Audibility floor relative to the local syllable level: emotional
    # dynamics may soften a word, but never bury it 10+ dB under its
    # neighbours.
    post_level = generated_raw_db + pre_lift + delta_db
    post_local = _local_voiced_level(post_level, generated_speech)
    deficit = (post_local - 10.0) - post_level
    boost = generated_speech & (deficit > 0)
    delta_db[boost] += deficit[boost]
    # Leave true silence (incl. inserted pauses) untouched.
    delta_db[~generated_speech] = 0.0
    pre_lift[~generated_speech] = 0.0
    # Smooth only the emotional delta. Smoothing the combined gain
    # halved a 60 ms faint-syllable lift, leaving the word inaudible.
    delta_smooth = gaussian_filter1d(delta_db, sigma=2.0)
    frame_gain = 10.0 ** ((delta_smooth + pre_lift) / 20.0)
    # Enforce the audibility floor on the achieved contour: smoothing
    # and sample-rate gain interpolation shave dB off narrow lifts.
    achieved_db = generated_raw_db + 20.0 * np.log10(frame_gain + 1e-8)
    deficit2 = (post_local - 10.0) - achieved_db
    from scipy.ndimage import binary_dilation as _bd
    near_lift = (
        _bd(faint, iterations=6) if np.any(faint)
        else np.zeros_like(faint)
    )
    fix_mask = generated_speech & near_lift & (deficit2 > 0)
    if np.any(fix_mask):
        corr = np.zeros_like(deficit2)
        corr[fix_mask] = np.clip(deficit2[fix_mask], 0.0, 12.0)
        corr = gaussian_filter1d(corr, sigma=1.0)
        frame_gain *= 10.0 ** (corr / 20.0)

    frame_times = (
        np.arange(frame_gain.size) * hop_length
        + frame_length / 2.0
    )
    sample_times = np.arange(generated_audio.size)
    sample_gain = np.interp(
        sample_times,
        frame_times,
        frame_gain,
        left=float(frame_gain[0]),
        right=float(frame_gain[-1]),
    )

    output = generated_audio * sample_gain

    # Calibrate loudness on speech frames only. Whole-file RMS is
    # dominated by silence: when the source has long pauses it would
    # dim every spoken word by several dB.
    output_rms = librosa.feature.rms(
        y=output,
        frame_length=frame_length,
        hop_length=hop_length,
    )[0]
    output_db = 20.0 * np.log10(output_rms + 1e-8)
    n = min(output_db.size, generated_speech.size)
    speech_mask = both_voiced[:n]
    if np.count_nonzero(speech_mask) >= 5:
        output_speech_level = float(
            np.median(output_db[:n][speech_mask])
        )
        target_speech_level = (
            generated_median * (1.0 - strength)
            + source_median * strength
        )
        global_gain_db = float(
            np.clip(
                target_speech_level - output_speech_level, -6.0, 6.0
            )
        )
        output *= 10.0 ** (global_gain_db / 20.0)

    return write_audio(output_path, output, sample_rate)


# ----------------------------- 客观指标 -----------------------------

def _load_ser_model():
    """Lazy-load emotion2vec once; prefer the local cache (offline)."""
    global _ser_model, _ser_load_failed
    if _ser_model is not None or _ser_load_failed:
        return _ser_model
    try:
        import logging
        logging.getLogger("modelscope").setLevel(logging.ERROR)
        from funasr import AutoModel
        model_ref = (
            str(SER_CACHE_DIR) if SER_CACHE_DIR.exists() else SER_MODEL_ID
        )
        _ser_model = AutoModel(
            model=model_ref, disable_update=True, device="cpu"
        )
    except Exception:
        _ser_load_failed = True
        _ser_model = None
    return _ser_model


def estimate_emotion_model(path: str | Path) -> dict | None:
    """Utterance-level SER with emotion2vec (trained, multi-corpus).

    Returns {label: probability} over angry/happy/neutral/sad (the
    four UI emotions; other model classes are folded away and the
    kept four renormalized), or None when the model is unavailable.
    """
    model = _load_ser_model()
    if model is None:
        return None
    try:
        result = model.generate(
            str(path), granularity="utterance", extract_embedding=False
        )
        keep = {"angry", "happy", "neutral", "sad"}
        scores = {}
        for label, score in zip(result[0]["labels"], result[0]["scores"]):
            name = str(label).split("/")[-1]
            if name in keep:
                scores[name] = scores.get(name, 0.0) + float(score)
        total = sum(scores.values())
        if total <= 1e-6:
            return None
        return {k: round(v / total, 4) for k, v in scores.items()}
    except Exception:
        return None


def estimate_emotion(
    f0_std: float,
    f0_range: float,
    energy_std: float,
    voiced_ratio: float,
) -> str:
    """Register-independent heuristic.

    Absolute f0 mean encodes speaker identity (removed by anonymization),
    so emotion cues must come from relative dynamics: pitch spread,
    tempo/pause structure (voiced ratio) and energy variation.
    """
    if voiced_ratio < 0.5 and f0_range >= 4.5:
        # Slow tempo with long pauses and sigh-like pitch excursions.
        return "sad"
    # Range bar sits below 0.7 * typical happy range so a faithful
    # strength-0.8 transfer (which loses ~25% spread) still classifies.
    if f0_std >= 2.0 and f0_range >= 6.0 and voiced_ratio >= 0.5:
        return "happy"
    if energy_std >= 7.5 and voiced_ratio >= 0.6 and f0_std >= 3.0:
        return "angry"
    return "neutral"


def analyze_audio(path: str | Path) -> dict:
    audio, sample_rate = read_audio(path)
    duration = len(audio) / sample_rate

    # Use the same pitch tracker as the transfer stage (Praat, 5 ms) so
    # reported metrics and transferred contours share one measurement
    # basis; pyin hallucinates f0 in silence and disagrees with Praat.
    pitch = parselmouth.Sound(str(path)).to_pitch(
        time_step=0.005, pitch_floor=60.0, pitch_ceiling=600.0
    )
    f0 = np.asarray(pitch.selected_array["frequency"], dtype=np.float64)
    f0 = np.where(f0 > 0, f0, np.nan)
    rms = librosa.feature.rms(
        y=audio,
        frame_length=1024,
        hop_length=256,
    )[0]
    energy_db = 20.0 * np.log10(rms + 1e-8)
    gate_db = float(np.percentile(energy_db, 95)) - 30.0
    active = energy_db > gate_db
    active_energy = energy_db[active]
    energy_std = (
        float(np.std(active_energy))
        if active_energy.size >= 2
        else 0.0
    )

    # Gate f0 by frame energy: pyin hallucinates pitch (usually pinned at
    # fmin) inside silence, inflating std/range and flipping the emotion
    # estimate. Only speech frames carry real intonation.
    f0_times = np.asarray(pitch.xs())
    rms_times = librosa.frames_to_time(
        np.arange(rms.size), sr=sample_rate, hop_length=256
    )
    f0_energy_db = np.interp(f0_times, rms_times, energy_db)
    voiced = np.isfinite(f0) & (f0 > 0) & (f0_energy_db > gate_db)
    if np.count_nonzero(voiced) >= 3:
        repaired = _fix_octave_jumps(np.nan_to_num(f0), voiced)
        valid_f0 = repaired[voiced]
    else:
        valid_f0 = f0[voiced]

    if valid_f0.size >= 3:
        f0_mean = float(np.mean(valid_f0))
        semitones = 12.0 * np.log2(
            valid_f0 / max(float(np.median(valid_f0)), 1e-8)
        )
        # Robust spread: isolated octave jumps should not dominate.
        f0_std = float(np.std(semitones))
        f0_range = float(
            np.percentile(semitones, 95) - np.percentile(semitones, 5)
        )
    else:
        f0_mean = 0.0
        f0_std = 0.0
        f0_range = 0.0

    # Speech ratio from energy VAD = tempo/pause cue (low for sad speech).
    voiced_ratio = float(np.count_nonzero(active) / max(active.size, 1))

    heuristic = estimate_emotion(
        f0_std,
        f0_range,
        energy_std,
        voiced_ratio,
    )
    scores = estimate_emotion_model(path)
    if scores:
        emotion = max(scores, key=scores.get)
        method = "emotion2vec"
    else:
        emotion = heuristic
        method = "heuristic"

    return {
        "duration_sec": round(duration, 3),
        "f0_mean_hz": round(f0_mean, 2),
        "f0_std_semitones": round(f0_std, 3),
        "f0_range_semitones": round(f0_range, 3),
        "energy_std_db": round(energy_std, 3),
        "voiced_ratio": round(voiced_ratio, 3),
        "emotion_estimate": emotion,
        "emotion_method": method,
        "emotion_scores": scores,
        "emotion_heuristic": heuristic,
    }


# ----------------------------- 主流程 -----------------------------

def anonymize(
    audio_path: str | None,
    transcript: str,
    reference_label: str,
    seed: float,
    pitch_strength: float,
    rate_strength: float,
    energy_strength: float,
):
    if not audio_path:
        raise gr.Error("请先上传或录制一段语音。")

    try:
        transcript = (transcript or "").strip()
        if not transcript:
            transcript = transcribe_audio(audio_path)

        reference_emotion = EMOTION_MAP.get(
            reference_label,
            "neutral",
        )

        run_name = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        run_dir = OUTPUT_ROOT / run_name
        run_dir.mkdir(parents=True, exist_ok=True)

        source_path = normalize_audio(
            audio_path,
            run_dir / "source.wav",
        )

        tts_text = normalize_text_for_tts(transcript)
        generated_audio, generated_rate = synthesize(
            tts_text,
            int(seed),
        )

        raw_path = write_audio(
            run_dir / "pseudo_speaker_raw.wav",
            generated_audio,
            generated_rate,
        )

        rate_path = transfer_rate(
            source_path,
            raw_path,
            run_dir / "pseudo_speaker_rate.wav",
            float(np.clip(rate_strength, 0.0, 1.0)),
            tts_text,
        )
        pitch_path, pitch_status = transfer_pitch(
            source_path,
            rate_path,
            run_dir / "pseudo_speaker_pitch.wav",
            float(np.clip(pitch_strength, 0.0, 1.0)),
        )
        output_path = transfer_energy(
            source_path,
            pitch_path,
            run_dir / "anonymized.wav",
            float(np.clip(energy_strength, 0.0, 1.0)),
        )

        before = analyze_audio(source_path)
        after = analyze_audio(output_path)

        duration_error = abs(
            after["duration_sec"] - before["duration_sec"]
        ) / max(before["duration_sec"], 1e-8)

        if pitch_status is None:
            pitch_note = "音高迁移未启用（强度为 0）。"
        elif pitch_status.startswith("failed"):
            pitch_note = f"音高迁移失败，已跳过：{pitch_status[8:]}"
        else:
            pitch_note = f"音高迁移已应用（{pitch_status} 内容对齐）。"

        # Total-variation distance between the two emotion mixtures:
        # 0 = identical distribution, 1 = disjoint. More informative
        # than top-1 equality when both clips are mixed/low-arousal.
        emotion_distance = None
        sb = before.get("emotion_scores")
        sa = after.get("emotion_scores")
        if sb and sa:
            keys = set(sb) | set(sa)
            emotion_distance = round(
                0.5 * sum(
                    abs(sb.get(k, 0.0) - sa.get(k, 0.0)) for k in keys
                ),
                4,
            )

        report = {
            "pitch_transfer": pitch_status,
            "transcript": transcript,
            "tts_text": tts_text,
            "reference_emotion": reference_emotion,
            "emotion_estimated_before": before["emotion_estimate"],
            "emotion_after": after["emotion_estimate"],
            "emotion_preserved": (
                before["emotion_estimate"] == after["emotion_estimate"]
            ),
            "matches_reference": (
                reference_emotion == after["emotion_estimate"]
            ),
            "emotion_distance": emotion_distance,
            "duration_error_pct": round(duration_error * 100.0, 2),
            "source": before,
            "anonymized": after,
        }

        report_path = run_dir / "report.json"
        report_path.write_text(
            json.dumps(report, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

        if before.get("emotion_method") == "emotion2vec":
            emotion_line = (
                f"情绪评估（emotion2vec 模型）："
                f"原音频 {before['emotion_estimate']} → "
                f"匿名化 {after['emotion_estimate']}"
            )
            if emotion_distance is not None:
                emotion_line += f"，情绪分布距离 {emotion_distance:.3f}（0为完全一致）"
        else:
            emotion_line = (
                f"情绪评估（规则法后备，模型未加载）："
                f"原音频 {before['emotion_estimate']} → "
                f"匿名化 {after['emotion_estimate']}"
            )

        status = (
            f"处理完成。\n"
            f"{pitch_note}\n"
            f"原识别文本：{transcript}\n"
            f"ChatTTS 实际输入：{tts_text}\n"
            f"{emotion_line}\n"
            f"输出目录：{run_dir}"
        )

        return str(output_path), report, status

    except Exception as error:
        raise gr.Error(f"匿名化失败：{error}") from error


# ----------------------------- 界面 -----------------------------

with gr.Blocks(title="情绪保持的伪说话人语音匿名化") as demo:
    gr.Markdown(
        "# 情绪保持的伪说话人语音匿名化\n"
        "上传单人语音，使用 ChatTTS 生成伪说话人语音，"
        "并迁移语速、音高变化和能量起伏。"
    )

    audio_input = gr.Audio(
        label="原始语音",
        type="filepath",
    )
    transcribe_button = gr.Button("识别原始语音")
    transcript_input = gr.Textbox(
        label="识别文本，可手动修改",
        lines=4,
    )

    with gr.Row():
        reference_emotion = gr.Dropdown(
            choices=list(EMOTION_MAP.keys()),
            value="平静",
            label="本次朗读情绪",
        )
        seed_input = gr.Number(
            value=42,
            precision=0,
            label="伪说话人种子",
        )

    with gr.Row():
        pitch_strength = gr.Slider(  # fix29 default below
            0.0,
            1.0,
            value=1.0,
            step=0.05,
            label="音高变化保持强度",
        )
        rate_strength = gr.Slider(
            0.0,
            1.0,
            value=0.9,
            step=0.05,
            label="语速保持强度",
        )
        energy_strength = gr.Slider(
            0.0,
            1.0,
            value=0.9,
            step=0.05,
            label="能量变化保持强度",
        )

    anonymize_button = gr.Button(
        "生成伪说话人语音",
        variant="primary",
    )

    audio_output = gr.Audio(
        label="匿名化结果",
        type="filepath",
    )
    report_output = gr.JSON(label="客观指标")
    status_output = gr.Textbox(label="处理信息", lines=8)

    transcribe_button.click(
        fn=transcribe_audio,
        inputs=[audio_input],
        outputs=[transcript_input],
    )

    anonymize_button.click(
        fn=anonymize,
        inputs=[
            audio_input,
            transcript_input,
            reference_emotion,
            seed_input,
            pitch_strength,
            rate_strength,
            energy_strength,
        ],
        outputs=[
            audio_output,
            report_output,
            status_output,
        ],
    )


if __name__ == "__main__":
    OUTPUT_ROOT.mkdir(exist_ok=True)
    demo.queue().launch(
        server_name="127.0.0.1",
        server_port=7860,
        inbrowser=True,
    )
