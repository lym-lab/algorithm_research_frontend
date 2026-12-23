import shutil
import subprocess
from pathlib import Path

import soundfile as sf

from . import config

AUDIO_EXTENSIONS = {".wav", ".mp3", ".flac", ".ogg", ".opus", ".m4a", ".aac", ".webm"}
GENERIC_MIME = {"", "application/octet-stream"}


class AudioValidationError(ValueError):
    pass


def _ffmpeg() -> str:
    configured = shutil.which("ffmpeg")
    if configured:
        return configured
    bundled = config.VENV_PYTHON.parent / "ffmpeg"
    if bundled.exists():
        return str(bundled)
    raise RuntimeError("ffmpeg not found; install ffmpeg or expose the venv ffmpeg on PATH")


def validate_upload_type(filename: str, content_type: str | None) -> None:
    suffix = Path(filename or "").suffix.lower()
    mime = (content_type or "").lower()
    if suffix not in AUDIO_EXTENSIONS and not (mime.startswith("audio/") and mime not in GENERIC_MIME):
        raise AudioValidationError("请上传常见音频文件（WAV / MP3 / FLAC / OGG / M4A）。")
    if mime.startswith("video/"):
        raise AudioValidationError("接口只接受音频文件，不接受视频。")


async def save_upload(upload, destination: Path, max_bytes: int) -> int:
    written = 0
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("wb") as handle:
        while True:
            chunk = await upload.read(1024 * 1024)
            if not chunk:
                break
            written += len(chunk)
            if written > max_bytes:
                handle.close()
                destination.unlink(missing_ok=True)
                raise AudioValidationError(f"音频文件不能超过 {max_bytes // (1024 * 1024)} MB。")
            handle.write(chunk)
    if written == 0:
        destination.unlink(missing_ok=True)
        raise AudioValidationError("上传的音频为空，请重新选择文件。")
    return written


def decode_to_16k_mono(source: Path, destination: Path) -> dict:
    # Decode at most MAX_INPUT_SEC + 2 s. Anything that exhausts the cap is
    # longer than the CPU limit and gets rejected after decoding.
    cap_seconds = config.MAX_INPUT_SEC + 2.0
    command = [
        _ffmpeg(),
        "-hide_banner",
        "-loglevel",
        "error",
        "-nostdin",
        "-y",
        "-i",
        str(source),
        "-vn",
        "-ac",
        "1",
        "-ar",
        "16000",
        "-c:a",
        "pcm_s16le",
        "-t",
        f"{cap_seconds:.1f}",
        str(destination),
    ]
    try:
        result = subprocess.run(command, capture_output=True, text=True, timeout=120)
    except subprocess.TimeoutExpired as exc:
        raise AudioValidationError("音频解码超时，请换一个更短或更常见的音频文件。") from exc
    if result.returncode != 0 or not destination.exists():
        detail = (result.stderr or "").strip().splitlines()
        hint = detail[-1] if detail else "ffmpeg 无法解码"
        raise AudioValidationError(f"音频无法解码：{hint[:200]}")
    try:
        info = sf.info(str(destination))
    except Exception as exc:
        raise AudioValidationError("解码结果无法读取，请换一个音频文件重试。") from exc
    duration = float(info.frames) / float(info.samplerate)
    if duration < config.MIN_INPUT_SEC:
        raise AudioValidationError(f"音频太短（{duration:.2f} 秒），请上传至少 {config.MIN_INPUT_SEC:.1f} 秒的语音。")
    if duration > config.MAX_INPUT_SEC + 0.05:
        raise AudioValidationError(
            f"CPU 单任务最多处理 {config.MAX_INPUT_SEC:.1f} 秒音频（当前约 {duration:.1f} 秒），请先截取片段。"
        )
    return {"duration_sec": round(duration, 3), "sample_rate": int(info.samplerate), "channels": int(info.channels)}