"""FastAPI adapter for the speech watermarking implementation.

Start from the project root with:
    uv run uvicorn backend.main:app --reload --port 8000
"""

from __future__ import annotations

import json
import shutil
import subprocess
import tempfile
import uuid
from pathlib import Path

import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from scipy import signal

from reproduce_paper import (
    attacks,
    compress_secret,
    decompress_secret,
    embed,
    extract,
    mp3_attack,
    ncc,
    odg_score,
    pesq_score,
    read_wav,
    snr,
    write_wav,
)


ROOT = Path(__file__).resolve().parents[1]
RUNTIME = ROOT / "backend" / "runtime"
FILES = RUNTIME / "files"
FILES.mkdir(parents=True, exist_ok=True)

app = FastAPI(title="Speech Watermarking API", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)
app.mount("/files", StaticFiles(directory=FILES), name="files")


def public_url(job_id: str, filename: str) -> str:
    return f"/files/{job_id}/{filename}"


async def save_upload(upload: UploadFile, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as handle:
        shutil.copyfileobj(upload.file, handle)


def ffmpeg_executable() -> str | None:
    executable = shutil.which("ffmpeg")
    if executable:
        return executable
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except ImportError:
        return None


def normalize_audio(source: Path, target: Path, sample_rate: int) -> Path:
    """Convert common audio formats to mono PCM WAV for the algorithm."""
    executable = ffmpeg_executable()
    if executable is None:
        raise HTTPException(400, "无法转换音频格式：未找到 FFmpeg。请运行 uv sync 后重试。")
    target.parent.mkdir(parents=True, exist_ok=True)
    try:
        subprocess.run(
            [executable, "-y", "-i", str(source), "-vn", "-ac", "1",
             "-ar", str(sample_rate), "-c:a", "pcm_s16le", str(target)],
            check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
            timeout=120,
        )
    except (OSError, subprocess.CalledProcessError, subprocess.TimeoutExpired) as exc:
        detail = getattr(exc, "stderr", b"")
        if isinstance(detail, bytes):
            detail = detail.decode("utf-8", errors="replace")[-300:]
        raise HTTPException(400, f"音频格式转换失败：{detail}") from exc
    return target


async def save_and_normalize(upload: UploadFile, job: Path, name: str,
                             sample_rate: int) -> Path:
    source = job / f"{name}.upload{Path(upload.filename or '').suffix}"
    target = job / f"{name}.wav"
    await save_upload(upload, source)
    return normalize_audio(source, target, sample_rate)


def artifact(job_id: str, filename: str, kind: str, label: str) -> dict:
    return {"kind": kind, "label": label, "filename": filename,
            "url": public_url(job_id, filename)}


def safe_map_name(value: str) -> str:
    allowed = {"logistic", "tent", "sine", "random"}
    if value not in allowed:
        raise HTTPException(400, f"未知选帧映射：{value}")
    return value


def make_key_file(path: Path, key: dict, secret_fs: int) -> None:
    np.savez(
        path,
        locations=key["locations"],
        u=key["u"],
        v=key["v"],
        secret_frames=key["secret_frames"],
        alpha=key["alpha"],
        w_normalization=key["w_normalization"],
        secret_fs=secret_fs,
    )


def key_from_file(path: Path) -> tuple[dict, int]:
    try:
        data = np.load(path, allow_pickle=False)
        key = {
            "locations": data["locations"],
            "u": data["u"],
            "v": data["v"],
            "secret_frames": int(data["secret_frames"]),
            "alpha": float(data["alpha"]),
            "w_normalization": float(data["w_normalization"]),
        }
        secret_fs = int(data["secret_fs"]) if "secret_fs" in data else 8_000
        return key, secret_fs
    except (KeyError, ValueError, OSError) as exc:
        raise HTTPException(400, f"无法读取密钥文件：{exc}") from exc


def attack_with_strength(x: np.ndarray, fs: int, name: str, strength: float) -> np.ndarray:
    """Apply one named attack; strength is normalized to [0, 1]."""
    strength = float(np.clip(strength, 0.0, 1.0))
    if name == "NoAttack":
        return x.copy()
    if name == "AS":
        return (1.0 - 0.8 * strength) * x
    if name == "AWGN":
        rng = np.random.default_rng(2024)
        power = np.mean(x * x) + 1e-30
        snr_db = 40.0 - 30.0 * strength
        noise_power = power / (10 ** (snr_db / 10))
        return x + rng.normal(0, np.sqrt(noise_power), len(x))
    if name == "LPF":
        cutoff = max(1_000.0, fs / 2 * (1.0 - 0.8 * strength))
        sos = signal.butter(2, cutoff, btype="low", fs=fs, output="sos")
        return signal.sosfiltfilt(sos, x)
    if name == "RQ":
        levels = max(8, int(round(32768 - 32600 * strength)))
        return np.round(np.clip(x, -1, 1) * levels) / levels
    if name == "RS":
        down_factor = max(1.05, 1.0 + 1.5 * strength)
        down = signal.resample_poly(x, 1, int(round(down_factor)))
        return signal.resample_poly(down, int(round(down_factor)), 1)[:len(x)]
    raise HTTPException(400, f"未知攻击方式：{name}")


def calculate_metrics(secret: np.ndarray, recovered: np.ndarray,
                      cover_path: Path, attacked_path: Path,
                      cover: np.ndarray, watermarked: np.ndarray,
                      secret_fs: int) -> dict:
    return {
        "cover_snr_db": snr(cover[:len(watermarked)], watermarked),
        "cover_odg": odg_score(cover_path, attacked_path),
        "recovered_ncc": ncc(secret[:len(recovered)], recovered),
        "recovered_pesq": pesq_score(secret, recovered, secret_fs),
    }


@app.get("/api/health")
def health() -> dict:
    return {"status": "ok", "service": "speech-watermarking"}


@app.post("/api/encrypt")
async def encrypt(
    secret_audio: UploadFile = File(...),
    cover_audio: UploadFile = File(...),
    map_name: str = Form("logistic"),
) -> dict:
    map_name = safe_map_name(map_name)
    job_id = uuid.uuid4().hex
    job = FILES / job_id
    job.mkdir(parents=True)
    secret_path = await save_and_normalize(secret_audio, job, "secret", 8_000)
    cover_path = await save_and_normalize(cover_audio, job, "cover", 48_000)
    try:
        secret_fs, secret = read_wav(secret_path)
        cover_fs, cover = read_wav(cover_path)
        compressed, compression = compress_secret(secret)
        watermarked, key = embed(compressed, cover, map_name=map_name)
        recovered = decompress_secret(extract(watermarked, key))
        watermarked_path = job / "watermarked.wav"
        recovered_path = job / "recovered_secret.wav"
        key_path = job / "key.npz"
        write_wav(watermarked_path, cover_fs, watermarked)
        write_wav(recovered_path, secret_fs, recovered)
        make_key_file(key_path, key, secret_fs)
        metrics = calculate_metrics(secret, recovered, cover_path, watermarked_path,
                                    cover, watermarked, secret_fs)
        report = {**metrics, "compression": compression, "map_name": map_name,
                  "job_id": job_id}
        (job / "metrics.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        return {"message": "加密和嵌入完成", "job_id": job_id, "metrics": report,
                "artifacts": [
                    artifact(job_id, "watermarked.wav", "audio", "嵌入水印后的载体音频"),
                    artifact(job_id, "recovered_secret.wav", "audio", "嵌入阶段恢复的秘密音频"),
                    artifact(job_id, "key.npz", "file", "解密所需密钥"),
                    artifact(job_id, "metrics.json", "json", "加密质量指标"),
                ]}
    except (ValueError, RuntimeError) as exc:
        raise HTTPException(400, str(exc)) from exc


@app.post("/api/decrypt")
async def decrypt(
    watermarked_audio: UploadFile = File(...),
    key_file: UploadFile = File(...),
) -> dict:
    job_id = uuid.uuid4().hex
    job = FILES / job_id
    job.mkdir(parents=True)
    watermarked_upload = job / f"watermarked.upload{Path(watermarked_audio.filename or '').suffix}"
    await save_upload(watermarked_audio, watermarked_upload)
    watermarked_path = normalize_audio(watermarked_upload, job / "watermarked.wav", 48_000)
    key_path = job / "key.npz"
    await save_upload(key_file, key_path)
    try:
        cover_fs, watermarked = read_wav(watermarked_path)
        key, secret_fs = key_from_file(key_path)
        recovered = decompress_secret(extract(watermarked, key))
        recovered_path = job / "recovered_secret.wav"
        write_wav(recovered_path, secret_fs, recovered)
        report = {"job_id": job_id, "sample_rate": secret_fs,
                  "recovered_samples": len(recovered), "cover_sample_rate": cover_fs}
        (job / "metrics.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        return {"message": "解密完成", "job_id": job_id, "metrics": report,
                "artifacts": [artifact(job_id, "recovered_secret.wav", "audio", "还原后的秘密音频"),
                              artifact(job_id, "metrics.json", "json", "解密信息")]}
    except (ValueError, KeyError, RuntimeError) as exc:
        raise HTTPException(400, str(exc)) from exc


@app.post("/api/experiment")
async def experiment(
    secret_audio: UploadFile = File(...),
    cover_audio: UploadFile = File(...),
    attack: str = Form("AWGN"),
    strength: float = Form(0.5),
    map_name: str = Form("logistic"),
) -> dict:
    map_name = safe_map_name(map_name)
    if attack not in {"NoAttack", "AS", "AWGN", "LPF", "RQ", "RS", "MP3"}:
        raise HTTPException(400, f"未知攻击方式：{attack}")
    job_id = uuid.uuid4().hex
    job = FILES / job_id
    job.mkdir(parents=True)
    secret_path = await save_and_normalize(secret_audio, job, "secret", 8_000)
    cover_path = await save_and_normalize(cover_audio, job, "cover", 48_000)
    try:
        secret_fs, secret = read_wav(secret_path)
        cover_fs, cover = read_wav(cover_path)
        compressed, compression = compress_secret(secret)
        watermarked, key = embed(compressed, cover, map_name=map_name)
        watermarked_path = job / "watermarked.wav"
        write_wav(watermarked_path, cover_fs, watermarked)
        if attack == "MP3":
            attacked = mp3_attack(watermarked, cover_fs, job / "mp3")
            if attacked is None:
                raise HTTPException(400, "MP3 编码器不可用")
            attacked_path = job / "mp3" / "attack_MP3.wav"
            secret_attacked = mp3_attack(secret, secret_fs, job / "mp3_secret")
            if secret_attacked is None:
                raise HTTPException(400, "MP3 编码器不可用")
            secret_attacked_path = job / "mp3_secret" / "attack_MP3.wav"
        else:
            attacked = attack_with_strength(watermarked, cover_fs, attack, strength)
            attacked_path = job / "attacked_watermarked.wav"
            write_wav(attacked_path, cover_fs, attacked)
            secret_attacked = attack_with_strength(secret, secret_fs, attack, strength)
            secret_attacked_path = job / "direct_attacked_secret.wav"
            write_wav(secret_attacked_path, secret_fs, secret_attacked)
        attacked_recovered = decompress_secret(extract(attacked, key))
        recovered_path = job / "recovered_secret.wav"
        write_wav(recovered_path, secret_fs, attacked_recovered)
        metrics = calculate_metrics(secret, attacked_recovered, cover_path, attacked_path,
                                    cover, watermarked, secret_fs)
        if attack == "MP3":
            direct_secret_filename = "mp3_secret/attack_MP3.wav"
        else:
            direct_secret_filename = "direct_attacked_secret.wav"
        report = {**metrics, "attack": attack, "strength": strength,
                  "map_name": map_name, "compression": compression, "job_id": job_id}
        report["direct_secret_attack_ncc"] = ncc(secret, secret_attacked)
        report["direct_secret_attack_pesq"] = pesq_score(secret, secret_attacked, secret_fs)
        (job / "metrics.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        attacked_filename = "mp3/attack_MP3.wav" if attack == "MP3" else "attacked_watermarked.wav"
        return {"message": "攻击实验完成", "job_id": job_id, "metrics": report,
                "artifacts": [
                    artifact(job_id, "secret.wav", "audio", "攻击前的秘密音频"),
                    artifact(job_id, direct_secret_filename, "audio", "直接攻击后的秘密音频"),
                    artifact(job_id, "watermarked.wav", "audio", "攻击前的载体音频（已嵌入水印）"),
                    artifact(job_id, attacked_filename, "audio", "攻击后的载体音频"),
                    artifact(job_id, "recovered_secret.wav", "audio", "攻击后还原的秘密音频"),
                    artifact(job_id, "metrics.json", "json", "实验指标报告"),
                ]}
    except (ValueError, RuntimeError) as exc:
        raise HTTPException(400, str(exc)) from exc


@app.post("/api/platform/process")
async def platform_process(
    secret_audio: UploadFile = File(...),
    cover_audio: UploadFile = File(...),
    method_id: str = Form("group_n039_speech_watermark"),
    parameters: str = Form("{}"),
) -> dict:
    """Adapter for algorithm_research_frontend's HTTP method contract."""
    if method_id != "group_n039_speech_watermark":
        raise HTTPException(400, "method_id 不属于第 N039 组语音水印方法")
    try:
        values = json.loads(parameters)
    except json.JSONDecodeError as exc:
        raise HTTPException(400, "parameters 必须是合法 JSON 对象") from exc
    if not isinstance(values, dict):
        raise HTTPException(400, "parameters 必须是 JSON 对象")
    try:
        attack = str(values.get("attack", "NoAttack"))
        strength = float(values.get("strength", 0.5))
        map_name = str(values.get("map_name", "logistic"))
    except (TypeError, ValueError) as exc:
        raise HTTPException(400, "attack、strength、map_name 参数格式错误") from exc
    return await experiment(
        secret_audio=secret_audio,
        cover_audio=cover_audio,
        attack=attack,
        strength=strength,
        map_name=map_name,
    )
