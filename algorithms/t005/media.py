import json
import subprocess

import numpy as np
import soundfile as sf

RATE = 16_000
FPS = 25
SAMPLES_PER_FRAME = RATE // FPS
MIN_FRAMES = 10
MAX_SECONDS = 12

# 面部掩码模型在 AAC 音轨上的定位阈值。
THRESHOLD = 0.508
STRIDE_MS = 10
MAX_MIB = 24
FORMATS = {
    "rgb": ["-c:v", "libx264rgb", "-crf", "0", "-pix_fmt", "rgb24"],
    "web": ["-c:v", "libx264", "-crf", "18", "-pix_fmt", "yuv420p"],
}
OUTPUTS = ("protected.mp4", "recovered.wav", "timeline.png", "intervals.json")


def ffmpeg(args, raw=None):
    return subprocess.run(
        [
            "ffmpeg",
            "-nostdin",
            "-v",
            "error",
            "-y",
            "-threads",
            "2",
            "-filter_threads",
            "1",
            *map(str, args),
        ],
        input=raw,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        timeout=90,
        check=True,
    ).stdout


def decode(path):
    options = ["-protocol_whitelist", "file", "-f", "mov"]
    info = json.loads(
        subprocess.check_output(
            [
                "ffprobe",
                "-v",
                "error",
                *options,
                "-show_streams",
                "-show_format",
                "-of",
                "json",
                str(path),
            ],
            stderr=subprocess.PIPE,
            timeout=15,
        )
    )
    video = next((x for x in info["streams"] if x["codec_type"] == "video"), None)
    audio = next((x for x in info["streams"] if x["codec_type"] == "audio"), None)
    if not video or not audio:
        raise ValueError("MP4 必须同时包含画面和音轨。")
    duration = float(info["format"].get("duration", 0))
    if (
        not 0.4 <= duration <= MAX_SECONDS + 0.05
        or max(video["width"], video["height"]) > 4096
    ):
        raise ValueError("请上传时长 0.4 至 12 秒、最长边不超过 4096 像素的 MP4。")
    if (
        abs(float(video.get("start_time", 0)) - float(audio.get("start_time", 0)))
        > 1 / FPS
    ):
        raise ValueError("音轨和视频起点相差超过一帧。请先对齐。")
    source = [*options, "-i", path, "-t", MAX_SECONDS]
    pixels = ffmpeg(
        [
            *source,
            "-map",
            "0:v:0",
            "-vf",
            "fps=25,scale=256:256:flags=bicubic,setsar=1",
            "-pix_fmt",
            "rgb24",
            "-f",
            "rawvideo",
            "-",
        ]
    )
    samples = ffmpeg(
        [*source, "-map", "0:a:0", "-ar", RATE, "-ac", "1", "-f", "f32le", "-"]
    )
    frames = np.frombuffer(pixels, np.uint8).reshape(-1, 256, 256, 3)
    wave = np.frombuffer(samples, "<f4")
    count = min(len(frames), len(wave) // SAMPLES_PER_FRAME)
    if count < MIN_FRAMES or abs(len(frames) * SAMPLES_PER_FRAME - len(wave)) > 2048:
        raise ValueError("音画长度不匹配或有效时长不足 0.4 秒。")
    if not np.isfinite(wave).all():
        raise ValueError("音频包含非有限采样值。")
    return frames[:count].copy(), wave[: count * SAMPLES_PER_FRAME].copy()


def encode(path, frames, audio_path, codec):
    ffmpeg(
        [
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            "256x256",
            "-r",
            FPS,
            "-i",
            "pipe:0",
            "-i",
            audio_path,
            "-map",
            "0:v",
            "-map",
            "1:a",
            *FORMATS[codec],
            "-preset",
            "veryfast",
            "-threads",
            "2",
            "-c:a",
            "aac",
            "-b:a",
            "128k",
            "-movflags",
            "+faststart",
            "-shortest",
            path,
        ],
        frames.tobytes(),
    )


def spans(mask):
    edges = np.flatnonzero(np.diff(np.r_[False, mask, False].astype(np.int8)))
    return [[int(start) / 100, int(end) / 100] for start, end in edges.reshape(-1, 2)]


def chart(scores, path):
    from matplotlib.figure import Figure

    fig = Figure(figsize=(10, 3.3), layout="constrained")
    ax = fig.subplots()
    t = np.arange(len(scores) + 1) / 100
    hit = scores >= THRESHOLD
    for j, (left, right) in enumerate(spans(hit)):
        ax.axvspan(
            left,
            right,
            color="#f5b980",
            alpha=0.38,
            label="Detected" if j == 0 else None,
        )
    ax.stairs(
        scores, t, baseline=None, color="#164b78", linewidth=1.35, label="Mismatch"
    )
    ax.axhline(THRESHOLD, ls="--", color="#af3f2c", label=f"Threshold {THRESHOLD}")
    ax.set(
        xlim=(0, t[-1]),
        ylim=(0, max(0.8, float(np.max(scores)) * 1.22)),
        xlabel="Time (seconds)",
        ylabel="1 - cosine similarity",
    )
    ax.grid(axis="y", alpha=0.25)
    ax.legend(loc="upper right", ncol=3, fontsize=9)
    fig.savefig(path, dpi=125)


def process(engine, path, folder, method_id, parameters):
    frames, wave = decode(path)
    if method_id == "t005_embed":
        protected = engine.transform(frames, wave)
        source = folder / "original.wav"
        try:
            sf.write(source, wave, RATE, subtype="FLOAT")
            encode(
                folder / "protected.mp4",
                protected,
                source,
                parameters.get("codec", "rgb"),
            )
        finally:
            source.unlink(missing_ok=True)

        if (folder / "protected.mp4").stat().st_size > MAX_MIB * 1024**2:
            raise ValueError("无损结果超过 24 MiB。请缩短视频或改用 H.264 编码。")
        return [("video", "带水印视频", "protected.mp4")]
    if method_id != "t005_recover":
        raise ValueError("未知方法。")
    recovered = engine.transform(frames)
    scores = engine.mismatch(recovered, wave)
    if not np.isfinite(scores).all():
        raise ValueError("无法生成有效的定位分数。")
    sf.write(folder / "recovered.wav", recovered, RATE, subtype="PCM_16")
    chart(scores, folder / "timeline.png")
    mask = scores >= THRESHOLD
    report = {
        "model": "matched160_facial",
        "sha256": engine.digest,
        "seconds": len(wave) / RATE,
        "threshold": THRESHOLD,
        "score_stride_ms": STRIDE_MS,
        "interval_convention": "[start,end)",
        "intervals_seconds": spans(mask),
        "flagged_fraction": float(mask.mean()),
        "scores": scores.tolist(),
    }
    (folder / "intervals.json").write_text(
        json.dumps(report, allow_nan=False), encoding="utf-8"
    )
    return [
        ("audio", "从画面重建的语音", "recovered.wav"),
        ("image", "可疑区间与逐窗分数", "timeline.png"),
        ("json", "时间区间及分数明细", "intervals.json"),
    ]
