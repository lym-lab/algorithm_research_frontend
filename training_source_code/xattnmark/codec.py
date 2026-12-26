"""Independent mono FFmpeg AAC/MP3 round-trip with no shared codec state."""
from concurrent.futures import ThreadPoolExecutor
import os
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import torch


def compress_group(inputs, sr, fmt, rate, sizes=None):
    n, _, t = inputs.shape
    temp = "/dev/shm" if os.name == "posix" and os.access("/dev/shm", os.W_OK) else None
    with tempfile.TemporaryDirectory(dir=temp) as td:
        paths = [str(Path(td) / f"{i}.{'m4a' if fmt == 'aac' else 'mp3'}") for i in range(n)]
        base = [
            "ffmpeg",
            "-nostdin",
            "-loglevel",
            "error",
            "-filter_complex_threads",
            "1",
            "-filter_threads",
            "1",
        ]
        enc = base + ["-f", "f32le", "-ar", str(sr), "-ac", "1", "-i", "pipe:0"]
        dec = base.copy()
        codec = "aac" if fmt == "aac" else "libmp3lame"
        for i, p in enumerate(paths):
            enc += [
                "-map",
                "0:a",
                "-af",
                f"atrim=start_sample={i * t}:end_sample={(i + 1) * t},asetpts=PTS-STARTPTS",
                "-threads",
                "1",
                "-c:a",
                codec,
                "-b:a",
                rate,
                p,
            ]
            dec += ["-threads", "1", "-i", p]
        subprocess.run(enc, input=inputs.numpy().tobytes(), check=True, timeout=120)
        if sizes is not None:
            sizes.extend(Path(p).stat().st_size for p in paths)
        filters = ";".join(
            f"[{i}:a]atrim=end_sample={t},asetpts=PTS-STARTPTS[y{i}]" for i in range(n)
        )
        filters += ";" + "".join(f"[y{i}]" for i in range(n)) + f"concat=n={n}:v=0:a=1[o]"
        pcm = subprocess.check_output(
            dec + ["-filter_complex", filters, "-map", "[o]", "-f", "f32le", "pipe:1"],
            timeout=120,
        )
        if len(pcm) != n * t * 4:
            raise ValueError(f"{fmt} returned {len(pcm)} bytes, expected {n * t * 4}")
        return torch.from_numpy(np.frombuffer(pcm, dtype="<f4").copy()).view(n, 1, t)


def ffmpeg_compress(x, sr, fmt, bitrate="128k", parallel=True):
    assert fmt in ("aac", "mp3") and x.ndim == 3 and x.shape[1] == 1
    chunks = x.detach().float().cpu().split(8)
    if parallel and len(chunks) > 1:
        with ThreadPoolExecutor(max_workers=min(4, len(chunks))) as pool:
            values = list(pool.map(lambda z: compress_group(z, sr, fmt, bitrate), chunks))
    else:
        values = [compress_group(z, sr, fmt, bitrate) for z in chunks]
    return torch.cat(values).to(x)
