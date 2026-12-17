from __future__ import annotations

import sys
import functools
import os
import shutil
import subprocess

_ENV_FFMPEG = os.path.join(sys.prefix, "Library", "bin", "ffmpeg.exe")


@functools.lru_cache(maxsize=4)
def _has_lame(ff: str) -> bool:
    try:
        out = subprocess.run([ff, "-hide_banner", "-encoders"],
                             capture_output=True, text=True, timeout=20).stdout
        return "libmp3lame" in out
    except Exception:
        return False


@functools.lru_cache(maxsize=1)
def find_ffmpeg() -> str:
    env = os.environ.get("SG_FFMPEG")
    if env and os.path.exists(env):
        return env
    sys_ff = shutil.which("ffmpeg")
    if sys_ff and _has_lame(sys_ff):
        return sys_ff
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        pass
    if sys_ff:
        return sys_ff
    if os.path.exists(_ENV_FFMPEG):
        return _ENV_FFMPEG
    raise FileNotFoundError(
        "找不到可用 ffmpeg；请安装含 libmp3lame 的版本并设置 SG_FFMPEG")
