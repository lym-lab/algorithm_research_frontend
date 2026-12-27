from __future__ import annotations

import runpy
import sys
from pathlib import Path

import torch

from n019.audio import read_audio


def load_wav_compat(
    filepath: str | Path,
    *,
    frame_offset: int = 0,
    num_frames: int = -1,
    normalize: bool = True,
    **_: object,
) -> tuple[torch.Tensor, int]:

    waveform, sample_rate = read_audio(filepath)
    if frame_offset < 0:
        raise ValueError("frame_offset must be non-negative")
    if frame_offset:
        waveform = waveform[frame_offset:]
    if num_frames >= 0:
        waveform = waveform[:num_frames]
    if waveform.numel() == 0:
        raise ValueError(f"No samples selected from audio: {filepath}")
    # PCM 已转为浮点数，此处不再按峰值归一化。
    return waveform.unsqueeze(0), sample_rate


def main() -> int:
    if len(sys.argv) < 2:
        raise SystemExit(
            "Usage: python -m n019.vpc_eval_compat VPC_RUN_EVALUATION.py [args...]"
        )
    vendor_script = Path(sys.argv[1]).resolve()
    if not vendor_script.is_file():
        raise FileNotFoundError(vendor_script)

    import torchaudio

    import os

    sys.path.insert(0, str(vendor_script.parent))
    import utils

    # VPC 原始依赖面向旧版 Python，这里校验项目的训练环境。
    check = utils.check_dependencies
    requirements = Path(__file__).resolve().parents[2] / "requirements-train.txt"
    utils.check_dependencies = lambda _: check(str(requirements))
    torchaudio.load = load_wav_compat
    if int(os.environ.get("N019_AUDIO_THREADS", "0")) > 0:
        from n019.ordered_audio import install_speechbrain

        install_speechbrain()
    sys.argv = [str(vendor_script), *sys.argv[2:]]
    runpy.run_path(str(vendor_script), run_name="__main__")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
