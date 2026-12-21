"""PEAQ Basic evaluator adapter for the educational PQevalAudio MATLAB code."""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from numpy.typing import NDArray
from scipy.io import wavfile


_ODG_MARKER = "__FRAMELET_PEAQ_ODG__"
_ODG_PATTERN = re.compile(rf"{_ODG_MARKER}\s+([-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?)")
_MAX_RUNTIME_SECONDS = 600


def _configured_executable() -> Path:
    configured = os.environ.get("FRAMELET_PEAQ_OCTAVE_CLI")
    executable = Path(configured) if configured else Path(shutil.which("octave-cli") or "")
    if not str(executable) or not executable.is_file():
        raise RuntimeError(
            "Set FRAMELET_PEAQ_OCTAVE_CLI to the full path of octave-cli.exe."
        )
    return executable.resolve()


def _configured_peaq_root() -> Path:
    configured = os.environ.get("FRAMELET_PEAQ_ROOT")
    if not configured:
        raise RuntimeError(
            "Set FRAMELET_PEAQ_ROOT to the directory containing PQevalAudio.m."
        )
    root = Path(configured).resolve()
    if not (root / "PQevalAudio.m").is_file():
        raise RuntimeError(f"FRAMELET_PEAQ_ROOT does not contain PQevalAudio.m: {root}")
    return root


def _octave_string(path: Path) -> str:
    return str(path.resolve()).replace("\\", "/").replace("'", "''")


def evaluate(
    reference: NDArray[np.floating],
    test: NDArray[np.floating],
    sample_rate: int,
) -> float:
    """Return a Basic PEAQ ODG score using an external Octave runtime."""
    original = np.asarray(reference, dtype=np.float64)
    degraded = np.asarray(test, dtype=np.float64)
    if sample_rate != 48000:
        raise ValueError("PQevalAudio Basic requires a 48000 Hz sample rate.")
    if original.ndim not in (1, 2) or original.size == 0:
        raise ValueError("reference must be a non-empty mono or stereo array.")
    if original.ndim == 2 and original.shape[1] not in (1, 2):
        raise ValueError("PEAQ supports at most two audio channels.")
    if degraded.ndim != original.ndim or degraded.shape != original.shape:
        raise ValueError("test must have the same mono/stereo shape as reference.")
    if not np.all(np.isfinite(original)) or not np.all(np.isfinite(degraded)):
        raise ValueError("PEAQ inputs must contain only finite samples.")

    octave = _configured_executable()
    peaq_root = _configured_peaq_root()
    with tempfile.TemporaryDirectory(prefix="framelet-peaq-") as temp_dir:
        temp_path = Path(temp_dir)
        reference_path = temp_path / "reference.wav"
        test_path = temp_path / "test.wav"
        wavfile.write(reference_path, sample_rate, original.astype(np.float32))
        wavfile.write(test_path, sample_rate, degraded.astype(np.float32))

        expression = (
            f"addpath(genpath('{_octave_string(peaq_root)}')); "
            f"score = PQevalAudio('{_octave_string(reference_path)}', "
            f"'{_octave_string(test_path)}'); "
            f"fprintf('{_ODG_MARKER} %.17g\\n', score);"
        )
        try:
            completed = subprocess.run(
                [str(octave), "--quiet", "--no-gui", "--eval", expression],
                cwd=peaq_root,
                capture_output=True,
                check=False,
                text=True,
                timeout=_MAX_RUNTIME_SECONDS,
                encoding="utf-8",
                errors="replace",
            )
        except subprocess.TimeoutExpired as error:
            raise RuntimeError(
                f"Octave PEAQ evaluation exceeded {_MAX_RUNTIME_SECONDS} seconds."
            ) from error
        except OSError as error:
            raise RuntimeError(f"Could not start Octave PEAQ evaluator: {error}") from error

    output = f"{completed.stdout}\n{completed.stderr}"
    if completed.returncode != 0:
        raise RuntimeError(
            f"Octave PEAQ evaluation failed with exit code {completed.returncode}:\n{output}"
        )
    matches = _ODG_PATTERN.findall(output)
    if not matches:
        raise RuntimeError(f"Octave PEAQ output did not contain an ODG score:\n{output}")
    score = float(matches[-1])
    if not np.isfinite(score):
        raise ValueError(f"PEAQ returned a non-finite ODG score: {score}")
    return score
