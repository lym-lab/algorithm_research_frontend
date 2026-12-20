from __future__ import annotations

import re
import subprocess

import numpy as np
import pytest
from scipy.io import wavfile

from experiments import peaq_octave_adapter


def test_evaluate_requires_peaq_supported_sample_rate() -> None:
    signal = np.zeros(16, dtype=np.float64)
    with pytest.raises(ValueError, match="48000 Hz"):
        peaq_octave_adapter.evaluate(signal, signal, 44100)


def test_evaluate_runs_octave_and_parses_odg(tmp_path, monkeypatch) -> None:
    octave = tmp_path / "octave-cli.exe"
    octave.touch()
    peaq_root = tmp_path / "PQevalAudio"
    peaq_root.mkdir()
    (peaq_root / "PQevalAudio.m").touch()
    monkeypatch.setenv("FRAMELET_PEAQ_OCTAVE_CLI", str(octave))
    monkeypatch.setenv("FRAMELET_PEAQ_ROOT", str(peaq_root))
    calls = []

    def fake_run(command, **kwargs):
        calls.append((command, kwargs))
        expression = command[-1]
        assert "PQevalAudio(" in expression
        assert kwargs["cwd"] == peaq_root.resolve()
        paths = re.findall(
            r"PQevalAudio\('([^']+)', '([^']+)'\)", expression
        )[0]
        assert wavfile.read(paths[0])[1].shape == (64, 2)
        assert wavfile.read(paths[1])[1].shape == (64, 2)
        return subprocess.CompletedProcess(
            command, 0, stdout="PEAQ model output\n__FRAMELET_PEAQ_ODG__ -0.375\n", stderr=""
        )

    monkeypatch.setattr(peaq_octave_adapter.subprocess, "run", fake_run)
    mono = np.linspace(-0.2, 0.2, 64)
    reference = np.column_stack((mono, mono))
    degraded = reference.copy()
    degraded[0] += 0.001

    score = peaq_octave_adapter.evaluate(reference, degraded, 48000)

    assert score == -0.375
    assert len(calls) == 1
    assert calls[0][0][0] == str(octave.resolve())
    assert calls[0][1]["timeout"] == peaq_octave_adapter._MAX_RUNTIME_SECONDS


def test_evaluate_surfaces_octave_failures(tmp_path, monkeypatch) -> None:
    octave = tmp_path / "octave-cli.exe"
    octave.touch()
    peaq_root = tmp_path / "PQevalAudio"
    peaq_root.mkdir()
    (peaq_root / "PQevalAudio.m").touch()
    monkeypatch.setenv("FRAMELET_PEAQ_OCTAVE_CLI", str(octave))
    monkeypatch.setenv("FRAMELET_PEAQ_ROOT", str(peaq_root))
    monkeypatch.setattr(
        peaq_octave_adapter.subprocess,
        "run",
        lambda command, **kwargs: subprocess.CompletedProcess(
            command, 1, stdout="", stderr="audioinfo is undefined"
        ),
    )

    with pytest.raises(RuntimeError, match="audioinfo is undefined"):
        peaq_octave_adapter.evaluate(np.zeros(16), np.zeros(16), 48000)


def test_evaluate_preserves_positive_odg_from_reference_implementation(tmp_path, monkeypatch) -> None:
    octave = tmp_path / "octave-cli.exe"
    octave.touch()
    peaq_root = tmp_path / "PQevalAudio"
    peaq_root.mkdir()
    (peaq_root / "PQevalAudio.m").touch()
    monkeypatch.setenv("FRAMELET_PEAQ_OCTAVE_CLI", str(octave))
    monkeypatch.setenv("FRAMELET_PEAQ_ROOT", str(peaq_root))
    monkeypatch.setattr(
        peaq_octave_adapter.subprocess,
        "run",
        lambda command, **kwargs: subprocess.CompletedProcess(
            command, 0, stdout="__FRAMELET_PEAQ_ODG__ 0.10034\n", stderr=""
        ),
    )

    score = peaq_octave_adapter.evaluate(np.zeros(16), np.zeros(16), 48000)

    assert score == 0.10034
