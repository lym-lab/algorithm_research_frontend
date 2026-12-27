from __future__ import annotations

from pathlib import Path

import torch

from n019 import vpc_eval_compat


def test_load_wav_compat_returns_torchaudio_shape(
    monkeypatch,
    tmp_path: Path,
) -> None:
    samples = torch.linspace(-1.0, 1.0, 160)
    monkeypatch.setattr(
        vpc_eval_compat,
        "read_audio",
        lambda _: (samples, 16_000),
    )

    waveform, sample_rate = vpc_eval_compat.load_wav_compat(
        tmp_path / "audio.wav"
    )

    assert sample_rate == 16_000
    assert waveform.shape == (1, 160)
    assert torch.isclose(waveform.abs().max(), torch.tensor(1.0))


def test_load_wav_compat_honours_frame_range(
    monkeypatch,
    tmp_path: Path,
) -> None:
    samples = torch.zeros(100)
    samples[30:40] = 0.5
    monkeypatch.setattr(
        vpc_eval_compat,
        "read_audio",
        lambda _: (samples, 16_000),
    )

    waveform, _ = vpc_eval_compat.load_wav_compat(
        tmp_path / "audio.wav",
        frame_offset=25,
        num_frames=20,
        normalize=False,
    )

    assert waveform.shape == (1, 20)
    assert float(waveform[0, 5]) == 0.5
