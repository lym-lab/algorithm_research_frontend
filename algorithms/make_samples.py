"""Generate digital examples from synthetic audio, leaving field references intact."""

import json

import numpy as np
import torch

import a014_audiomarknet
import a054_dear
from audio_io import HERE, read, wav

PUBLIC = HERE.parent / "public"


def melody():
    """Generate one 500,000-sample DeAR input with overlapping notes."""
    sr = 44_100
    audio = np.zeros(500_000, dtype="float32")
    notes = [
        62, 69, 74, 78, 76, 69, 66, 69, 59, 66, 71, 74, 73, 69, 66, 62,
        55, 62, 67, 71, 74, 71, 69, 66, 57, 64, 69, 73, 76, 73, 69, 62,
    ]
    for i, note in enumerate(notes):
        start = round(i * sr / 3)
        segment = audio[start : start + sr * 2]
        t = np.arange(len(segment)) / sr
        phase = 2 * np.pi * 440 * 2 ** ((note - 69) / 12) * t
        tone = np.sin(phase) + 0.28 * np.sin(2.002 * phase) + 0.12 * np.sin(3.01 * phase)
        segment += tone * (1 - np.exp(-80 * t)) * np.exp(-3.7 * t)

    audio[-sr // 2 :] *= np.linspace(1, 0, sr // 2)
    return wav(0.85 * audio / np.abs(audio).max(), sr)[0]


def vowels():
    """Synthesize four seconds of voiced audio from repeated formant patterns."""
    sr = 16_000
    t = np.arange(sr // 2) / sr
    patterns = [(750, 1200, 2650), (350, 2200, 2900), (450, 840, 2480), (530, 1760, 2500)]
    parts = []
    for i, formants in enumerate(patterns * 2):
        pitch = 142 + 22 * np.sin(i * 1.5) + 6 * np.sin(10 * t)
        phase = 2 * np.pi * np.cumsum(pitch) / sr
        segment = np.zeros(len(t))
        for h in range(1, 41):
            gain = sum(np.exp(-0.5 * ((pitch * h - f) / 108) ** 2) for f in formants)
            segment += np.sin(phase * h) * (0.12 + gain) / h**0.65
        parts.append(segment * np.sin(np.pi * 2 * t) ** 1.5)

    audio = np.concatenate(parts)
    return wav(0.8 * audio / np.abs(audio).max(), sr)[0]


def generate_examples(method, source):
    key = method.__name__
    config = json.loads((PUBLIC / "methods" / f"{key}.json").read_text(encoding="utf-8"))
    folder = PUBLIC / "samples" / key
    (folder / "source.wav").write_bytes(source)

    for example in config["examples"]:
        signal = source
        if example["input"]["src"].endswith("/pauses.wav"):
            # Change only the second half of each second in the continuous sample.
            samples, rate = read(source)
            samples.reshape(-1, rate)[:, rate // 2 :] = 0
            signal = wav(samples, rate)[0]
            (folder / "pauses.wav").write_bytes(signal)

        message, files, report = method.process(*read(signal), example["parameters"])
        assert files[0][0] == "audio"
        output = PUBLIC / example["output"]["src"]
        output.write_bytes(files[0][-1])
        output.with_suffix(".json").write_text(
            json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
        print(key, message, flush=True)


if __name__ == "__main__":
    torch.set_num_threads(3)
    generate_examples(a054_dear, melody())
    generate_examples(a014_audiomarknet, vowels())
