"""Synthesize the LCBC showcase and publish it after a PCM16 round trip.

Run from the project root with the Python environment for backend/requirements.txt:
    python scripts/generate_lcbc_demo_audio.py
Pass --output-dir to reproduce the pair in a separate directory.
"""

import argparse
from dataclasses import asdict
import json
from pathlib import Path
from shutil import copyfile
import sys
from tempfile import TemporaryDirectory

import numpy as np
import soundfile as sf


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "backend" / "watermark"))

from backend.service.boundary_smoothing import DEMO_SMOOTHING_MS, smooth_embedding_boundaries
from config import WatermarkConfig
from engine import embed_watermark, extract_watermark


RATE = 44100
DURATION = 16
BEAT = 0.5
PAYLOAD = "A1B2C3D4"
EXAMPLE_DIR = ROOT / "public" / "samples" / "group_42_audio_watermark"


def synthesize():
    """An original eight-bar arrangement made entirely from oscillators and noise."""
    stereo = np.zeros((DURATION * RATE, 2), dtype=np.float64)
    rng = np.random.Generator(np.random.PCG64(44100))

    def place(signal, beat, gain, pan=0.0):
        start = round(beat * BEAT * RATE)
        end = min(start + signal.size, len(stereo))
        stereo[start:end] += gain * signal[:end - start, None] * np.array([1 - pan, 1 + pan])

    def time_axis(seconds):
        return np.arange(round(seconds * RATE), dtype=np.float64) / RATE

    def tone(note, beats, harmonics, decay, attack):
        t = time_axis(beats * BEAT)
        phase = 2 * np.pi * 440 * 2 ** ((note - 69) / 12) * t
        signal = sum(level * np.sin(index * phase) for index, level in enumerate(harmonics, 1))
        # Smooth the note edges before mixing the voices and percussion.
        envelope = np.minimum(t / attack, 1) * np.minimum((t[-1] - t) / 0.045, 1)
        return signal * envelope * np.exp(-t / decay)

    chords = [(48, 52, 55, 59), (45, 48, 52, 55), (41, 45, 48, 52), (43, 47, 50, 57)]
    melody = [
        (72, 76, 79, 81, 79, 76), (72, 74, 76, 79, 76, 72),
        (69, 72, 77, 79, 77, 76), (74, 76, 79, 83, 81, 79),
        (76, 79, 84, 83, 79, 76), (81, 79, 76, 72, 74, 76),
        (77, 81, 84, 81, 79, 77), (74, 79, 83, 79, 76, 72),
    ]
    kick_t = time_axis(0.23)
    kick_phase = 2 * np.pi * (49 * kick_t + 3.1 * (1 - np.exp(-kick_t / 0.025)))
    kick = np.sin(kick_phase) * np.exp(-kick_t / 0.062) * np.minimum(kick_t / 0.004, 1)
    for bar, notes in enumerate(melody):
        start = 4 * bar
        chord = chords[bar % len(chords)]
        for voice, note in enumerate(chord):
            place(tone(note + 12, 4, (1, .28, .16, .07), 2.5, .028),
                  start, .047, (voice - 1.5) * .09)
        for offset, note, duration in zip((0, .5, 1.25, 2, 2.75, 3.5), notes,
                                          (.66, .78, .8, .82, .77, .5)):
            place(tone(note, duration, (1, .4, .21, .12, .035), .34, .012),
                  start + offset, .128, -.045 if bar % 2 else .045)
        for beat in range(4):
            bass = chord[0] - 12 if beat != 3 else chord[2] - 12
            place(tone(bass, .96, (1, .34, .13), .39, .017), start + beat, .12)
            if beat in (0, 2):
                place(kick, start + beat, .099)
            else:
                t = time_axis(.16)
                snare = (.5 * rng.uniform(-1, 1, t.size) + .35 * np.sin(2 * np.pi * 180 * t))
                place(snare * np.exp(-t / .039) * np.minimum(t / .003, 1), start + beat, .065)
            t = time_axis(.072)
            hat = np.diff(rng.uniform(-1, 1, t.size), prepend=0)
            place(hat * np.exp(-t / .022) * np.minimum(t / .003, 1), start + beat + .5, .025, .19)

    fade = time_axis(.035) / .035
    stereo[:len(fade)] *= fade[:, None]
    stereo[-len(fade):] *= fade[::-1, None]
    return stereo


def peak(audio):
    return float(np.max(np.abs(audio)))


def write_pcm16(path, audio):
    if not np.all(np.isfinite(audio)) or audio.min() < -1 or audio.max() > 32767 / 32768:
        raise ValueError(f"{path.name}: non-finite audio or PCM16 clipping risk")
    sf.write(path, audio, RATE, subtype="PCM_16")


def create_samples(output_dir):
    names = ("input.wav", "marked.wav", "marked_baseline.wav")
    if any((output_dir / name).exists() for name in names):
        raise FileExistsError(f"Refusing to replace existing samples in {output_dir}")
    config = WatermarkConfig()
    with TemporaryDirectory(prefix="lcbc-showcase-") as temp:
        original, marked, baseline = (Path(temp) / name for name in names)
        write_pcm16(original, synthesize())
        host, rate = sf.read(original, dtype="float64")
        result = embed_watermark(host, rate, PAYLOAD, config)
        if not result.ok or result.audio is None:
            failed = result.metadata["per_frame_diagnostics"][-1:]
            raise RuntimeError(f"{result.error_code}: {result.message}; {failed}")
        write_pcm16(baseline, result.audio)
        length = config.frame_length(rate)
        boundaries = range(length, result.metadata["embedded_bits"] * length + 1, length)
        smoothed = smooth_embedding_boundaries(host, result.audio, boundaries, rate)
        write_pcm16(marked, smoothed)
        received, received_rate = sf.read(marked, dtype="float64")
        expected_shape = (DURATION * RATE, 2)
        if (host.shape != expected_shape or received.shape != expected_shape
                or rate != RATE or received_rate != RATE
                or any(sf.info(path).subtype != "PCM_16" for path in (original, marked))):
            raise RuntimeError("Unexpected WAV format or audio length after PCM16 readback")
        extracted = extract_watermark(received, received_rate, config)
        blocks = [{"sync_ok": block.sync_ok, "payload_hex": block.payload_hex, "reason": block.reason}
                  for block in extracted.blocks]
        if (not extracted.ok or extracted.payload_hex != PAYLOAD
                or len(blocks) != result.metadata["repeat_count"]
                or not all(block["sync_ok"] and block["payload_hex"] == PAYLOAD for block in blocks)):
            raise RuntimeError(f"PCM16 extraction failed: {extracted.error_code}: {extracted.message}; {blocks}")

        output_dir.mkdir(parents=True, exist_ok=True)
        for path in (original, marked, baseline):
            copyfile(path, output_dir / path.name)

    diagnostics = result.metadata["per_frame_diagnostics"]
    rhos = [item["rho_before"] for item in diagnostics]
    return {
        "sample_rate": rate, "channels": 2, "subtype": "PCM_16", "samples_per_channel": len(host),
        "duration_seconds": len(host) / rate, "config": asdict(config),
        **{key: result.metadata[key] for key in ("total_frames", "embedded_bits", "repeat_count",
                                                "unused_frames", "successful_frames", "failed_frames")},
        "blocks": blocks, "rho_before_range_over_embedded_frames": [min(rhos), max(rhos)],
        "boundary_smoothing_ms": DEMO_SMOOTHING_MS,
        "input_peak": peak(host), "marked_peak_before_save": peak(smoothed),
        "marked_peak_after_readback": peak(received),
        "max_pcm16_quantization_error": peak(received - smoothed),
        "waveform_snr_db": float(10 * np.log10(np.sum(host ** 2) / np.sum((host - received) ** 2))),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=EXAMPLE_DIR)
    args = parser.parse_args()
    print(json.dumps(create_samples(args.output_dir), indent=2))
