"""Generate a deterministic toy multi-speaker corpus for pipeline experiments.

This produces controlled, speech-like harmonic utterances, not natural speech.
It is intended only to validate training/data plumbing when licensed corpora
are unavailable; metrics from this corpus must not be compared to the paper.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from diffanon.audio import save_wav


SAMPLE_RATE = 16_000
VOWELS = {
    "aa": (730.0, 1090.0, 2440.0),
    "ae": (660.0, 1720.0, 2410.0),
    "eh": (530.0, 1840.0, 2480.0),
    "ih": (390.0, 1990.0, 2550.0),
    "iy": (280.0, 2250.0, 2900.0),
    "ow": (500.0, 900.0, 2500.0),
    "uh": (440.0, 1020.0, 2240.0),
}
ONSETS = ("m", "n", "s", "sh", "t", "k", "p", "l")
CODAS = ("", "m", "n", "s", "t", "k")
SPEAKER_F0 = (104.0, 132.0, 174.0, 218.0, 236.0, 118.0)
SPEAKER_FORMANT_SCALE = (1.14, 1.06, 0.96, 0.86, 0.81, 1.10)
SPEAKER_SPECTRAL_TILT = (0.68, 0.82, 0.98, 1.14, 1.28, 0.76)


def harmonic_vowel(rng: np.random.Generator, vowel: str, duration: float,
                   speaker: int, intonation: float) -> np.ndarray:
    n = max(1, round(duration * SAMPLE_RATE))
    time = np.arange(n, dtype=np.float64) / SAMPLE_RATE
    base = SPEAKER_F0[speaker]
    # A slow phrase contour and a small vibrato provide observable F0 variation.
    f0 = base * (1.0 + intonation * time / max(duration, 1e-3)
                 + 0.018 * np.sin(2 * np.pi * 5.2 * time + rng.uniform(0, 2 * np.pi)))
    phase = 2 * np.pi * np.cumsum(f0) / SAMPLE_RATE
    formants = np.asarray(VOWELS[vowel]) * SPEAKER_FORMANT_SCALE[speaker]
    bandwidths = (95.0, 145.0, 235.0)
    harmonics = np.arange(1, 36, dtype=np.float64)
    frequencies = harmonics * base
    envelope = sum(np.exp(-0.5 * ((frequencies - f) / bw) ** 2)
                   for f, bw in zip(formants, bandwidths))
    envelope *= harmonics ** -SPEAKER_SPECTRAL_TILT[speaker]
    envelope /= max(envelope.max(), 1e-8)
    signal = np.zeros(n, dtype=np.float64)
    for h, amplitude in zip(harmonics, envelope):
        signal += amplitude * np.sin(h * phase + rng.uniform(-0.15, 0.15))
    signal /= max(np.max(np.abs(signal)), 1e-8)
    signal *= np.sin(np.linspace(0, np.pi, n)) ** 0.35
    return signal


def consonant(rng: np.random.Generator, phone: str, duration: float,
              speaker: int) -> np.ndarray:
    n = max(1, round(duration * SAMPLE_RATE))
    noise = rng.normal(0.0, 1.0, n)
    freqs = np.fft.rfftfreq(n, 1.0 / SAMPLE_RATE)
    center, width = (5200.0, 2600.0) if phone in ("s", "sh") else (2200.0, 1900.0)
    if phone in ("m", "n", "l"):
        center, width = 750.0 * SPEAKER_FORMANT_SCALE[speaker], 950.0
    response = np.exp(-0.5 * ((freqs - center) / width) ** 2)
    shaped = np.fft.irfft(np.fft.rfft(noise) * response, n=n)
    shaped /= max(np.max(np.abs(shaped)), 1e-8)
    envelope = np.sin(np.linspace(0, np.pi, n)) ** 0.6
    if phone in ("t", "k", "p"):
        envelope[: max(1, n // 5)] *= 1.8  # short release burst
    return shaped * envelope


def render_phrase(rng: np.random.Generator, phones: list[str], speaker: int,
                  phrase_id: int) -> tuple[np.ndarray, list[dict], list[dict]]:
    chunks = []
    syllable_count = max(1, len(phones) // 3)
    phone_spans: list[dict] = []
    word_spans: list[dict] = []
    sample_cursor = 0
    word_start = 0
    word_id = 0
    word_phones: list[str] = []

    def append(chunk: np.ndarray) -> None:
        nonlocal sample_cursor
        chunks.append(chunk)
        sample_cursor += len(chunk)

    for i in range(0, len(phones), 3):
        onset, vowel, coda = phones[i:i + 3]
        syllable = i // 3
        word_id = syllable // 2
        if syllable % 2 == 0:
            word_start = sample_cursor
            word_phones = []

        def phone(label: str, chunk: np.ndarray) -> None:
            start = sample_cursor
            append(chunk)
            phone_spans.append({"label": label, "start": start / SAMPLE_RATE,
                                "end": sample_cursor / SAMPLE_RATE,
                                "word_id": word_id})
            word_phones.append(label)

        if onset:
            phone(onset, consonant(rng, onset, rng.uniform(0.045, 0.075), speaker))
        # alternate phrase fall/rise, so identical text spans varied prosody
        contour = (0.10 if phrase_id % 2 else -0.08) * ((i // 3 + 1) / syllable_count)
        phone(vowel, harmonic_vowel(rng, vowel, rng.uniform(0.105, 0.16), speaker, contour))
        if coda:
            phone(coda, consonant(rng, coda, rng.uniform(0.04, 0.07), speaker))
        next_word_id = (syllable + 1) // 2
        word_end = sample_cursor
        if syllable + 1 == syllable_count or next_word_id != word_id:
            word_spans.append({"start": word_start / SAMPLE_RATE,
                               "end": word_end / SAMPLE_RATE,
                               "text": "".join(word_phones), "word_id": word_id})
        if i + 3 < len(phones):
            # Word-internal pauses are narrow; between-word pauses are slower
            # and deliberately speaker-dependent for the rhythm-control test.
            if next_word_id == word_id:
                pause = rng.uniform(0.006, 0.016)
            else:
                pause_scale = (0.55, 0.85, 1.15, 1.45, 1.7, 0.68)[speaker]
                pause = rng.uniform(0.035, 0.085) * pause_scale
            append(np.zeros(round(pause * SAMPLE_RATE), dtype=np.float64))
    audio = np.concatenate(chunks).astype(np.float32)
    audio = np.tanh(audio * 1.8)
    peak = float(np.max(np.abs(audio)))
    if peak > 0:
        audio *= 0.82 / peak
    return audio, phone_spans, word_spans


def make_sequences(seed: int, count: int) -> list[list[str]]:
    rng = np.random.default_rng(seed)
    sequences = []
    for _ in range(count):
        phones = []
        for _ in range(int(rng.integers(3, 6))):
            phones.extend((str(rng.choice(ONSETS)), str(rng.choice(tuple(VOWELS))),
                           str(rng.choice(CODAS))))
        sequences.append(phones)
    return sequences


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--speakers", type=int, default=4)
    p.add_argument("--train-phrases", type=int, default=8)
    p.add_argument("--valid-phrases", type=int, default=2)
    args = p.parse_args()
    if not 2 <= args.speakers <= len(SPEAKER_F0):
        raise ValueError(f"speakers must be between 2 and {len(SPEAKER_F0)}")
    if args.train_phrases <= 0 or args.valid_phrases <= 0:
        raise ValueError("train/valid phrase counts must be positive")
    train_sequences = make_sequences(args.seed, args.train_phrases)
    valid_sequences = make_sequences(args.seed + 1, args.valid_phrases)
    args.output.mkdir(parents=True, exist_ok=True)
    summaries = {"sample_rate": SAMPLE_RATE, "seed": args.seed,
                 "speakers": args.speakers, "train": [], "valid": []}
    phone_vocab = {phone: index + 1 for index, phone in
                   enumerate(sorted(set(ONSETS) | set(VOWELS) | {x for x in CODAS if x}))}
    for split, sequences in (("train", train_sequences), ("valid", valid_sequences)):
        split_dir = args.output / split
        split_dir.mkdir(parents=True, exist_ok=True)
        rows = []
        alignments = []
        for speaker in range(args.speakers):
            for phrase_id, phones in enumerate(sequences):
                rng = np.random.default_rng(args.seed + 10_000 * speaker
                                            + 100 * (split == "valid") + phrase_id)
                audio, phone_spans, word_spans = render_phrase(rng, phones, speaker, phrase_id)
                name = f"spk{speaker:02d}_utt{phrase_id:03d}"
                wav_path = split_dir / f"{name}.wav"
                save_wav(wav_path, torch.from_numpy(audio), SAMPLE_RATE)
                transcript = " ".join(phones)
                relative_path = wav_path.relative_to(args.output).as_posix()
                rows.append(f"{relative_path}\tspk{speaker:02d}\t{transcript}")
                summaries[split].append({"path": relative_path,
                                         "speaker": f"spk{speaker:02d}",
                                         "phones": phones, "samples": len(audio)})
                alignments.append({"path": relative_path, "phones": phone_spans,
                                   "words": word_spans})
        (args.output / f"{split}.tsv").write_text("\n".join(rows) + "\n", encoding="utf-8")
        (args.output / f"{split}_alignments.jsonl").write_text(
            "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in alignments),
            encoding="utf-8",
        )
    (args.output / "phone_vocab.json").write_text(
        json.dumps(phone_vocab, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (args.output / "corpus.json").write_text(json.dumps(summaries, indent=2), encoding="utf-8")
    print(json.dumps({"train_utterances": len(summaries["train"]),
                      "valid_utterances": len(summaries["valid"]),
                      "speakers": args.speakers,
                      "seconds": round(sum(x["samples"] for x in summaries["train"]) / SAMPLE_RATE, 2),
                      "output": str(args.output)}, indent=2))


if __name__ == "__main__":
    main()
