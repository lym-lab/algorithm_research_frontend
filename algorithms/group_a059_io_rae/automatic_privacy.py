"""Locate all designated phrases in English speech and produce one recoverable WAV."""

import argparse
from getpass import getpass
from pathlib import Path

import numpy as np
from vosk import Model, SetLogLevel

from audio_privacy import MAX_WAV, decode_wav, interval_frames, read_limited
from evaluate_asr import tokens
from evaluate_reference_free import _fallback_location
from locate_phrase import load_locator, match_span, padded_interval
from reversible_attenuation import Interval, make_carrier, protect_intervals, recover_carrier


def models(whisper_path, vosk_path):
    SetLogLevel(-1)
    return load_locator(whisper_path), Model(str(vosk_path.resolve()))


def locate(wav, phrases, whisper, vosk):
    audio = decode_wav(wav)
    if audio.rate != 16000 or audio.channels != 1:
        raise ValueError("Expected 16 kHz mono 16-bit PCM WAV")
    if not phrases or any(not tokens(phrase) for phrase in phrases):
        raise ValueError("Provide one or more English phrases")
    pcm = np.frombuffer(audio.pcm, dtype="<i2").astype(np.float32) / 32768
    segments, _ = whisper.transcribe(pcm, language="en", beam_size=5, temperature=0.0,
                                     condition_on_previous_text=False, vad_filter=False, word_timestamps=True)
    words = [(token, item.start, item.end) for segment in segments for item in (segment.words or [])
             for token in tokens(item.word)]
    locations = []
    for phrase in phrases:
        span = match_span(words, phrase)
        source = "whisper"
        if span["status"] == "missing":
            span = _fallback_location(vosk, wav, phrase)
            source = "vosk"
        locations.append({**span, "source": source})
    return locations


def seal(wav, locations, password, margin_ms=40):
    if not locations or any(item["status"] != "located" for item in locations):
        raise ValueError("At least one phrase lacks a unique location. Output withheld.")
    if not 0 <= margin_ms <= 500:
        raise ValueError("Padding must be within 0 to 500 ms")
    audio = decode_wav(wav)
    spans = sorted(interval_frames(audio, *padded_interval(audio, item, margin_ms)) for item in locations)
    merged = []
    for start, end in spans:
        if merged and start <= merged[-1].last:
            merged[-1] = Interval(merged[-1].first, max(end, merged[-1].last), 0)
        else:
            merged.append(Interval(start, end, 0))
    public, package = protect_intervals(wav, merged, password)
    carrier, mode, _ = make_carrier(public, package)
    if recover_carrier(carrier, password) != wav:
        raise ValueError("Recovery verification failed")
    return carrier, mode, merged


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wav", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--phrase", action="append", required=True)
    parser.add_argument("--whisper-model", type=Path, required=True)
    parser.add_argument("--vosk-model", type=Path, required=True)
    parser.add_argument("--margin-ms", type=int, default=40)
    args = parser.parse_args()
    try:
        wav = read_limited(args.wav, MAX_WAV)
        locations = locate(wav, args.phrase, *models(args.whisper_model, args.vosk_model))
        if any(item["status"] != "located" for item in locations):
            parser.exit(1, "Some phrases lack unique locations. Output withheld.\n")
        carrier, mode, intervals = seal(wav, locations, getpass("Recovery password: "), args.margin_ms)
        with args.output.open("xb") as stream:
            stream.write(carrier)
        print(f"{len(locations)} phrases, {len(intervals)} intervals, {mode} carrier, exact recovery verified")
    except (OSError, ValueError) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
