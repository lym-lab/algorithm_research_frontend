"""Suggest the time interval for a user-specified English phrase in a WAV."""

import argparse
from decimal import Decimal, ROUND_DOWN
from hashlib import file_digest
from io import BytesIO
import json
from pathlib import Path

from faster_whisper import WhisperModel
from faster_whisper.utils import download_model

from audio_privacy import MAX_WAV, decode_wav, read_limited
from evaluate_asr import MODEL_REVISION, MODEL_SHA256, tokens


def load_locator(directory=None):
    directory = Path(directory or download_model("tiny.en", revision=MODEL_REVISION,
                                                 cache_dir=str(Path(__file__).parent / ".asr-cache")))
    with (directory / "model.bin").open("rb") as stream:
        if file_digest(stream, "sha256").hexdigest() != MODEL_SHA256:
            raise ValueError("Model file does not match the pinned tiny.en revision")
    return WhisperModel(str(directory), device="cpu", compute_type="int8", cpu_threads=4,
                        local_files_only=True)


def timed_words(model, data):
    segments, _ = model.transcribe(BytesIO(data), language="en", word_timestamps=True,
                                   temperature=0.0, beam_size=5, condition_on_previous_text=False,
                                   vad_filter=False)
    return [(token, item.start, item.end) for seg in segments for item in (seg.words or [])
            for token in tokens(item.word)]


def match_span(words, phrase):
    target = tokens(phrase)
    if not target:
        raise ValueError("A nonempty target phrase is required")
    width = len(target)
    matches = [words[i:i + width] for i in range(len(words) - width + 1)
               if [word[0] for word in words[i:i + width]] == target]
    if len(matches) != 1:
        return {"status": "missing" if not matches else "ambiguous"}
    start, end = matches[0][0][1], matches[0][-1][2]
    if end <= start:
        return {"status": "invalid_timestamps"}
    return {"status": "located", "start": start, "end": end}


def padded_interval(audio, span, padding_ms):
    margin = Decimal(padding_ms) / 1000
    start = max(Decimal(0), Decimal(str(span["start"])) - margin)
    end = min(Decimal(audio.frames) / audio.rate, Decimal(str(span["end"])) + margin)
    precision = Decimal("0.000001")
    return tuple(format(value.quantize(precision, rounding=ROUND_DOWN), "f") for value in (start, end))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wav", type=Path)
    parser.add_argument("phrase")
    parser.add_argument("--model-dir", type=Path)
    parser.add_argument("--padding-ms", type=int, default=0, choices=range(0, 501), metavar="0..500")
    args = parser.parse_args()
    wav = read_limited(args.wav, MAX_WAV)
    audio = decode_wav(wav)
    span = match_span(timed_words(load_locator(args.model_dir), wav), args.phrase)
    if span["status"] == "located":
        span["suggested_interval"] = padded_interval(audio, span, args.padding_ms)
    print(json.dumps(span, indent=2))
    raise SystemExit(0 if span["status"] == "located" else 2)
