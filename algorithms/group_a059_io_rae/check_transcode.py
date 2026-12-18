"""Check recovery from a protected waveform after an MP3 round trip."""

import argparse
from io import BytesIO
import json
from pathlib import Path

import av

from audio_privacy import Audio, decode_wav, encode_wav, protect, recover


ROOT = Path(__file__).resolve().parent
TEST_PASSWORD = "transcode-fixture-only-2026"


def mp3_round_trip(wav):
    audio = decode_wav(wav)
    encoded = BytesIO()
    with av.open(BytesIO(wav)) as source, av.open(encoded, mode="w", format="mp3") as sink:
        stream = sink.add_stream("libmp3lame", rate=audio.rate)
        stream.layout = "mono"
        stream.bit_rate = 64000
        for frame in source.decode(audio=0):
            for packet in stream.encode(frame):
                sink.mux(packet)
        for packet in stream.encode(None):
            sink.mux(packet)
    encoded.seek(0)
    resampler = av.AudioResampler(format="s16", layout="mono", rate=audio.rate)
    chunks = []
    with av.open(encoded, format="mp3") as source:
        for frame in source.decode(audio=0):
            chunks.extend(part.to_ndarray().tobytes() for part in resampler.resample(frame))
        chunks.extend(part.to_ndarray().tobytes() for part in resampler.resample(None))
    pcm = b"".join(chunks)
    return encode_wav(Audio(audio.rate, 1, len(pcm) // 2, pcm), pcm)


def run():
    corpus = ROOT / "evaluation" / "corpus"
    cases = json.loads((corpus / "manifest.json").read_text(encoding="utf-8"))["cases"]
    outcomes = []
    for case in cases:
        original = (corpus / case["file"]).read_bytes()
        protected, package = protect(original, case["start"], case["end"], TEST_PASSWORD)
        assert recover(protected, package, TEST_PASSWORD) == original
        transcoded = mp3_round_trip(protected)
        assert transcoded != protected
        decode_wav(transcoded)
        try:
            recover(transcoded, package, TEST_PASSWORD)
        except ValueError as exc:
            outcomes.append({"case": case["id"], "original_protected_wav_recovers": True,
                             "transcoded_wav_authentication_rejected": True, "reason": str(exc)})
        else:
            raise AssertionError(f"Transcoded file was unexpectedly accepted for {case['id']}")
    return {"conversion": "PCM WAV -> MP3 (libmp3lame, 64 kb/s target) -> PCM WAV",
            "pyav": av.__version__, "cases": outcomes}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="Optional path for the JSON report")
    args = parser.parse_args()
    result = json.dumps(run(), indent=2, ensure_ascii=False) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(result, encoding="utf-8")
    print(result, end="")
