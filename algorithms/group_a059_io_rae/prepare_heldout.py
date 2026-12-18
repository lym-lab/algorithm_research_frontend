"""Freeze a speaker-disjoint LibriSpeech test subset before running any ASR."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from urllib.parse import urlencode, urlsplit
from urllib.error import URLError
from urllib.request import urlopen
from time import sleep

import av

from audio_privacy import Audio, encode_wav
from evaluate_asr import tokens


DATASET = "openslr/librispeech_asr"
API = "https://datasets-server.huggingface.co/rows"
OFFSETS = (*range(0, 2600, 200), 2500)
PAGE_SIZE = 32
SPEAKERS = 12
CLIPS_PER_SPEAKER = 2
STOP_WORDS = set(("about after again also been before being both could does down even from have here "
                  "into just like made more most much must never only other over said same some such "
                  "than that them then there these they this those through time under upon very were "
                  "what when where which while will with would your").split())


def _read_url(url, limit):
    for attempt in range(3):
        try:
            with urlopen(url, timeout=25) as response:
                data = response.read(limit + 1)
            break
        except (TimeoutError, URLError):
            if attempt == 2:
                raise
            sleep(attempt + 1)
    if len(data) > limit:
        raise ValueError("Download exceeded the expected fixture size")
    return data


def _page(offset, config):
    query = urlencode({"dataset": DATASET, "config": config, "split": "test",
                       "offset": offset, "length": PAGE_SIZE})
    return json.loads(_read_url(f"{API}?{query}", 2 * 1024 * 1024))["rows"]


def _phrase(reference):
    words = tokens(reference)
    if not 10 <= len(words) <= 30:
        return None
    count = Counter(words)
    candidates = [i for i, (first, second) in enumerate(zip(words, words[1:]))
                  if all(w.isalpha() and len(w) >= 4 and count[w] == 1 and w not in STOP_WORDS
                         for w in (first, second))]
    if not candidates:
        return None
    index = min(candidates, key=lambda i: (abs(i + 1 - len(words) / 2), i))
    return " ".join(words[index:index + 2]), " ".join(words[:index] + words[index + 2:])


def _convert(source):
    chunks = []
    resampler = av.AudioResampler(format="s16", layout="mono", rate=16000)
    with av.open(BytesIO(source)) as container:
        for frame in container.decode(audio=0):
            if frame.sample_rate != 16000 or frame.layout.nb_channels != 1:
                raise ValueError("Expected 16 kHz mono LibriSpeech audio")
            chunks.extend(part.to_ndarray().astype("<i2", copy=False).tobytes() for part in resampler.resample(frame))
        chunks.extend(part.to_ndarray().astype("<i2", copy=False).tobytes() for part in resampler.resample(None))
    pcm = b"".join(chunks)
    if not pcm or len(pcm) % 2:
        raise ValueError("Invalid LibriSpeech PCM fixture")
    return encode_wav(Audio(16000, 1, len(pcm) // 2, pcm), pcm)


def _download_fixture(row, target, public, output):
    case = row["row"]
    case_id = case["id"]
    if not all(part.isdecimal() for part in case_id.split("-")) or case_id.count("-") != 2:
        raise ValueError("Unexpected LibriSpeech utterance identifier")
    url = case["audio"][0]["src"]
    origin = urlsplit(url)
    if origin.scheme != "https" or origin.hostname != "datasets-server.huggingface.co":
        raise ValueError("Unexpected audio source host")
    raw = _read_url(url, 2 * 1024 * 1024)
    wav = _convert(raw)
    name = case_id + ".wav"
    (output / name).write_bytes(wav)
    return {"id": case_id, "speaker": case["speaker_id"], "source_row": row["row_idx"], "file": name,
            "reference": case["text"], "phrase": target, "public_reference": public,
            "source_sha256": sha256(raw).hexdigest(), "sha256": sha256(wav).hexdigest()}


def prepare(output, calibration_manifest, config="clean", additional_manifests=()):
    excluded = {case["speaker"] for path in (calibration_manifest, *additional_manifests)
                for case in json.loads(path.read_text(encoding="utf-8"))["cases"]}
    salt = "io-rae-heldout-20261215" if config == "clean" else "io-rae-heldout-other-20261215"
    with ThreadPoolExecutor(max_workers=4) as pool:
        pages = list(pool.map(lambda offset: _page(offset, config), OFFSETS))
    by_speaker = defaultdict(list)
    seen = set()
    for row in sorted((row for page in pages for row in page), key=lambda item: item["row_idx"]):
        case = row["row"]
        speaker = case["speaker_id"]
        if speaker in excluded or case["id"] in seen:
            continue
        seen.add(case["id"])
        label = _phrase(case["text"])
        if label:
            by_speaker[speaker].append((row, *label))
    eligible = [speaker for speaker, cases in by_speaker.items() if len(cases) >= CLIPS_PER_SPEAKER]
    ranked = sorted(eligible, key=lambda speaker: sha256(f"{salt}:{speaker}".encode()).digest())
    if len(ranked) < SPEAKERS:
        raise ValueError(f"Expected {SPEAKERS} eligible speakers; found {len(ranked)}")
    selected = [item for speaker in ranked[:SPEAKERS] for item in by_speaker[speaker][:CLIPS_PER_SPEAKER]]
    output.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=4) as pool:
        futures = [pool.submit(_download_fixture, *item, output) for item in selected]
        cases = [job.result() for job in futures]
    manifest = {"dataset": DATASET, "config": config, "split": "test", "license": "CC BY 4.0",
                "license_url": "https://creativecommons.org/licenses/by/4.0/",
                "creators": ["Vassil Panayotov", "Guoguo Chen", "Daniel Povey", "Sanjeev Khudanpur"],
                "source": "https://www.openslr.org/12", "api_offsets": OFFSETS, "api_page_size": PAGE_SIZE,
                "speaker_order_salt": salt, "excluded_calibration_speakers": sorted(excluded),
                "targets": "Unique adjacent content-like words nearest transcript midpoint; selected before ASR",
                "conversion": "Downloaded fixture decoded to canonical 16 kHz mono PCM WAV with PyAV",
                "cases": cases}
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Froze {len(cases)} clips from {len({case['speaker'] for case in cases})} speakers")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--calibration-manifest", type=Path, default=Path(__file__).resolve().parent /
                        "evaluation" / "natural" / "manifest.json")
    parser.add_argument("--config", choices=("clean", "other"), default="clean")
    parser.add_argument("--exclude-manifest", type=Path, action="append", default=[])
    args = parser.parse_args()
    prepare(args.output, args.calibration_manifest, args.config, args.exclude_manifest)
