"""Fetch a deterministic speaker-balanced AISHELL-1 test subset."""

from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
import json
from pathlib import Path
import re
from urllib.parse import urlencode
from urllib.request import urlopen


DATASET = "TwinkStart/AISHELL-1"
ENDPOINT = "https://datasets-server.huggingface.co/rows"
DESTINATION = Path(__file__).resolve().parents[1] / "outputs" / "aishell-test-subset"
OFFSETS = range(0, 7176, 170)
PER_SPEAKER = 3


def fetch(url):
    for attempt in range(3):
        try:
            with urlopen(url, timeout=30) as response:
                return response.read()
        except OSError:
            if attempt == 2:
                raise


def read_rows(offset):
    query = urlencode(dict(dataset=DATASET, config="default", split="test", offset=offset, length=6))
    return json.loads(fetch(f"{ENDPOINT}?{query}"))["rows"]


def save_audio(entry):
    row = entry["row"]
    name = row["name"]
    audio = fetch(row["audio"][0]["src"])
    if audio[:4] != b"RIFF" or audio[8:12] != b"WAVE":
        raise ValueError(f"Unexpected audio encoding for {name}")
    path = DESTINATION / f"{name}.wav"
    path.write_bytes(audio)
    return dict(utterance=name, speaker=re.search(r"S\d{4}", name).group(),
                row_index=entry["row_idx"], sha256=hashlib.sha256(audio).hexdigest())


def main():
    DESTINATION.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=5) as pool:
        groups = {}
        for rows in pool.map(read_rows, OFFSETS):
            for entry in rows:
                name = entry["row"]["name"]
                speaker = re.search(r"S\d{4}", name).group()
                groups.setdefault(speaker, {})[name] = entry
        subset = [groups[speaker][name] for speaker in sorted(groups)
                  if len(groups[speaker]) >= PER_SPEAKER
                  for name in sorted(groups[speaker])[:PER_SPEAKER]]
        if len(subset) < 30:
            raise RuntimeError("Test subset did not meet the minimum of 30 utterances")
        rows = list(pool.map(save_audio, subset))
    with (DESTINATION / "manifest.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"{len(rows)} utterances, {len({row['speaker'] for row in rows})} speakers")


if __name__ == "__main__":
    main()
