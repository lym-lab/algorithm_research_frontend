"""Measure fixed-alignment sensitivity without changing the baseline decoder."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
import tempfile

import numpy as np

from watermark import WatermarkPipeline
from watermark.baseline import SAMPLE_RATE, _read_wav, _write_wav
from .run import load_clips, payloads


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, nargs="+", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    clips = load_clips(args.manifest, split="test", per_speaker=1)
    pipeline = WatermarkPipeline()
    results = []
    with tempfile.TemporaryDirectory(prefix="a046-framing-") as work:
        original, marked, changed = (Path(work) / name for name in ("original.wav", "marked.wav", "shift.wav"))
        for path, clip in clips:
            source = _read_wav(path)
            _write_wav(original, source)
            for length in (8, 32):
                for index, _, seed, bits in payloads(481, clip["sample"], length, "full", 3, False):
                    try:
                        pipeline.embed(original, marked, bits)
                        audio = _read_wav(marked)
                    except ValueError as exc:
                        results.append(dict(clip, bits=length, trial=index, payload_seed=seed, payload=bits,
                                            condition="embedding", status="capacity_signal", error=str(exc)))
                        continue
                    for mode in ("crop_head", "pad_head"):
                        for milliseconds in (0, 20, 40, 100, 480, 960):
                            count = int(milliseconds * SAMPLE_RATE / 1000)
                            if mode == "crop_head":
                                processed = audio[count:]
                            else:
                                processed = np.pad(audio, (count, 0))[:len(audio)]
                            row = dict(clip, bits=length, trial=index, payload_seed=seed, payload=bits, condition=mode,
                                       shift_ms=milliseconds, signed_shift_samples=count if mode=="pad_head" else -count,
                                       before_samples=len(audio), after_samples=len(processed))
                            try:
                                _write_wav(changed, processed)
                                report = pipeline.extract(changed, length)
                            except ValueError as exc:
                                row.update(status="capacity_short",error=str(exc))
                            else:
                                recovered = report["verified_watermark"] == bits
                                row.update(status="ok" if recovered else "payload_failed", recovered=int(recovered),
                                           decoded_bits=report["watermark"], candidate_bits=report["candidate_bits"],
                                           marker=report["marker_match"], crc=report["checksum_match"])
                            results.append(row)
    fields = list(dict.fromkeys(key for row in results for key in row))
    with args.out.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(results)
    print(f"{len(results)} actual shift observations on {len(clips)} utterances.")

if __name__ == "__main__":
    main()
