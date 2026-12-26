"""
Extract VCTK audio files from a HuggingFace parquet shard into:
  <out_dir>/<speaker_id>/<utterance_id>.wav
Supports pyarrow parquet reading (fast, low memory).
"""
from __future__ import annotations

import argparse
import io
import os
from collections import defaultdict

import pyarrow.parquet as pq
import soundfile as sf


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--parquet", required=True)
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--max_per_speaker", type=int, default=15)
    parser.add_argument("--max_speakers", type=int, default=110)
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    pf = pq.ParquetFile(args.parquet)
    print("Parquet schema:", pf.schema.names)

    counts = defaultdict(int)
    saved = 0

    for batch in pf.iter_batches(batch_size=64):
        rows = batch.to_pylist()
        for idx, row in enumerate(rows):
            spk = str(row.get("speaker_id") or row.get("speaker") or row.get("client_id") or "unknown")
            if spk not in counts and len(counts) >= args.max_speakers:
                continue
            if counts[spk] >= args.max_per_speaker:
                continue

            audio = row.get("audio")
            if not isinstance(audio, dict):
                continue

            spk_dir = os.path.join(args.out_dir, spk)
            os.makedirs(spk_dir, exist_ok=True)

            utt_name = row.get("file") or row.get("id") or f"{spk}_{counts[spk]:03d}.wav"
            utt_base = os.path.splitext(os.path.basename(str(utt_name)))[0]
            out_path = os.path.join(spk_dir, f"{utt_base}.wav")

            if audio.get("bytes") is not None:
                data, sr = sf.read(io.BytesIO(audio["bytes"]))
                sf.write(out_path, data, sr)
            elif audio.get("array") is not None:
                sr = int(audio.get("sampling_rate", 16000))
                sf.write(out_path, audio["array"], sr)
            else:
                continue

            counts[spk] += 1
            saved += 1

    print(f"Done! Extracted {saved} wav files across {len(counts)} speakers into {args.out_dir}")
    for spk in sorted(counts.keys())[:15]:
        print(f"  {spk}: {counts[spk]} files")


if __name__ == "__main__":
    main()
