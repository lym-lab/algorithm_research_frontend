"""Validate local PCM WAV/transcript manifests before model integration."""

import argparse
import json
from pathlib import Path
import wave


def validate_manifests(paths, sample_rate=16000):
    """Paths in each JSONL are relative to that manifest, never to the cwd.

    Schema: {"id": str, "audio": str, "text": str, "speaker": str}.
    Speaker is optional; repeated speakers across splits are reported.
    """
    seen_ids, seen_audio, speakers, summary = {}, {}, {}, {}
    for split, manifest in paths.items():
        manifest = Path(manifest).resolve()
        count, seconds = 0, 0.0
        for line_number, line in enumerate(manifest.read_text().splitlines(), 1):
            if not line.strip():
                continue
            label = f"{manifest}:{line_number}"
            row = json.loads(line)
            for key in ("id", "audio", "text"):
                if not isinstance(row.get(key), str) or not row[key].strip():
                    raise ValueError(f"{label}: {key} must be a nonempty string")
            audio = (manifest.parent / row["audio"]).resolve()
            if row["id"] in seen_ids:
                raise ValueError(f"{label}: duplicate id {row['id']!r}")
            if audio in seen_audio:
                raise ValueError(f"{label}: reused audio from {seen_audio[audio]}")
            seen_ids[row["id"]], seen_audio[audio] = split, split
            with wave.open(str(audio), "rb") as wav:
                if (wav.getnchannels(), wav.getsampwidth(), wav.getframerate(), wav.getcomptype()) != (1, 2, sample_rate, "NONE"):
                    raise ValueError(f"{label}: expected mono PCM16 WAV at {sample_rate} Hz")
                frames = wav.getnframes()
                if frames == 0 or len(wav.readframes(frames)) != frames * 2:
                    raise ValueError(f"{label}: empty or truncated WAV")
                seconds += frames / sample_rate
            speaker = row.get("speaker")
            if speaker is not None:
                if not isinstance(speaker, str) or not speaker.strip():
                    raise ValueError(f"{label}: invalid speaker")
                speakers.setdefault(speaker, set()).add(split)
            count += 1
        if count == 0:
            raise ValueError(f"{manifest}: empty manifest")
        summary[split] = {"samples": count, "seconds": seconds}
    return {"splits": summary, "shared_speakers": sorted(s for s, splits in speakers.items() if len(splits) > 1)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for split in ("train", "validation", "test"):
        parser.add_argument(f"--{split}", type=Path)
    parser.add_argument("--sample-rate", type=int, default=16000)
    args = parser.parse_args()
    paths = {s: getattr(args, s) for s in ("train", "validation", "test") if getattr(args, s)}
    if not paths:
        parser.error("provide at least one manifest")
    try:
        print(json.dumps(validate_manifests(paths, args.sample_rate), indent=2))
    except (ValueError, OSError, wave.Error, EOFError) as exc:
        parser.exit(1, f"Manifest validation failed: {exc}\n")


if __name__ == "__main__":
    main()
