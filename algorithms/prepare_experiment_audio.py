"""Prepare the five A053 music inputs and compare them with the archived references."""

import argparse
from hashlib import file_digest, sha256
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import wave


_CATALOG = Path(__file__).with_name("five_music_sources.json")
_SAMPLE_RATE = 44_100


def _prepare_track(track, source, destination):
    with source.open("rb") as stream:
        source_hash = file_digest(stream, "sha256").hexdigest()
    # Input seeking reproduces the archived MP3 crop, especially at 0.52 seconds.
    subprocess.run(
        [
            "ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error",
            "-ss", str(track["clip_start_seconds"]), "-i", str(source.resolve()),
            "-t", str(track["clip_duration_seconds"]), "-map", "0:a:0", "-map_metadata", "-1",
            "-ar", str(_SAMPLE_RATE), "-ac", "1", "-c:a", "pcm_s16le", str(destination),
        ],
        check=True,
    )

    expected_frames = _SAMPLE_RATE * track["clip_duration_seconds"]
    with wave.open(str(destination), "rb") as wav:
        if (wav.getframerate(), wav.getnchannels(), wav.getsampwidth(), wav.getnframes()) != (
            _SAMPLE_RATE, 1, 2, expected_frames
        ):
            raise ValueError(f"{source.name}: expected a full {track['clip_duration_seconds']}-second PCM16 clip")
        pcm_hash = sha256(wav.readframes(expected_frames)).hexdigest()
    with destination.open("rb") as stream:
        wav_hash = file_digest(stream, "sha256").hexdigest()

    return {
        "source_file": source.name,
        "wav": destination.name,
        "clip_start_seconds": track["clip_start_seconds"],
        "clip_duration_seconds": track["clip_duration_seconds"],
        "source_sha256": source_hash,
        "source_matches_reference": source_hash == track["source_sha256"],
        "wav_sha256": wav_hash,
        "wav_matches_reference": wav_hash == track["clip_sha256"],
        "pcm_sha256": pcm_hash,
        "pcm_matches_reference": pcm_hash == track["pcm_sha256"],
    }


def main():
    tracks = json.loads(_CATALOG.read_text(encoding="utf-8"))
    parser = argparse.ArgumentParser(description=__doc__)
    for track in tracks:
        parser.add_argument(f"--{track['id']}", type=Path, required=True, help=track["title"])
    parser.add_argument("--output", type=Path, required=True, help="new output directory")
    args = parser.parse_args()
    inputs = [(track, getattr(args, track["id"])) for track in tracks]
    for _, source in inputs:
        if not source.is_file():
            parser.error(f"audio file not found: {source}")
    if args.output.exists():
        parser.error(f"output directory already exists: {args.output}")

    try:
        ffmpeg_version = subprocess.run(
            ["ffmpeg", "-version"], check=True, capture_output=True, text=True,
            encoding="utf-8", errors="replace",
        ).stdout.splitlines()[0]
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=args.output.parent) as scratch:
            prepared = Path(scratch) / "prepared"
            prepared.mkdir()
            report = {
                "ffmpeg": ffmpeg_version,
                "tracks": [_prepare_track(track, source, prepared / track["wav"]) for track, source in inputs],
            }
            (prepared / "preparation.json").write_text(
                json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8",
            )
            prepared.rename(args.output)
    except (OSError, ValueError, wave.Error, subprocess.CalledProcessError) as exc:
        parser.exit(1, f"{exc}\n")

    for track in report["tracks"]:
        print(
            f"{track['wav']}: source match={track['source_matches_reference']}, "
            f"WAV match={track['wav_matches_reference']}, PCM match={track['pcm_matches_reference']}"
        )
    print(f"Report: {args.output / 'preparation.json'}")


if __name__ == "__main__":
    main()
