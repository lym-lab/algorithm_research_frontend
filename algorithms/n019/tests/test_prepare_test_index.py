from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from n019.prepare_test_index import build_dataset


class PrepareVpcLibriTestDatasetTests(unittest.TestCase):
    def test_writes_required_vpc_metadata(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            audio_a = root / "a.wav"
            audio_b = root / "b.wav"
            audio_a.write_bytes(b"a")
            audio_b.write_bytes(b"bb")
            records = root / "records.jsonl"
            rows = [
                {
                    "id": "speaker-a-1",
                    "audio": str(audio_a),
                    "speaker": "speaker-a",
                    "gender": "f",
                    "text": "HELLO",
                    "seconds": 1.25,
                },
                {
                    "id": "speaker-b-1",
                    "audio": str(audio_b),
                    "speaker": "speaker-b",
                    "gender": "m",
                    "text": "WORLD",
                    "samples_used": 32_000,
                    "sample_rate": 16_000,
                },
            ]
            records.write_text(
                "".join(json.dumps(row) + "\n" for row in rows),
                encoding="utf-8",
            )
            output = root / "libri_test"

            summary = build_dataset(records, output)

            self.assertEqual(summary["utterances"], 2)
            self.assertEqual(summary["speakers"], 2)
            self.assertEqual(summary["audio_bytes"], 3)
            self.assertEqual(
                (output / "text").read_text(encoding="utf-8").splitlines(),
                ["speaker-a-1 HELLO", "speaker-b-1 WORLD"],
            )
            self.assertEqual(
                (output / "spk2gender").read_text(encoding="utf-8").splitlines(),
                ["speaker-a f", "speaker-b m"],
            )
            self.assertEqual(
                (output / "utt2dur").read_text(encoding="utf-8").splitlines(),
                ["speaker-a-1 1.250", "speaker-b-1 2.000"],
            )

    def test_rejects_duplicate_ids(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            audio = root / "a.wav"
            audio.write_bytes(b"a")
            records = root / "records.jsonl"
            row = {
                "id": "same-id",
                "audio": str(audio),
                "speaker": "speaker-a",
                "gender": "f",
                "text": "HELLO",
                "seconds": 1.0,
            }
            records.write_text(
                json.dumps(row) + "\n" + json.dumps(row) + "\n",
                encoding="utf-8",
            )

            with self.assertRaisesRegex(ValueError, "Duplicate utterance ID"):
                build_dataset(records, root / "output")


if __name__ == "__main__":
    unittest.main()
