import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from uniap.score_clean import score_clean


class CleanScoringTests(unittest.TestCase):
    def test_corpus_rates_with_short_and_long_examples(self):
        scores = score_clean({"a": "Hi", "b": "one two three"}, {"b": "one two tree", "a": ""})
        self.assertEqual(scores["wer"], 2 / 4)
        self.assertEqual(scores["cer"], 3 / 13)

    def test_normalizes_whitespace_case_and_unicode(self):
        scores = score_clean({"a": "  CAFÉ   TIME "}, {"a": "cafe\u0301 time"})
        self.assertEqual((scores["wer"], scores["cer"]), (0, 0))

    def test_rejects_misaligned_ids_and_empty_reference(self):
        with self.assertRaisesRegex(ValueError, "1 missing .*1 unexpected"):
            score_clean({"a": "hello"}, {"b": "hello"})
        with self.assertRaisesRegex(ValueError, "empty normalized reference"):
            score_clean({"a": "  "}, {"a": ""})

    def test_cli_preserves_punctuation_and_detects_duplicate_ids(self):
        with tempfile.TemporaryDirectory() as temp:
            refs, hyps = (Path(temp) / f"{part}.jsonl" for part in ("refs", "hyps"))
            refs.write_text('{"id":"a","text":"a!","audio":"a.wav"}\n', encoding="utf-8")
            hyps.write_text('{"id":"a","text":"a"}\n', encoding="utf-8")
            command = [sys.executable, "-m", "uniap.score_clean",
                       "--references", str(refs), "--hypotheses", str(hyps)]
            result = subprocess.run(command, capture_output=True, text=True, check=True)
            self.assertEqual(json.loads(result.stdout)["cer"], 0.5)
            with hyps.open("a", encoding="utf-8") as out:
                out.write('{"id":"a","text":""}\n')
            failed = subprocess.run(command, capture_output=True, text=True)
            self.assertEqual(failed.returncode, 1)
            self.assertIn("duplicate id", failed.stderr)


if __name__ == "__main__":
    unittest.main()
