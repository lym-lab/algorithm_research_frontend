"""Offline tests using only the submitted samples."""
import json
from pathlib import Path
import unittest
from server import process

ROOT = Path(__file__).resolve().parents[2] / 'public'
CONFIG = json.loads((ROOT / 'methods/lwt_v3_audio.json').read_text(encoding='utf8'))
EXAMPLE = CONFIG['examples'][0]
SOURCE = (ROOT / EXAMPLE['input']['src']).read_bytes()
MARKED = (ROOT / EXAMPLE['output']['src']).read_bytes()


class AdapterTest(unittest.TestCase):
    def test_roundtrip(self):
        _, outputs = process(SOURCE, EXAMPLE['parameters'])
        self.assertEqual(outputs[0][-1], MARKED)
        self.assertEqual(json.loads(outputs[1][-1])['ber_percent'], 0)
        _, reports = process(MARKED, dict(action='extract', message='ignored', sync=False))
        self.assertEqual(json.loads(reports[0][-1])['text'], EXAMPLE['parameters']['message'])

    def test_reject(self):
        for data, params in [(SOURCE, dict(action='extract')), (b'bad', EXAMPLE['parameters']),
                             (SOURCE, dict(action='embed', message='音' * 8)),
                             (MARKED, dict(action='extract', sync='false'))]:
            with self.subTest(params=params), self.assertRaises(ValueError):
                process(data, params)


if __name__ == '__main__':
    unittest.main()
