"""Tests use synthetic fixtures only; they do not measure A076 robustness."""
import tempfile
import unittest
import wave
import json
import subprocess
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from run_attacks import assess, crop_wav, read_bits, bit_errors, wav_info


class HarnessTests(unittest.TestCase):
    def test_truncated_audio_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'truncated.wav'
            with wave.open(str(path), 'wb') as w:
                w.setparams((1, 2, 44100, 0, 'NONE', 'not compressed'))
                w.writeframes(b'\0\0' * 100)
            path.write_bytes(path.read_bytes()[:-4])
            with self.assertRaisesRegex(ValueError, 'truncated'):
                wav_info(path)

    def test_ber_exact_and_incomplete(self):
        self.assertEqual(bit_errors('0' * 4096, '0' * 4096), (0, 0))
        self.assertEqual(bit_errors('1' + '0' * 4095, '0' * 4096), (1, 1 / 4096))
        self.assertEqual(bit_errors('1' * 4096, '0' * 4096), (4096, 1))
        with self.assertRaises(ValueError):
            bit_errors('0' * 4095, '0' * 4096)

    def test_dry_run_uses_no_adapter_or_codec(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with wave.open(str(root / 'audio.wav'), 'wb') as w:
                w.setparams((1, 2, 44100, 0, 'NONE', 'not compressed'))
                w.writeframes(b'\0\0' * 100)
            (root / 'key').write_text('fixture', encoding='utf-8')
            (root / 'bits').write_text('0' * 4096, encoding='utf-8')
            cfg = {'samples': [{'id': 'fixture', 'reference': 'audio.wav', 'marked': 'audio.wav',
                                'key': 'key', 'watermark_bits': 'bits'}],
                   'crops': [{'id': 'fixture_crop', 'start_sample': 10, 'end_sample': 90}],
                   'conditions': ['baseline', 'mp3_128']}
            (root / 'config.json').write_text(json.dumps(cfg), encoding='utf-8')
            p = subprocess.run([sys.executable, str(Path(__file__).resolve().parents[1] / 'scripts/run_attacks.py'),
                                '--config', str(root / 'config.json'), '--dry-run'], capture_output=True, text=True)
            self.assertEqual(p.returncode, 0, p.stderr)
            self.assertIn('2 Extract calls', p.stdout)
            self.assertFalse((root / 'runs').exists())

    def test_crop_preserves_exact_samples(self):
        with tempfile.TemporaryDirectory() as tmp:
            src, dst = Path(tmp) / 'src.wav', Path(tmp) / 'dst.wav'
            payload = b''.join(i.to_bytes(2, 'little', signed=True) for i in range(20))
            with wave.open(str(src), 'wb') as w:
                w.setparams((1, 2, 44100, 0, 'NONE', 'not compressed'))
                w.writeframes(payload)
            crop_wav(src, dst, 3, 9)
            with wave.open(str(dst), 'rb') as w:
                self.assertEqual(w.getnframes(), 6)
                self.assertEqual(w.readframes(6), payload[6:18])
            with self.assertRaises(ValueError):
                crop_wav(src, dst, 0, 21)

    def test_location_and_recovery_are_independent(self):
        result = assess({'bits': '0' * 4096, 'located_start_sample': 107}, 100, 2)
        self.assertEqual(result['status'], 'ok')
        self.assertFalse(result['location_success'])
        self.assertEqual(result['location_error_samples'], 7)

    def test_missing_location_is_unknown(self):
        self.assertIsNone(assess({'bits': '1' * 4096}, 100, 0)['location_success'])

    def test_incomplete_recovery_is_failure(self):
        self.assertEqual(assess({'bits': '01'}, 0, 0)['status'], 'extraction_failed')
        self.assertEqual(assess({'bits': None}, 0, 0)['status'], 'extraction_failed')
        with self.assertRaises(ValueError):
            assess({'bits': 'invalid'}, 0, 0)

    def test_watermark_validation(self):
        with tempfile.TemporaryDirectory() as tmp:
            file = Path(tmp) / 'bits.txt'
            file.write_text(('01' * 2048) + '\n', encoding='utf-8')
            self.assertEqual(len(read_bits(file)), 4096)
            file.write_text('01', encoding='utf-8')
            with self.assertRaises(ValueError):
                read_bits(file)


if __name__ == '__main__':
    unittest.main()
