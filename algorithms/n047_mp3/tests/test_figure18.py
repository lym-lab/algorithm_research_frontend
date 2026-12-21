from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import numpy as np

from n047.figure18 import add_coordinates, assess, measure, raw_decode, receive, trial
from n047.hybrid import band_map, frame_parameters, requantize, spectra
from n047.mp3 import Bits, Granule, MP3Error, frames, read_signs
from n047.paper import calibrate, detect, protect
from n047.rebuild import pair_word, write_part
from scripts.experiment import ffmpeg

SOURCE = Path('upstream/MP3tamperdetection/classic15.mp3')


class FigureTests(unittest.TestCase):
    def test_grids_and_quantizer(self):
        for rate in (32000, 44100, 48000):
            for short, mixed in ((False, False), (True, False), (True, True)):
                order, widths, _ = band_map(rate, short, mixed)
                np.testing.assert_array_equal(np.sort(order), np.arange(576))
                self.assertEqual(widths.sum(), 576)
        q = np.arange(-8206, 8207)
        exponent = np.linspace(-22, 10, len(q))
        values = np.sign(q) * np.abs(q)**(4/3) * np.exp2(exponent)
        np.testing.assert_array_equal(requantize(values, exponent), q)

    def test_reservoir_scatter_and_linbits(self):
        data = bytearray(b'\xff\xaa\xaa\x00')
        write_part(data, SimpleNamespace(main_byte_offsets=(0, 3)), 5, '000111')
        self.assertEqual(data, b'\xf8\xaa\xaa\xe0')
        for t, x, y in [(1, 1, -1), (15, -15, 3), (16, -16, 15), (31, 8206, -17)]:
            word = pair_word(t, x, y)
            buf = int(word + '0' * (-len(word) % 8), 2).to_bytes((len(word)+7)//8, 'big')
            g = Granule(len(word), 1, 210, 0, 0, 0, (0, 0, t), (0, 0))
            sites = {}
            read_signs(Bits(buf), [g], 1, [0], sites)
            self.assertEqual([sites[0, k].value for k in (0, 1)], [x, y])

    def test_missing_sign_is_never_filled_from_key(self):
        result = assess(['1', None, '1'], {'reference_bits': '101'}, [])
        self.assertFalse(result['exact'])
        self.assertEqual(result['nc_on_available_only'], 1)
        self.assertNotIn('nc', result)
        self.assertEqual(result['status'], 'unverified')

    def test_reconstruction_on_authors_audio(self):
        raw = SOURCE.read_bytes()
        raw = raw[:next(f.end for index, f in enumerate(frames(raw)) if index == 36)]
        stage = calibrate(raw, raw)
        with self.assertRaisesRegex(MP3Error, '每帧 1 位'):
            protect(raw, stage, one_bit_per_frame=True)
        marked, key, _ = protect(raw, stage)
        add_coordinates(raw, key)
        audio = receive(marked)
        pcm = raw_decode(marked, audio)
        original = [f for f in frames(marked, region2_details=True) if not f.info]
        total = same = 0
        for i, slot, _, _, _, _, q in spectra(marked, audio, pcm):
            if 2 <= i < len(audio)-2:
                for (s, k), item in original[i].region2.items():
                    if s == slot:
                        total += 1
                        same += int(q[k] == item.value)
        self.assertGreater(total, 1000)
        self.assertGreater(same / total, 0.999)
        rebuilt, report = trial(marked, audio, pcm, key, 0)
        self.assertEqual(len(rebuilt), len(marked))
        self.assertGreater(report['physical']['nc'], 0.95)
        altered, report = trial(marked, audio, pcm, key, 10)
        self.assertNotEqual(altered, marked)
        self.assertTrue(report['side_preserved'])
        self.assertTrue(report['ffmpeg_decoded'])
        self.assertNotEqual(measure(altered, receive(altered), key)['physical']['status'], 'intact')
        verification = detect(altered, key, sync_cut=0)
        self.assertEqual(verification['reason'], 'synchronization_failed')
        self.assertTrue(verification['reconstruction']['ffmpeg_decoded'])
        self.assertNotIn('reconstruction', detect(marked, key, sync_cut=10))
        with self.assertRaises(MP3Error):
            trial(marked, audio, pcm, key, -1)

    def test_mono_and_stereo_controls(self):
        with TemporaryDirectory() as tmp:
            out = Path(tmp) / 'clip.mp3'
            for rate, channels in [(32000, 1), (44100, 2), (48000, 2)]:
                ffmpeg('-y', '-i', SOURCE, '-t', '1.4', '-ar', rate, '-ac', channels,
                       '-c:a', 'libmp3lame', '-b:a', '128k', out)
                data = out.read_bytes()
                audio = receive(data)
                params = list(frame_parameters(audio[4]))
                self.assertEqual(len(params), channels*2)
                self.assertEqual(params[-1][2], audio[4].main_bits)
                pcm = raw_decode(data, audio)
                from n047.rebuild import rebuild
                rebuilt, _ = rebuild(data, audio, pcm, 0)
                decoded = raw_decode(rebuilt, receive(rebuilt))
                # Exclude boundary coefficients with missing lookahead.
                error = (pcm-decoded)[2304:-2304]
                self.assertLess(np.linalg.norm(error), 0.01*np.linalg.norm(pcm))


if __name__ == '__main__':
    unittest.main()
