from pathlib import Path
import unittest

from n047.mp3 import frames
from n047.paper import (
    calibrate, canonical_codes, compare_frames, decode_features, detect, encode_features, huffman_lengths, protect,
)


class PaperTests(unittest.TestCase):
    def test_huffman_roundtrip(self):
        for source in ([0] * 14, [0, 1, 11, 510, 11, 511, 0, 11]):
            codes = canonical_codes(huffman_lengths(source))
            self.assertEqual(decode_features(encode_features(source, codes), codes, len(source)), source)

    def test_calibrated_threshold_rule(self):
        result = compare_frames([7, 8, 6], [5, 9, 1, 2], [2, 1, 2], 44100)
        self.assertEqual(result['doubly_compressed_frames'], 2)
        self.assertEqual(result['unclassified_candidate_frames'], 1)
        self.assertEqual(result['intervals'][0]['frame_start'], 2)

    def test_huffman_sign_write_preserves_mpeg_side_information(self):
        source = Path('upstream/MP3tamperdetection/classic15.mp3').read_bytes()
        end = next(frame.end for index, frame in enumerate(frames(source)) if index == 35)
        source = source[:end]
        stage = calibrate(source, source)
        output, key, details = protect(source, stage)
        self.assertGreater(details['payload_bits'], 0)
        self.assertEqual(len(source), len(output))
        expected = [(frame.offset, frame.end, frame.side) for frame in frames(source)]
        actual = [(frame.offset, frame.end, frame.side) for frame in frames(output)]
        self.assertEqual(actual, expected)
        self.assertEqual(detect(output, key)['status'], 'intact')
        self.assertEqual(detect(output, key)['ber'], 0)


if __name__ == '__main__':
    unittest.main()
