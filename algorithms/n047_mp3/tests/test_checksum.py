from pathlib import Path
from types import SimpleNamespace
import unittest

from n047.checksum import embed, inspect, parity, possible_originals
from n047.figure18 import receive
from n047.mp3 import frames
from n047.paper import calibrate, decode_features, encode_features
from scripts.octave_compare import matlab_offsets
from scripts.octave_payload import offset_codes
from scripts.table4 import score


class ReproductionTests(unittest.TestCase):
    def test_matlab_reservoir_coordinates(self):
        def frame(byte, back):
            return SimpleNamespace(offset=byte,end=byte+417,channels=2,main_data_begin=back,
                                   main=bytes(381+back))
        # Two header deletions are reflected in the final zero-reservoir frame.
        audio = [frame(0,0),frame(417,5),frame(834,10),frame(1251,0)]
        positions = matlab_offsets(audio)
        self.assertEqual(positions, [1+8*b for b in (36,412,788,1215)])
        codes = offset_codes(positions)
        self.assertEqual(decode_features(encode_features(positions,codes),codes,4),positions)

    def test_ambiguity_and_bounds(self):
        self.assertEqual(possible_originals(3,1,1), {2,4})
        self.assertEqual(possible_originals(511,0,1),{511})
        self.assertEqual(possible_originals(0,1,0),set())
        for source in range(512):
            for y in (0,17,123,511):
                self.assertIn(source,possible_originals(y,abs(source-y),parity(source)))

    def test_one_bit_per_logical_frame_and_missing(self):
        data = Path('upstream/MP3tamperdetection/classic15.mp3').read_bytes()
        data = data[:next(f.end for i,f in enumerate(frames(data)) if i == 35)]
        marked, key = embed(data,calibrate(data,data))
        sites = key['spectral_sites']
        self.assertEqual(len(sites),len({i for i,_,_ in sites}))
        self.assertNotIn('reference_bits',key)
        audio = receive(marked)
        self.assertEqual(inspect(audio,key,recoded=False)['incompatible'],0)
        self.assertEqual(inspect(audio[:-1],key,recoded=True)['status'],'unverified')
        frame,slot,line = sites[0]
        audio[frame].long_signs[slot,line] ^= 1
        self.assertEqual(inspect(audio,key,recoded=False)['incompatible'],1)
        del audio[frame].long_signs[slot,line]
        r = inspect(audio,key,recoded=False)
        self.assertEqual((r['missing'],r['status']),(1,'unverified'))

    def test_table5_semantics(self):
        t = 1152/44100
        result = score((0,2*t),[dict(start_s=t,end_s=4*t)])
        self.assertEqual((result['paper_tn'],result['paper_fp'],result['paper_fn']),(1,1,2))
        self.assertEqual(result['paper_tnr'],.5)
        self.assertEqual(result['paper_fnr'],2/3)
        self.assertEqual(result['frame_iou'],.25)
        self.assertIsNone(score((0,t),[])['paper_fnr'])
