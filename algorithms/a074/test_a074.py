import tempfile
from pathlib import Path
import unittest
import torch
import soundfile as sf
from audio_data import synth, read, message, metrics
from audio import process, parse_bits, bitstring
from model import Watermark, dwt, idwt, distortion
from train import update


class Checks(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        torch.manual_seed(74)
        self.x = synth(2, 4000, "cpu")
        self.m = message(2, "cpu")
        self.net = Watermark()

    def test_wavelet(self):
        x = self.x
        torch.testing.assert_close(idwt(*dwt(x)), x)
        y = self.net.embed(x, self.m)
        torch.testing.assert_close(dwt(x)[1], dwt(y)[1])
        self.assertEqual(self.net.extract(y).shape, (2,100))

    def test_file(self):
        with tempfile.TemporaryDirectory() as t:
            file = Path(t)/"test.wav"
            x = self.x[:1,:,:3801]
            y = process(self.net, 2000, x, self.m[:1])
            sf.write(str(file), y.flatten().numpy(), 44100, subtype="PCM_16")
            self.assertEqual(read(file).shape, x.shape)
            self.assertEqual(process(self.net, 2000, read(file)).shape, (1,100))

    def test_message(self):
        bits = "10"*50
        self.assertEqual(bitstring(parse_bits(bits,"cpu")), bits)
        with self.assertRaises(ValueError):
            parse_bits("101", "cpu")
        self.assertEqual(metrics(self.x,self.x,self.m,-self.m)["acc_pct"],0.)

    def test_noise(self):
        for name in ["clean","reverb","bandpass","echo","median","fade","shift",
                     "lowpass","volume","gaussian","environment","resample"]:
            y = distortion(self.x, name, 20, self.x.flip(-1))
            self.assertEqual(y.shape, self.x.shape)
            self.assertTrue(y.isfinite().all())
        z = distortion(self.x, "gaussian", 20)
        self.assertAlmostEqual(metrics(self.x,z,self.m,self.m)["snr_db"],20,places=4)

    def test_backprop(self):
        net = self.net
        opt = torch.optim.Adam([*net.encoder.parameters(), *net.decoder.parameters()],lr=1e-4)
        adv = torch.optim.Adam(net.adversary.parameters(),lr=1e-4)
        for noise in ("reverb","gaussian","bandpass"):
            params = [next(m.parameters()) for m in (net.encoder,net.decoder,net.adversary)]
            old = [t.detach().clone() for t in params]
            update(net, self.x, self.m, opt, adv, noise, True)
            for a,b in zip(old,params):
                self.assertFalse(torch.equal(a,b))


if __name__ == "__main__":
    unittest.main()
