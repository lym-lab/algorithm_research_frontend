import unittest
import torch
from edit_eval import N, variants
from model import RATE


class Editing(unittest.TestCase):
    def test_flow(self):
        torch.set_num_threads(2)
        y=.18*torch.sin(torch.arange(2*N).reshape(1,1,-1)*.07)
        intro=torch.full((1,1,RATE),.02)
        samples={name:(z,k) for name,z,k in variants(y,intro)}
        self.assertEqual(len(samples),11)
        for z,k in samples.values():
            self.assertEqual(z.shape,(1,1,N))
            self.assertTrue(torch.isfinite(z).all())
        for key in ('cut22050','cut55125','cut88200'):
            z,k=samples[key]
            torch.testing.assert_close(z,y[...,-k:N-k])
        torch.testing.assert_close(samples['intro'][0][...,:RATE],intro)
        self.assertEqual(samples['edit'][1],22050)
        z=samples['edit'][0]
        torch.testing.assert_close(z[...,RATE:-17640],y[...,22050:N-17640-22050]*.25)
        self.assertEqual(float(z[...,0]),0)
        self.assertEqual(float(z[...,-1]),0)
        for key in ('mp3_96','mp3_128','mp3_192','edit_mp3'):
            src=samples['edit' if key=='edit_mp3' else 'clean'][0]
            self.assertFalse(torch.equal(samples[key][0],src))
            self.assertGreater(float(torch.cosine_similarity(samples[key][0],src,dim=-1)),.97)
