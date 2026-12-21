import unittest
import torch
import fade_frame as fade
import sync_frame as sync
from compare import transform,frame
from sync_eval import shift
from test100_eval import change


class FadeTest(unittest.TestCase):
    def test_curves(self):
        torch.set_num_threads(2)
        p=sync.pilot(torch.device('cpu'))[0].view(1,1,-1)
        for name in ('clean',*fade.PROFILES):
            for k,order in [(32000,'last'),(-37691,'first'),(0,'last')]:
                z=transform(p,k,name,order)
                ref=change(shift(p,k),name) if order=='last' else shift(change(p,name),k)
                torch.testing.assert_close(z,ref,rtol=1e-5,atol=1e-6)
                lag=sync.estimate(z)
                self.assertEqual(lag,k)
                y,profile=fade.compensate(z,lag)
                self.assertEqual(profile,name)
                torch.testing.assert_close(y,p[...,sync.GUARD:-sync.GUARD])

    def test_limits(self):
        x=torch.zeros(1,1,500000)
        with self.assertRaises(ValueError): frame(x[...,:-1])
        with self.assertRaises(ValueError): transform(x,70001,'clean','last')
        with self.assertRaises(ValueError): transform(x,0,'invalid','last')
