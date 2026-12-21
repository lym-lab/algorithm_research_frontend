import unittest
import torch
import sync_frame as sf
from model import dwt
from sync_eval import shift


class SyncTest(unittest.TestCase):
    def test_lag(self):
        torch.set_num_threads(2)
        p = sf.pilot(torch.device("cpu"))[0].reshape(1,1,-1)
        self.assertEqual(dwt(p)[0].abs().max().item(), 0)
        for k in [-70000,-31993,0,16000,32000,63999,70000]:
            x = shift(p,k)
            self.assertEqual(sf.estimate(x),k)
            self.assertTrue(torch.equal(x[...,sf.GUARD+k:sf.N-sf.GUARD+k],
                                        p[...,sf.GUARD:-sf.GUARD]))

    def test_length(self):
        with self.assertRaises(ValueError):
            sf.estimate(torch.zeros(1,1,499999))
