import unittest
import torch
from train import Privacy, Probe, pairs, split

class Checks(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)
        torch.set_num_threads(2)
        self.ids = torch.cartesian_prod(torch.arange(10),torch.arange(6),torch.arange(50))

    def test_split(self):
        tr,va,te = split(self.ids)
        self.assertEqual([len(tr),len(va),len(te)],[2400,300,300])
        self.assertEqual(torch.cat((tr,va,te)).unique().numel(),3000)
        self.assertTrue((self.ids[te,2]<5).all())

    def test_pairs(self):
        tr,va,_ = split(self.ids)
        for ix in (tr,va):
            a = self.ids[ix]
            b = a[pairs(a)]
            self.assertTrue((a[:,0]==b[:,0]).all())
            self.assertTrue((a[:,1]!=b[:,1]).all())

    def test_gradients(self):
        net = Privacy(768)
        x = torch.randn(4,12,768)
        y = net(x,torch.randint(6,(4,12)))
        self.assertEqual(y.shape,x.shape)
        (y-x).square().mean().backward()
        for p in net.parameters():
            self.assertTrue(torch.isfinite(p.grad).all())
        self.assertGreater(net.spk.weight.grad.abs().sum(),0)
        self.assertEqual(Probe(768,6)(y).shape,(4,6))

    def test_condition(self):
        net = Privacy(768).eval()
        x = torch.randn(1,12,768)
        t = torch.zeros(1,12,dtype=torch.long)
        self.assertFalse(torch.allclose(net(x,t),net(x,t+1)))
