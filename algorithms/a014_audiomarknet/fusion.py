"""Compact dual-prototype spread-spectrum extension for registered 16-bit codes."""
import torch
from torch.nn import functional as F

SR = 16000
PERIOD = 1600


def carriers(prototypes, low, high, seed=104):
    """Interleave independent phase projections from paired decoder activations."""
    g = torch.Generator().manual_seed(seed)
    phase = torch.zeros(11, PERIOD//2+1, dtype=torch.complex64)
    for branch in range(2):
        h = prototypes[:, branch].double()
        h = F.normalize(h-h.mean(0), dim=1)
        bins = torch.arange(low+branch,high,2)
        p = h @ torch.randn(h.size(1),len(bins)*2,generator=g,dtype=h.dtype)
        z = torch.view_as_complex(p.reshape(11,-1,2))
        phase[:,bins] = (z/z.abs().clamp_min(1e-12)).to(phase.dtype)
    raw = torch.fft.irfft(phase)
    return raw/raw.square().mean(-1, keepdim=True).sqrt()


class Fusion(torch.nn.Module):
    def __init__(self, state):
        super().__init__()
        self.config = state["config"]
        self.epoch = None
        self.register_buffer("codes",state["codes"][:11].bool())
        self.register_buffer("waves",state["waves"])
        lo,hi = self.config["band"]
        p = torch.fft.rfft(self.waves)
        bins = torch.arange(lo,hi)
        bank = (p[:,bins]/p[:,bins].abs().clamp_min(1e-7)).conj()
        self.register_buffer("bank",bank)
        # Slight taper limits leakage from the low-frequency speech band.
        w = torch.ones(PERIOD)
        w[:80] = torch.hann_window(160)[:80]
        w[-80:] = w[:80].flip(0)
        self.register_buffer("window",w)

    def embed(self, blocks, ids, strong=False):
        # Smooth the strength over 20 ms cells and leave digital silence untouched.
        cells = blocks.reshape(len(blocks),50,-1)
        levels = cells.square().mean(2).sqrt()
        floor = .5 if strong else self.config.get("floor",0.)
        if floor:
            # Keep a fraction of the energy across pauses within the same
            # second, with no addition in a completely silent second.
            levels = ((1-floor)*levels.square()+floor*levels.square().mean(1,keepdim=True)).sqrt()
        env = F.interpolate(levels[:,None], size=SR, mode="linear",align_corners=False)[:,0]
        noise = self.waves[ids].repeat(1,10)*env
        factor = 10**(-(36 if strong else self.config["snr"])/20)
        return (blocks+factor*noise).clamp(-1,1)

    def scores(self, blocks, weighted=False):
        # A shift produces the same delay in both interleaved frequency banks.
        # Aggregate phase over frames, then search the common delay by FFT.
        lo,hi = self.config["band"]
        x = blocks.reshape(-1,10,PERIOD)
        z = torch.fft.rfft(x*self.window)[:,:,lo:hi]
        unit = z/z.abs().clamp_min(1e-7)
        if weighted:
            # Estimate the local carrier magnitude from the speech envelope.
            # Suppress bins dominated by the host as well as erased bands.
            scale = x.square().mean(-1,keepdim=True).sqrt().clamp_min(1e-7)
            ratio = z.abs()/scale
            unit = unit * (ratio / (.32 + ratio.square()))
        folded = unit.sum(1)
        product = folded[:,None,:]*self.bank
        cross = torch.fft.irfft(F.pad(product,(lo,0)),n=PERIOD,norm="forward")
        scale = (folded.abs().square().sum(1)*(hi-lo)).sqrt().clamp_min(1e-5)
        combined, lag = cross.max(-1)
        # At half a period the two banks change relative sign. Use this to
        # recover the weaker branch's contribution without an extra FFT.
        diff = cross.gather(2,((lag+PERIOD//2)%PERIOD).unsqueeze(-1)).squeeze(-1).abs()
        return (combined-self.config["balance"]*diff)/(2*scale[:,None])

    def decide(self,scores):
        top,ids = scores.topk(2,dim=1)
        ok = (top[:,0]>=self.config["threshold"]) & (top[:,0]-top[:,1]>=self.config["margin"])
        return torch.where(ok,ids[:,0],-1)

    def fallback(self,b):
        result = self.decide(self.scores(b,True))
        # Search a fixed, symmetric list only on rejected blocks. Require
        # stronger evidence when comparing multiple resampling hypotheses.
        if self.config.get("speed"):
            todo = (result<0).nonzero().flatten()
            if len(todo):
                part = b[todo]
                timeline = torch.arange(SR, device=b.device)-SR//2
                scores = []
                for speed in self.config["speed"]:
                    pos = (timeline/speed+SR//2).clamp(0,SR-1)
                    i = pos.long()
                    aligned = part[:,i].lerp(part[:,(i+1).clamp_max(SR-1)],pos-i)
                    scores.append(self.scores(aligned,True))
                best = torch.stack(scores).amax(0)
                result[todo] = torch.where(best.amax(1)>=self.config["speed_threshold"],
                                           self.decide(best),-1)
        return result

    def decode(self,blocks):
        out = []
        for b in blocks.split(64):
            b = b.to(self.bank.device)
            pred = self.decide(self.scores(b))
            if self.config.get("adaptive"):
                todo = (pred<0).nonzero().flatten()
                if len(todo):
                    pred[todo] = self.fallback(b[todo])
            out.append(pred)
        return torch.cat(out)

    def inference(self,x,pool,benign_wm_included=False):
        if benign_wm_included or not torch.equal(pool.bool(),self.codes):
            raise ValueError("融合版仅支持项目内的 11 个注册码")
        b = torch.as_tensor(x,device=self.bank.device,dtype=torch.float32)
        return self.decode(F.pad(b,(0,(-b.numel())%SR)).reshape(-1,SR))

    def encode_file(self,x,code,strong=False):
        b = torch.as_tensor(x,device=self.bank.device,dtype=torch.float32)
        blocks = F.pad(b,(0,(-b.numel())%SR)).reshape(-1,SR)
        ids = torch.full((len(blocks),),code,device=b.device,dtype=torch.long)
        return self.embed(blocks,ids,strong).flatten()[:len(x)].cpu().numpy()
