import torch
import torch.nn as nn

SR = 16000
N_FFT = 1022   # 512个频点
HOP = 511
N_FRAMES = 64
SEG_LEN = HOP * (N_FRAMES - 1)   # 约2s
N_BITS = 512


def sqrt_hann(n, device=None):
    return torch.hann_window(n, periodic=True, device=device).sqrt()


def stft(x):
    X = torch.stft(x, N_FFT, HOP, N_FFT, window=sqrt_hann(N_FFT, x.device),
                   center=True, return_complex=True)
    X = X.transpose(1, 2)
    return torch.stack([X.real, X.imag], 1)


def istft(S, length=SEG_LEN):
    X = torch.complex(S[:, 0], S[:, 1]).transpose(1, 2)
    return torch.istft(X, N_FFT, HOP, N_FFT, window=sqrt_hann(N_FFT, S.device),
                       center=True, length=length)


class Down(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(cin, cout, 5, 2, 2),
            nn.BatchNorm2d(cout),
            nn.LeakyReLU(0.2))

    def forward(self, x):
        return self.net(x)


class Up(nn.Module):
    def __init__(self, cin, cout, drop=False):
        super().__init__()
        layers = [nn.ConvTranspose2d(cin, cout, 4, 2, 1), nn.BatchNorm2d(cout), nn.ReLU()]
        if drop:
            layers.append(nn.Dropout(0.5))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


class Embedder(nn.Module):
    def __init__(self, n_bits=N_BITS, dropout=True):
        super().__init__()
        self.inp = nn.Sequential(nn.Conv2d(2, 8, 3, 1, 1), nn.ReLU())
        ch = [8, 16, 32, 64, 128, 256]
        self.downs = nn.ModuleList([Down(ch[i], ch[i + 1]) for i in range(5)])
        self.mid = nn.Conv2d(256 + n_bits, 256, 3, 1, 1)
        self.ups = nn.ModuleList([
            Up(256, 128, dropout),
            Up(256, 64, dropout),
            Up(128, 32, dropout),
            Up(64, 16),
            Up(32, 8),
        ])
        self.out = nn.Conv2d(16, 2, 3, 1, 1)

    def forward(self, S, msg):
        h = self.inp(S)
        skips = [h]
        for d in self.downs:
            h = d(h)
            skips.append(h)
        m = msg[:, :, None, None].expand(-1, -1, h.shape[2], h.shape[3])
        h = self.mid(torch.cat([h, m], 1))
        for i, u in enumerate(self.ups):
            if i > 0:
                h = torch.cat([h, skips[-1 - i]], 1)
            h = u(h)
        h = torch.cat([h, skips[0]], 1)
        return self.out(h)


class Detector(nn.Module):
    def __init__(self, n_bits=N_BITS):
        super().__init__()
        cfg = [(2, 32, 2), (32, 32, 2), (32, 64, (1, 2)), (64, 64, (1, 2)),
               (64, 128, (1, 2)), (128, 128, (1, 2))]
        layers = []
        for cin, cout, s in cfg:
            layers += [nn.Conv2d(cin, cout, 5, s, 2), nn.BatchNorm2d(cout), nn.LeakyReLU(0.2)]
        self.conv = nn.Sequential(*layers)
        self.fc = nn.Linear(128 * 16 * 8, n_bits)

    def forward(self, S):
        h = self.conv(S)
        return self.fc(h.flatten(1))


def rms(x):
    return x.pow(2).mean(-1, keepdim=True).sqrt() + 1e-5


class WMSystem(nn.Module):
    def __init__(self, dropout=True):
        super().__init__()
        self.emb = Embedder(dropout=dropout)
        self.det = Detector()

    def embed(self, x, msg):
        g = rms(x)
        S = stft(x / g)
        S_hat = self.emb(S, msg * 2 - 1)
        y = istft(S_hat, x.shape[-1]) * g
        return y, S, S_hat

    def detect(self, y):
        return self.det(stft(y / rms(y)))
