"""单元自测:合成信号上验证各损失的方向性与端到端可优化性。

运行:python -m tests.test_losses(项目根目录)
"""
import sys
import torch
import torch.nn as nn

sys.path.insert(0, ".")
from src.losses import mask_misguiding_loss, cross_track_loss, identity_loss  # noqa: E402
from src import dsp  # noqa: E402
from src.optimize import protect, OrpheusConfig, LossLogger  # noqa: E402


def test_mask_misguiding():
    """L_MM 应随 m_adv 靠近 m_ref 而减小。"""
    torch.manual_seed(0)
    m_ref, m_orig = torch.randn(2, 8, 10), torch.randn(2, 8, 10)
    m_a = torch.randn(2, 8, 10)
    l_far = mask_misguiding_loss(m_a, m_ref, m_orig)
    l_near = mask_misguiding_loss(m_ref + 0.01 * torch.randn_like(m_ref), m_ref, m_orig)
    assert l_near < l_far, (l_near, l_far)
    print(f"  L_MM 靠近参考:{l_far:.4f} -> {l_near:.4f} ✓")


def test_cross_track():
    """人声输出贴近原始伴奏时 L_CT 应更低。"""
    v_org = torch.randn(2, 16000)
    a_org = torch.randn(2, 16000)
    v_rand = torch.randn(2, 16000)
    l_rand = cross_track_loss(v_rand, a_org, v_org, a_org)
    l_mixed = cross_track_loss(a_org + 0.01 * torch.randn_like(a_org), a_org, v_org, a_org)
    assert l_mixed < l_rand
    print(f"  L_CT 混淆方向:{l_rand:.4f} -> {l_mixed:.4f} ✓")


def test_identity():
    """嵌入远离本人时 L_ID 的 untargeted 项应更负(总损失更低)。"""
    e_o = torch.zeros(1, 64)
    e_r = torch.ones(1, 64) * 3
    e_near = e_o + 0.1
    e_far = e_o + 2.0
    l_near = identity_loss([e_near], [e_o], [e_r], lam_id=1.0)
    l_far = identity_loss([e_far], [e_o], [e_r], lam_id=1.0)
    assert l_far < l_near, (l_near, l_far)
    print(f"  L_ID 远离本人:{l_near:.4f} -> {l_far:.4f} ✓")


def test_chroma_pitch_class():
    """440Hz(A4)单音的 chroma 峰值应在 class 9(A);261.6Hz(C4)在 class 0。"""
    sr = 44100
    t = torch.linspace(0, 1, sr)
    for freq, want in [(440.0, 9), (261.63, 0)]:
        wav = torch.sin(2 * torch.pi * freq * t).unsqueeze(0)
        c = dsp.diff_chroma(wav, sr)
        assert c.argmax(dim=1).item() == want, (freq, c)
    print("  chroma 音级定位(A4->9, C4->0) ✓")


def test_bark_threshold():
    """Θ(x) 形状应与幅度谱一致且处处为正。"""
    sr = 44100
    wav = torch.randn(1, sr)
    theta = dsp.bark_masking_threshold(wav, sr)
    assert theta.shape == dsp.stft_mag(wav).shape and (theta > 0).all()
    print(f"  Θ(x) 形状/正性 ✓ ({tuple(theta.shape)})")


def test_end_to_end():
    """玩具 surrogate/encoder 上跑通 protect(),损失应下降且扰动有界。"""

    class ToySurrogate(nn.Module):
        """把波形经 1D 卷积映射为 mask 与双 head 输出。"""

        def __init__(self):
            super().__init__()
            self.net = nn.Conv1d(1, 3, 33, padding=16)

        def forward(self, x):  # x: (B, samples)
            y = self.net(x.unsqueeze(1))
            return y[:, 0:1], (y[:, 1], y[:, 2])

    class ToyEncoder(nn.Module):
        def __init__(self, k):
            super().__init__()
            self.net = nn.Conv1d(1, k, 65, stride=32, padding=32)

        def forward(self, x):
            return self.net(x.unsqueeze(1)).mean(dim=2)

    torch.manual_seed(0)
    sr = 44100
    x = torch.randn(1, sr).cuda()
    x_r = torch.randn(1, sr).cuda()
    sur = ToySurrogate().cuda()
    encs = [ToyEncoder(16).cuda(), ToyEncoder(32).cuda()]
    cfg = OrpheusConfig(T=150, log_every=50)
    log = LossLogger()
    x_adv = protect(x, x_r, sur, encs, cfg, log)
    delta = x_adv - x
    assert delta.abs().max() <= cfg.eps + 1e-6, "扰动越界"
    first, last = log.history[0][-1], log.history[-1][-1]
    assert last < first, f"总损失未下降: {first} -> {last}"
    print(f"  端到端 protect():损失 {first:.2f} -> {last:.2f},"
          f"|δ|max={delta.abs().max():.4f} ≤ ε ✓")


if __name__ == "__main__":
    for fn in [test_mask_misguiding, test_cross_track, test_identity,
               test_chroma_pitch_class, test_bark_threshold, test_end_to_end]:
        print(fn.__name__)
        fn()
    print("\n全部单元测试通过 ✅")
