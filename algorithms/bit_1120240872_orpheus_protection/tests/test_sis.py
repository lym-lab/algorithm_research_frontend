"""SIS 指标单元测试。运行:python -m tests.test_sis"""
import sys
import torch

sys.path.insert(0, ".")
from src.metrics import SISMetric  # noqa: E402


def test_toy_backend():
    """同一音频 SIS=1;不同音频应更低。"""
    m = SISMetric(backend="toy", device="cpu")
    torch.manual_seed(0)
    a = torch.randn(2, 16000)
    same = m.sis(a, a)
    diff = m.sis(a, torch.randn(2, 16000))
    assert torch.allclose(same, torch.ones_like(same), atol=1e-5), same
    assert (diff < same).all(), (diff, same)
    print(f"  toy 后端:自相似={same[0]:.4f},异音频={diff.tolist()} ✓")


def test_real_resnetse():
    """真实 ResNetSE 后端(下载 ~65MB 权重,走 hf-mirror)。"""
    m = SISMetric(backend="resnetse", device="cuda" if torch.cuda.is_available() else "cpu")
    sr = 44100
    torch.manual_seed(0)
    t = torch.linspace(0, 3, 3 * sr)
    # 两个"伪语音"(不同基频的谐波+噪声),同人恒定 vs 变化激励
    a = torch.stack([torch.sin(2 * torch.pi * 120 * t) + 0.1 * torch.randn(len(t)),
                     torch.sin(2 * torch.pi * 120 * t) + 0.1 * torch.randn(len(t))])
    b = torch.stack([torch.sin(2 * torch.pi * 210 * t) + 0.1 * torch.randn(len(t)),
                     torch.sin(2 * torch.pi * 210 * t) + 0.1 * torch.randn(len(t))])
    same = m.sis(a, a, sr)
    cross = m.sis(a, b, sr)
    assert torch.allclose(same, torch.ones_like(same), atol=1e-4), same
    print(f"  ResNetSE 后端:自相似={same[0]:.4f},异源={cross.tolist()} ✓(异源应明显低)")


if __name__ == "__main__":
    print("test_toy_backend"); test_toy_backend()
    print("test_real_resnetse"); test_real_resnetse()
    print("\nSIS 测试通过 ✅")
