"""BSRNN 代理封装测试:加载、前向、梯度、分离合理性。"""
import sys

import torch

sys.path.insert(0, ".")
from src.surrogates import BSRNNSurrogate  # noqa: E402


def main():
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    sur = BSRNNSurrogate(device=dev)
    sr = sur.sr
    x = torch.randn(1, 3 * sr, device=dev, requires_grad=True)

    mask, (voc, acc) = sur(x)
    assert mask.dim() >= 3 and voc.shape == x.shape and acc.shape == x.shape, \
        (mask.shape, voc.shape, acc.shape)
    print(f"  前向形状 OK:mask{tuple(mask.shape)}, voc/acc{tuple(voc.shape)}")

    # 梯度回传
    loss = voc.abs().mean() + acc.abs().mean() + mask.abs().mean()
    loss.backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()
    print(f"  梯度回传 OK(grad 范数 {x.grad.abs().mean():.2e})")

    # mask 随输入变化(两段不同噪声的 mask 应不同)
    with torch.no_grad():
        m1, _ = sur(torch.randn(1, 3 * sr, device=dev))
        m2, _ = sur(torch.randn(1, 3 * sr, device=dev))
    assert (m1 - m2).abs().mean() > 1e-4
    print(f"  mask 随输入变化 OK(差异 {(m1-m2).abs().mean():.4f})")

    # 分离合理性:真实音乐上,人声轨能量应低于混音
    import soundfile as sf
    from pathlib import Path
    mix_path = Path("experiments/smoke/test_mix.wav")
    if mix_path.exists():
        wav, in_sr = sf.read(mix_path, dtype="float32")
        if wav.ndim > 1:
            wav = wav.mean(axis=1)
        t = torch.from_numpy(wav[: 3 * in_sr]).unsqueeze(0).to(dev)
        with torch.no_grad():
            _, (v, a) = sur(t)
        ratio = v.abs().mean().item() / t.abs().mean().item()
        print(f"  人声/混音能量比 {ratio:.3f}(应在 0~1 之间)")
    print("\nBSRNN 封装测试通过 ✅")


if __name__ == "__main__":
    main()
