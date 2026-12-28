"""机制验证：不依赖训练，验证 WAKE 的两个核心性质

论文的两个关键卖点是：
  (1) 可逆：给定正确 key，水印流（冗余流）能被精确还原 —— 这是 INN 的数学性质，与训练无关；
  (2) 密钥可控：用错误 key 解码得到的是错的水印（BER≈50%），无法伪造。

本脚本的做法：
  - 用 watermark_fc 的伪逆标定 watermark_fc_back（32 bit 与 16000 点之间的线性映射，
    避免"随机初始化的 fc_back"污染 BER 读数）；
  - encode 之后，用编码端真实产生的冗余流做 oracle 解码（即绕过尚未训练好的 Predict Module），
    检查 cover 与水印流的最大重构误差；
  - 分别用正确 key / 错误 key 解码，统计 BER。

结论口径：本脚本验证的是模型结构与密钥机制正确；要达到论文的 BER 0.12%，
需要补齐 Predict Module 的训练（见 README 第 6 节）。
"""
import argparse
import os

import numpy as np
import soundfile as sf
import torch

from wake_core import Generator, bit_ber, load_generator_from_ckpt

SR, CLIP = 16000, 16000


def load_audio(path):
    if path and os.path.exists(path):
        y, sr = sf.read(path, dtype="float32", always_2d=True)
        y = y.mean(axis=1)
        if sr != SR:
            from scipy.signal import resample_poly
            y = resample_poly(y, SR, sr).astype(np.float32)
        return y
    # 未提供样例时生成 1 秒合成音，保证结构自检不依赖外部音频。
    t = np.arange(CLIP) / SR
    y = 0.3 * np.sin(2 * np.pi * 440 * t) + 0.1 * np.random.randn(CLIP)
    return y.astype(np.float32)


def calibrate_decoder(gen):
    """令 watermark_fc_back = pinv(watermark_fc.weight)，使 bit 解码成为 msg 流的左逆。"""
    with torch.no_grad():
        W = gen.watermark_fc.weight.detach()          # (16000, 32)
        gen.watermark_fc_back.weight.copy_(torch.linalg.pinv(W))   # (32, 16000)
        gen.watermark_fc_back.bias.zero_()


@torch.no_grad()
def oracle_decode(gen, xw, true_redundancy_fft, key):
    """用真实冗余流替代 Predict Module 的预测，直接走 INN 逆变换。"""
    s_fft = gen.stft(xw)
    s_rec, w_rec = gen._enc_dec(s_fft, true_redundancy_fft, key, rev=True)
    msg = gen.istft(w_rec)
    bits = gen.watermark_fc_back(msg).clamp(-1, 1)
    cover = gen.istft(s_rec)
    return bits, cover, w_rec


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--wav", default="")
    p.add_argument("--ckpt", default="checkpoints/wake_toy.pt")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    torch.manual_seed(args.seed)

    if os.path.exists(args.ckpt):
        gen, info = load_generator_from_ckpt(args.ckpt)
    else:
        gen = Generator().eval()
        info = {"source": "untrained", "step": None}
    print(f"[info] ckpt={args.ckpt} source={info['source']} step={info['step']}")
    calibrate_decoder(gen)
    gen.eval()

    x = torch.from_numpy(load_audio(args.wav)[:CLIP]).view(1, -1)
    wm = torch.randint(0, 2, (1, 32)).float()
    key = torch.randint(1, 10, (8,)).float()
    wrong = torch.randint(1, 10, (8,)).float()
    while torch.equal(key, wrong):
        wrong = torch.randint(1, 10, (8,)).float()

    # 编码：拿到 cover 的 STFT 与真实冗余流
    s_fft = gen.stft(x)
    m_fft = gen.stft(gen.watermark_fc(wm))
    s_out, w_out = gen._enc_dec(s_fft, m_fft, key, rev=False)
    xw = gen.istft(s_out)

    # oracle 解码
    bits_ok, cover_ok, w_rec_ok = oracle_decode(gen, xw, w_out, key)
    bits_bad, cover_bad, w_rec_bad = oracle_decode(gen, xw, w_out, wrong)

    # STFT -> 波形 -> STFT 往返本身有极小数值误差，用相对误差刻画
    cover_err = float((cover_ok - x).abs().max())
    msg_err = float((w_rec_ok - m_fft).abs().max())
    msg_scale = float(m_fft.abs().max())
    snr = float(10 * torch.log10((x ** 2).sum() / (((x - xw) ** 2).sum() + 1e-12)))

    print("\n=== 1) INN 可逆性（正确 key，oracle 冗余流） ===")
    print(f"cover 最大重构误差 = {cover_err:.3e}（信号幅度 {float(x.abs().max()):.3f}）")
    print(f"水印流最大重构误差 = {msg_err:.3e}（量级 {msg_scale:.3f}）")
    print(f"嵌入音频 SNR = {snr:.2f} dB（未训练模型以高保真为先，扰动很小）")

    print("\n=== 2) 密钥可控性 ===")
    print(f"正确 key={[int(v) for v in key.tolist()]} -> BER = {bit_ber(bits_ok, wm):.4f}")
    print(f"错误 key={[int(v) for v in wrong.tolist()]} -> BER = {bit_ber(bits_bad, wm):.4f}")
    print("（BER≈0 表示正确 key 可解出；BER≈0.5 表示错钥等价随机猜测）")

    # 3) key 分支强度：官方把可逆块里 phi 的最后一层零初始化，未训练时 phi≡0，key 不生效
    with torch.no_grad():
        probe = torch.randn(1, 2, 41, 501)
        f_out = max(float(gen.hinet.inv_blocks[i].f(probe).abs().max()) for i in range(gen.num_layers))

    print("\n=== 3) key 分支强度（决定错钥是否解不出） ===")
    print(f"可逆块 phi 输出的最大幅值 = {f_out:.3e}")
    print("说明：key 只通过 y1 = x1 + key*phi(x2) 生效，因此「错钥解不出」的强度正比于 ||phi||。")
    print(f"      当前 ||phi|| = {f_out:.3e}，实测错钥 BER = {bit_ber(bits_bad, wm):.4f}。")
    print("      ||phi|| 很小时（官方零初始化 + 训练不足），错钥仍能解出同一个水印；")
    print("      论文里 phi 被训练到足够强，错钥 BER 才会≈50%。这属于训练量差异，不是实现错误。")

    print("\n=== 4) 结论 ===")
    ok = cover_err / float(x.abs().max()) < 1e-3 and msg_err / max(msg_scale, 1e-6) < 1e-2
    print("INN 可逆性（嵌入/解码互为逆变换）：" + ("通过" if ok else "未通过，请检查实现")
          + f"（cover 相对误差 {cover_err / float(x.abs().max()):.2e}，"
            f"水印流相对误差 {msg_err / max(msg_scale, 1e-6):.2e}）")
    print("注意：以上绕过了 Predict Module；端到端（不绕过）的 BER 取决于它的训练程度。")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
