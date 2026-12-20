import glob
import os
from math import gcd

import gradio as gr
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch
from pesq import pesq
from scipy.signal import resample_poly

from attacks import ATTACKS, drop_samples
from model import WMSystem, SEG_LEN, N_BITS, SR

dev = 'cuda' if torch.cuda.is_available() and torch.cuda.device_count() > 0 else 'cpu'
CKPT_DIR = 'checkpoints'
_models = {}


def list_models():
    return sorted(os.path.splitext(os.path.basename(p))[0] for p in glob.glob(os.path.join(CKPT_DIR, '*.pt')))


def get_model(name):
    if name not in _models:
        net = WMSystem().to(dev)
        net.load_state_dict(torch.load(os.path.join(CKPT_DIR, name + '.pt'), map_location=dev))
        net.eval()
        _models[name] = net
    return _models[name]


def text_to_bits(text):
    b = text.encode('utf-8')[:N_BITS // 8]
    b = b + b'\x00' * (N_BITS // 8 - len(b))
    return np.unpackbits(np.frombuffer(b, dtype=np.uint8)).astype(np.float32)


def bits_to_text(bits):
    b = np.packbits(bits.astype(np.uint8)).tobytes()
    return b.rstrip(b'\x00').decode('utf-8', errors='replace')


def load_audio(audio):
    sr, x = audio
    x = x.astype(np.float32)
    if x.ndim > 1:
        x = x.mean(1)
    if np.abs(x).max() > 1.5:
        x = x / 32768.0
    if sr != SR:
        g = gcd(sr, SR)
        x = resample_poly(x, SR // g, sr // g).astype(np.float32)
    return x


def to_blocks(x):
    # 按2s切块，不够2s补零
    if len(x) < SEG_LEN:
        x = np.concatenate([x, np.zeros(SEG_LEN - len(x), dtype=np.float32)])
    n = len(x) // SEG_LEN
    return torch.from_numpy(x[:n * SEG_LEN].reshape(n, SEG_LEN).copy())


@torch.no_grad()
def embed_signal(net, x, bits):
    n = len(x)
    blocks = to_blocks(x).to(dev)
    msg = torch.from_numpy(bits).to(dev)[None].repeat(blocks.shape[0], 1)
    y, _, _ = net.embed(blocks, msg)
    y = y.cpu().numpy().reshape(-1)
    if n <= SEG_LEN:
        return y[:n], blocks.shape[0]
    out = x.copy()
    out[:len(y)] = y
    rest = n - len(y)
    if rest > 0:
        # 尾巴不够一块，取最后2s嵌入后只写回尾部
        t = torch.from_numpy(x[-SEG_LEN:].copy())[None].to(dev)
        yt, _, _ = net.embed(t, msg[:1])
        out[-rest:] = yt.cpu().numpy()[0, -rest:]
    return out, blocks.shape[0]


def spec_fig(x, y):
    fig, ax = plt.subplots(3, 1, figsize=(8, 7))
    for a, s, t in zip(ax, [x, y, y - x], ['原始语音', '含水印语音', '差值(水印)']):
        a.specgram(s + 1e-9, NFFT=512, Fs=SR, noverlap=256, cmap='magma', vmin=-160)
        a.set_title(t)
        a.set_ylabel('Hz')
    ax[-1].set_xlabel('s')
    fig.tight_layout()
    return fig


def bit_fig(true_bits, pred_bits):
    err = (true_bits != pred_bits).reshape(16, 32)
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.imshow(err, cmap='Reds', vmin=0, vmax=1)
    ax.set_title('错误比特分布 (红色为错误位, 共 %d/%d)' % (err.sum(), N_BITS))
    ax.set_xticks([]); ax.set_yticks([])
    fig.tight_layout()
    return fig


plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False


@torch.no_grad()
def do_embed(audio, text, model_name):
    if audio is None:
        raise gr.Error('请先上传或录制一段语音')
    net = get_model(model_name)
    x = load_audio(audio)
    bits = text_to_bits(text)
    y, nb = embed_signal(net, x, bits)
    snr = 10 * np.log10(np.sum(x ** 2) / np.sum((x - y) ** 2))
    try:
        p = pesq(SR, x, y, 'nb')
    except Exception:
        p = float('nan')
    info = '时长 %.2f s，共 %d 个 2 s 数据块，每块嵌入 512 bit\nSNR = %.2f dB    PESQ = %.2f' % (len(x) / SR, nb, snr, p)
    state = {'x': x, 'y': y, 'bits': bits}
    return (SR, y), info, spec_fig(x, y), state


@torch.no_grad()
def do_detect(state, attack, model_name, wm_audio):
    if not state:
        raise gr.Error('请先嵌入水印')
    net = get_model(model_name)
    y = state['y'] if wm_audio is None else load_audio(wm_audio)
    if attack != '无攻击':
        key = {'高斯噪声 (30 dB)': 'noise', '低通滤波 (4 kHz)': 'lowpass', '随机置零 1000 点': 'drop'}[attack]
        t = torch.from_numpy(y.astype(np.float32))[None]
        if key == 'drop':
            t = drop_samples(t, int(1000 * len(y) / SEG_LEN))
        else:
            t = ATTACKS[key](t)
        y = t[0].numpy()
    blocks = to_blocks(y).to(dev)
    logits = net.detect(blocks)
    # 多块取平均
    pred = (logits.mean(0) > 0).float().cpu().numpy()
    block_ber = ((logits > 0).float().cpu().numpy() != state['bits']).mean(1) * 100
    ber = (pred != state['bits']).mean() * 100
    msg = bits_to_text(pred)
    info = '提取结果: %s\n合并后 BER = %.2f %%\n各数据块 BER: %s' % (
        msg, ber, ', '.join('%.1f%%' % b for b in block_ber))
    return info, bit_fig(state['bits'], pred), (SR, y)


with gr.Blocks(title='语音水印演示') as demo:
    gr.Markdown('## 语音水印演示\n上传语音，输入水印文本（最多64个英文字符），嵌入后可选择攻击方式再提取')
    state = gr.State()
    with gr.Row():
        with gr.Column():
            audio_in = gr.Audio(label='原始语音', type='numpy')
            text_in = gr.Textbox(label='水印内容', value='BIT-2024 watermark demo')
            names = list_models()
            model_sel = gr.Dropdown(names, value=names[0] if names else None, label='模型')
            btn_embed = gr.Button('嵌入水印', variant='primary')
            samples = sorted(glob.glob('samples/*.wav'))
            if samples:
                gr.Examples(samples, inputs=audio_in, label='示例语音')
        with gr.Column():
            audio_wm = gr.Audio(label='含水印语音（可下载）', type='numpy')
            embed_info = gr.Textbox(label='嵌入信息', lines=2)
    spec = gr.Plot(label='语谱图对比')
    with gr.Row():
        with gr.Column():
            attack_sel = gr.Radio(['无攻击', '高斯噪声 (30 dB)', '低通滤波 (4 kHz)', '随机置零 1000 点'],
                                  value='无攻击', label='攻击方式')
            btn_detect = gr.Button('提取水印', variant='primary')
            audio_att = gr.Audio(label='攻击后的语音', type='numpy')
        with gr.Column():
            det_info = gr.Textbox(label='提取结果', lines=4)
            bitmap = gr.Plot(label='比特错误图')

    btn_embed.click(do_embed, [audio_in, text_in, model_sel], [audio_wm, embed_info, spec, state])
    btn_detect.click(do_detect, [state, attack_sel, model_sel, audio_wm], [det_info, bitmap, audio_att])

if __name__ == '__main__':
    demo.launch(server_name='127.0.0.1', server_port=7860)
