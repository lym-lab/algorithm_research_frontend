"""
WAKE 核心模型（可独立运行版）
Paper: WAKE: Watermarking Audio with Key Enrichment (Interspeech 2025)
Repo:  https://github.com/thuhcsi/WAKE

与原实现的差异：
1. 去掉 lightning / omegaconf / julius / audiomentations 依赖，只保留纯 torch + numpy；
2. Generator 的 encode / decode 计算图、STFT 参数（n_fft=1000, hop=400, center=True）、
   INN（8 个可逆块，key 每 bit 控制一块）、Predict Module（8 个残差块）与原仓库逐行一致；
3. 多尺度 Mel 损失里的 librosa mel 滤波器改用 numpy 自实现（Slaney 刻度，与 librosa 默认一致）；
4. 攻击集见 attacks.py（纯 torch 实现，替代原仓库的 julius/audiomentations 版本）。
"""
import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# --------------------------------------------------------------------------------------
# 多尺度 Mel 损失所需的 Mel 滤波器（等价 librosa.filters.mel(sr, n_fft, n_mels, htk=False)）
# --------------------------------------------------------------------------------------
def _hz_to_mel(f):
    f = np.atleast_1d(np.asarray(f, dtype=np.float64)).copy()
    f_min, f_sp = 0.0, 200.0 / 3
    mels = (f - f_min) / f_sp
    min_log_hz, min_log_mel = 1000.0, (1000.0 - f_min) / f_sp
    logstep = math.log(6.4) / 27.0
    log_t = f >= min_log_hz
    mels[log_t] = min_log_mel + np.log(f[log_t] / min_log_hz) / logstep
    return mels


def _mel_to_hz(mels):
    mels = np.atleast_1d(np.asarray(mels, dtype=np.float64)).copy()
    f_min, f_sp = 0.0, 200.0 / 3
    freqs = f_min + f_sp * mels
    min_log_hz, min_log_mel = 1000.0, (1000.0 - f_min) / f_sp
    logstep = math.log(6.4) / 27.0
    log_t = mels >= min_log_mel
    freqs[log_t] = min_log_hz * np.exp(logstep * (mels[log_t] - min_log_mel))
    return freqs


def mel_filterbank(sr=16000, n_fft=1024, n_mels=64, fmin=0.0, fmax=None):
    fmax = sr / 2.0 if fmax is None else fmax
    fftfreqs = np.linspace(0, sr / 2.0, 1 + n_fft // 2)
    mel_f = _mel_to_hz(np.linspace(float(_hz_to_mel(fmin)[0]),
                                  float(_hz_to_mel(fmax)[0]), n_mels + 2)).ravel()
    fdiff = np.diff(mel_f)
    ramps = mel_f[:, None] - fftfreqs[None, :]
    weights = np.zeros((n_mels, 1 + n_fft // 2))
    for i in range(n_mels):
        lower = -ramps[i] / fdiff[i]
        upper = ramps[i + 2] / fdiff[i + 1]
        weights[i] = np.maximum(0, np.minimum(lower, upper))
    # Slaney norm
    enorm = 2.0 / (mel_f[2:n_mels + 2] - mel_f[:n_mels])
    weights *= enorm[:, None]
    return weights.astype(np.float32)


class Audio2Mel(nn.Module):
    """与原仓库 utils/audio_to_mel.py 数值等价（center=False + reflect pad）。"""

    def __init__(self, n_fft=1024, hop_length=256, win_length=1024,
                 sampling_rate=16000, n_mel_channels=64, mel_fmin=0.0, mel_fmax=None):
        super().__init__()
        self.register_buffer("mel_basis", torch.from_numpy(
            mel_filterbank(sampling_rate, n_fft, n_mel_channels, mel_fmin, mel_fmax)))
        self.register_buffer("window", torch.hann_window(win_length).float())
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.win_length = win_length

    def forward(self, audioin):
        p = (self.n_fft - self.hop_length) // 2
        audio = F.pad(audioin, (p, p), "reflect").squeeze(1)
        fft = torch.stft(audio, n_fft=self.n_fft, hop_length=self.hop_length,
                         win_length=self.win_length, window=self.window.to(audio.device),
                         center=False, return_complex=True)
        mel_output = torch.matmul(self.mel_basis.to(audio.device), fft.abs().pow(2))
        return torch.log10(torch.clamp(mel_output, min=1e-5))


# --------------------------------------------------------------------------------------
# INN 基础模块（与仓库 module/rrdb_denselayer.py、module/invblock_key.py、module/predict_module.py 一致）
# --------------------------------------------------------------------------------------
def initialize_weights(net_l, scale=1):
    if not isinstance(net_l, list):
        net_l = [net_l]
    for net in net_l:
        for m in net.modules():
            if isinstance(m, nn.Conv2d):
                torch.nn.init.kaiming_normal_(m.weight, a=0, mode="fan_in")
                m.weight.data *= scale
                if m.bias is not None:
                    m.bias.data.zero_()
            elif isinstance(m, nn.Linear):
                torch.nn.init.kaiming_normal_(m.weight, a=0, mode="fan_in")
                m.weight.data *= scale
                if m.bias is not None:
                    m.bias.data.zero_()


def initialize_weights_xavier(net_l, scale=1):
    if not isinstance(net_l, list):
        net_l = [net_l]
    for net in net_l:
        for m in net.modules():
            if isinstance(m, nn.Conv2d):
                torch.nn.init.xavier_normal_(m.weight)
                m.weight.data *= scale
                if m.bias is not None:
                    m.bias.data.zero_()


class ResidualDenseBlock_out(nn.Module):
    def __init__(self, in_channel, out_channel, bias=True):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channel, 32, 3, 1, 1, bias=bias)
        self.conv2 = nn.Conv2d(in_channel + 32, 32, 3, 1, 1, bias=bias)
        self.conv3 = nn.Conv2d(in_channel + 2 * 32, 32, 3, 1, 1, bias=bias)
        self.conv4 = nn.Conv2d(in_channel + 3 * 32, 32, 3, 1, 1, bias=bias)
        self.conv5 = nn.Conv2d(in_channel + 4 * 32, out_channel, 3, 1, 1, bias=bias)
        self.lrelu = nn.LeakyReLU(inplace=True)
        initialize_weights([self.conv5], 0.)

    def forward(self, x):
        x1 = self.lrelu(self.conv1(x))
        x2 = self.lrelu(self.conv2(torch.cat((x, x1), 1)))
        x3 = self.lrelu(self.conv3(torch.cat((x, x1, x2), 1)))
        x4 = self.lrelu(self.conv4(torch.cat((x, x1, x2, x3), 1)))
        x5 = self.conv5(torch.cat((x, x1, x2, x3, x4), 1))
        return x5


class INV_block_key(nn.Module):
    """单个可逆块，key_i ∈ {0..9} 控制 cover 分支的注入强度（公式 1）。"""

    def __init__(self, channel=2, clamp=2.0):
        super().__init__()
        self.clamp = clamp
        self.r = ResidualDenseBlock_out(channel, channel)   # ρ
        self.y = ResidualDenseBlock_out(channel, channel)   # η
        self.f = ResidualDenseBlock_out(channel, channel)   # φ

    def e(self, s):
        return torch.exp(self.clamp * 2 * (torch.sigmoid(s) - 0.5))

    def forward(self, x1, x2, key, rev=False):
        if not rev:
            t2 = self.f(x2)
            y1 = x1 + key * t2
            s1, t1 = self.r(y1), self.y(y1)
            y2 = self.e(s1) * x2 + t1
        else:
            s1, t1 = self.r(x1), self.y(x1)
            y2 = (x2 - t1) / self.e(s1)
            t2 = self.f(y2)
            y1 = x1 - key * t2
        return y1, y2


class Hinet(nn.Module):
    def __init__(self, in_channel=2, num_layers=8):
        super().__init__()
        self.inv_blocks = nn.ModuleList([INV_block_key(in_channel) for _ in range(num_layers)])
        self.num_layers = num_layers

    def forward(self, x1, x2, key, rev=False):
        if not rev:
            for i, blk in enumerate(self.inv_blocks):
                x1, x2 = blk(x1, x2, key[i])
        else:
            for i, blk in enumerate(reversed(self.inv_blocks)):
                x1, x2 = blk(x1, x2, key[self.num_layers - 1 - i], rev=True)
        return x1, x2


class ResidualBlockNoBN(nn.Module):
    def __init__(self, nf=64):
        super().__init__()
        self.conv1 = nn.Conv2d(nf, nf, 3, 1, 1, bias=True)
        self.conv2 = nn.Conv2d(nf, nf, 3, 1, 1, bias=True)
        self.relu = nn.LeakyReLU(negative_slope=0.2, inplace=True)
        initialize_weights_xavier([self.conv1, self.conv2], 0.1)

    def forward(self, x):
        out = self.relu(self.conv1(x))
        return x + self.conv2(out)


class PredictiveModule(nn.Module):
    """解码端提供与音频相关的冗余特征 wm_pre，替代随机高斯采样。"""

    def __init__(self, channel_in=41, nf=41, block_num_rbm=8):
        super().__init__()
        self.conv_in = nn.Conv2d(channel_in, nf, 3, 1, 1, bias=True)
        self.residual_block = nn.Sequential(*[ResidualBlockNoBN(nf) for _ in range(block_num_rbm)])

    def forward(self, x):
        return self.residual_block(self.conv_in(x))


# --------------------------------------------------------------------------------------
# 判别器（与 module/detector.py 的 base_discriminator 一致）
# --------------------------------------------------------------------------------------
class Discriminator(nn.Module):
    def __init__(self, hidden_size=32, channels_size=1):
        super().__init__()
        self.conv1 = self._convblock(channels_size, hidden_size)
        self.conv2 = self._convblock(hidden_size, hidden_size)
        self.conv3 = self._convblock(hidden_size, hidden_size)
        self.conv_out = nn.Conv1d(hidden_size, 1, kernel_size=3, padding=1)

    @staticmethod
    def _convblock(in_ch, out_ch):
        return nn.Sequential(
            nn.Conv1d(in_ch, out_ch, kernel_size=3, padding=1),
            nn.LeakyReLU(inplace=True),
            nn.InstanceNorm1d(out_ch, affine=True),
        )

    def forward(self, wav):
        x = self.conv1(wav)
        x = self.conv2(x)
        x = self.conv3(x)
        x_out = self.conv_out(x)
        return torch.mean(x_out.reshape(x_out.size(0), -1), dim=1).unsqueeze(1)


# --------------------------------------------------------------------------------------
# 生成器：嵌入 / 解码
# --------------------------------------------------------------------------------------
class Generator(nn.Module):
    def __init__(self, sample_rate=16000, num_bit=32, n_fft=1000, hop_length=400, num_layers=8):
        super().__init__()
        self.sample_rate = sample_rate
        self.num_bit = num_bit
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.num_layers = num_layers
        self.hinet = Hinet(num_layers=num_layers)
        self.watermark_fc = nn.Linear(num_bit, sample_rate)       # 32 bit -> 16000 采样点
        self.watermark_fc_back = nn.Linear(sample_rate, num_bit)
        self.addmodule = PredictiveModule(41, 41)

    # --- STFT / iSTFT（保持原仓库 n_fft=1000, hop=400 的参数） ---
    def stft(self, data):
        window = torch.hann_window(self.n_fft).to(data.device)
        return torch.view_as_real(torch.stft(data, n_fft=self.n_fft, hop_length=self.hop_length,
                                             window=window, center=True, return_complex=True))

    def istft(self, spec):
        window = torch.hann_window(self.n_fft).to(spec.device)
        length = (spec.shape[2] - 1) * self.hop_length  # spec: (B, freq, frames, 2)
        return torch.istft(torch.view_as_complex(spec.contiguous()), n_fft=self.n_fft,
                           hop_length=self.hop_length, window=window, length=length)

    def _enc_dec(self, signal, watermark, key, rev):
        signal = signal.permute(0, 3, 2, 1)
        watermark = watermark.permute(0, 3, 2, 1)
        s2, w2 = self.hinet(signal, watermark, key, rev)
        return s2.permute(0, 3, 2, 1), w2.permute(0, 3, 2, 1)

    @torch.no_grad()
    def encode(self, signal, message, key):
        signal_fft = self.stft(signal)
        message_fft = self.stft(self.watermark_fc(message))
        signal_wmd_fft, msg_remain = self._enc_dec(signal_fft, message_fft, key, rev=False)
        return self.istft(signal_wmd_fft), self.istft(msg_remain)

    @torch.no_grad()
    def decode(self, signal, key):
        signal_fft = self.stft(signal)
        payload = self.addmodule(signal_fft.permute(0, 2, 1, 3)).permute(0, 2, 1, 3)
        wav_recover, msg_restored_fft = self._enc_dec(signal_fft, payload, key, rev=True)
        msg_restored = self.istft(msg_restored_fft)
        wav_recover = self.istft(wav_recover)
        return self.watermark_fc_back(msg_restored).clamp(-1, 1), wav_recover

    # 训练时需要梯度，提供不带 no_grad 的版本
    def encode_grad(self, signal, message, key):
        signal_fft = self.stft(signal)
        message_fft = self.stft(self.watermark_fc(message))
        signal_wmd_fft, msg_remain = self._enc_dec(signal_fft, message_fft, key, rev=False)
        return self.istft(signal_wmd_fft), self.istft(msg_remain)

    def decode_grad(self, signal, key):
        signal_fft = self.stft(signal)
        payload = self.addmodule(signal_fft.permute(0, 2, 1, 3)).permute(0, 2, 1, 3)
        wav_recover, msg_restored_fft = self._enc_dec(signal_fft, payload, key, rev=True)
        msg_restored = self.istft(msg_restored_fft)
        wav_recover = self.istft(wav_recover)
        return self.watermark_fc_back(msg_restored).clamp(-1, 1), wav_recover


# --------------------------------------------------------------------------------------
# 损失
# --------------------------------------------------------------------------------------
def wav_loss(input_wav, output_wav, scales=(5, 6, 7, 8, 9, 10, 11), device="cpu"):
    """L2 + 多尺度 Mel（L1+L2）+ BroadWeight(首尾 3% 加权 10)，对应论文式 (2)。"""
    l2 = nn.MSELoss()(input_wav, output_wav)
    l_f = torch.zeros((), device=device)
    for i in scales:
        n_fft = 2 ** i
        mel = Audio2Mel(n_fft=n_fft, win_length=n_fft, hop_length=n_fft // 4,
                        n_mel_channels=64, sampling_rate=16000).to(device)
        fi, fo = mel(input_wav), mel(output_wav)
        weight = torch.ones_like(fi)
        len_w = weight.shape[2]
        weight[:, :, :int(len_w * 0.03) + 1] = 10
        weight[:, :, int(len_w * 0.97) - 1:] = 10
        fi, fo = fi * weight, fo * weight
        l_f = l_f + nn.L1Loss()(fi, fo) + nn.MSELoss()(fi, fo)
    return l2 + 5 * l_f


def bit_ber(pred, target):
    pred_bin = (pred.detach() > 0.5).float()
    return (pred_bin - target.detach().float()).abs().sum().item() / target.numel()


# --------------------------------------------------------------------------------------
# checkpoint 加载（兼容官方 lightning ckpt 与本地训练的 dict）
# --------------------------------------------------------------------------------------
def load_generator_from_ckpt(path, device="cpu"):
    """返回 (model, info)。支持三种格式：
    1) 本仓库 train_toy.py 保存的 {'generator': state_dict, ...}
    2) 官方 lightning ckpt（{'state_dict': {'generator.xxx': ...}}）
    3) 裸 state_dict
    """
    try:
        obj = torch.load(path, map_location=device, weights_only=True)
    except Exception:
        obj = torch.load(path, map_location=device)
    if isinstance(obj, dict) and "generator" in obj and isinstance(obj["generator"], dict) \
            and not any(k.startswith("generator.") for k in obj["generator"]):
        sd = obj["generator"]
        info = {"step": obj.get("step"), "ber": obj.get("ber"), "source": "trained"}
    else:
        sd = obj.get("state_dict", obj) if isinstance(obj, dict) else obj
        sd = {k.replace("generator.", "", 1): v for k, v in sd.items() if k.startswith("generator.")}
        info = {"step": None, "ber": None, "source": "official"}
    model = Generator()
    missing, unexpected = model.load_state_dict(sd, strict=False)
    info["missing"] = len(missing)
    info["unexpected"] = len(unexpected)
    info["ckpt"] = path
    model.eval().to(device)
    return model, info
