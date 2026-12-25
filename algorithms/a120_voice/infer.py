"""A120: one recording in, reconstruction and modified speech out."""
import argparse
import io
import math
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

from assets_path import verify
from subspace import remove_subspace

RATE = 16000
SEED = 1054575262  # same diffusion noise for both conditions, as in demo 1993-147149-0011
MAX_BYTES = 12 * 1024 * 1024


def options(params):
    allowed = {"model", "space", "dimensions", "clip_pitch"}
    if not isinstance(params, dict) or set(params) - allowed:
        raise ValueError("参数必须为对象且只包含页面列出的字段。")
    model, space = params.get("model"), params.get("space")
    if model not in ("diffhiervc", "facodec") or space not in ("primary", "secondary", "residual"):
        raise ValueError("请选择有效的生成器和子空间。")
    fac = model == "facodec"
    default, start, direction = {
        "primary": (20, 1, "+"), "secondary": (45 if fac else 170, 200 if fac else 218, "-"),
        "residual": (5, 256, "-")
    }[space]
    k, clip = params.get("dimensions", default), params.get("clip_pitch", True)
    limit = 200 if space == "secondary" else 80
    if type(k) is not int or not 0 <= k <= limit or type(clip) is not bool:
        raise ValueError(f"当前子空间的 K 应为 0–{limit} 的整数；音高限制应为布尔值。")
    return model, (start, k, direction), clip and not fac


def decode(data):
    if len(data) > MAX_BYTES:
        raise ValueError("录音超过 12 MB。")
    try:
        with sf.SoundFile(io.BytesIO(data)) as f:
            sr = f.samplerate
            if f.format not in ("WAV", "WAVEX", "FLAC") or f.channels not in (1, 2):
                raise ValueError("请上传单声道或双声道的 WAV / FLAC 录音。")
            if not 8000 <= sr <= 96000 or not sr <= len(f) <= 15 * sr:
                raise ValueError("请选择 1–15 秒、采样率 8–96 kHz 的录音。")
            wave = f.read(dtype="float32", always_2d=True).mean(axis=1)
    except (RuntimeError, OSError) as exc:
        raise ValueError("录音解码失败，请换一个有效的 WAV 或 FLAC 文件。") from exc
    if sr != RATE:
        gcd = math.gcd(RATE, sr)
        wave = resample_poly(wave, RATE // gcd, sr // gcd)
    if not RATE <= len(wave) <= RATE * 15 or not np.isfinite(wave).all() or np.max(np.abs(wave)) < 1e-5:
        raise ValueError("录音损坏或接近静音，请换一段清晰的人声。")
    return wave / max(1., float(np.max(np.abs(wave))))


def as_wav(wave):
    buf = io.BytesIO()
    sf.write(buf, wave, RATE, format="WAV", subtype="PCM_16")
    return buf.getvalue()


def waveform(y, length, peak=None):
    if len(y) < length or not np.isfinite(y).all() or not np.any(y[:length]):
        raise ValueError("未生成有效波形，请降低 K 或更换语音。")
    peak = float(np.max(np.abs(y))) if peak is None else peak
    return y[:length] * (.999 / peak if peak > 1 else 1.)


class FACodec:
    def __init__(self, files, device):
        import torch
        sys.path.insert(0, str(files["facodec_space/Amphion/models/ns3_codec/__init__.py"].parents[2]))
        from models.ns3_codec import FACodecDecoder, FACodecEncoder
        self.device = device
        self.encoder = FACodecEncoder(ngf=32, up_ratios=[2, 4, 5, 5], out_channels=256)
        self.decoder = FACodecDecoder(
            in_channels=256, upsample_initial_channel=1024, ngf=32, up_ratios=[5, 5, 4, 2],
            vq_num_q_c=2, vq_num_q_p=1, vq_num_q_r=3, vq_dim=256, codebook_dim=8,
            codebook_size_prosody=10, codebook_size_content=10, codebook_size_residual=10,
            use_gr_x_timbre=True, use_gr_residual_f0=True, use_gr_residual_phone=True)
        for module, name in [(self.encoder, "encoder"), (self.decoder, "decoder")]:
            path = files[f"facodec/ns3_facodec_{name}.bin"]
            module.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
            module.requires_grad_(False).eval().to(device)

    def pair(self, wave, basis, spec, clip):
        import torch
        import torch.nn.functional as F
        x = torch.from_numpy(wave).reshape(1, 1, -1).to(self.device)
        z = self.encoder(F.pad(x, (0, -len(wave) % 200)))
        codes, _, _, _, speaker = self.decoder(z, vq=True, eval_vq=True)
        def synth(s):
            y = self.decoder.inference(codes, s).reshape(-1).float().cpu().numpy()
            return waveform(y, len(wave))
        baseline = synth(speaker)
        if spec[1] == 0:
            return baseline, baseline
        changed = remove_subspace(speaker.cpu().numpy(), basis, spec)
        return baseline, synth(torch.as_tensor(changed, dtype=speaker.dtype, device=self.device))


class DiffHierVC:
    def __init__(self, files, device):
        import torch
        sys.path.insert(0, str(files["Diff-HierVC/inference.py"].parent))
        from model.diffhiervc import DiffHierVC as NativeModel
        from utils.utils import MelSpectrogramFixed, get_hparams_from_file
        from transformers import Wav2Vec2ForPreTraining
        from vocoder.bigvgan import BigvGAN
        self.device = device
        hp = get_hparams_from_file(str(files["Diff-HierVC/ckpt/config_bigvgan.json"]))
        d, cfg = hp.data, hp.diffusion
        self.net = NativeModel(d.n_mel_channels, cfg.spk_dim, cfg.dec_dim, cfg.beta_min, cfg.beta_max, hp)
        self.net.load_state_dict(torch.load(files["diffhiervc/model_diffhier.pth"], map_location="cpu", weights_only=True))
        self.mel = MelSpectrogramFixed(sample_rate=d.sampling_rate, n_fft=d.filter_length,
            win_length=d.win_length, hop_length=d.hop_length, f_min=d.mel_fmin, f_max=d.mel_fmax,
            n_mels=d.n_mel_channels, window_fn=torch.hann_window).to(device)
        self.w2v = Wav2Vec2ForPreTraining.from_pretrained(
            str(files["xls-r-300m/config.json"].parent), local_files_only=True, use_safetensors=False)
        self.vocoder = BigvGAN(d.n_mel_channels, hp.train.segment_size // d.hop_length, **hp.model)
        weights = torch.load(files["diffhiervc/voc_bigvgan.pth"], map_location="cpu", weights_only=True)
        self.vocoder.load_state_dict(weights["model"])
        for module in (self.net, self.w2v, self.vocoder):
            module.requires_grad_(False).eval().to(device)
        self.vocoder.dec.remove_weight_norm()

    def pair(self, wave, basis, spec, clip):
        import torch
        import torch.nn.functional as F
        from inference import get_yaapt_f0
        audio = F.pad(torch.from_numpy(wave)[None], (0, 1280 - len(wave) % 1280))
        try:
            f0 = get_yaapt_f0(audio.numpy())
        except (ValueError, IndexError, ZeroDivisionError) as exc:
            raise ValueError("未能提取基频，请换一段清晰的人声。") from exc
        voiced = f0 != 0
        if (f0.shape != (1, 1, audio.shape[-1] // 80) or not np.isfinite(f0).all()
                or not voiced.any() or f0[voiced].std() == 0):
            raise ValueError("无法提取稳定的音高变化，请换一段人声或选 FACodec。")
        norm = f0.copy()
        norm[voiced] = (f0[voiced] - f0[voiced].mean()) / f0[voiced].std()
        norm = torch.tensor(norm, dtype=torch.float32, device=self.device)
        logf0 = torch.tensor(np.log(f0 + 1), dtype=torch.float32, device=self.device)
        audio = audio.to(self.device)
        mel = self.mel(audio)
        length = torch.tensor([mel.shape[-1]], device=self.device)
        content = self.w2v(F.pad(audio, (40, 40), "reflect"),
                           output_hidden_states=True).hidden_states[12].transpose(1, 2)
        encoder = self.net.encoder
        predict = encoder.mel_predictor

        def bounded(x, mask, speaker, pitch):
            fixed = torch.where(pitch == 0, pitch, pitch.clamp(math.log1p(20), math.log1p(1000)))
            return predict(x, mask, speaker, fixed)

        def change(module, inputs, speaker):
            new = remove_subspace(speaker.cpu().numpy(), basis, spec)
            return torch.as_tensor(new, dtype=speaker.dtype, device=speaker.device)

        def synth():
            torch.manual_seed(SEED)
            y = self.net.infer_vc(mel, content, norm, logf0, length, mel, length, 30, 6)
            if not torch.isfinite(y).all():
                raise ValueError("预测频谱异常，请打开音高限制或减小 K。")
            out = self.vocoder(y).reshape(-1).float().cpu().numpy()
            out = waveform(out, len(wave), peak=1.)
            return out * (.999 / np.max(np.abs(out)))

        if clip:
            encoder.mel_predictor = bounded
        try:
            baseline = synth()
            if spec[1] == 0:
                return baseline, baseline
            handle = encoder.emb_g.register_forward_hook(change)
            try:
                return baseline, synth()
            finally:
                handle.remove()
        finally:
            if clip:
                del encoder.mel_predictor


@lru_cache(maxsize=2)
def load(model):
    import torch
    files = verify(model)
    with np.load(files[f"{model}/speaker_space.npz"], allow_pickle=False) as data:
        basis = data["basis"]
    torch.set_num_threads(min(4, torch.get_num_threads()))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    engine = FACodec if model == "facodec" else DiffHierVC
    return engine(files, device), basis


def run(wave, params):
    import torch
    model, spec, clip = options(params)
    engine, basis = load(model)
    with torch.inference_mode():
        baseline, changed = engine.pair(wave, basis, spec, clip)
    return baseline, changed


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("input", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--model", default="diffhiervc")
    p.add_argument("--space", default="secondary")
    p.add_argument("--dimensions", type=int)
    p.add_argument("--no-clip", action="store_true")
    args = p.parse_args()
    params = dict(model=args.model, space=args.space, clip_pitch=not args.no_clip)
    if args.dimensions is not None:
        params["dimensions"] = args.dimensions
    options(params)
    with args.input.open("rb") as src:
        wave = decode(src.read(MAX_BYTES + 1))
    if args.output.exists():
        p.error("请使用新的输出文件名，避免覆盖已有文件。")
    _, result = run(wave, params)
    with args.output.open("xb") as output:
        output.write(as_wav(result))
