import io
import math
import subprocess
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

from . import KeyPool, MaskMarkSystem
from .config import config_from_dict
from .stft import normalize_energy, resample
from .transforms import DifferentiableChannelSimulation, EvalTransformSuite

RATE = 48000
EXTENSIONS = {'.wav', '.flac', '.mp3', '.ogg', '.m4a'}
ATTACKS = ('none', *EvalTransformSuite.names, *EvalTransformSuite.optional)


def load_audio(source):
    data = source if isinstance(source, bytes) else Path(source).read_bytes()
    try:
        samples, rate = sf.read(io.BytesIO(data), dtype='float32', always_2d=True)
    except (RuntimeError, ValueError):
        cmd = ['ffmpeg', '-v', 'error', '-protocol_whitelist', 'pipe', '-i', 'pipe:0',
               '-vn', '-ac', '1', '-c:a', 'pcm_f32le', '-f', 'wav', 'pipe:1']
        try:
            wav = subprocess.run(cmd, input=data, capture_output=True, timeout=60, check=True)
            samples, rate = sf.read(io.BytesIO(wav.stdout), dtype='float32', always_2d=True)
        except (OSError, subprocess.SubprocessError, RuntimeError, ValueError) as exc:
            raise ValueError('Cannot decode audio. Check file and FFmpeg installation.') from exc
    if not samples.size or not np.isfinite(samples).all():
        raise ValueError('Empty or non-finite audio')
    return torch.from_numpy(samples.mean(axis=1)), rate


def prepare(waveform, sample_rate):
    audio = torch.as_tensor(waveform, dtype=torch.float32, device='cpu').detach()
    if audio.ndim == 2:
        audio = audio.mean(dim=0 if audio.size(0) <= audio.size(1) else 1)
    if audio.ndim != 1 or not audio.numel() or not audio.isfinite().all():
        raise ValueError('Expected finite mono or stereo audio')
    return resample(audio, sample_rate, RATE)


def quality(clean, marked):
    snr = 20 * math.log10(max(clean.norm().item(), 1e-8) /
                          max((clean - marked).norm().item(), 1e-8))
    score = None
    if len(clean) >= RATE // 2 and clean.abs().max() > 0:
        try:
            from pesq import PesqError, pesq
        except ImportError:
            pass
        else:
            ref, deg = resample(torch.stack([clean, marked]), RATE, 16000).numpy()
            try:
                value = pesq(16000, ref, deg, 'wb')
                if math.isfinite(value):
                    score = float(value)
            except (PesqError, ValueError):
                pass
    return dict(snr_db=snr, pesq=score)


class MaskMarkInference:
    """Return CPU waveforms and time-major spectra. Analysis always uses 48 kHz."""

    def __init__(self, checkpoint=None, device='cpu'):
        self.device = torch.device(device)
        self.checkpoint_loaded = bool(checkpoint)
        state = torch.load(checkpoint, map_location='cpu', weights_only=True) if checkpoint else {}
        cfg = config_from_dict(state.get('config', {}))
        if cfg.stft.sample_rate != RATE:
            raise ValueError('Expected a 48 kHz checkpoint')
        self.config = cfg
        self.model = MaskMarkSystem(cfg)
        if self.checkpoint_loaded:
            self.model.load_state_dict(state['model'])
        self.model.to(self.device).eval()
        self.pool = KeyPool(cfg.training.seed, state.get('keys'))
        threshold = state.get('calibrated_threshold')
        if threshold is None:
            threshold = (state.get('history') or [{}])[-1].get('threshold', cfg.inference.threshold)
        self.calibrated_threshold = float(threshold) if threshold is not None else 0.62
        channel = DifferentiableChannelSimulation(cfg.transforms, cfg.stft)
        self.suite = EvalTransformSuite(channel).to(self.device).eval()

    @torch.inference_mode()
    def embed(self, waveform, sample_rate, key_id, *, restore_rate=False):
        clean = prepare(waveform, sample_rate)
        key = self.pool.lookup(key_id)[None].to(self.device)
        cfg = self.config.stft
        audio = normalize_energy(clean, cfg.target_dbfs)
        # Limit attention memory. Discard context edges and synthesize once.
        hop = cfg.hop_length
        frames = len(audio) // hop + 1
        masks = []
        for start in range(0, frames, 752):
            left, right = max(0, start - 94), min(frames, start + 752 + 94)
            chunk = audio[left * hop:right * hop].to(self.device)
            _, mask = self.model.embedder(chunk[None], key, return_mask=True)
            offset = start - left
            masks.append(mask[0, offset:offset + min(752, frames - start)].cpu())
        mask = torch.cat(masks)
        stft = self.model.embedder.stft
        spectrum = stft(clean[None].to(self.device))
        marked = stft.inverse(spectrum * mask.T.to(self.device), len(clean))[0].cpu()
        output = resample(marked, RATE, sample_rate) if restore_rate else marked
        return dict(clean_wav=clean, wm_wav=marked, mask=mask, waveform=output,
                    sample_rate=sample_rate if restore_rate else RATE,
                    clean_mag=spectrum[0].abs().T.cpu(),
                    wm_mag=stft(marked[None].to(self.device))[0].abs().T.cpu(),
                    **quality(clean, marked))

    @torch.inference_mode()
    def detect(self, waveform, sample_rate, key_id=None, threshold=None):
        audio = normalize_energy(prepare(waveform, sample_rate), self.config.stft.target_dbfs)
        # Keep a sub-second tail with the previous chunk.
        chunks = list(audio.split(16 * RATE))
        if len(chunks) > 1 and len(chunks[-1]) < RATE:
            chunks[-2:] = [torch.cat(chunks[-2:])]
        logits = torch.cat([self.model.detector(x[None].to(self.device))[0].cpu()
                            for x in chunks], dim=1)
        bits = (logits.T >= 0).float()
        keys = self.pool.keys if key_id is None else self.pool.lookup(key_id)[None]
        scores = 1 - torch.cdist(keys, bits, p=1) / 512
        maxima, windows = scores.max(1)
        index = int(maxima.argmax())
        score = float(maxima[index])
        threshold = self.calibrated_threshold if threshold is None else threshold
        return dict(best_key_id=index if key_id is None else key_id, best_score=score,
                    score=score, threshold=threshold, detected=score >= threshold, ber=1 - score,
                    window_scores=scores[index].tolist(), pred_bits=bits[windows[index]].int().tolist(),
                    target_bits=keys[index].int().tolist())

    @torch.inference_mode()
    def attack(self, audio, name):
        if name == 'none':
            return audio
        return self.suite(audio[None].to(self.device), name)[0].cpu()

    def process(self, waveform, sample_rate, mode='embed_and_verify', key_id=0,
                threshold=None, attack_type='none'):
        if mode not in ('embed_and_verify', 'embed', 'detect') or attack_type not in ATTACKS:
            raise ValueError('Invalid mode or attack')
        clean = prepare(waveform, sample_rate)
        result = dict(clean_wav=clean, wm_wav=clean, mask=None, sample_rate=RATE)
        report = dict(mode=mode, key_id=key_id, checkpoint_loaded=self.checkpoint_loaded,
                      attack_type=attack_type, sample_rate=RATE,
                      threshold=self.calibrated_threshold if threshold is None else threshold)
        if mode != 'detect':
            result.update(self.embed(clean, RATE, key_id))
            report.update(snr_db=result['snr_db'], pesq=result['pesq'])
        preview = self.attack(result['wm_wav'], attack_type)
        if mode != 'embed':
            report.update(self.detect(preview, RATE, key_id, threshold))
        result.update(waveform=preview, report=report)
        return result
