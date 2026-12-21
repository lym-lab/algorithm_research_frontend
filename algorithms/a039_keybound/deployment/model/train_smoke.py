"""Train and evaluate a compact KeyBound-inspired model on 1 s LibriSpeech clips."""

import argparse
import json
import random
import time
import wave
from pathlib import Path

import soundfile as sf
import torch
import torch.nn.functional as F
from torch import nn
from torchaudio.transforms import MelSpectrogram

from seanet_watermark import LATENT_CHANNELS, build_encoder, build_generator


SAMPLE_RATE = 16000
BITS = 16
HOP = 160
ARCHITECTURES = ('compact', 'seanet')
ROOT = Path(__file__).resolve().parent


class Watermarker(nn.Module):
    def __init__(self, host_bound=True, architecture='compact', learned_strength=False):
        super().__init__()
        if architecture not in ARCHITECTURES:
            raise ValueError(f'Unknown watermark architecture: {architecture}')
        self.architecture = architecture
        self.host_bound = host_bound
        self.learned_strength = learned_strength
        dimensions = LATENT_CHANNELS if architecture == 'seanet' else 64
        self.mel = MelSpectrogram(SAMPLE_RATE, n_fft=400, hop_length=HOP, n_mels=40)
        self.host = nn.Conv1d(40, 2 * dimensions, 3, padding=1)
        self.payload = nn.Linear(BITS, dimensions)
        if architecture == 'seanet':
            self.generator = build_generator()
            self.encoder = build_encoder()
        else:
            self.generator = nn.Sequential(
                nn.Conv1d(dimensions, dimensions, 3, padding=1),
                nn.GELU(),
                nn.ConvTranspose1d(dimensions, 1, 320, stride=HOP, padding=80),
            )
            self.encoder = nn.Sequential(
                nn.Conv1d(1, dimensions, 320, stride=HOP, padding=80),
                nn.GELU(),
                nn.Conv1d(dimensions, dimensions, 3, padding=1),
                nn.GELU(),
            )
        self.presence = nn.Conv1d(dimensions, 1, 1)
        self.message = nn.Conv1d(dimensions, BITS, 1)

    def embed(self, audio, bits, key, snr_db):
        masked = (bits ^ key).float() * 2 - 1
        code = self.payload(masked).unsqueeze(-1).expand(-1, -1, audio.shape[-1] // HOP)
        if self.host_bound:
            features = self.mel(audio).clamp_min(1e-6).log()[..., :-1]
            features = (features + 5) / 5
            scale, bias = self.host(features).chunk(2, dim=1)
            code = code * (1 + scale.tanh()) + bias.tanh()
        residual = self.generator(code).squeeze(1)
        if self.learned_strength:
            return audio + residual
        host_rms = audio.square().mean(dim=1, keepdim=True).clamp_min(1e-8).sqrt()
        residual_rms = residual.square().mean(dim=1, keepdim=True).clamp_min(1e-8).sqrt()
        return audio + residual / residual_rms * host_rms * 10 ** (-snr_db / 20)

    def detect(self, audio):
        rms = audio.square().mean(dim=1, keepdim=True).clamp_min(1e-8).sqrt()
        features = self.encoder((audio / rms).unsqueeze(1))
        presence = self.presence(features).squeeze(1)
        message = (self.message(features) * presence.softmax(dim=-1).unsqueeze(1)).sum(-1)
        return presence.sigmoid().mean(-1), message


def load_clips(directory, count, seed, speaker_ids=None, passes=1):
    files = sorted(path for path in directory.rglob('*.flac')
                   if speaker_ids is None or path.parent.parent.name in speaker_ids)
    rng = random.Random(seed)
    rng.shuffle(files)
    clips = []
    for path in files * passes:
        with sf.SoundFile(path) as recording:
            if recording.samplerate != SAMPLE_RATE or recording.channels != 1:
                continue
            if len(recording) < SAMPLE_RATE:
                continue
            start = rng.randrange(len(recording) - SAMPLE_RATE + 1)
            recording.seek(start)
            clip = torch.from_numpy(recording.read(SAMPLE_RATE, dtype='float32'))
        if clip.square().mean() < 1e-5:
            continue
        clips.append(clip * (0.8 / clip.abs().max()))
        if len(clips) == count:
            return torch.stack(clips)
    raise ValueError(f'Found {len(clips)} usable clips in {directory}, expected {count}')


def random_bits(count, device, generator=None):
    return torch.randint(2, (count, BITS), device=device, dtype=torch.bool, generator=generator)


def pcm16(audio):
    return (audio.clamp(-1, 1) * 32767).round().to(torch.int16)


def embed_in_batches(model, audio, bits, key, snr_db, batch_size=12):
    batches = zip(audio.split(batch_size), bits.split(batch_size), key.split(batch_size))
    return torch.cat([model.embed(waveform, payload, secret, snr_db)
                      for waveform, payload, secret in batches])


def detect_in_batches(model, waveforms, batch_size=32):
    scores, logits = zip(*(model.detect(batch) for batch in waveforms.split(batch_size)))
    return torch.cat(scores), torch.cat(logits)


def save_wav(path, samples):
    with wave.open(str(path), 'wb') as file:
        file.setparams((1, 2, SAMPLE_RATE, 0, 'NONE', 'not compressed'))
        file.writeframes(samples.cpu().numpy().tobytes())


@torch.no_grad()
def evaluate(model, calibration, audio, snr_db, output):
    model.eval()
    bits = random_bits(len(audio), audio.device)
    key = random_bits(len(audio), audio.device)
    marked = embed_in_batches(model, audio, bits, key, snr_db)
    encoded = pcm16(marked)
    decoded_wav = encoded.float() / 32767
    threshold = torch.quantile(detect_in_batches(model, calibration)[0], 0.99)
    score, logits = detect_in_batches(model, decoded_wav)
    predicted = logits.gt(0)
    correct = ((predicted ^ key) == bits)
    wrong_key = random_bits(len(audio), audio.device)
    while (wrong_key == key).all(-1).any():
        same = (wrong_key == key).all(-1)
        wrong_key[same] = random_bits(int(same.sum()), audio.device)
    wrong = ((predicted ^ wrong_key) == bits)
    detected = score >= threshold
    accepted = detected & (correct.sum(-1) >= 14)
    example = int(accepted.to(torch.int64).argmax())
    save_wav(output / 'original.wav', pcm16(audio[example]))
    save_wav(output / 'watermarked.wav', encoded[example])
    return {
        'threshold': float(threshold),
        'calibration_clips': len(calibration),
        'test_clips': len(audio),
        'detection_rate': float(detected.float().mean()),
        'clean_false_positive_rate': float((detect_in_batches(model, audio)[0] >= threshold).float().mean()),
        'correct_key_bit_accuracy': float(correct.float().mean()),
        'wrong_key_bit_accuracy': float(wrong.float().mean()),
        'attribution_rate': float(accepted.float().mean()),
        'snr_db': float((10 * torch.log10(audio.square().sum(-1) / (decoded_wav - audio).square().sum(-1))).mean()),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--steps', type=int, default=200)
    parser.add_argument('--batch-size', type=int, default=2)
    parser.add_argument('--architecture', choices=ARCHITECTURES, default='compact')
    parser.add_argument('--snr-ramp-steps', type=int, default=150)
    parser.add_argument('--data', type=Path, default=ROOT / 'data' / 'LibriSpeech')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if min(args.steps, args.batch_size, args.snr_ramp_steps) <= 0:
        parser.error('steps, batch size and SNR ramp steps must be positive')
    if args.output is None:
        args.output = ROOT / 'outputs' / ('smoke' if args.architecture == 'compact' else 'smoke-seanet')
    if not torch.cuda.is_available():
        raise RuntimeError('This smoke run requires CUDA to measure GPU performance')

    torch.manual_seed(39)
    torch.set_float32_matmul_precision('high')
    device = torch.device('cuda')
    torch.backends.cudnn.allow_tf32 = True
    train_pool = load_clips(args.data / 'dev-clean', 384, 1).to(device)
    test_pool = load_clips(args.data / 'test-clean', 320, 2).to(device)
    calibration, test = test_pool[:192], test_pool[192:]
    model = Watermarker(architecture=args.architecture).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    args.output.mkdir(parents=True, exist_ok=True)
    print(f'{torch.cuda.get_device_name()} | {torch.__version__} | {len(train_pool)} training clips', flush=True)

    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    for step in range(1, args.steps + 1):
        indices = torch.randint(len(train_pool), (args.batch_size,), device=device)
        audio = train_pool[indices]
        bits = random_bits(len(audio), device)
        key = random_bits(len(audio), device)
        snr_db = min(22.0, 10.0 + 12.0 * step / args.snr_ramp_steps)
        marked = model.embed(audio, bits, key, snr_db)
        presence, logits = model.detect(torch.cat((audio, marked)))
        labels = torch.cat((torch.zeros_like(presence[:len(audio)]), torch.ones_like(presence[len(audio):])))
        presence_loss = F.binary_cross_entropy(presence, labels)
        message_loss = F.binary_cross_entropy_with_logits(logits[len(audio):], (bits ^ key).float())
        loss = message_loss + 0.5 * presence_loss
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if step == 1 or step % max(50, args.steps // 10) == 0 or step == args.steps:
            print(f'step {step}/{args.steps} | loss {loss.item():.4f} | target SNR {snr_db:.1f} dB', flush=True)
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    report = {
        'device': torch.cuda.get_device_name(),
        'torch_version': torch.__version__,
        'steps': args.steps,
        'batch_size': args.batch_size,
        'architecture': args.architecture,
        'snr_ramp_steps': args.snr_ramp_steps,
        'parameters': sum(parameter.numel() for parameter in model.parameters()),
        'training_clips': len(train_pool),
        'training_seconds': elapsed,
        'ms_per_step': 1000 * elapsed / args.steps,
        'training_peak_allocated_mib': torch.cuda.max_memory_allocated() / 2**20,
        'training_peak_reserved_mib': torch.cuda.max_memory_reserved() / 2**20,
    }
    report.update(evaluate(model, calibration, test, snr_db, args.output))
    torch.save(model.state_dict(), args.output / 'weights.pt')
    summary = json.dumps(report, indent=2)
    (args.output / 'metrics.json').write_text(summary + '\n', encoding='utf-8')
    print(summary, flush=True)


if __name__ == '__main__':
    main()
