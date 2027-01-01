from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from main.melshield import mel_shield_embed, mel_shield_decode
from utils.audio import extract_diffwave_mel_from_wav, run_diffwave_inference_cli


def main() -> int:
    parser = argparse.ArgumentParser(description='Embed a watermark and extract it from the saved output audio.')
    parser.add_argument('--method', choices=['melshield', 'wavmark'], default='melshield')
    parser.add_argument('--input', type=Path, required=True, help='MelShield: clean .npy Mel or 22050 Hz WAV; WavMark: WAV')
    parser.add_argument('--model', type=Path, help='DiffWave checkpoint (required for MelShield)')
    parser.add_argument('--out-dir', type=Path, default=Path('outputs'))
    parser.add_argument('--bits', help='Binary message; defaults to 32 seeded random bits')
    parser.add_argument('--key', type=int, default=1234, help='MelShield watermark key: a non-negative integer')
    parser.add_argument('--seed', type=int, default=1234)
    parser.add_argument('--alpha', type=float, default=0.005)
    parser.add_argument('--freq-start', type=int, default=20)
    parser.add_argument('--freq-end', type=int, default=55)
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--full-sampling', action='store_true', help='Use the full DiffWave schedule instead of fast sampling')
    args = parser.parse_args()

    source = args.input.resolve()
    if not source.is_file():
        parser.error(f'Input file not found: {source}')
    if args.threads < 1:
        parser.error('--threads must be positive')
    bits = args.bits if args.bits is not None else ''.join(map(str, np.random.default_rng(args.seed).integers(0, 2, 32)))
    if not bits or any(b not in '01' for b in bits):
        parser.error('--bits must be a non-empty binary string')
    if args.method == 'melshield':
        if args.key < 0:
            parser.error('--key must be a non-negative integer for MelShield')
        if args.model is None or not args.model.is_file():
            parser.error('--model must point to an existing DiffWave checkpoint')
        if not 0 <= args.freq_start < args.freq_end <= 80:
            parser.error('Frequency range must satisfy 0 <= start < end <= 80')
        if args.alpha <= 0 or not np.isfinite(args.alpha):
            parser.error('--alpha must be finite and positive')
    elif len(bits) != 32:
        parser.error('WavMark requires exactly 32 bits')

    out = args.out_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)
    wav_path = out / 'watermarked.wav'
    if source == wav_path:
        parser.error('Input audio must not be the output watermarked.wav')
    direct_bits = None

    if args.method == 'melshield':
        clean = np.load(source, allow_pickle=False) if source.suffix.lower() == '.npy' else extract_diffwave_mel_from_wav(source)
        if clean.ndim == 3 and clean.shape[0] == 1:
            clean = clean[0]
        if clean.ndim != 2 or clean.shape[0] != 80 or clean.shape[1] < 1 or not np.isfinite(clean).all():
            parser.error('Expected finite DiffWave Mel data with shape [80, T] or [1, 80, T]')
        if clean.min() < 0 or clean.max() > 1:
            parser.error('DiffWave Mel values must be normalized to [0, 1]')
        marked, meta = mel_shield_embed(clean, bits, alpha=args.alpha, key=args.key,
                                        freq_range=(args.freq_start, args.freq_end))

        meta.pop('bits_str', None)
        np.save(out / 'clean_mel.npy', clean)
        np.save(out / 'watermarked_mel.npy', marked)
        direct_bits, _ = mel_shield_decode(marked, clean, meta)
        print('Generating DiffWave audio...', flush=True)
        run_diffwave_inference_cli(Path(__file__).resolve().parents[1], args.model.resolve(),
                                  out / 'watermarked_mel.npy', wav_path,
                                  fast=not args.full_sampling, seed=args.seed, threads=args.threads)
        detected = extract_diffwave_mel_from_wav(wav_path)
        decoded, scores = mel_shield_decode(detected, clean, meta)
    else:

        import soundfile as sf
        import torch
        from wm.wavmark_api import wavmark_embed_audio, wavmark_decode_audio
        torch.manual_seed(args.seed)
        torch.set_num_threads(args.threads)
        audio, sr = sf.read(source, dtype='float32', always_2d=True)
        marked, meta = wavmark_embed_audio(audio, sr, bits, key=args.key)
        meta.pop('bits_str', None)
        sf.write(wav_path, marked, meta['sample_rate'], subtype='PCM_16')
        saved_audio, saved_sr = sf.read(wav_path, dtype='float32')
        decoded, scores = wavmark_decode_audio(saved_audio, saved_sr, meta)

    errors = sum(a != b for a, b in zip(bits, decoded)) + abs(len(bits) - len(decoded))
    report = dict(method=args.method, input=str(source), seed=args.seed, expected_bits=bits,
                  decoded_bits=decoded, bit_errors=errors, bit_accuracy=1-errors/len(bits),
                  exact_match=bits == decoded, direct_mel_decoded_bits=direct_bits,
                  metadata=meta, scores=scores, output_audio=str(wav_path))
    (out / 'metadata.json').write_text(json.dumps(meta, indent=2), encoding='utf-8')
    (out / 'result.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(f'Expected: {bits}\nDecoded:  {decoded}\nBit errors: {errors}/{len(bits)}')
    print(f'Exact match: {bits == decoded}\nReport: {out / "result.json"}')
    return 0 if bits == decoded else 1


if __name__ == '__main__':
    raise SystemExit(main())
