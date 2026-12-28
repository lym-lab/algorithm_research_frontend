"""Official SilentCipher mono WAV round trip, local checkpoints only."""
import argparse
import json
import sys
from pathlib import Path
from time import perf_counter, time_ns
import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT / 'projects/silentcipher'


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--audio', type=Path, default=REPO / 'examples/colab/test.wav')
    parser.add_argument('--model', choices=['16k', '44.1k'], default='44.1k')
    parser.add_argument('--message', nargs=5, type=int, default=[123,234,111,222,11])
    parser.add_argument('--check-only', action='store_true')
    args = parser.parse_args()
    if any(not 0 <= v <= 255 for v in args.message):
        parser.error('Expected five bytes (0..255)')
    x, rate = sf.read(args.audio, dtype='float32')
    if x.ndim != 1 or not np.isfinite(x).all() or not np.any(x):
        parser.error('Expected non-silent, finite, mono input')
    print('Input:', rate, 'Hz,', len(x)/rate, 's; payload:', args.message)
    folder = '16_khz/97561_iteration' if args.model == '16k' else '44_1_khz/73999_iteration'
    ckpt = ROOT / 'weights/A018/Models' / folder
    config = ckpt / 'hparams.yaml'
    missing = [n for n in ('enc_c.ckpt','dec_c.ckpt','dec_m_0.ckpt','hparams.yaml') if not (ckpt/n).is_file()]
    if missing:
        print('Not ready: missing', missing)
        return 2
    if args.model == '16k':
        print('16k checkpoint uses 15 payload symbols; incompatible with the 20-symbol demo.')
        return 2
    if args.check_only:
        return 0
    from decode_a018 import load_model, encode_aligned, decode_checked
    model = load_model()
    dest = ROOT / 'results/A018' / args.model / str(time_ns())
    dest.mkdir(parents=True)
    start = perf_counter()
    y, sdr, extra = encode_aligned(model, x, rate, args.message)
    elapsed = perf_counter()-start
    if not np.isfinite(y).all():
        raise ValueError('Nonfinite output')
    sf.write(dest/'marked.wav', y, rate, subtype='PCM_16')
    saved, sr = sf.read(dest/'marked.wav', dtype='float32')
    def decode(wave, sample_rate):
        return decode_checked(model, wave, sample_rate)
    result = decode(saved, sr)
    control = decode(x, rate)
    def matches(r):
        return bool(r.get('status') and r.get('messages') is not None and len(r['messages']) and list(r['messages'][0]) == args.message)
    report = dict(input=args.audio.name, extra_frames=extra, model=args.model, input_sr=rate, payload=args.message, encode_seconds=elapsed, pre_save_sdr_db=float(sdr), decoded=result, original_control=control, recovered=matches(result), control_matches=matches(control))
    text = json.dumps(report, indent=2, default=lambda v: np.asarray(v).tolist(), allow_nan=False)
    (dest/'result.json').write_text(text, encoding='utf-8')
    print(dest, text)
    return 0 if matches(result) and not matches(control) else 1


if __name__ == '__main__':
    sys.exit(main())
