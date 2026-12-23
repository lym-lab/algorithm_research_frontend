"""Paired 2-second evaluation, calibrated separately for each channel."""
import argparse
import csv
import json
import random
import sys
from pathlib import Path
from statistics import mean

import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from maskmark.dataset import SyntheticSpeechDataset
from maskmark.infer import EXTENSIONS, RATE, MaskMarkInference, load_audio, prepare
from maskmark.stft import normalize_energy
from maskmark.transforms import EvalTransformSuite
from maskmark.visualize import plot_robustness_bars, plot_roc_and_scores, roc
from scripts.train import calibrate


def excerpts(directory, count, rng):
    if directory is None:
        yield from SyntheticSpeechDataset(size=count, seed=73000)
        return
    files = sorted(p for p in directory.rglob('*') if p.suffix.lower() in EXTENSIONS and p.is_file())
    if not files:
        raise ValueError(f'No audio found in {directory}')
    length = RATE * 2
    for i in range(count):
        if i % len(files) == 0:
            rng.shuffle(files)
        audio = prepare(*load_audio(files[i % len(files)]))
        start = rng.randint(0, max(0, len(audio) - length))
        yield normalize_energy(F.pad(audio[start:start + length], (0, max(0, length - len(audio)))))


def evaluate(engine, directory, count, names, output, label, seed):
    rng = random.Random(seed)
    pairs = {name: ([], []) for name in names}
    snrs, pesqs = [], []
    for clean in excerpts(directory, count, rng):
        key = rng.randrange(64)
        result = engine.embed(clean, RATE, key)
        snrs.append(result['snr_db'])
        if result['pesq'] is not None:
            pesqs.append(result['pesq'])
        for name, (positive, negative) in pairs.items():
            # Replay the random channel settings for the corresponding negative.
            channel_seed = rng.getrandbits(32)
            for audio, scores in ((result['wm_wav'], positive), (clean, negative)):
                torch.manual_seed(channel_seed)
                attacked = engine.attack(audio, name)
                scores.append(engine.detect(attacked, RATE, key)['score'])
    rows = {}
    for name, (pos, neg) in pairs.items():
        threshold = calibrate(torch.tensor(neg))
        rows[name] = dict(threshold=threshold, fpr=mean(x >= threshold for x in neg),
                          auc=roc(pos, neg)[2], ber=1 - mean(pos), snr_db=mean(snrs),
                          pesq=mean(pesqs) if pesqs else None, pesq_count=len(pesqs),
                          **{'tpr@1.00%fpr': mean(x >= threshold for x in pos)})
    output.mkdir(parents=True, exist_ok=True)
    report = dict(dataset=label, num_samples=count, seed=seed, checkpoint_loaded=engine.checkpoint_loaded,
                  quality_reference='before attacks', results=rows)
    (output / 'eval_report.json').write_text(json.dumps(report, indent=2, allow_nan=False), encoding='utf8')
    with (output / 'eval_summary.csv').open('w', newline='', encoding='utf8') as stream:
        writer = csv.DictWriter(stream, fieldnames=['transform', *rows['clean']])
        writer.writeheader()
        for name, row in rows.items():
            writer.writerow(dict(transform=name, **row))
    title = label if engine.checkpoint_loaded else f'{label} · untrained demonstration'
    plot_roc_and_scores(output / 'roc_clean.png', *pairs['clean'], rows['clean']['threshold'], title)
    plot_robustness_bars(output / 'robustness_bars.png', rows, title)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--real-dir', type=Path)
    parser.add_argument('--synth-dir', type=Path)
    parser.add_argument('--synthetic-demo', action='store_true')
    parser.add_argument('--checkpoint', type=Path)
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--num-samples', type=int, default=200)
    parser.add_argument('--seed', type=int, default=73)
    parser.add_argument('--output-dir', type=Path, default=Path('runs/eval'))
    parser.add_argument('--transforms', nargs='+', default=['all'])
    args = parser.parse_args()
    sources = {k: v for k, v in [('real', args.real_dir), ('synthetic', args.synth_dir)] if v}
    if args.synthetic_demo and not sources:
        sources['demo'] = None
    elif not sources or not args.checkpoint or args.synthetic_demo:
        parser.error('Use --synthetic-demo or supply --checkpoint and speech directories')
    names = list(dict.fromkeys(['clean', *','.join(args.transforms).split(',')]))
    suite = EvalTransformSuite
    if args.transforms == ['all']:
        names = list(suite.names + suite.optional)
    if args.num_samples < 1 or set(names) - set(suite.names + suite.optional):
        parser.error('Invalid sample count or transform name')
    torch.manual_seed(args.seed)
    torch.set_num_threads(min(4, torch.get_num_threads()))
    engine = MaskMarkInference(args.checkpoint, args.device)
    for label, directory in sources.items():
        output = args.output_dir if len(sources) == 1 else args.output_dir / label
        evaluate(engine, directory, args.num_samples, names, output, label, args.seed)


if __name__ == '__main__':
    main()
