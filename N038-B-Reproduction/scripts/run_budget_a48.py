"""Supplementary A48 runs using the paper's 10-100 epoch / patience-10 budget.

The frozen B primary table uses 10 epochs to match A's formal A48 weights. This
script records a separate validation-only check of the paper's early-stopping
budget without replacing the primary weights. It uses the same inputs, payload,
selection metric and validation full-length protocol.
"""
import os
for name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ[name] = '1'
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import redirect_stdout
import argparse
import io
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from n038b.a48 import A48Adapter
from n038b.a48_data import OUT, SEEDS, load_inputs, require, sha, write_json
from n038b.a48_examples import load_group
from n038b.models import build_model
from n038b.training import TrainingConfig, train_model
from run_a48_b import RUNS, load_best, score


def job(name, seed, threads):
    torch.set_num_threads(threads)
    model_name, optimizer, activation = RUNS[name]
    A48Adapter(seed)
    train_x, train_y, meta = load_group(seed, 'train')
    val_x, val_y, _ = load_group(seed, 'selection')
    folder = OUT / 'budget' / name / f'seed{seed}'
    folder.mkdir(parents=True, exist_ok=True)
    result = folder / 'report.json'
    if result.exists():
        r = json.loads(result.read_text(encoding='utf8'))
        require(r['input_id'] == meta['input_id'] and
                r['checkpoint_sha256'] == sha((folder / r['weights']).read_bytes()),
                'Run identity mismatch')
        return name, seed, 'already completed'
    cfg = TrainingConfig(
        model=model_name, optimizer=optimizer, activation=activation, loss='mse',
        seed=seed, min_epochs=10, epochs=100, patience=10, batch_size=32,
        learning_rate=.001,
        data_role='A48 full-budget supplementary: training clips 60-64s, selection 130-134s')
    loaders = []
    for is_train, x, y in [(True, train_x, train_y), (False, val_x, val_y)]:
        loaders.append(torch.utils.data.DataLoader(
            torch.utils.data.TensorDataset(torch.from_numpy(x), torch.from_numpy(y)),
            batch_size=32, shuffle=is_train,
            generator=torch.Generator().manual_seed(seed + 1057)))
    saved = folder / 'trained.json'
    if not saved.exists():
        with redirect_stdout(io.StringIO()):
            train = train_model(*loaders, cfg, folder)
        train['checkpoint'] = Path(train['checkpoint']).name
        train['input_id'] = meta['input_id']
        write_json(saved, train)
    train = json.loads(saved.read_text(encoding='utf8'))
    require(train['input_id'] == meta['input_id'] and train['config'] == vars(cfg),
            'Stale training')
    path = folder / train['checkpoint']
    best, epoch = load_best(path)
    require(epoch == min(train['history'], key=lambda x: x['validation_loss'])['epoch'],
            'Selection mismatch')
    vx, vy, vmeta = load_group(seed, 'validation')
    evaluation = score(best, vx, vy, vmeta['records'], seed)
    require(evaluation['validation']['full']['bits'] == 352256, 'Incomplete coverage')
    report = dict(
        name=name, seed=seed, config=vars(cfg), input_id=meta['input_id'],
        weights=path.name, checkpoint_sha256=sha(path.read_bytes()),
        test_accessed=False, best_epoch=epoch,
        elapsed_train_s=train['elapsed_seconds'],
        peak_rss_sampled=train['sampled_peak_rss_bytes'],
        parameters=train['parameter_count'], epochs_completed=train['epochs_completed'],
        **evaluation)
    write_json(result, report)
    return name, seed, round(train['elapsed_seconds'], 2), round(report['inference_s'], 2), \
        evaluation['validation']['full']['ber']


def summarize(names=None):
    # Include every completed supplementary run, even if this invocation only
    # trained a subset (a later DCNN invocation must not drop earlier groups).
    available = sorted({p.parent.parent.name
                        for p in (OUT / 'budget').glob('*/seed*/report.json')})
    rows = []
    for name in available:
        for seed in SEEDS:
            path = OUT / 'budget' / name / f'seed{seed}' / 'report.json'
            if not path.exists():
                continue
            r = json.loads(path.read_text(encoding='utf8'))
            full = r['validation']['full']
            rows.append(dict(name=name, seed=seed, best_epoch=r['best_epoch'],
                             epochs_completed=r.get('epochs_completed'),
                             training_s=r['elapsed_train_s'], ber=full['ber'],
                             errors=full['errors'], bits=full['bits'],
                             exact_images=full['exact_images'],
                             accuracy=full['accuracy'], precision=full['precision'],
                             recall=full['recall'], f1=full['f1']))
    if not rows:
        return
    path = OUT / 'budget' / 'summary.csv'
    import csv
    with path.open('w', newline='', encoding='utf-8-sig') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--names', nargs='+', choices=RUNS, default=['dcnn'])
    parser.add_argument('--seeds', type=int, nargs='+', choices=SEEDS, default=SEEDS)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--threads', type=int, default=3)
    args = parser.parse_args()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        jobs = [pool.submit(job, n, s, args.threads)
                for n in dict.fromkeys(args.names) for s in dict.fromkeys(args.seeds)]
        for done in as_completed(jobs):
            print(done.result(), flush=True)
    summarize(list(dict.fromkeys(args.names)))
