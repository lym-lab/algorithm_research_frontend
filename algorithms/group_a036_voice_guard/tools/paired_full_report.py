"""Check the long-budget VG run against the original 40 paired references."""
from pathlib import Path
import argparse
import json
from statistics import mean

from paired_report import EVIDENCE, OUT, METHODS, audit, read, score
from spectrum_report import quality, paired_interval


def collect(root, plan, rows):
    results = []
    for r in rows:
        u = r['utterance']
        folder = root / u
        record = read(folder / 'result.json')
        if (record['target'] != r['vg_target'] or record['steps'] != [3000, 1500]
                or record['seed'] != plan['seed'] or record['eps'] != plan['eps']
                or set(record['vc']) != set(plan['contents'])):
            raise ValueError('Protocol mismatch: ' + u)
        if (record['stage2'] != [s['steps'] for s in record['search']]
                or any(not 1 <= n <= 1500 for n in record['stage2'])
                or bool(record['stage2']) != (record['stage'] == 2)):
            raise ValueError('Search trace mismatch: ' + u)
        ref = score(record['ref'], folder / 'reference.wav')
        vc = {c: score(record['vc'][c], folder / (c+'.wav')) for c in plan['contents']}
        for role in (ref, *vc.values()):
            quality(role, u[:4])
        results.append(dict(utterance=u, reference=ref, converted=vc,
                            **{k: record[k] for k in ('target', 'device', 'seed', 'steps', 'eps',
                                'stage', 'stage2', 'search', 'selected_weight', 'seconds')}))
    return results


def compare(rows, full):
    passed = {m: set() for m in (*METHODS, 'vg-full')}
    good = set()
    changed = 0
    if len(full) != len(rows):
        raise ValueError('Expected one complete result for every reference')
    for row, candidate in zip(rows, full):
        u = row['utterance']
        if (candidate['utterance'] != u or candidate['target'] != row['vg_target']
                or candidate['steps'] != [3000, 1500] or set(candidate['converted']) != set(row['controls'])):
            raise ValueError('Reference alignment error')
        if quality(candidate['reference'], u[:4]):
            good.add(u)
        for c, scores in row['pairs'].items():
            for m in METHODS:
                if quality(row['refs'][m], u[:4]) and not quality(scores[m], u[:4]):
                    passed[m].add((u, c))
            vc = candidate['converted'][c]
            if u in good and not quality(vc, u[:4]):
                passed['vg-full'].add((u, c))
                changed += int(vc['asv_ge2e'] != u[:4])
    after = passed['vg-full']
    total = sum(len(r['pairs']) for r in rows)
    if len(rows) != 40 or total != 46:
        raise ValueError('Incomplete original pairs')
    return dict(eligible=total, success=len(after), quality=len(good), identity=changed,
                mos=mean(r['reference']['mos_original'] for r in full),
                wer=mean(r['reference']['wer_small_en'] for r in full),
                full_minus_other={m: dict(gains=sorted(after-passed[m]), losses=sorted(passed[m]-after),
                    interval_pp=paired_interval(rows, dict(before=passed[m], after=after))) for m in METHODS})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, default=OUT/'blind'/'vg-full')
    parser.add_argument('--export', type=Path, help='Write only after checking all 200 WAV files')
    parser.add_argument('--read', type=Path, help='Recompute from a previously verified JSON export')
    args = parser.parse_args()
    plan, rows = read(EVIDENCE/'blind.json'), read(EVIDENCE/'results.json')
    baseline = audit(plan, rows)
    if args.read:
        saved = read(args.read)
        full = saved['rows']
        if any(r['seed'] != plan['seed'] or r['eps'] != plan['eps'] for r in full):
            raise ValueError('Mismatched seed or perturbation bound')
    else:
        full = collect(args.run, plan, rows)
    summary = dict(original=baseline, full=compare(rows, full))
    if args.read and saved.get('summary') != json.loads(json.dumps(summary, allow_nan=False)):
        raise ValueError('Recorded and recomputed summary disagree')
    if args.export and not args.read:
        args.export.parent.mkdir(parents=True, exist_ok=True)
        args.export.write_text(json.dumps(dict(rows=full, summary=summary), indent=2, allow_nan=False)+'\n', encoding='utf8')
    print(json.dumps(summary, indent=2, allow_nan=False))
