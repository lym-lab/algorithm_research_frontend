"""Scan sample offsets on a fixed clip without changing its true crop boundary.

Diagnostic only: no watermark ground truth or crop start is supplied. This does
not reconstruct a watermark and does not claim to improve the original method.
"""
import argparse
import csv
import json
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'algorithm_source'))
from watermark import read_wav, segment_length, graph_basis, transform, STRENGTH, BITS_PER_SEGMENT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reference', type=Path, required=True)
    parser.add_argument('--evidence', type=Path, required=True)
    parser.add_argument('--offsets', default='-500,-300,-100,-1,0,1,100,300,500')
    args = parser.parse_args()
    offsets = [int(x) for x in args.offsets.split(',')]
    original = read_wav(args.reference)
    clip = read_wav(args.evidence.with_suffix('.wav'))
    evidence = json.loads(args.evidence.read_text(encoding='utf-8'))
    candidates = evidence['extract']['diagnostics']['correlation_candidates']
    length, basis = segment_length(original), graph_basis()
    rows = []
    for candidate in candidates:
        index = candidate['segment']
        clean = original[index * length:(index + 1) * length]
        centered = clean - clean.mean()
        coefficients, _ = transform(clean, basis)
        singular = np.linalg.svd(coefficients, compute_uv=False)
        for offset in offsets:
            position = candidate['sample'] + offset
            row = {'segment': index, 'peak_sample': candidate['sample'], 'offset_samples': offset,
                   'tested_sample': position, 'status': 'out_of_bounds', 'correlation': None,
                   'max_bit_residual': None, 'passes_both_thresholds': False}
            if 0 <= position <= len(clip) - length:
                attacked = clip[position:position + length]
                centered_attacked = attacked - attacked.mean()
                denominator = np.sqrt(np.sum(centered ** 2) * np.sum(centered_attacked ** 2))
                score = float(np.dot(centered, centered_attacked) / denominator) if denominator > 1e-12 else 0.0
                changed, _ = transform(attacked, basis)
                delta = (np.linalg.svd(changed, compute_uv=False) - singular) / STRENGTH
                delta -= 2 * np.arange(BITS_PER_SEGMENT - 1, -1, -1)
                residual = float(np.max(np.minimum(np.abs(delta), np.abs(delta - 1))))
                row.update(status='measured', correlation=score, max_bit_residual=residual,
                           passes_both_thresholds=score >= 0.98 and residual <= 0.1)
            rows.append(row)
    target = args.evidence.with_suffix('.alignment.csv')
    with target.open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary = {'offsets_samples': offsets, 'fixed_clip': str(args.evidence.with_suffix('.wav')),
               'ground_truth_used': False, 'rows': len(rows),
               'passes_per_offset': {str(offset): sum(r['passes_both_thresholds'] for r in rows if r['offset_samples'] == offset) for offset in offsets}}
    args.evidence.with_suffix('.alignment.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    print(json.dumps(summary))


if __name__ == '__main__':
    main()
