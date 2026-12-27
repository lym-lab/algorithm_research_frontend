"""Inspect existing correlation candidates using the unchanged residual formula."""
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
    args = parser.parse_args()
    evidence = json.loads(args.evidence.read_text(encoding='utf-8'))
    candidates = evidence['extract']['diagnostics']['correlation_candidates']
    reference = read_wav(args.reference)
    clip = read_wav(args.evidence.with_suffix('.wav'))
    length, basis = segment_length(reference), graph_basis()
    rows = []
    for match in candidates:
        row = dict(match)
        row['correlation_pass'] = row['correlation'] >= 0.98
        row['max_bit_residual'] = None
        row['residual_pass'] = None
        if row['correlation_pass']:
            start, position = row['segment'] * length, row['sample']
            clean, _ = transform(reference[start:start + length], basis)
            marked, _ = transform(clip[position:position + length], basis)
            delta = (np.linalg.svd(marked, compute_uv=False)
                     - np.linalg.svd(clean, compute_uv=False)) / STRENGTH
            delta -= 2 * np.arange(BITS_PER_SEGMENT - 1, -1, -1)
            residual = float(np.max(np.minimum(np.abs(delta), np.abs(delta - 1))))
            row['max_bit_residual'] = residual
            row['residual_pass'] = residual <= 0.1
        rows.append(row)
    output = args.evidence.with_suffix('.residuals.csv')
    with output.open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=['segment', 'sample', 'correlation',
                               'correlation_pass', 'max_bit_residual', 'residual_pass'])
        writer.writeheader()
        writer.writerows(rows)
    residuals = [r['max_bit_residual'] for r in rows if r['correlation_pass']]
    summary = {'correlation_threshold': 0.98, 'residual_threshold': 0.1,
               'all_segments': len(rows), 'correlation_pass_count': len(residuals),
               'residual_pass_count': sum(r['residual_pass'] is True for r in rows),
               'residual_min': min(residuals) if residuals else None,
               'residual_max': max(residuals) if residuals else None}
    args.evidence.with_suffix('.residuals.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    print(json.dumps(summary))


if __name__ == '__main__':
    main()
