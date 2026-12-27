"""Validate the full supplied-data matrix and consolidate its measured results."""
import argparse
import csv
import hashlib
import json
from pathlib import Path, PureWindowsPath
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def read_rows(file):
    with file.open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def write_rows(file, rows):
    with file.open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--batch', type=Path, required=True)
    parser.add_argument('--diagnose', action='store_true')
    args = parser.parse_args()
    batch = args.batch.resolve()
    completion = json.loads((batch / 'batch_completion.json').read_text())
    if len(completion) != 5 or any(x['exit_code'] for x in completion):
        raise ValueError('All five sample processes must finish successfully')
    config = json.loads((ROOT / 'config.real.portable.json').read_text())
    samples = {s['id']: s for s in config['samples']}
    expected = {(s, c, crop['id'] + '_offset_0') for s in samples for c in config['conditions'] for crop in config['crops']}
    rows = []
    evidence = {}
    for file in sorted(batch.rglob('results.csv')):
        for row in read_rows(file):
            key = (row['sample'], row['condition'], row['crop'])
            if key in evidence:
                raise ValueError(f'Duplicate formal case: {key}')
            proof = file.parent / row['evidence'].replace('\\', '/')
            data = json.loads(proof.read_text(encoding='utf-8'))
            if data['row']['status'] != row['status'] or any(str(data['row'][field]) != row[field] for field in ['run_id', 'sample', 'condition', 'crop', 'true_start_sample', 'true_end_sample']):
                raise ValueError('CSV/evidence disagreement')
            if row['status'] not in {'ok', 'extraction_failed'}:
                raise ValueError(f'Processing or harness error must be resolved: {key}, {row["error"]}')
            if row['status'] == 'ok':
                bits = data['extract']['bits']
                truth = ''.join((ROOT / samples[row['sample']]['watermark_bits']).read_text().split())
                errors = sum(a != b for a, b in zip(bits, truth))
                if len(bits) != 4096 or int(row['error_bits']) != errors or float(row['ber']) != errors / 4096:
                    raise ValueError('Incorrect BER')
            elif row['ber'] or row['error_bits']:
                raise ValueError('Failed recovery must have blank BER/error_bits')
            extracted = data.get('extract', {})
            candidates = extracted.get('diagnostics', {}).get('correlation_candidates', [])
            correlation_pass = sum(c['correlation'] >= 0.98 for c in candidates)
            row['correlation_candidates_pass'] = correlation_pass
            if row['status'] == 'ok':
                row['failure_stage'] = ''
            elif not correlation_pass:
                row['failure_stage'] = 'correlation_gate'
            elif int(row['matched_segments'] or 0) == 0:
                row['failure_stage'] = 'singular_value_residual_gate'
            else:
                row['failure_stage'] = 'reconstruction_consistency'
            row['evidence'] = proof.relative_to(ROOT).as_posix()
            evidence[key] = proof
            rows.append(row)
    if set(evidence) != expected or len(rows) != 330:
        raise ValueError(f'Incomplete matrix: {len(rows)}/330')
    # Verify inputs remained unchanged throughout the batch.
    for metadata in batch.rglob('metadata.json'):
        document = json.loads(metadata.read_text(encoding='utf-8'))
        for file, digest in document['input_sha256'].items():
            name = PureWindowsPath(file).name if '\\' in file else Path(file).name
            current = ROOT / 'audio_real' / name
            if not current.is_file():
                current = Path(file)
            if hashlib.sha256(current.read_bytes()).hexdigest() != digest:
                raise ValueError('Input changed after execution')
    order = {c: i for i, c in enumerate(config['conditions'])}
    rows.sort(key=lambda r: (r['sample'], order[r['condition']], r['crop']))
    write_rows(ROOT / 'results.csv', rows)
    summaries = []
    for condition in config['conditions']:
        group = [r for r in rows if r['condition'] == condition]
        success = [r for r in group if r['status'] == 'ok']
        ber = [float(r['ber']) for r in success]
        summaries.append({'condition': condition, 'tests': len(group), 'full_recovery': len(success),
                          'extraction_failed': len(group) - len(success),
                          'location_correct': sum(r['location_success'] == 'True' for r in group),
                          'location_wrong': sum(r['location_success'] == 'False' for r in group),
                          'location_unknown': sum(r['location_success'] == '' for r in group),
                          'ber_min_when_recovered': min(ber) if ber else '',
                          'ber_max_when_recovered': max(ber) if ber else '',
                          'correlation_gate_failures': sum(r['failure_stage'] == 'correlation_gate' for r in group),
                          'residual_gate_failures': sum(r['failure_stage'] == 'singular_value_residual_gate' for r in group),
                          'reconstruction_failures': sum(r['failure_stage'] == 'reconstruction_consistency' for r in group)})
    write_rows(ROOT / 'condition_summary.csv', summaries)
    baseline = [r for r in rows if r['condition'] == 'baseline']
    verification = {'formal_batch': str(batch.relative_to(ROOT)), 'formal_cases': len(rows),
                    'audio_input_files': len(samples), 'unique_cases': len(evidence),
                    'processing_errors': 0, 'evidence_csv_agreement': True,
                    'ber_recomputed_from_saved_bits': True, 'input_hashes_unchanged': True,
                    'baseline_full_recovery': sum(r['status'] == 'ok' for r in baseline),
                    'baseline_cases': len(baseline)}
    (ROOT / 'formal_verification.json').write_text(json.dumps(verification, indent=2), encoding='utf-8')
    if args.diagnose:
        for sample in samples.values():
            for condition in ['baseline', 'mp3_128']:
                proof = evidence[(sample['id'], condition, 'T04_offset_0')]
                for script in ['diagnose_residuals.py', 'scan_alignment.py']:
                    suffix = '.residuals.json' if script == 'diagnose_residuals.py' else '.alignment.json'
                    if proof.with_suffix(suffix).exists():
                        continue
                    subprocess.run([sys.executable, str(ROOT / 'scripts' / script), '--reference',
                                    str(ROOT / sample['reference']), '--evidence', str(proof)], check=True)
    print(json.dumps(verification, indent=2))


if __name__ == '__main__':
    main()
