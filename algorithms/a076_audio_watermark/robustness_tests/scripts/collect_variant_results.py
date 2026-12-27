"""Compare the exploratory 0.3 residual tolerance with the original 0.1 method."""
import csv
import json
import hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def read(file):
    with file.open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def verify(row, file):
    proof = file.parent / row['evidence'].replace('\\', '/')
    data = json.loads(proof.read_text(encoding='utf-8'))
    if row['status'] not in {'ok', 'extraction_failed'}:
        raise ValueError('Resolve processing errors before comparing variants')
    if row['status'] == 'ok':
        truth = ''.join((ROOT / 'audio_real/smoke_watermark.txt').read_text().split())
        bits = data['extract']['bits']
        errors = sum(a != b for a, b in zip(bits, truth))
        if len(bits) != 4096 or errors != int(row['error_bits']) or errors / 4096 != float(row['ber']):
            raise ValueError('Variant BER mismatch')
    elif row['ber']:
        raise ValueError('Failed variant must have blank BER')
    return proof.relative_to(ROOT).as_posix()


def main():
    original = {(r['sample'], r['condition'], r['crop']): r for r in read(ROOT / 'results.csv')}
    batch = sorted((ROOT / 'runs_variant').glob('batch_*'))[-1]
    done = json.loads((batch / 'batch_completion.json').read_text())
    if len(done) != 5 or any(r['exit_code'] for r in done):
        raise ValueError('Incomplete variant batch')
    comparisons = []
    for file in batch.rglob('results.csv'):
        for row in read(file):
            proof = verify(row, file)
            base = original[(row['sample'], row['condition'], row['crop'])]
            if abs(float(base['correlation_peak']) - float(row['correlation_peak'])) > 1e-12:
                raise ValueError('Unexpected correlation change in a tolerance-only comparison')
            media_identical = True
            if row['condition'].startswith('mp3_'):
                first = (ROOT / base['evidence']).parent / 'encoded.mp3'
                second = (ROOT / proof).parent / 'encoded.mp3'
                media_identical = hashlib.sha256(first.read_bytes()).digest() == hashlib.sha256(second.read_bytes()).digest()
                if not media_identical:
                    raise ValueError('Paired MP3 inputs differ')
            comparisons.append({'sample': row['sample'], 'condition': row['condition'], 'crop': row['crop'],
                                'original_tolerance': 0.1, 'original_status': base['status'], 'original_ber': base['ber'],
                                'variant_tolerance': 0.3, 'variant_status': row['status'], 'variant_ber': row['ber'],
                                'original_matched_segments': base['matched_segments'],
                                'variant_matched_segments': row['matched_segments'],
                                'original_location_success': base['location_success'],
                                'variant_location_success': row['location_success'],
                                'original_location_error_samples': base['location_error_samples'],
                                'variant_location_error_samples': row['location_error_samples'],
                                'encoded_media_identical': media_identical,
                                'original_evidence': base['evidence'], 'variant_evidence': proof})
    expected = {(s, c, 'T04_offset_0') for s in {r['sample'] for r in original.values()}
                for c in ['baseline', 'mp3_320', 'mp3_128']}
    if len(comparisons) != 15 or {(r['sample'], r['condition'], r['crop']) for r in comparisons} != expected:
        raise ValueError('Incomplete or duplicate variant comparison')
    comparisons.sort(key=lambda r: (r['sample'], r['condition']))
    with (ROOT / 'variant_comparison.csv').open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(comparisons[0]))
        writer.writeheader()
        writer.writerows(comparisons)
    negatives = []
    for file in (ROOT / 'runs_negative_controls').rglob('results.csv'):
        for row in read(file):
            verify(row, file)
            negatives.append(row)
    if len(negatives) != 5 or len({r['sample'] for r in negatives}) != 5:
        raise ValueError('Five unmarked negative controls are required')
    result = {'tolerance_values': {'original': 0.1, 'candidate': 0.3}, 'paired_cases': len(comparisons),
              'negative_controls': len(negatives), 'negative_full_outputs': sum(r['status'] == 'ok' for r in negatives),
              'conditions': {c: {'cases': 5,
                                 'original_full_recovery': sum(r['original_status'] == 'ok' for r in comparisons if r['condition'] == c),
                                 'candidate_full_recovery': sum(r['variant_status'] == 'ok' for r in comparisons if r['condition'] == c),
                                 'candidate_zero_ber': sum(r['variant_status'] == 'ok' and float(r['variant_ber']) == 0 for r in comparisons if r['condition'] == c)}
                             for c in ['baseline', 'mp3_320', 'mp3_128']},
              'scope': 'Exploratory same-dataset T04 comparison only; no held-out validation or deployment'}
    (ROOT / 'variant_verification.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
