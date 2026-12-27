"""Join 25 new candidate cases with the five existing T04 cases; no duplicates."""
import csv
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def read(file):
    with file.open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def main():
    original = {(r['sample'], r['condition'], r['crop']): r for r in read(ROOT / 'results.csv')}
    batch = sorted((ROOT / 'runs_variant_extended').glob('batch_*'))[-1]
    completion = json.loads((batch / 'batch_completion.json').read_text())
    if len(completion) != 5 or any(r['exit_code'] for r in completion):
        raise ValueError('The five extended sample jobs must finish')
    sources = [(file, row) for file in batch.rglob('results.csv') for row in read(file)]
    if len(sources) != 25:
        raise ValueError('Expected exactly 25 new cases')
    old = sorted((ROOT / 'runs_variant').glob('batch_*'))[-1]
    sources += [(file, row) for file in old.rglob('results.csv') for row in read(file)
                if row['condition'] == 'mp3_320' and row['crop'] == 'T04_offset_0']
    combined = []
    seen = set()
    truth = ''.join((ROOT / 'audio_real/smoke_watermark.txt').read_text().split())
    for file, row in sources:
        key = (row['sample'], row['condition'], row['crop'])
        if key in seen:
            raise ValueError('Duplicate comparison')
        seen.add(key)
        base = original[key]
        proof = file.parent / row['evidence'].replace('\\', '/')
        data = json.loads(proof.read_text(encoding='utf-8'))
        if row['status'] not in {'ok', 'extraction_failed'}:
            raise ValueError('Processing error is not an algorithm result')
        if row['status'] == 'ok':
            bits = data['extract']['bits']
            errors = sum(a != b for a, b in zip(bits, truth))
            if len(bits) != 4096 or errors != int(row['error_bits']) or errors / 4096 != float(row['ber']):
                raise ValueError('BER mismatch')
        elif row['ber']:
            raise ValueError('Failed recovery must have no BER')
        first = (ROOT / base['evidence']).parent / 'encoded.mp3'
        second = proof.parent / 'encoded.mp3'
        if hashlib.sha256(first.read_bytes()).digest() != hashlib.sha256(second.read_bytes()).digest():
            raise ValueError('Paired encoded inputs differ')
        if abs(float(base['correlation_peak']) - float(row['correlation_peak'])) > 1e-12:
            raise ValueError('Unexpected correlation change')
        combined.append({'sample': row['sample'], 'condition': row['condition'], 'crop': row['crop'],
                         'original_status': base['status'], 'original_ber': base['ber'],
                         'candidate_status': row['status'], 'candidate_ber': row['ber'],
                         'original_location_success': base['location_success'],
                         'candidate_location_success': row['location_success'],
                         'encoded_media_identical': True, 'original_evidence': base['evidence'],
                         'candidate_evidence': proof.relative_to(ROOT).as_posix(),
                         'reused_existing_T04': row['crop'] == 'T04_offset_0'})
    samples = {r['sample'] for r in read(ROOT / 'results.csv')}
    expected = {(s, 'mp3_320', f'T{i:02d}_offset_0') for s in samples for i in range(1, 7)}
    if seen != expected or len(combined) != 30:
        raise ValueError('Incomplete six-crop comparison')
    combined.sort(key=lambda r: (r['sample'], r['crop']))
    with (ROOT / 'variant_all_crops_comparison.csv').open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(combined[0]))
        writer.writeheader()
        writer.writerows(combined)

    def count(group):
        return {'cases': len(group), 'original_full_recovery': sum(r['original_status'] == 'ok' for r in group),
                'candidate_full_recovery': sum(r['candidate_status'] == 'ok' for r in group),
                'candidate_zero_ber': sum(r['candidate_status'] == 'ok' and float(r['candidate_ber']) == 0 for r in group)}

    summary = {'new_extract_calls': 25, 'reused_existing_cases': 5, 'total_paired_cases': 30,
               'total': count(combined),
               'by_crop': {f'T{i:02d}': count([r for r in combined if r['crop'] == f'T{i:02d}_offset_0']) for i in range(1, 7)},
               'by_sample': {s: count([r for r in combined if r['sample'] == s]) for s in sorted(samples)},
               'scope': 'MP3 320 kbps, same five inputs, T01-T06, exploratory, no held-out audio or deployment'}
    (ROOT / 'variant_all_crops_verification.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
