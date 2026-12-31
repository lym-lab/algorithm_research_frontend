"""Rebuild A48's 35 non-test inputs, using content hashes as the acceptance criterion."""
import csv
import hashlib
import io
import json
from pathlib import Path
import zipfile
from collections import Counter

import numpy as np
from scipy.io import wavfile
from scipy.signal import resample_poly
import soundfile as sf

from .a48 import project_root, verify_handoff

ROOT = project_root()
CACHE = ROOT / 'data/cache/a48_exact'
OUT = ROOT / 'results/a48_exact'
SPLIT = 'record-group-v1-dd0fb50d7079'
DATA = 'n038-41-50e81ab97663d2ae'
TRAIN_SHA = 'fe5a0b869ab2c0b5c9def14e85b3e91db5a86ba127d7160a89c54a1c013cf823'
SEEDS = tuple(range(121, 131))
SIZE = 64000


def sha(data):
    return hashlib.sha256(data).hexdigest()


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def write_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf8')
    tmp.replace(path)


def index(rows, name):
    mapping = {r[name]: r for r in rows}
    require(len(mapping) == len(rows), f'Duplicate {name}')
    return mapping


def intervals(samples):
    require(samples >= SIZE, 'Under four seconds')
    for start in range(0, samples, SIZE):
        if samples - start < 2 * SIZE:
            yield start, samples
            return
        yield start, start + SIZE


def verify_bundle(folder):
    archive = folder / 'N038_A48_results.zip'
    handoff, receipt = verify_handoff()
    with zipfile.ZipFile(archive) as z:
        hashes = json.loads(z.read('SHA256.json'))
        require(len(z.namelist()) == len(hashes) + 1 and
                set(z.namelist()) == set(hashes) | {'SHA256.json'}, 'Archive inventory mismatch')
        for name, digest in hashes.items():
            require(sha(z.read(name)) == digest, f'Checksum mismatch: {name}')
        for name, digest in receipt['files'].items():
            require(hashes['B_A48/' + name] == digest, f'Different B snapshot: {name}')
        models = json.loads((handoff / 'models.json').read_text(encoding='utf8'))
        require([m['seed'] for m in models] == list(SEEDS), 'Seed set mismatch')
        for m in models:
            run = 'runs/main/seed%d/' % m['seed']
            report = json.loads(z.read(run + 'report.json'))
            require(m['weight_sha256'] == hashes[run + 'best.npz'] == report['sha256']
                    and report['position'] == m['position'] and report['training_sha'] == TRAIN_SHA
                    and report['state'] == 'complete' and report['test_accessed'] is False,
                    'Main run mismatch: ' + run)
        return (json.loads(z.read('two/plan.json')), json.loads(z.read('inputs.json')),
                dict(zip_sha256=sha(archive.read_bytes()), verified_files=len(hashes),
                     matched_handoff_files=len(receipt['files']), environment=json.loads(z.read('environment.json'))))


def prepare_audio(path, row):
    raw = path.read_bytes()
    require(sha(raw) == row['source_sha256'], f'Raw audio changed: {path.name}')
    if not row['reused_source_without_copy']:
        x, rate = sf.read(io.BytesIO(raw), dtype='float32', always_2d=True)
        mono = x.mean(axis=1, dtype=np.float32)
        y = resample_poly(mono, 16000, rate)
        buffer = io.BytesIO()
        sf.write(buffer, y, 16000, format='WAV', subtype='PCM_16')
        raw = buffer.getvalue()
    rate, x = wavfile.read(io.BytesIO(raw))
    require(rate == 16000 and x.dtype == np.int16 and x.shape == (row['frames'],), 'PCM format mismatch')
    return raw, x


def prepare(folder=ROOT.parent, allow_local_validation=False):
    require(not allow_local_validation, 'Strict run requires verified WAVs')
    plan, inputs, bundle = verify_bundle(folder)
    paths = [folder / n for n in ('partitions_v1.json', 'prepared_audio_manifest.json')]
    part, prepared = [json.loads(p.read_text(encoding='utf-8-sig')) for p in paths]
    require(part['dataset_id'] == prepared['dataset_id'] == DATA and prepared['state'] == 'complete'
            and inputs['partition'] == part['partition_id'] == SPLIT and inputs['test_audio'] is False,
            'Dataset or split ID mismatch')
    split = index(part['records'], 'sample_id')
    files = index(prepared['files'], 'sample_id')
    with (ROOT / 'data/manifest.csv').open(encoding='utf-8-sig') as stream:
        old = index(list(csv.DictReader(stream)), 'sha256')
    require(len(split) == len(old) == 41 and split.keys() == files.keys() and
            {r['source_sha256'] for r in files.values()} == old.keys(), 'Source inventory mismatch')
    counts = Counter(r['split'] for r in split.values())
    require(counts == part['counts'] == {'train':29,'validation':6,'test':6}, 'Split counts')
    groups = {}
    mapped = []
    for sid, r in split.items():
        f = files[sid]
        require(all(f[k] == r[k] for k in ('audio_path','prepared_sha256','source_sha256'))
                and f['dataset_id'] == DATA and f['sample_rate'] == 16000 and f['channels'] == 1,
                f'Manifests disagree: {sid}')
        require(groups.setdefault(r['group_id'], r['split']) == r['split'], 'Group leakage')
        prev = old[f['source_sha256']]
        require('data/raw/' + prev['relative_path'] == f['source_audio_path'], 'Path mismatch')
        mapped.append(dict(sample_id=sid, split=r['split'], group_id=r['group_id'],
                           previous_B_split=prev['split'], source_id=prev['source_id'],
                           relative_path=prev['relative_path'], source_sha256=f['source_sha256'],
                           prepared_sha256=f['prepared_sha256'], frames=f['frames']))
    exports = index(inputs['files'], 'id')
    require(index(plan,'id').keys() == exports.keys() == {k for k,v in split.items() if v['split']!='test'},
            'Unexpected A48 inputs')
    clips = hashlib.sha256()
    differences = []
    for rec in plan:
        sid = rec['id']
        f, item = files[sid], exports[sid]
        train = split[sid]['split'] == 'train'
        require(rec['split'] == split[sid]['split'] and rec['sha256'] == f['prepared_sha256']
                and rec['samples'] == f['frames'] and rec['chunks'] == f['frames']//SIZE
                and item['start_s'] == (60 if train else 0)
                and item['path'] == rec['split'] + '/' + sid + '.wav', 'Input plan mismatch')
        path = (folder / 'raw' / old[f['source_sha256']]['relative_path']).resolve()
        require(path.is_relative_to((folder / 'raw').resolve()), 'Source outside raw')
        raw, audio = prepare_audio(path, f)
        supplied = folder / (sid + '.wav')
        if sha(raw) != f['prepared_sha256'] and supplied.is_file():
            raw = supplied.read_bytes()
            require(sha(raw) == f['prepared_sha256'], 'Unverified replacement WAV')
            audio = wavfile.read(io.BytesIO(raw))[1]
        if sha(raw) != f['prepared_sha256']:
            require(allow_local_validation and not train, f'Prepared WAV hash differs: {sid}')
            differences.append(dict(id=sid, expected=f['prepared_sha256'], local=sha(raw)))
        if train:
            segment = audio[960000:1024000]
            clips.update(segment.tobytes())
            buf = io.BytesIO()
            wavfile.write(buf, 16000, segment)
            raw = buf.getvalue()
        rec['input_sha256'] = sha(raw)
        rec['verified_export'] = rec['input_sha256'] == item['sha256']
        require(rec['verified_export'] or (not train and differences and differences[-1]['id']==sid),
                f'Export hash mismatch: {sid}')
        rec['cache_path'] = item['path'] if rec['verified_export'] else 'local_validation/' + sid + '.wav'
        dest = (CACHE / rec['cache_path']).resolve()
        require(dest.is_relative_to(CACHE.resolve()), 'Invalid export path')
        dest.parent.mkdir(parents=True, exist_ok=True)
        if dest.exists():
            require(sha(dest.read_bytes()) == rec['input_sha256'], f'Existing cache differs: {sid}')
        else:
            dest.write_bytes(raw)
    require(clips.hexdigest() == TRAIN_SHA, 'Concatenated training PCM digest mismatch')
    valid = [r for r in plan if r['split']=='validation']
    segments = [s for r in valid for s in intervals(r['samples'])]
    overlaps = sum(a < 134*16000 and b > 130*16000 for a,b in segments)
    require((len(segments), overlaps) == (344,12), 'Validation coverage mismatch')
    if not differences:
        write_json(CACHE / 'index.json', inputs)
    OUT.mkdir(parents=True, exist_ok=True)
    with (ROOT / 'data/a48_exact_manifest.csv').open('w', newline='', encoding='utf-8-sig') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(mapped[0]))
        writer.writeheader()
        writer.writerows(mapped)
    result = dict(bundle=bundle, metadata={p.name:sha(p.read_bytes()) for p in paths},
                  partition_id=SPLIT, dataset_id=DATA, counts=counts, speaker_disjoint=part['speaker_disjoint_certified'],
                  source_matches_previous_inventory=41, verified_non_test_raw=len(plan),
                  validation_differences=differences, verified_export_files=len(plan)-len(differences),
                  training_sha256=clips.hexdigest(), test_audio_read_this_run=False,
                  validation_intervals=len(segments), selection_overlaps=overlaps,
                  old_B_usage_of_A_test=Counter(r['previous_B_split'] for r in mapped if r['split']=='test'),
                  inputs=plan)
    write_json(OUT / 'data_verified.json', result)
    return result


def load_inputs():
    report = json.loads((OUT / 'data_verified.json').read_text(encoding='utf8'))
    require(report['training_sha256'] == TRAIN_SHA and report['partition_id'] == SPLIT, 'Wrong data')
    audio = {}
    for rec in report['inputs']:
        sid, split = rec['id'], rec['split']
        require(split in ('train','validation') and Path(sid).name == sid, 'Invalid input')
        require(rec['cache_path'] == (split if rec['verified_export'] else 'local_validation')+'/'+sid+'.wav',
                'Input path mismatch')
        raw = (CACHE / rec['cache_path']).read_bytes()
        require(sha(raw) == rec['input_sha256'], 'Changed A48 input: ' + sid)
        audio[sid] = wavfile.read(io.BytesIO(raw))[1]
    return report['inputs'], audio
