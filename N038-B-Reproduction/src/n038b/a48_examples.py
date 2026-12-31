"""Reproduce the compact A48 payload schedule and build receiver inputs.

A's BCC convention is an experimental reversible mapping only. Its public,
seeded experiment is used for comparability, never to protect real data.
"""
import importlib
import json
import zipfile
import time

import numpy as np

from .a48 import A48Adapter
from .a48_data import ROOT, CACHE, OUT, SIZE, load_inputs, sha, intervals, require, write_json


def message(sid, split, start, seed):
    curve = importlib.import_module('curve')
    from hashlib import sha256
    nonce = sha256(f'{seed}|{split}|{sid}|{start}'.encode()).digest()[:16]
    rng = np.random.default_rng(int.from_bytes(nonce, 'little'))
    image = rng.integers(0, 2, (16,16), dtype=np.uint8)
    scalar = int(np.random.default_rng(7200+seed).integers(1, curve.N))
    return image, curve.encode(image, scalar, rng), scalar


def get_example(adapter, audio, rec, start):
    image, target, _ = message(rec['id'], rec['split'], start, adapter.row['seed'])
    pcm, public = adapter.embed(audio, target)
    blocks = adapter.make_blocks(pcm, public)
    mask = adapter.api.valid_mask(public)
    require(mask.shape == (32,32) and mask.all() and blocks.shape == (32,1,128,128),
            'Unexpected A48 primary layout')
    return blocks, target, pcm, public


def comparisons(truth, predicted):
    a = truth.astype(bool)
    b = predicted.astype(bool)
    return dict(tp=int((a & b).sum()), tn=int((~a & ~b).sum()),
                fp=int((~a & b).sum()), fn=int((a & ~b).sum()))


def image_errors(pred, sid, start, seed):
    image, _, scalar = message(sid, 'validation', start, seed)
    try:
        restored = importlib.import_module('curve').decode(pred, scalar)
        return int((image != restored).sum())
    except ValueError:
        return None


def input_id(plan, adapter):
    return sha(json.dumps([plan, adapter.receipt['archive_sha256'], adapter.row['seed'],
                           'a48-compact-inputs-v1'], sort_keys=True).encode())


def build_samples(seed, complete=True):
    started = time.monotonic()
    adapter = A48Adapter(seed)
    plan, audio = load_inputs()
    identity = input_id(plan, adapter)
    folder = CACHE / 'blocks' / str(seed)
    folder.mkdir(exist_ok=True, parents=True)
    with zipfile.ZipFile(ROOT.parent/'N038_A48_results.zip') as archive:
        reference = json.loads(archive.read(f'runs/main/seed{seed}/report.json'))
    counts = dict(train=29, selection=6, validation=344)
    for group in ('train','selection','validation') if complete else ('train','selection'):
        checkpoint = folder / (group+'.json')
        if checkpoint.is_file():
            last = json.loads(checkpoint.read_text(encoding='utf8'))
            require(last['input_id'] == identity, 'Different input digest, regenerate in a separate cache')
            continue
        n = counts[group]
        dst = folder / (group+'.npy')
        x = np.lib.format.open_memmap(dst, mode='w+', dtype='float32', shape=(n*32,1,128,128))
        y = np.empty((n,1024), dtype='uint8')
        records = []
        for rec in plan:
            if (rec['split']=='train') != (group=='train'):
                continue
            wave = audio[rec['id']]
            if group == 'train':
                spans = [(60*16000, 64*16000)]
            elif group == 'selection':
                spans = [(130*16000, 134*16000)]
            else:
                spans = intervals(len(wave))
            for start, end in spans:
                source = wave if group=='train' else wave[start:end]
                blocks, bits, pcm, public = get_example(adapter, source, rec, start)
                i = len(records)
                x[i*32:(i+1)*32] = blocks
                y[i] = bits
                row = dict(id=rec['id'],start=start,stop=end,verified_export=rec['verified_export'],
                           target_digest=sha(bits.tobytes()),marked_digest=sha(pcm.tobytes()),
                           selection_overlap=bool(group=='validation' and start<134*16000 and end>130*16000))
                if group == 'validation':
                    ref = reference['validation_segments'][i]
                    require((rec['id'],start,end)==(ref['id'],ref['start'],ref['stop']), 'Different interval order')
                    pred = (adapter.api.predict(blocks, adapter.weights).ravel()>=.5).astype('u1')
                    c = comparisons(bits,pred)
                    require(int(bits.sum()) == ref['metrics']['tp'] + ref['metrics']['fn'], 'Payload disagreement')
                    row.update(**c, errors=c['fp']+c['fn'], reference_errors=ref['metrics']['fp']+ref['metrics']['fn'],
                               pixel_errors=image_errors(pred,rec['id'],start,seed),image_evaluated=True,
                               counts_match=all(ref['metrics'][k]==v for k,v in c.items()),
                               source_energy_match=float(np.sum((source.astype('d')/32768)**2))==ref['energy'])
                records.append(row)
        require(len(records)==n, 'Incomplete group')
        x.flush()
        del x
        np.save(folder/(group+'_y.npy'), y.reshape(-1,32), allow_pickle=False)
        meta = dict(input_id=identity, seed=seed, group=group, records=records,
                    elapsed_s=time.monotonic()-started)
        if group == 'validation':
            meta.update(matched_segments=sum(r['counts_match'] for r in records),
                        local_errors=sum(r['errors'] for r in records),
                        archived_errors=adapter.row['clean_errors'])
            write_json(OUT / 'replay' / f'seed{seed}.json', meta)
        write_json(checkpoint,meta)
        print(seed,group,n,round(meta['elapsed_s'],1),meta.get('matched_segments',''),flush=True)
    return seed


def score_cached_images(seed):
    adapter = A48Adapter(seed)
    x,y,meta = load_group(seed,'validation')
    for i,row in enumerate(meta['records']):
        if row.get('image_evaluated'):
            continue
        truth = y[i*32:i*32+32].ravel()
        if row['errors']:
            pred=(adapter.api.predict(x[i*32:i*32+32],adapter.weights).ravel()>=.5).astype('u1')
            require(int((truth!=pred).sum())==row['errors'],'Different prediction when replaying errors')
        else:
            # A perfect 1024-bit match implies equality of the two ciphertexts.
            pred=truth
        row.update(pixel_errors=image_errors(pred,row['id'],row['start'],seed),image_evaluated=True)
    write_json(OUT/'replay'/f'seed{seed}.json',meta)
    print(seed, sum(r['pixel_errors']==0 for r in meta['records']), flush=True)


def load_group(seed, group):
    folder = CACHE / 'blocks' / str(seed)
    meta = json.loads((folder/(group+'.json')).read_text(encoding='utf8'))
    plan = json.loads((OUT/'data_verified.json').read_text(encoding='utf8'))['inputs']
    require(meta['input_id'] == input_id(plan,A48Adapter(seed)), 'Stale group')
    x = np.load(folder/(group+'.npy'),mmap_mode='c',allow_pickle=False)
    y = np.load(folder/(group+'_y.npy'),allow_pickle=False)
    require(x.shape==(len(meta['records'])*32,1,128,128) and y.shape==(len(x),32), 'Bad cache dimensions')
    require(all(sha(t.tobytes())==r['target_digest'] for t,r in zip(y.reshape(-1,1024),meta['records'])),
            'Label order mismatch')
    return x,y,meta
