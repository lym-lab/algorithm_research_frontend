"""Recompute report aggregates from archived observations, without external files."""
from pathlib import Path
import json, csv
from statistics import mean
from PIL import Image, ImageChops

BASE = Path(__file__).resolve().parent / 'results'


def read(name):
    with (BASE / (name + '.csv')).open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def load(name):
    return json.loads((BASE / (name + '.json')).read_text('utf-8-sig'))


def differences(a, b):
    with Image.open(BASE/'cases'/(a+'.png')) as x, Image.open(BASE/'cases'/(b+'.png')) as y:
        assert x.size == y.size
        return ImageChops.difference(x.convert('L'), y.convert('L')).histogram()[255]


def main():
    for row in read('control'):
        for stage, col in [('modified', 'modified_known_g_errors'), ('redecomposed', 'redecomposed_known_g_errors'),
                           ('blind', 'blind_wav_errors'), ('single', 'engineering_errors')]:
            assert differences('original', row['track']+'_'+stage) == int(row[col])
    print('64x64: verified eight images against control.csv')
    clean = [r for r in read('single') if r['method']=='local_gain' and r['part'] in ('dev','repeat') and r['attack']=='clean']
    assert len(clean) == len({r['id'] for r in clean}) == 60
    assert all(int(r['errors']) == 0 and float(r['ber']) == 0 for r in clean)
    snr = [float(r['snr_db']) for r in clean]
    assert min(snr) > 37 and round(mean(snr),4) == 37.9722
    print('64x64: errors 0/245760, min SNR %.6f, average %.6f dB' % (min(snr),mean(snr)))
    pairs = read('t7_pairs') + read('t7_more')
    for mark, table8, expected in [('图案','music',(34,26)),('第二图案','diamond',(29,26)),('随机','random',(4,3))]:
        t7 = [r for r in pairs if r['name']==mark and r['paper'] and int(r['seed_offset'])==0]
        t8 = [r for r in read('t8_'+table8) if r['paper']]
        result = []
        for rows, size in [(t7,34),(t8,26)]:
            assert len(rows)==len({(r['track'],r['attack']) for r in rows})==size
            result.append(sum(float(r['ncc'])+1e-10 >= float(r['paper']) for r in rows))
        assert tuple(result)==expected, (mark,result)
        print('%s: NCC >= reference in %d/34 and %d/26' % (table8,*result))
        if table8=='music':
            assert sum(int(r['errors'])==0 for r in t7)==30
            assert all(int(r['errors'])==0 for r in t8)
        if table8 in ('music','random'):
            stem = 'note' if table8=='music' else table8
            got = differences(stem+'_original', stem+'_crop30')
            assert got==int(next(r['errors'] for r in t8 if r['track']=='004069' and r['attack']=='crop30'))
            print('  crop30 on 004069:',got,'errors')
    rows = read('t7_songs')
    good = {r['track'] for r in rows}
    bad = {r['track'] for r in load('t7_rejected')}
    assert len(good)==58 and len(bad)==2 and not good.intersection(bad)
    assert len(rows)==len({(r['track'], r['attack']) for r in rows})==58*18
    assert len([r for r in rows if r['attack']=='clean' and int(r['errors'])==0])==58
    noisy = [r for r in rows if r['attack']=='awgn2']
    ncc = mean(float(r['ncc']) for r in noisy)
    ber = sum(int(r['errors']) for r in noisy)/(len(noisy)*16384)
    assert len(noisy)==58 and round(ncc,4)==.8195 and round(100*ber,3)==8.116
    print('128x128: 58/60 embedded, AWGN 2 dB NCC %.4f, BER %.3f%%' % (ncc,ber*100))
    for method, expected in [('frame',638),('gain',2)]:
        sub = [r for r in read('mp3') if r['method']==method and r['condition']=='mp3_64_twice']
        errors = sum(int(r['errors']) for r in sub)
        assert len(sub)==12 and errors==expected
        print('16x16: MP3 twice,',method,errors,'errors out of 3072')
    for item in ('cloud1','cloud2'):
        receipt=load(item)
        assert len(receipt['extraction'])==2 and all(x['errors']==0 and x['ncc']==1 for x in receipt['extraction'])
    print('PASS')


if __name__ == '__main__':
    main()
