"""Offline input triage. No downloads, feature generation or optimization."""
import json
import wave
import hashlib
from fetch_a010 import ROOT, DEST, INDEX


def main():
    cfg=json.loads((DEST/'bert_vits2/configs/libritts_bert_vits2.json').read_bytes())
    data=cfg['data']
    rows=(DEST/data['training_files']).read_text('utf8').splitlines()
    lookup={row.split('|')[0]:row for row in rows}
    if len(lookup)!=len(rows): raise ValueError('Duplicate WAV annotation')
    selected={}
    from a010_sample import checked_feature, prepare
    for manifest in sorted((ROOT/'results/A010').glob('*.cleaned')):
        key=manifest.stem
        _,row,_=prepare(key)
        checked_feature(row)
        name=row.split('|')[0]
        if lookup.get(name)!=row or name in selected: raise ValueError('Check manifest: '+key)
        selected[name]=key
    ready=set()
    for path in sorted((DEST/'data/LibriTTS').rglob('*.wav')):
        name=path.relative_to(DEST).as_posix()
        if name not in lookup:
            print(path.name,'no training-text row'); continue
        _,speaker,lang,text,phones,tones,counts=lookup[name].split('|')
        issues=[]
        raw=path.read_bytes()
        if hashlib.sha1(f'blob {len(raw)}\0'.encode()+raw).hexdigest()!=INDEX[name]['sha']:
            issues.append('upstream digest mismatch')
        if lang!='EN' or not text.strip() or not 1<=len(phones)<=384:
            issues.append('language/text length')
        if not len(phones.split())==len(tones.split())==sum(map(int,counts.split())):
            issues.append('alignment counts')
        with wave.open(str(path)) as w:
            if (w.getframerate(),w.getnchannels(),w.getsampwidth())!=(data['sampling_rate'],1,2):
                issues.append('need mono PCM16 at configured rate')
            frames=w.getnframes()
            if frames<cfg['train']['segment_size']: issues.append('below segment_size policy')
        if len(raw)>1024**2: issues.append('above course size limit')
        if not path.with_suffix('.bert.pt').is_file(): issues.append('no feature file')
        if name not in selected: issues.append('not registered')
        if not issues: ready.add(selected[name])
        print(path.name,frames,'; '.join(issues) or selected[name]+' metadata OK')
    if not {'single','long'}<=ready or ready!=set(selected.values()):
        raise SystemExit('Prepare both default examples and every registered sample before building.')


if __name__=='__main__': main()
