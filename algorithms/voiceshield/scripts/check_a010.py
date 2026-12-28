"""Check local LibriTTS metadata without running the neural network."""
import json, wave
from fetch_a010 import DEST, ROOT, INDEX
config=json.loads((DEST/'bert_vits2/configs/libritts_bert_vits2.json').read_bytes())
rows=(DEST/config['data']['training_files']).read_text('utf8').splitlines()
candidates=[]
for row in rows:
    path, speaker, lang, text, phones, tones, counts = row.split('|')
    assert path in INDEX and text.strip() and lang=='EN'
    assert len(phones.split())==len(tones.split())==sum(map(int,counts.split()))
    if not (DEST/path).is_file(): continue
    with wave.open(str(DEST/path)) as w:
        assert w.getframerate()==config['data']['sampling_rate'] and w.getnchannels()==1
        frames=w.getnframes()
        print(path,frames,frames/w.getframerate())
        if frames>=config['train']['segment_size'] and len(phones)<=384:
            candidates.append((frames,row))
assert candidates
out=ROOT/'results/A010/single.cleaned'
out.parent.mkdir(parents=True,exist_ok=True)
# Keep the demo and its generated features paired even if more WAVs are downloaded.
expected='data/LibriTTS/5339/5339_14134_000091_000007.wav'
matching=[row for _,row in candidates if row.split('|',1)[0]==expected]
if len(matching)!=1:
    raise ValueError('Missing or invalid default recording: '+expected)
selected=matching[0]+'\n'
if out.exists():
    if out.read_text('utf8')!=selected:
        raise ValueError('Existing sample list differs; not overwriting it')
else:
    with out.open('x',encoding='utf8') as f: f.write(selected)
print('metadata:',len(rows),'selected:',selected.split('|')[0])
