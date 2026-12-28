"""English-only single example, following bert_gen.py and english_bert_mock.py."""
import json, tempfile, shutil
from pathlib import Path
import torch
from transformers import DebertaV2Tokenizer, DebertaV2Model
from a010_weights import ROOT, BASE, valid


def main():
    torch.set_num_threads(4)
    folder = BASE/'bert/deberta-v3-large'
    manifest=json.loads((ROOT/'results/A010/resources.json').read_bytes())
    items=next(r['files'] for r in manifest if r['repo']=='microsoft/deberta-v3-large')
    for entry in items:
        if entry['path'] in ('spm.model','pytorch_model.bin') and not valid(folder/entry['path'],entry):
            raise ValueError('Invalid local model file')
    with tempfile.TemporaryDirectory() as tmp:
        for name in ('spm.model','config.json','tokenizer_config.json'):
            shutil.copyfile(folder/name,Path(tmp)/name)
        tok=DebertaV2Tokenizer.from_pretrained(tmp,local_files_only=True)
    state=torch.load(folder/'pytorch_model.bin',map_location='cpu',weights_only=True)
    net,info=DebertaV2Model.from_pretrained(str(folder),state_dict=state,local_files_only=True,output_loading_info=True)
    if info['missing_keys'] or info['mismatched_keys']: raise ValueError(info['missing_keys'])
    net.eval()
    import argparse
    from a010_sample import prepare, checked_feature
    ap=argparse.ArgumentParser()
    ap.add_argument('--sample',default='single')
    ap.add_argument('--source',help='Already local, pinned data/LibriTTS/... WAV with upstream training annotation')
    args=ap.parse_args()
    registration,row,item=prepare(args.sample,args.source)
    wav,_,lang,text,phones,_,counts=row.split('|')
    target=(BASE/wav).resolve()
    if lang!='EN' or not target.is_relative_to(BASE.resolve()) or not target.is_file(): raise ValueError(wav)
    repeats=list(map(int,counts.split()))
    config=json.loads((BASE/'bert_vits2/configs/libritts_bert_vits2.json').read_bytes())
    length=len(phones.split())
    if config['data']['add_blank']:
        repeats=[n*2 for n in repeats]; repeats[0]+=1; length=length*2+1
    with torch.no_grad():
        x=tok(text,return_tensors='pt')
        h=net(**x,output_hidden_states=True).hidden_states[-3][0]
        assert len(h)==len(repeats)
        feature=torch.repeat_interleave(h,torch.tensor(repeats),dim=0).T.contiguous()
    assert feature.shape==(1024,length) and torch.isfinite(feature).all() and feature.std()>0
    output=target.with_suffix('.bert.pt')
    if not output.exists():
        with output.open('xb') as f: torch.save(feature,f)
    restored=checked_feature(row)
    torch.testing.assert_close(restored,feature)
    if not registration.exists():
        with registration.open('x',encoding='utf8') as f: f.write(row+'\n')
    print(output.name, tuple(feature.shape), 'std',feature.std().item(),'readback OK')

if __name__=='__main__': main()
