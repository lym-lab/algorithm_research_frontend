"""Load only the generator used by protect.perturb, offline and on CPU."""
import os, sys, json
from a010_weights import ROOT, BASE, valid
import torch


def load():
    os.environ['HF_HUB_OFFLINE']='1'
    os.chdir(BASE)
    sys.path[:0]=[str(BASE),str(BASE/'bert_vits2')]
    torch.set_num_threads(4)
    from bert_vits2.models_noise import SynthesizerTrn
    from bert_vits2 import utils
    from bert_vits2.text.symbols import symbols
    hp=utils.get_hparams_from_file('bert_vits2/configs/libritts_bert_vits2.json')
    torch.manual_seed(hp.train.seed)
    path=BASE/'checkpoints/base_models/G_0.pth'
    record=next(f for r in json.loads((ROOT/'results/A010/resources.json').read_bytes()) for f in r['files'] if f['path']==path.name)
    if not valid(path,record): raise ValueError('Unexpected checkpoint hash')
    net=SynthesizerTrn(len(symbols),hp.data.filter_length//2+1,hp.train.segment_size//hp.data.hop_length,n_speakers=hp.data.n_speakers,mas_noise_scale_initial=.01,noise_scale_delta=2e-6,**hp.model)
    state=torch.load(path,map_location='cpu',weights_only=True)['model']
    # As in utils.load_checkpoint, retain seeded initialization for absent speaker embeddings only.
    missing=set(net.state_dict())-set(state)
    if missing=={'emb_g.weight'}:
        state['emb_g.weight']=net.emb_g.weight.detach().clone()
        print('Not pretrained: emb_g.weight; using initialization with seed',hp.train.seed)
    net.load_state_dict(state,strict=True)
    net.requires_grad_(False)
    print('Loaded:',len(state)-len(missing),'checkpoint entries;',sum(p.numel() for p in net.parameters()),'total parameters')
    return hp,net

if __name__=='__main__': load()
