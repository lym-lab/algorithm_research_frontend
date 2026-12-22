"""Inference-only automatic same-prediction matching on development data. Does not read source emotions."""
from pathlib import Path
import json, random, os
import torch, numpy as np, soundfile as sf
from torch.nn import functional as F
from experiment import read, wave
from model import logmel
from dev_cache import CACHE

def load(path):return json.loads(Path(path).read_bytes())

def selections():
    pred=load('runs/dev/predictions.json')
    groups=load('runs/dev/groups.json')
    dev=read('dev')
    refs=set(read('reference'))
    assert set(dev).isdisjoint(refs)
    rng=random.Random(161217)
    out={}
    for u in sorted(dev):
        pool=sorted({r for g in groups[u] for r in g})
        assert set(pool)<=refs
        c=pred[u]['emotion']
        opts=[r for r in pool if pred[r]['emotion']==c]
        assert opts,(u,c)
        out[u]=dict(ref=rng.choice(opts),predicted=c)
    return out

@torch.no_grad()
def demo(root,step,net,v,mel,render):
    pairs=selections()
    ids=load('runs/emotion1215/summary.json')['samples']+['9308f24f4c18a5ee','7a38bf58ccc132d0']
    path=root/'preview'
    path.mkdir(exist_ok=True)
    net.eval();v.eval()
    try:
        for u in ids:
            ref=pairs[u]['ref']
            with np.load(CACHE/(u+'.npz')) as c:b=torch.from_numpy(c['bn']).cuda()
            for tag,r in [('self',u),('auto',ref)]:
                m=F.interpolate(logmel(mel,wave(r)),size=256,mode='linear',align_corners=False)
                y=render(net,v,b,m)[0][0].cpu().numpy()
                assert np.isfinite(y).all() and abs(y).max()>1e-5
                tmp=path/'pending.wav'
                sf.write(tmp,.85*y/abs(y).max(),16000,subtype='PCM_16')
                tmp.replace(path/(u+'_'+tag+'.wav'))
        (path/'selection.json').write_text(json.dumps(dict(step=step,ids=ids,pairs=pairs),indent=1))
        sections=[]
        for i,u in enumerate(ids,1):
            tags=[('原声','../../../data/audio/'+u+'.wav'),('自重建',u+'_self.wav'),('同情绪预测换声',u+'_auto.wav')]
            clips=''.join(f'<label>{name}<audio preload="none" controls src="{src}"></audio></label>' for name,src in tags)
            sections.append(f'<article><h2>{i:02}</h2><div>{clips}</div></article>')
        html="""<!doctype html><html lang="zh"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>A085 · R16</title><style>body{font:16px/1.65 system-ui;background:#f4f7f7;color:#153439;max-width:1080px;margin:4vw auto;padding:0 16px}article,aside{padding:18px 22px;margin:16px 0;background:white;border-radius:14px}div{display:grid;grid-template-columns:repeat(auto-fit,minmax(250px,1fr));gap:16px}h2{margin:0 0 5px;color:#06796c}audio{width:100%;display:block;margin-top:6px}button{background:#086d64;border:none;padding:10px 16px;border-radius:10px;color:white}textarea{display:block;width:98%;margin:10px 0}</style>
<h1>R16 · 第 STEP 步</h1><p>开发集诊断，训练时刷新会替换试听。01–07 沿用原编号，08–09 是发声跨度同为 1.24 秒的对照。先听原声和自重建，再听自动匹配参考的换声。记录哪里第一次丢词、像机器人或丢了情绪。自动匹配可能选错情绪。</p>""".replace('STEP',str(step))+''.join(sections)+"""
<aside>组内听评 · 仅本机，关闭前请复制<textarea id="note" rows="6"></textarea><button id="copy">复制反馈</button> <span id="msg"></span></aside>
<p>诊断用 RAVDESS 及转换样音 · Livingstone 与 Russo · doi:10.5281/zenodo.1188976 · CC BY-NC-SA 4.0</p>
<script>let n=document.querySelector('#note'),msg=document.querySelector('#msg');n.value=document.querySelector('h1').textContent+'\\n';document.querySelector('#copy').onclick=async()=>{try{await navigator.clipboard.writeText(n.value);msg.textContent='已复制'}catch(e){n.focus();n.select();try{if(document.execCommand('copy')){msg.textContent='已复制';return}}catch(e){}msg.textContent='已选中文字，请按 Ctrl+C'}};document.addEventListener('play',e=>document.querySelectorAll('audio').forEach(a=>{if(a!==e.target)a.pause()}),true)</script></html>"""
        (path/'index.html').write_text(html,encoding='utf8')
    finally:
        net.train();v.train()
