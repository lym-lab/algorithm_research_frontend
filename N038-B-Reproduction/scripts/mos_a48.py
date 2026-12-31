"""Create 20 blinded offline listening pages and score complete, paired responses."""
import argparse
import base64
import csv
import io
import json
import secrets
import zipfile
from pathlib import Path
from scipy.io import wavfile
import numpy as np
from summarize_a48_b import OUT, table, require, sha, write_json, summarize, ttest_rel
from n038b.a48_eval import inventory, full_audio
from n038b.a48_examples import message, A48Adapter
from n038b.metrics import snr_db, psnr_db, log_spectral_distance, segmented_pesq

HOME=OUT/'mos'
PEOPLE=[f'L{i:02}' for i in range(1,21)]
TEMPLATE="""<!DOCTYPE html><html lang="zh"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>音频质量听评</title>
<style>body{background:#f3f6fa;color:#153144;font:18px/1.65 system-ui;margin:auto;max-width:630px;padding:6vw}
main{background:white;border-radius:24px;padding:6%;box-shadow:0 6px 36px #16354b12}
h1{font-size:27px;margin:0}audio,progress{width:100%;accent-color:#087b73}
button,a{background:#086963;color:white;padding:14px;border-radius:12px;border:0;font:inherit;margin:4px;cursor:pointer}
button:disabled{background:#dde6e8;color:#657b85;cursor:auto}small{color:#476475}</style>
<main><small>N038　·　@ID@</small><h1>音频质量听评</h1>
<p>请在安静环境中戴耳机，调到舒适音量后保持不变。每段听完再给整体音质评分，可重播，凭自己的感受判断。参与自愿，可随时退出。</p>
<progress id="bar" max="82"></progress><p id="status"></p><audio controls id="player"></audio>
<p id="buttons"></p><p id="end"></p><small>请保持页面开启。完成后下载评分文件并交给组织者，无需填写姓名。</small></main>
<script>
const clips=@CLIPS@, scores=[], player=document.getElementById('player'), buttons=document.getElementById('buttons');
function draw(){
const i=scores.length;document.getElementById('bar').value=i;
document.getElementById('status').textContent=i<82?'第 '+(i+1)+' / 82 段':'已完成 82 段，感谢参与。';
buttons.replaceChildren();
if(i===82){
player.hidden=true;
let link=document.createElement('a');
link.href=URL.createObjectURL(new Blob([JSON.stringify({listener:'@ID@',kit:'@KIT@',scores})],{type:'application/json'}));
link.download='@ID@.json';link.textContent='下载评分文件';document.getElementById('end').append(link);return}
player.src='data:audio/wav;base64,'+clips[i];
['差','较差','一般','良好','优秀'].forEach((label,k)=>{
let b=document.createElement('button');b.textContent=(k+1)+' '+label;b.disabled=true;
b.onclick=()=>{scores.push(k+1);draw()};buttons.append(b)});
player.onended=()=>{for(const b of buttons.children)b.disabled=false};
}draw()</script></html>"""


def make():
    private=HOME/'private.json'
    if private.exists():
        check()
        return
    public=HOME/'listeners'
    public.mkdir(exist_ok=True,parents=True)
    (HOME/'responses').mkdir(exist_ok=True)
    adapter=A48Adapter(121)
    clips=[]
    lookup=[]
    quality=[]
    for rec in inventory():
        sid=rec['sample_id']
        x=full_audio(rec)[960000:1024000]
        _,bits,_=message(sid,'mos',960000,121)
        y,_=adapter.embed(x,bits)
        require(len(x)==len(y)==64000 and not np.array_equal(x,y),'Invalid listening pair')
        a,b=x/32768.,y/32768.
        speech=sid.startswith('speech-')
        pesq=segmented_pesq(a,b) if speech else None
        quality.append(dict(id=sid,split=rec['split'],sha256=rec['prepared_sha256'],snr_db=snr_db(a,b),
                            psnr_db=psnr_db(a,b),lsd_db=log_spectral_distance(a,b),
                            speech=speech,pesq_wb=pesq['mean'] if speech else None))
        for kind,pcm in [('original',x),('marked',y)]:
            buf=io.BytesIO()
            wavfile.write(buf,16000,pcm)
            clips.append(base64.b64encode(buf.getvalue()).decode())
            lookup.append(dict(id=sid,kind=kind,sha256=sha(buf.getvalue())))
    require(len(set(c['sha256'] for c in lookup))==82,'Nonunique listening items')
    table(HOME/'quality.csv',quality)
    manifest=dict(kit=secrets.token_hex(12),lookup=lookup,orders={},pages={})
    rng=secrets.SystemRandom()
    for who in PEOPLE:
        order=list(range(82))
        while True:
            rng.shuffle(order)
            if all(abs(order.index(i)-order.index(i+1))>=5 for i in range(0,82,2)):
                break
        manifest['orders'][who]=order
        html=TEMPLATE.replace('@ID@',who).replace('@KIT@',manifest['kit']).replace(
             '@CLIPS@',json.dumps([clips[i] for i in order]))
        page=public/(who+'.html')
        page.write_bytes(html.encode())
        manifest['pages'][who]=sha(page.read_bytes())
    write_json(private,manifest)
    check()


def check():
    manifest=json.loads((HOME/'private.json').read_text(encoding='utf8'))
    for who in PEOPLE:
        html=(HOME/'listeners'/(who+'.html')).read_bytes()
        require(sha(html)==manifest['pages'][who] and sorted(manifest['orders'][who])==list(range(82)),
                'Invalid listener page or order')
        samples=json.loads(html.decode().split('const clips=')[1].split(', scores=')[0])
        for clip,index in zip(samples,manifest['orders'][who],strict=True):
            require(sha(base64.b64decode(clip,validate=True))==manifest['lookup'][index]['sha256'],'Audio mismatch')
    print('20 pages verified, 82 WAV items per page')


def pair(doc,manifest):
    who=doc['listener']
    require(who in PEOPLE and doc['kit']==manifest['kit'],'Unknown participant or kit')
    scores=doc['scores']
    require(isinstance(scores,list) and len(scores)==82 and
            all(type(v) is int and 1<=v<=5 for v in scores),'Expected 82 integer scores in 1..5')
    values=np.empty(82)
    values[manifest['orders'][who]]=scores
    return dict(listener=who,original=float(values[::2].mean()),marked=float(values[1::2].mean()))


def score():
    manifest=json.loads((HOME/'private.json').read_text(encoding='utf8'))
    rows=[pair(json.loads(p.read_text(encoding='utf-8-sig')),manifest)
          for p in sorted((HOME/'responses').glob('*.json'))]
    require(len(set(r['listener'] for r in rows))==len(rows),'Duplicate participant')
    require(len(rows)==20,f'Received {len(rows)}/20 valid responses. No MOS calculated.')
    a,b=[np.array([r[k] for r in rows]) for k in ('original','marked')]
    result=dict(original=summarize(a.tolist()),marked=summarize(b.tolist()),
                paired_delta_marked_minus_original=summarize((b-a).tolist()),
                paired_p=float(ttest_rel(b,a).pvalue) if np.ptp(b-a)>0 else None,alpha=.05)
    table(HOME/'by_listener.csv',rows)
    write_json(HOME/'mos.json',result)
    print(result)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('action',choices=['make','check','score'])
    {'make':make,'check':check,'score':score}[p.parse_args().action]()
