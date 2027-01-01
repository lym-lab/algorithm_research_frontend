"""Regenerate both SVGs from the frozen records with Python 3.12."""
import csv
import json
from pathlib import Path
from html import escape

root = Path(__file__).resolve().parent
def read(name):
    with (root/name).open(encoding="utf-8-sig") as file:
        return list(csv.reader(file))[1:]

def begin(height):
    return [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 960 {height}" font-family="Arial, Microsoft YaHei, sans-serif" font-size="18" fill="#e2e6ec">',
            '<rect width="100%" height="100%" fill="#191e25"/>']

def label(x,y,value,color="#e2e6ec",anchor="start",size=18):
    svg.append(f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" text-anchor="{anchor}">{escape(str(value))}</text>')

def line(x,y,u,v):
    svg.append(f'<path d="M{x} {y} L{u} {v}" stroke="#3b4552"/>')

def save(name):
    (root/name).write_bytes(('\n'.join(svg+['</svg>'])+'\n').encode())

colors = ['#aab6c5','#81b6d9','#dca27b']
svg=begin(356)
label(28,38,'10 位完整解码率   /   留出集',size=23)
label(932,38,'每条路径 1,310 条 · 横轴从 0 起，各列量程不同',anchor="end",size=16)
for i,(codec,title,limit) in enumerate([('dac','DAC',30),('encodec','EnCodec',2)]):
    rows=[json.loads(s) for s in (root/(codec+'.jsonl')).read_text('utf-8-sig').splitlines()]
    assert len({r['name'] for r in rows})==len(rows)==1310
    x=170+i*403
    label(x,85,title,size=21)
    for tick in range(3):
        pos=x+110*tick
        line(pos,120,pos,324)
        label(pos,112,f'{limit*tick/2:g}%',anchor="middle",size=15)
    for j,(key,name) in enumerate([('direct','直接解码'),('l1_20_pure','L1 · 100%'),('l1_20_mix25','L1 · 25%'),('joint_20_mix25','联合 · 25%')]):
        hits=sum(r['decoded'][key]==r['expected'] for r in rows)
        pct=100*hits/len(rows)
        assert pct<=limit
        y=149+51*j
        if i==0: label(28,y+6,name)
        svg.append(f'<rect x="{x}" y="{y-10}" width="{220*pct/limit:.2f}" height="20" fill="{colors[[0,1,1,2][j]]}"/>')
        label(x+362,y+6,f'{hits}  ·  {pct:.2f}%',anchor="end")
save('holdout.svg')

svg=begin(356)
label(28,38,'验证集完整解码率   /   25% 混合',size=23)
label(670,38,'频谱 L1',colors[1])
label(800,38,'联合损失',colors[2])
records={(a,int(b),c):int(hits)/13.1 for a,b,c,d,*loss,hits,correct,rate,bits,gain,lost in read('curves.csv') if d=='blend25'}
assert len(records)==52
for i,(codec,title,limit) in enumerate([('dac','DAC',30),('encodec','EnCodec',2)]):
    x=75+470*i
    label(x,83,title,size=21)
    label(x+370,83,'第 14 轮后分支',anchor="end",size=16)
    for j in range(5):
        y=290-45*j
        line(x,y,x+370,y)
        label(x-9,y+5,f'{limit*j/4:g}%',anchor='end',size=15)
    def at(epoch):
        return x+370*(epoch-1)/19
    for e in [1,5,10,14,20]:
        label(at(e),320,e,anchor='middle',size=16)
    line(at(14),110,at(14),290)
    for k in [1,2]:
        points=[]
        for e in range(1 if k==1 else 14,21):
            value=records[codec,e,'l1' if k==1 or e==14 else 'joint']
            assert 0<=value<=limit
            points.append(f'{at(e):.2f},{290-180*value/limit:.2f}')
        svg.append(f'<polyline fill="none" stroke="{colors[k]}" stroke-width="3" points="{" ".join(points)}"/>')
label(480,343,'训练轮次',anchor="middle",size=15)
save('validation.svg')
