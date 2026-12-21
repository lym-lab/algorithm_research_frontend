"""Opt-in adapters. Never silently substitute the CPU baseline."""
from speech import *
import subprocess,sys
def research(mode,p,o):
    prefix={'protect':'ANTI','voice':'IMS','content':'LONG'}[mode]
    if not all(os.getenv(prefix+k) for k in ('_ROOT','_PY')):
        raise ValueError('尚未配置 '+prefix+'_ROOT 和 '+prefix+'_PY，请参照 README')
    cwd=Path(os.environ[prefix+'_ROOT']).resolve()
    py=os.environ[prefix+'_PY']
    if mode=='protect':
        subprocess.run([py,'run.py',str(p),str(o)],cwd=cwd,check=True)
        return 'AntiFake 原仓库输出'
    if mode=='voice':
        subprocess.run([py,str(ROOT/'ims_single.py'),str(p),str(o)],cwd=cwd,check=True)
        return 'IMS 音素识别与匿名合成'
    a=p.with_suffix('.jsonl');b=o.with_suffix('.jsonl')
    subprocess.run([py,'-m','whisper',str(p),'--model','medium','--language','en','--output_format','json','--output_dir',str(p.parent)],check=True,cwd=cwd)
    lines=json.loads(p.with_suffix('.json').read_text(encoding='utf8'))['segments']
    with a.open('w',encoding='utf8') as f:
        for i,line in enumerate(lines):
            prompt='Rephrase the utterance in neutral English. Remove fillers and distinctive personal style. Preserve facts, meaning and negation. Output only the rewritten speech. Utterance: '+line['text']
            print(json.dumps(dict(custom_id=str(i),body=dict(messages=[dict(role='user',content=prompt)]))),file=f)
    subprocess.run([py,'scripts/content_anonymization/run_local_gemma_paraphrase.py','--prompts',str(a),'--output',str(b),'--model-id',os.getenv('GEMMA_ID','google/gemma-3-4b-it')],check=True,cwd=cwd)
    rows=[json.loads(l) for l in b.read_text(encoding='utf8').splitlines()]
    if not rows or len(rows)!=len(lines):raise RuntimeError('Incomplete Gemma output')
    text=' '.join(r['response']['body']['choices'][0]['message']['content'] for r in sorted(rows,key=lambda r:int(r['custom_id'])))
    save(o,anonymous(text))
    return 'Whisper 与原仓库 Gemma 改写，eSpeak NG 朗读。\n'+text
