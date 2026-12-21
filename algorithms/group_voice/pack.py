import csv,json,base64
from pathlib import Path
def wav(p):return 'data:audio/wav;base64,'+base64.b64encode(Path(p+'.wav').read_bytes()).decode()
D={}
for r in csv.DictReader(open('results/measure.csv',encoding='utf-8-sig')):
    i=r['sample'];p='results/'+i+'-'
    D[i]=dict(input=wav(p+'in'),asr=r['asr'],**{k:wav(p+k) for k in ('protect','voice','content')},
    protectMsg=f"单编码器优化 12 步，信噪比 {r['snr_db']} dB。\n打乱扰动后的相似度 {r['noise_cos']}，优化扰动后的相似度 {r['protected_cos']}。",
    voiceMsg=f"固定合成声音，声纹相似度 {r['new_voice_cos']}。\n原稿　{r['reference']}\n识别　{r['asr']}",
    contentMsg=f"规则匹配次数从 {r['markers_in']} 减到 {r['markers_out']}。\n识别　{r['asr']}\n改写　{r['rewrite']}")
D['long']=dict(input=wav('results/long-in'),asr=True,content=wav('results/long-content'),contentMsg='69.42 秒，三段录音重复四轮。口头语命中 20 次，处理后 0 次。\n'+Path('results/long.txt').read_text(encoding='utf8').split('\n',1)[1])
for n,a,b in [('human_1',0.45,0.7037),('libri_2',0.27,0.4886)]:
    D[n]=dict(input=wav('samples/'+n+'_source'),protect=wav('samples/'+n+'_protected'),protectMsg=f'作者仓库的配对录音。按互相关从原声第 {a} 秒开始对齐，重叠段的本地声纹相似度为 {b}。')
Path('data.js').write_text('const DATA='+json.dumps(D,ensure_ascii=False),encoding='utf8')
