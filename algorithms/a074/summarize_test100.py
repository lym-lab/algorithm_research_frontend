"""Aggregate the saved test outputs, one vote per bit per track."""
import json,csv,statistics as st
from pathlib import Path

out=Path("runs/test100")
cfg=json.loads((out/"config.json").read_text())
ref={**cfg["reference"],**cfg["paired_reference"]}
names=dict(clean="无干扰",AWGN15="高斯白噪声 15 dB",AWGN20="高斯白噪声 20 dB",car_horn="汽车喇叭",
           keyboard_typing="键盘敲击",laughing="笑声",siren="警笛",water_drops="水滴",rain="雨声",
           linear="线性淡入淡出",quarter="四分之一正弦淡入淡出",log="对数淡入淡出",
           echo1="回声 1000 点 × 0.2",echo2="回声 2000 点 × 0.5",shift16="右移 16000 点",
           shift32="右移 32000 点",vol01="音量 × 0.1",vol05="音量 × 0.5",lowpass="4 kHz 低通",
           resample="重采样 0.9 倍再恢复",median="3 点中值滤波",half="半正弦淡入淡出",exp="指数淡入淡出")
def label(k):
    return " → ".join(names[i] for i in k.split("+"))

rows=[json.loads(line) for line in (out/"predictions.jsonl").read_text().splitlines()]
assert len(rows)==len({r["track"] for r in rows})==100
keys=list(rows[0]["bits"])
assert set(keys)==set(ref)|{"clean","half","exp"} and len(keys)==47
for r in rows:
    assert all(len(b)==100 and set(b)<={"0","1"} for b in [r["msg"],*r["bits"].values()])
    assert set(r["bits"])==set(keys)
    r["correct"]={k:sum(a==b for a,b in zip(b,r["msg"])) for k,b in r["bits"].items()}
stats={}
for k in keys:
    vals=[r["correct"][k] for r in rows]
    acc=st.mean(vals)
    stats[k]=dict(acc=acc,exact=vals.count(100),paper=ref.get(k),delta=round(acc-ref[k],2) if k in ref else None)
snr=st.mean(r["snr"] for r in rows)
print("SNR",snr)
groups={"表 I 全部 19 项":list(cfg["reference"]),
        "表 I 其中 6 种环境声":list(names)[3:9],
        "表 I 其中 3 种淡入淡出":["linear","quarter","log"],
        "表 II 全部 25 项":list(cfg["paired_reference"]),
        "表 II 含时移":[k for k in cfg["paired_reference"] if "shift32" in k],
        "表 II 不含时移":[k for k in cfg["paired_reference"] if "shift32" not in k]}
averages={g:{m:st.mean(stats[k][m] for k in ks) for m in ["acc","paper","delta"]} for g,ks in groups.items()}
print(averages)
print({k:(v["acc"],v["exact"],v["delta"]) for k,v in stats.items() if "+" not in k})
(out/"summary.json").write_text(json.dumps(dict(snr=snr,stats=stats,means=averages),ensure_ascii=False,indent=2),encoding="utf8")
with (out/"conditions.csv").open("w",encoding="utf-8-sig",newline="") as f:
    w=csv.writer(f)
    w.writerow(["条件","编号","实测逐位准确率(%)","论文准确率(%)","差值(百分点)","100位全对曲目数","错误位数/10000"])
    for k,v in stats.items():
        w.writerow([label(k),k,v["acc"],v["paper"],v["delta"],v["exact"],10000-round(v["acc"]*100)])
with (out/"tracks.csv").open("w",encoding="utf-8-sig",newline="") as f:
    w=csv.writer(f)
    w.writerow(["FMA曲目","流派","嵌入SNR(dB)",*map(label,keys)])
    for r in rows:w.writerow([r["track"]+".mp3",r["genre"],round(r["snr"],4),*[r["correct"][k] for k in keys]])

def diff(d):
    return f'<b class="{"bad" if d < -1 else "ok" if d>1 else ""}">{d:+.2f}</b>'

def table(items):
    s="<table><tr><th>处理条件</th><th>实测 %</th><th>论文 %</th><th>差值 / 百分点</th><th>全对 / 100 首</th></tr>"
    for k in items:
        v=stats[k]
        compare=(f'<td>{v["paper"]:.2f}</td><td>{diff(v["delta"])}</td>' if k in ref else '<td>—</td><td>—</td>')
        s+=f'<tr><td>{label(k)}</td><td>{v["acc"]:.2f}</td>{compare}<td>{v["exact"]}</td></tr>'
    return s+"</table>"

h="""<!doctype html><html lang="zh"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>A074 · FMA 独立测试</title><style>
body{font:16px/1.7 system-ui,'Microsoft YaHei';color:#193336;background:#eff4f2;margin:0}
main{max-width:980px;margin:auto;background:white;padding:4vw}h1,h2{line-height:1.3}h2{margin-top:2em}
small,.ok{color:#086955}.bad{color:#ba4526}table{border-collapse:collapse;width:100%;font-size:14px;font-variant-numeric:tabular-nums}
td,th{padding:6px;text-align:right;border-bottom:1px solid #dce4e1}td:first-child,th:first-child{text-align:left}
th{background:#163e42;color:white}tr:nth-child(odd){background:#f5f8f7}tr:hover{background:#e0efea}
p{max-width:58em}section{overflow:auto}article{background:#edf6f1;padding:16px;border-left:4px solid #147560}
@media print{body,main{background:white;padding:0}table{font-size:10px}tr{break-inside:avoid}h2{break-after:avoid}th{color:black}section{overflow:visible}}
</style><main><small>A074　/　2026.12.15　/　FMA · TEST</small><h1>100 首独立音乐的音频水印鲁棒性</h1>"""
h+=f"""<article>无干扰时逐位准确率为 <strong>{stats["clean"]["acc"]:.2f}%</strong>，100 首中有 <strong>{stats["clean"]["exact"]}</strong> 首完整恢复了 100 位水印。嵌入后平均信噪比为 <strong>{snr:.2f} dB</strong>，相比论文的 25.99 dB 相差 {snr-25.99:+.2f} dB。</article>
<p>训练用 2000 首，验证选模用 100 首，以下 100 首仅用于测试。每首取开头 500000 点，约 11.34 秒，44.1 kHz 单声道。每个条件共比对 10000 位。差值为实测减论文。每个条件等权，均值由本次根据原表计算。</p>
<h2>差距集中在哪些条件</h2><section><table><tr><th>分组</th><th>实测 %</th><th>论文 %</th><th>差值 / 百分点</th></tr>"""
for g,v in averages.items():
    h+=f'<tr><td>{g}</td><td>{v["acc"]:.2f}</td><td>{v["paper"]:.2f}</td><td>{diff(v["delta"])}</td></tr>'
h+='</table></section><h2>单项处理 · 表 I</h2><section>'+table(["clean",*cfg["reference"],"half","exp"])+'</section>'
h+='<h2>两次连续处理 · 表 II</h2><p>箭头表示先后顺序。对角线也连续处理两次。原文没有单列组合实验的测试集，以下仅作数值对照。</p><section>'+table(cfg["paired_reference"])+'</section>'
h+="""
<h2>如何理解对照</h2>
<p>参考 Wen 等发表于 IEEE Signal Processing Letters 的 <a href="https://doi.org/10.1109/LSP.2024.3501285">A074 论文</a>第 129 页，两表均取 Our 列。表 I 取 FMA，原论文为 12000 首训练、500 首测试。原作者的划分、模型权重及部分参数未公开。样本与实现不同，微小差异不代表优劣。</p>
<p>固定第 20000 步权重，未调参。水印对每首独立生成，同一首的各条件共用相同水印。直接在浮点波形上评估，嵌入后限幅至 ±1。SNR 在干扰前按曲目计算，再取算术平均。只有当全部 100 位都正确时才计入全对曲目。</p>
<p>环境声取自 <a href="https://github.com/karoldvl/ESC-50">ESC-50</a>，每类 40 个文件按名称轮用，循环拉长至片段长度，以 20 dB 混合。淡入和淡出各占半段，Q 取四分之一正弦，LO 取对数。另测半正弦和指数，无原表分数。回声延迟与衰减取表头。时移向右补零并截尾。4 kHz 低通用频域硬截断，重采样使用线性插值，中值窗长 3。上述细节部分为本次实现假设。</p>
<p>模型按固定时间段逐位解码。时移可能造成分段错位，现有数据不足以确定原论文为何在 16000 点时移下仍保持高准确率。</p></main></html>"""
(out/"report.html").write_text(h,encoding="utf8")
# Post hoc diagnostic only. Do not replace the raw 100-bit benchmark.
diagnostics=[]
for key,shift in [("shift16",16000),("shift32",32000)]:
    off=round(shift/5000)
    for d in range(9):
        total=100*(100-d)
        correct=sum(sum(a==b for a,b in zip(r["msg"],r["bits"][key][d:])) for r in rows)
        diagnostics.append(dict(samples=shift,drop=d,correct=correct,total=total,acc=correct*100/total))
with (out/"alignment.csv").open("w",encoding="utf-8-sig",newline="") as f:
    w=csv.DictWriter(f,fieldnames=list(diagnostics[0]))
    w.writeheader()
    w.writerows(diagnostics)
extra="""<h2>时移后，水印信息还在吗？</h2>
<p>补充分析使用同一批已保存的预测。模型把 500000 个采样点等分为 100 个位置，每位约占 5000 点。按已知时移量，将预测序列开头的 3 位或 6 位跳过，再和原始水印前 97 位或 94 位比较。</p>
<section><table><tr><th>时移</th><th>不对齐</th><th>少移一位</th><th>按已知时移对齐</th><th>多移一位</th><th>对齐后比对位数</th></tr>"""
for shift,d in [(16000,3),(32000,6)]:
    by={r["drop"]:r for r in diagnostics if r["samples"]==shift}
    extra+=f'<tr><td>{shift} 点</td>'+''.join(f'<td>{by[j]["acc"]:.2f}%</td>' for j in [0,d-1,d,d+1])+f'<td>{by[d]["total"]}</td></tr>'
extra+='</table></section><p>对齐时强烈的局部峰值支持分段错位解释。该分析已知时移量且忽略了缺失的尾部，不能视为完整水印恢复，也不计入论文对照成绩。</p>'
print("shift diagnostic",[(r["samples"],r["drop"],r["acc"]) for r in diagnostics if r["drop"] in (3,6)])
(out/"report.html").write_text(h.replace("<h2>如何理解对照",extra+"<h2>如何理解对照"),encoding="utf8")
