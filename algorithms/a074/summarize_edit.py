"""Paired evaluation. Each independent sampling unit is an entire track."""
import csv,json
from pathlib import Path
import numpy as np

OUT=Path('runs/edit100')
NAMES={'clean':'未编辑','cut22050':'裁掉开头 0.5 秒','cut55125':'裁掉开头 1.25 秒','cut88200':'裁掉开头 2 秒','intro':'插入 1 秒独立片头','gain':'音量降至 25%','mp3_96':'MP3 · 96 kbps','mp3_128':'MP3 · 128 kbps','mp3_192':'MP3 · 192 kbps','edit':'组合剪辑','edit_mp3':'组合剪辑后转 MP3 · 128 kbps'}
METHODS=('base','sync','combined')


def correct(a,b):
    assert len(a)==len(b)==100 and set(a+b)<={'0','1'}
    return sum(u==v for u,v in zip(a,b))


def csvfile(name,rows):
    with (OUT/name).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


def summarize():
    data=list(map(json.loads,(OUT/'predictions.jsonl').read_text().splitlines()))
    assert len(data)==len({r['track'] for r in data})==len({r['intro'] for r in data})==100
    assert all(set(r['cases'])==set(NAMES) for r in data)
    samples=np.random.default_rng(74).integers(100,size=(10000,100))
    table={}
    details=[]
    for k,label in NAMES.items():
        tracks=[]
        for r in data:
            c=r['cases'][k]
            t=dict(track=r['track'],intro=r['intro'],case=k,condition=label,truth=c['truth'],
                   lag=c['lag'],profile=c['profile'],aligned=int(c['lag']==c['truth']))
            for m in (*METHODS,'known_lag'):
                t[m]=correct(r['msg'],c[m]) if m in c else None
            tracks.append(t)
        details.extend(tracks)
        row=dict(case=k,condition=label)
        for m in METHODS:
            scores=[t[m] for t in tracks]
            row[m]=sum(scores)/100
            row[m+'_exact']=scores.count(100)
        delta=np.array([t['combined']-t['base'] for t in tracks])
        row['gain_pp']=round(float(delta.mean()),2)
        row['lo95'],row['hi95']=np.quantile(delta[samples].mean(1),[.025,.975]).round(2)
        row['aligned']=sum(t['aligned'] for t in tracks)
        row['known_lag']=sum(t['known_lag'] for t in tracks)/100 if 'mp3' in k else None
        table[k]=row
    csvfile('summary.csv',list(table.values()))
    csvfile('tracks.csv',details)
    return table


def report(t):
    a,b=t['edit'],t['edit_mp3']
    doc=f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
    <title>A074 · 短视频配乐二次编辑</title>
    <style>body{{max-width:1110px;margin:4% auto;padding:0 18px;font:16px/1.7 system-ui;color:#153349}}h1,h2{{line-height:1.3}}header{{background:#14354a;color:white;padding:24px;border-radius:14px}}header p{{margin:0;color:#b4ebe2}}section{{overflow:auto}}b,a{{color:#017269}}table{{width:100%;border-collapse:collapse;white-space:nowrap;font-size:14px;font-variant-numeric:tabular-nums}}td,th{{text-align:right;padding:8px;border-bottom:1px solid #d6e2e7}}td:first-child,th:first-child{{text-align:left}}th{{background:#e9f0f4}}tr:nth-last-child(-n+2) td{{background:#e8f6f2}}.bar{{display:inline-block;height:8px;background:#138878;border-radius:2px}}small{{color:#4b6776}}@media print{{body{{font-size:12px}}td,th{{font-size:10px;padding:4px}}.bar{{display:none}}}}</style>
    <header><p>A074　/　FMA 100 首　/　11 项配对测试</p><h1>短视频配乐剪辑后，水印还能读回来吗？</h1>
    <p>组合剪辑后，改进版完整恢复 {a['combined_exact']} 首。再导出为 128 kbps MP3 后，完整恢复 {b['combined_exact']} 首。</p></header>
    <h2>剪辑流程</h2><p>删除开头 0.5 秒 → 插入 1 秒其他音乐 → 整体振幅降至 25% → 首尾各做 0.4 秒线性淡入淡出 → 对照是否导出 MP3。固定读取前 11.34 秒，因此原音乐净右移 0.5 秒。仅模拟音轨编辑，未经过实际短视频平台。</p>
    <h2>三种方法的配对结果</h2><p>各方法列依次显示<b>位准确率 / 完整恢复首数</b>。每首 100 位，每个条件共 10,000 位。增益为两项合用相对原复现的百分点变化。定位正确要求采样点误差为零。</p>
    <section><table><thead><tr><th>编辑操作</th><th>原复现</th><th>仅同步</th><th>同步 + 音量补偿</th><th>增益与 95% 区间</th><th>定位正确</th></tr></thead><tbody>"""
    for r in t.values():
        cells=''.join(f"<td>{r[m]:.2f}% / {r[m+'_exact']}</td>" for m in METHODS)
        doc+=f"""<tr><td>{r['condition']}</td>{cells}<td>{r['gain_pp']:+.2f} [{r['lo95']:.2f}, {r['hi95']:.2f}]</td><td>{r['aligned']}/100</td></tr>"""
    doc+='</tbody></table></section><small>按整首曲目配对重采样 10,000 次，取增益分布的 2.5% 和 97.5% 分位数。区间只反映这批曲目上的抽样差异。</small>'
    c=t['edit_mp3']
    doc+=f"""<h2>改进主要来自时间同步</h2><p>组合剪辑并转码后，位准确率从 {c['base']:.2f}% 提高到 {c['combined']:.2f}%，增益 {c['gain_pp']:.2f} 个百分点。仅同步已经达到 {c['sync']:.2f}%。这一场景的短淡入淡出在首尾各 17,640 点内，未触及对齐后的中心载荷，额外音量补偿没有提高完整恢复率。单独转码时原复现的位准确率也很高。</p>"""
    records=list(map(json.loads,(OUT/'predictions.jsonl').read_text().splitlines()))
    failed=[r for r in records if r['cases']['edit_mp3']['combined']!=r['msg']]
    missed=[r for r in failed if r['cases']['edit_mp3']['lag']!=22050]
    doc+=f"""<p>组合剪辑并转码后有 {len(failed)} 首未完整恢复。其中 {len(missed)} 首定位错误，另 {len(failed)-len(missed)} 首定位正确但仍有误码。下方可查看曲目 046717 的定位失败和 012508 的单比特错误。</p>"""
    doc+='<h2>转码后，定位还是解码出了问题？</h2><p>辅助实验直接指定真实偏移，关闭音量补偿，再用相同网络解码。将其与仅同步列比较，可以判断修正定位能挽回多少位。已知偏移的结果不计入盲提取成绩。</p>'
    for k in ('mp3_96','mp3_128','mp3_192','edit_mp3'):
        r=t[k]
        doc+=f"""<p>{r['condition']}　自动定位 {r['sync']:.2f}%　→　指定真实位置 {r['known_lag']:.2f}%</p>"""
    doc+='<h2>实验边界</h2><p>原始网络固定为第 20,000 步权重。每首连续两个 500,000 点片段嵌入同一串随机水印，裁剪后接续真实音乐。片头取自验证集另外 100 首曲目的第 3 至 4 秒。音频均为 44.1 kHz 单声道。MP3 经 libsndfile 恒定码率编码和解码，核对码率、帧头和输出长度。</p><p>同步搜索覆盖正负 70,000 点，约 1.59 秒。裁掉 2 秒会超出范围，也会删掉一部分中心载荷。沿用此前用于问题分析的 100 首测试曲目，没有根据本次结果重新调参。未测试无水印误报、平台二次分发或变速。</p><p><a href="summary.csv">汇总表</a>　<a href="tracks.csv">逐曲成绩</a>　<a href="predictions.jsonl">原始预测</a></p></html>'
    records=list(map(json.loads,(OUT/'predictions.jsonl').read_text().splitlines()))
    inspector=Path('edit_inspector.html').read_text(encoding='utf-8-sig')
    inspector=inspector.replace('__DATA__',json.dumps(records).replace('<',r'\u003c')).replace('__NAMES__',json.dumps(NAMES))
    doc=doc.replace('<h2>实验边界',inspector+'<h2>实验边界')
    (OUT/'report.html').write_text(doc,encoding='utf8')


if __name__=='__main__':report(summarize())
