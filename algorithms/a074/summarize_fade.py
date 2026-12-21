"""Generate a standalone paired comparison from saved predictions."""
import csv,json
from pathlib import Path

folder=Path('runs/fade100')
labels={'clean':'无处理','linear':'线性','quarter':'四分之一正弦','log':'对数','half':'半余弦','exp':'指数型','shift16':'右移 16,000 点','shift32':'右移 32,000 点','shift32+linear':'右移 32,000 点 → 线性','linear+shift32':'线性 → 右移 32,000 点','left+linear':'左移 37,691 点 → 线性'}
methods=['base','sync','combined']


def summarize(split):
    records=list(map(json.loads,(folder/(split+'.jsonl')).read_text().splitlines()))
    assert len(records)==len({r['track'] for r in records})==100
    if split=='test':
        old={r['track']:r for r in map(json.loads,Path('runs/test100/predictions.jsonl').read_text(encoding='utf8').splitlines())}
        for r in records:
            prev=old[r['track']]
            assert prev['msg']==r['msg']
            for k in r['base'].keys() & prev['bits'].keys():
                assert prev['bits'][k]==r['base'][k]
    rows=[]
    for k,name in labels.items():
        row=dict(condition=name)
        for m in methods:
            wrong=[sum(a!=b for a,b in zip(r[m][k],r['msg'],strict=True)) for r in records]
            row[m]=round(100-sum(wrong)/100,2)
            row[m+'_exact']=wrong.count(0)
        row['vs_sync_pp']=round(row['combined']-row['sync'],2)
        rows.append(row)
    with (folder/(split+'.csv')).open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    return rows,sorted({r['track'] for r in records if any(r['combined'][k]!=r['msg'] for k in labels)})


if __name__=='__main__':
    doc="""<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>A074 · 淡入淡出实验</title>
    <style>body{max-width:1020px;margin:4% auto;padding:0 18px;font:16px/1.7 system-ui;color:#193345}section{overflow:auto}b,a{color:#00756d}table{border-collapse:collapse;width:100%;white-space:nowrap;font-variant-numeric:tabular-nums}th,td{padding:7px 12px;text-align:right;border-bottom:1px solid #d9e4ea}th{background:#15364a;color:white}th:first-child,td:first-child{text-align:left}tr:nth-child(9){background:#dbf3eb}small{color:#4d6475}</style>
    <small>A074　/　FMA　/　100 位 × 100 首 × 11 种条件</small>
    <h1>时间同步后，音量补偿还能改善多少？</h1>
    <p>表中每格依次给出<b>位准确率 / 完整恢复曲目数</b>。完整恢复要求 100 位全对。最后一列只衡量加入音量补偿带来的变化，单位为百分点。箭头表示处理顺序。</p>"""
    for split,title in [('test','测试集复测'),('validation','验证集')]:
        rows,failed=summarize(split)
        doc+=f'<h2>{title}</h2><section><table><thead><tr><th>处理条件</th><th>原复现</th><th>仅时间同步</th><th>同步 + 补偿</th><th>补偿增益</th></tr></thead><tbody>'
        for r in rows:
            cells=''.join(f"<td>{r[m]:.2f}% / {r[m+'_exact']}</td>" for m in methods)
            doc+=f"<tr><td>{r['condition']}</td>{cells}<td>{r['vs_sync_pp']:+.2f}</td></tr>"
        doc+=f'</tbody></table></section><p>两项合用后，至少有一次未完整恢复的曲目为 {", ".join(failed)}。 <a href="{split}.csv">下载表格</a>　<a href="{split}.jsonl">逐首记录</a></p>'
    doc+="""<h2>如何解读</h2><p>先右移再做线性淡入淡出时，水印末端靠近音量最低的区域。仅恢复位置后，衰减仍会影响解码。加入补偿后，测试集完整恢复由 10 首升至 99 首。无处理和对数等条件下，补偿没有提高完整恢复数，位准确率有小幅下降。低音量曲目 046717 在同步阶段已经定位失败，后续增益估计也不可靠。</p>
    <h2>实验设置</h2><p>三种方法使用相同的第 20,000 步权重、音频与随机消息。每首取首个 500,000 点，44.1 kHz 单声道，平移补零并截尾。五种淡入淡出均覆盖整帧，前后各一半。原复现的共同条件与首轮记录逐位核对。仅同步和两项合用共用同一份嵌入音频，平均嵌入信噪比均为 28.52 dB。</p>
    <p>解码只接收处理后的音频。先通过伪随机序列定位，再将中间 360,000 点分为 36 段，利用相邻采样差与同步序列的相关性估算各段增益。按归一化相关性匹配恒定增益或五种曲线，同时考虑处理顺序。用匹配的包络做逆增益补偿，分母下限 0.035。原始消息仅用于评分。</p>
    <p>先在验证集前 20 首检查算法，再运行完整验证集和上次的测试集。这是已知问题上的配对复测。候选曲线包含本轮模拟的曲线，不能推断对任意剪辑、非对称衰减或转码都同样有效。批量评估使用浮点音频，网页为支持下载后复查，按 PCM 16 位 WAV 评分。</p></html>"""
    (folder/'report.html').write_text(doc,encoding='utf8')
