import csv, json, statistics
from pathlib import Path
from test100_eval import paper, pairs

folder=Path('runs/sync100')
names={'clean':'无处理','shift16':'右移 16,000 点','shift32':'右移 32,000 点','random+':'随机右移','random-':'随机左移','intro':'非静音片头','AWGN20':'白噪声 20 dB','linear':'线性淡入淡出','echo2':'回声','vol01':'音量 ×0.1'}


def summarize(split):
    data=list(map(json.loads,(folder/(split+'.jsonl')).read_text().splitlines()))
    assert len(data)==len({r['track'] for r in data})==100
    table=[]
    for k in data[0]['sync']:
        row={'key':k,'condition':' → '.join(names[t] for t in ([k] if k in names else k.split('+')))}
        for method in ['base','sync']:
            errors=[sum(a!=b for a,b in zip(r['msg'],r[method][k]['bits'],strict=True)) for r in data]
            row[method]=round(100-sum(errors)/100,2)
            row[method+'_exact']=errors.count(0)
        row['gain_pp']=round(row['sync']-row['base'],2)
        row['located']=sum(r['sync'][k]['lag']==r['sync'][k]['truth'] for r in data)
        row['paper']={**paper,**pairs}.get(k)
        table.append(row)
    assert len(table)==15
    with (folder/(split+'.csv')).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=table[0])
        w.writeheader()
        w.writerows(table)
    snr=[statistics.mean(r[m+'_snr'] for r in data) for m in ('base','sync')]
    return table,snr


def main():
    val,_=summarize('validation')
    table,snr=summarize('test')
    avg=lambda key: statistics.mean(r[key] for r in table[6:])
    print(snr,[(k,avg(k)) for k in ['base','sync','paper','sync_exact']])
    html="""<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
    <title>A074 · 时间偏移实验</title><style>body{margin:4% auto;padding:0 18px;max-width:1050px;font:16px/1.7 system-ui;color:#163244}h1,h2{line-height:1.35}b,strong{color:#007568}section{overflow:auto}table{width:100%;white-space:nowrap;border-collapse:collapse;font-variant-numeric:tabular-nums;font-size:14px}td,th{padding:8px;text-align:right;border-bottom:1px solid #dde6ec}td:first-child,th:first-child{text-align:left}th{background:#173746;color:white}tr:nth-child(2),tr:nth-child(3){background:#e5f7f3}a{color:#006956}small{color:#536877}@media print{body{font-size:12px}td,th{font-size:10px;padding:4px}}</style>
    <small>A074　/　FMA　/　100 首测试音乐　/　每首 100 位</small><h1>时间偏移后，还能读回完整水印吗？</h1>"""
    html+=f"""<p>右移 16,000 和 32,000 点后，新方法分别在 <b>{table[1]['sync_exact']} 首和 {table[2]['sync_exact']} 首</b>音乐上完整恢复了 100 位。9 种含偏移的组合条件下，平均位准确率从 {avg('base'):.2f}% 提高到 <b>{avg('sync'):.2f}%</b>，论文参考均值为 {avg('paper'):.2f}%。</p>
    <p>表中准确率单位为 %，增益单位为百分点。完整恢复指 100 位全部正确的曲目数。定位正确要求误差为 0 个采样点。组合操作按从左到右的顺序执行。</p>
    <section><table><thead><tr><th>测试条件</th><th>原复现</th><th>改进后</th><th>增益</th><th>论文</th><th>完整恢复（前 → 后）</th><th>定位正确</th></tr></thead><tbody>"""
    for r in table:
        ref='—' if r['paper'] is None else format(r['paper'],'.2f')
        html+=f"""<tr><td>{r['condition']}</td><td>{r['base']:.2f}</td><td><b>{r['sync']:.2f}</b></td><td>{r['gain_pp']:+.2f}</td><td>{ref}</td><td>{r['base_exact']} → {r['sync_exact']}</td><td>{r['located']}/100</td></tr>"""
    html+=f"""</tbody></table></section><h2>方法与代价</h2>
    <p>沿用第 20,000 步权重。原复现每位占 5,000 点。改进版将每位缩至 3,600 点，两侧各留 70,000 点并循环填充。再叠加幅度为原音频均方根 0.4% 的固定伪随机序列，相邻两点符号相反。解码器对信号一阶差分做互相关，在 ±70,000 点内寻找峰值，截取中间 360,000 点解码。输入只有受处理的音频，真实偏移与原始消息只用于评分。</p>
    <p>每帧仍为 500,000 点（44.1 kHz，约 11.34 秒），有效载荷仍为 100 位。平均嵌入信噪比从 {snr[0]:.3f} dB 变为 {snr[1]:.3f} dB，未做听感测试。旧版音频缺少同步序列，需要重新嵌入。方法假设水印已存在，不能鉴别无水印音频。未验证有损转码、变速、超过保护范围的偏移或刻意移除同步序列。</p>
    <h2>失败案例</h2><p>本轮测试曲目 046717 在无处理时也误判为右移 34,271 点。其输入波形标准差约 0.00135，改进版嵌入信噪比为 −8.31 dB。该片段音量很低，同步信号按原音频幅度缩放后可能过弱。所有统计均保留这首曲目。先右移再淡入淡出时，虽然有 99 首定位准确，但仅 10 首完整恢复，说明衰减造成的位错误仍需处理。</p><h2>实验边界</h2><p>先在验证集前 20 首检查参数，再跑 100 首验证与 100 首测试。验证集两项固定位移的位准确率为 {val[1]['sync']:.2f}% 和 {val[2]['sync']:.2f}%。测试集沿用上次曲目、消息、模型与共同条件的原复现预测，逐位核对。此测试集已用于发现问题，属于改进复测。浮点音频嵌入后限幅，平移后补零并截断。随机偏移每首每方向独立取 1 至 64,000 点。片头取带水印音频末尾 23,157 点反转并插入，等长截尾。</p>
    <p>论文参考来自 Wen 等 <a href="https://doi.org/10.1109/LSP.2024.3501285">原文</a>表 I 的 FMA 与表 II 的组合实验。训练规模、样本及处理实现有差异，表 II 数据集未明确。本文额外引入了同步信号，数值仅作参考。</p>
    <a href="test.csv">测试汇总</a>　<a href="validation.csv">验证汇总</a>　<a href="test.jsonl">逐曲记录</a></html>"""
    (folder/'report.html').write_text(html,encoding='utf8')


if __name__=='__main__':
    main()
