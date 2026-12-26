import { useId, useState } from 'react';
import t1 from '../../algorithms/group_a048_xattnmark_audio/results/Table1.csv?raw';
import t4 from '../../algorithms/group_a048_xattnmark_audio/results/Table4.csv?raw';
import t6 from '../../algorithms/group_a048_xattnmark_audio/results/Table6.csv?raw';
import t7 from '../../algorithms/group_a048_xattnmark_audio/results/Table7.csv?raw';
import './xattnmark-results.css';

function parseTable(csv) {
  const [header, ...rows] = csv.trim().split(/\r?\n/);
  const keys = header.split(',');
  return rows.map(row => Object.fromEntries(row.split(',').map((value, index) =>
    [keys[index], index === 0 ? value : Number(value)])));
}

const table1 = parseTable(t1);
const table4 = parseTable(t4);
const table6 = parseTable(t6);
const table7 = parseTable(t7);
const mean = table1.find(row => row.Edit === 'Average');
const speed = table1.find(row => row.Edit === 'speed');
const meanDetect = table6.find(row => row.Edit === 'Average');
const meanPool = table7.find(row => row.Edit === 'Average');
const [full, noTf, noGamma] = ['full', 'no_tf', 'no_gamma'].map(name => table4.find(row => row.Model === name));
const percent = new Intl.NumberFormat('zh-CN', {
  style: 'percent', minimumFractionDigits: 2, maximumFractionDigits: 2,
}).format;
const metricViews = {
  acc: { label: '检测准确率', rows: table1, key: 'acc' },
  att: { label: '条件归因（三池平均）', rows: table1, key: 'att' },
  auc: { label: '检测 AUC', rows: table6, key: 'auc' },
  N10000: { label: '条件归因（10,000 用户）', rows: table7, key: 'N10000' },
};
const metrics = [
  ['SI-SNR', 'SI-SNR (dB)', 2], ['PESQ', 'PESQ', 3], ['STOI', 'STOI', 3],
  ['ViSQOL', 'ViSQOL', 3], ['L(delta_w)', '残差响度 (LUFS)', 2],
];
const modelNames = { full: '完整模型', no_tf: '去掉 TF 损失', no_gamma: '固定 γ' };

function extent(trace) {
  return trace.reduce((max, [low, high]) => Math.max(max, Math.abs(low), Math.abs(high)), 0.001);
}

function Waveform({ label, trace, scale, residual }) {
  const path = trace.map(([low, high], i) => {
    const x = ((i + 0.5) * 800 / trace.length).toFixed(2);
    return 'M' + x + ' ' + (28 - high * 25 / scale).toFixed(2) + 'V' + (28 - low * 25 / scale).toFixed(2);
  }).join('');
  return <div className="xattnmark-wave">
    <div><strong>{label}</strong><span>±{scale.toFixed(3)}</span></div>
    <svg viewBox="0 0 800 56" preserveAspectRatio="none" role="img" aria-label={label}>
      <path d="M0 28H800" stroke="#c3d2c1" />
      <path d={path} stroke={residual ? '#a95c19' : '#375f47'} fill="none" />
    </svg>
  </div>;
}

export function XAttnMarkCase({ report }) {
  const id = useId();
  const { requested_bits: requested, output, waveforms, seconds, waveform_snr: snr } = report;
  if (!waveforms?.input?.length) return null;
  const { input, output: marked, residual } = waveforms;
  const scale = Math.max(extent(input), marked ? extent(marked) : 0);
  const decoded = output?.detected ? output.raw_bits : null;
  return <section className="xattnmark-case" aria-labelledby={id}>
    <h4 id={id}>案例可视化</h4>
    <p>时长 {seconds.toFixed(2)} 秒。写入前后的波形使用同一幅度轴，残差使用独立幅度轴显示输出与输入的差值。</p>
    <Waveform label="输入波形" trace={input} scale={scale} />
    {marked && <Waveform label="输出波形" trace={marked} scale={scale} />}
    {residual && <Waveform label="水印残差" trace={residual} scale={extent(residual)} residual />}
    {Number.isFinite(snr) && <p>波形 SNR {snr.toFixed(2)} dB。该数值与离线表中的 SI-SNR 分开统计。</p>}
    {requested && <div className="xattnmark-bit-panel">
      <h4>16 位消息对照</h4>
      <div className="xattnmark-bits"><span>写入</span>{[...requested].map((bit, i) => <code key={i}>{bit}</code>)}</div>
      {decoded
        ? <div className="xattnmark-bits"><span>回读</span>{[...decoded].map((bit, i) =>
          <code key={i} className={bit === requested[i] ? '' : 'mismatch'}>{bit}</code>)}</div>
        : <p>输出未检出，没有有效的回读消息。</p>}
    </div>}
  </section>;
}

export function XAttnMarkOfflineResults() {
  const [metric, setMetric] = useState('acc');
  const view = metricViews[metric];
  return <section className="xattnmark-results section_space" aria-labelledby="xattnmark-offline-title">
    <h2 id="xattnmark-offline-title">PaperFast 73k 实验结果</h2>
    <p>下表和图表来自正式版的 MusicCaps 离线评测。离线检测按编辑类型校准阈值，条件归因仅统计已检出的样本。上方现场推理采用未编辑音频的 identity 阈值并直接回读消息。</p>
    <dl className="xattnmark-metrics xattnmark-offline-summary">
      <div><dt>平均检测准确率</dt><dd>{percent(mean.acc)}</dd></div>
      <div><dt>平均检测 AUC</dt><dd>{meanDetect.auc.toFixed(5)}</dd></div>
      <div><dt>平均条件归因（三池）</dt><dd>{percent(mean.att)}</dd></div>
      <div><dt>平均条件归因（10,000 用户）</dt><dd>{percent(meanPool.N10000)}</dd></div>
    </dl>
    <div className="xattnmark-chart-header">
      <h3>16 种编辑的表现</h3>
      <label>图表指标 <select value={metric} onChange={event => setMetric(event.target.value)}>
        {Object.entries(metricViews).map(([key, item]) => <option key={key} value={key}>{item.label}</option>)}
      </select></label>
    </div>
    <ul className="xattnmark-bars" aria-label={view.label}>
      {view.rows.filter(row => row.Edit !== 'Average').map(row => <li key={row.Edit} className={row.Edit === 'speed' ? 'speed' : ''}>
        <span>{row.Edit}</span><meter aria-label={row.Edit + ' ' + view.label} min="0" max="1" value={row[view.key]} />
        <span>{view.key === 'auc' ? row[view.key].toFixed(5) : percent(row[view.key])}</span>
      </li>)}
    </ul>
    <p>变速时检测准确率为 <strong>{percent(speed.acc)}</strong>，检测真正率为 <strong>{percent(speed.tpr)}</strong>，条件归因为 <strong>{percent(speed.att)}</strong>。条件归因只反映少量已检出样本的表现。</p>
    <h3>音质与损失消融</h3>
    <div className="xattnmark-table"><table>
      <thead><tr><th scope="col">模型</th>{metrics.map(([key, label]) => <th scope="col" key={key}>{label}</th>)}</tr></thead>
      <tbody>{table4.map(row => <tr key={row.Model}><th scope="row">{modelNames[row.Model]}</th>
        {metrics.map(([key, , digits]) => <td key={key}>{row[key].toFixed(digits)}</td>)}</tr>)}</tbody>
    </table></div>
    <p>去掉 TF 损失后，SI-SNR 降低 {(full['SI-SNR'] - noTf['SI-SNR']).toFixed(2)} dB，残差响度升高 {(noTf['L(delta_w)'] - full['L(delta_w)']).toFixed(2)} LUFS。固定 γ 的 SI-SNR 低 {(full['SI-SNR'] - noGamma['SI-SNR']).toFixed(2)} dB；单次结果不足以判断差异是否稳定。</p>
    <p><a href="https://github.com/Variate123/algorithm_research_frontend/blob/xattnmark-integration/docs/group-a048-results.md" className="text_button">查看分析和四张原始结果表</a></p>
  </section>;
}
