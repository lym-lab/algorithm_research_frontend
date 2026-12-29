import './VoiceGuardReport.css';

const names = {
  vg: '原始 VG', 'vg-projected': 'VG 加谱投影细化', 'vg-fast': '快速谱投影',
  'vg-feedback': '谱投影 + 合成反馈', 'vg-adaptive': '自适应谱投影 + 合成反馈',
};
const decisions = {
  accepted: '已采用', skipped: '试合成已偏离参考声纹，跳过优化',
  identity: '保护音声纹变化过大，保留上一版', insufficient: '试合成改善不足，保留上一版',
};
const score = n => Number.isFinite(n) ? n.toFixed(3) : '未评分';

export default function VoiceGuardReport({ meta }) {
  const { protection: p, similarities: v = {}, stage_seconds: stages = {} } = meta;
  const anchor = meta.reference_type === 'upload' ? '上传原音' : `注册声纹 ${meta.target_speaker}`;
  return <section className="vg-report" aria-label="本次保护详情">
    <div className="vg-heading"><strong>实际采用 · {names[p.selected]}</strong><span>服务端处理 {meta.elapsed_s} 秒</span></div>
    <table><caption>与{anchor}的声纹相似度（ECAPA）</caption>
      <thead><tr><th>音频</th><th>保护前</th><th>保护后</th></tr></thead>
      <tbody>{[['发布录音', v.original, v.defended], ['模仿音', v.conv_clean, v.conv_def]].map(([label, a, b]) =>
        <tr key={label}><th scope="row">{label}</th><td>{score(a)}</td><td>{score(b)}</td></tr>)}</tbody>
    </table>
    <p>越接近 1，声纹越相似。理想情况下，发布录音保留原声，模仿音的相似度下降。</p>
    {Object.entries(p.decisions).map(([key, item]) => <p key={key}><b>{key === 'vg-feedback' ? '合成反馈' : '自适应预算'}</b>　{decisions[item.status]}</p>)}
    {Number.isFinite(p.snr_floor_db) && <p>信噪比下限 {p.snr_floor_db.toFixed(1)} dB　频谱上限放宽 {p.relaxed_db.toFixed(1)} dB
      {Number.isFinite(p.measured_snr_db) && `　语音段实测信噪比 ${p.measured_snr_db.toFixed(1)} dB`}</p>}
    <details><summary>查看各阶段耗时</summary><dl>{Object.entries(stages).map(([stage, seconds]) =>
      <div key={stage}><dt>{stage}</dt><dd>{seconds.toFixed(2)} 秒</dd></div>)}</dl></details>
  </section>;
}
