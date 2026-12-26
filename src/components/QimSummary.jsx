import { useEffect, useState } from 'react';
import './qim.css';
import { downloadFile } from '../lib/catalog.js';

const percent = value => (value * 100).toFixed(2) + '%';

function Score({ title, data, reference, offset }) {
  return <div className="qim-score">
    <div>{title}</div>
    <strong>{reference ? percent(data.ber) : '未提供参考水印'}</strong>
    {reference && <span>读错 {data.errors} / {reference.length} 位</span>}
    <div className="qim-strip" aria-hidden="true">
      {[...data.extracted.slice(offset, offset + 96)].map((bit, i) =>
        <i key={i} title={`第 ${offset+i+1} 位 · 读出 ${bit}${reference ? ' · 原值 '+reference[offset+i] : ''}`}
          className={bit === '?' ? 'missing' : !reference ? 'unknown' : reference[offset+i] !== bit ? 'wrong' : ''} />)}
    </div>
  </div>;
}

export default function QimSummary({ artifacts, onReuse, busy }) {
  const url = artifacts.find(a => a.filename === 'report.json')?.url;
  const [report, setReport] = useState(null);
  const [offset, setOffset] = useState(0);
  useEffect(() => {
    if (!url) return;
    const controller = new AbortController();
    fetch(url, { signal: controller.signal, credentials: 'omit' })
      .then(r => r.ok ? r.json() : null)
      .then(r => {
        if (!controller.signal.aborted && r?.method === 'qim_desync' &&
            typeof r.extracted === 'string' && (!r.comparison || typeof r.comparison.extracted === 'string'))
          setReport(r);
        else if (!controller.signal.aborted) setReport(false);
      }).catch(() => { if (!controller.signal.aborted) setReport(false); });
    return () => controller.abort();
  }, [url]);
  if (report === false) return <p role="alert">读取结果报告失败，请检查连接后重新处理。结果文件可能已过期。</p>;
  if (!report) return null;
  const { comparison: alt, reference, n_bits: n } = report;
  const delta = alt && report.errors - alt.errors;
  const rows = [['参考水印',reference], ['默认提取',report.extracted], [alt?.method,alt?.extracted]].filter(([,v])=>v);
  const wav = artifacts.find(a => a.filename === 'watermarked.wav');
  function exportBits() {
    const lines = ['位序,' + rows.map(([name])=>name).join(',')];
    for (let i=0; i<n; i++) lines.push([i+1,...rows.map(([,bits])=>bits[i])].join(','));
    downloadFile(new Blob(['\uFEFF'+lines.join('\r\n')], {type:'text/csv;charset=utf-8'}), 'qim-bits.csv');
  }
  return <section className="qim-summary" aria-label="水印提取对照">
    <div className="qim-title">
      <b>{reference ? '水印误码率' : '已读取 ' + n + ' 位'}</b>
      {alt && <b>{delta === 0 ? '读错位数相同' : (delta > 0 ? '少' : '多') + '读错 ' + Math.abs(delta) + ' 位'}</b>}
    </div>
    <div className="qim-pair">
      <Score title="默认提取" data={report} reference={reference} offset={offset} />
      {alt && <Score title={alt.method} data={alt} reference={reference} offset={offset} />}
    </div>
    <div className="qim-note">
      {reference ? <>绿色表示正确，橙红色表示读错。</> :
        <>未提供参考水印，无法判断准确率。读出比特本身不能证明水印存在。</>}
      {alt?.erased != null && <> 灰色为缺失。共缺失 {alt.erased} 位，按原长度对齐后补零计分，保留位误码率 {percent(alt.retained_ber)}。</>}
    </div>
    <div className="qim-controls qim-pages">
      <span aria-live="polite">第 {offset+1}–{Math.min(offset+96,n)} 位 / 共 {n} 位</span>
      {n>96 && <>
        <button className="text_button" disabled={!offset} onClick={()=>setOffset(offset-96)}>上一段</button>
        <button className="text_button" disabled={offset+96>=n} onClick={()=>setOffset(offset+96)}>下一段</button>
      </>}
    </div>
    <div className="qim-meta">
      <span>输入 {report.duration_s.toFixed(2)} 秒</span>
      {Number.isFinite(report.snr_db) && <span>嵌入信噪比 {report.snr_db.toFixed(2)} dB</span>}
      {Number.isFinite(report.clean_ber) && <span>处理前误码率 {percent(report.clean_ber)}</span>}
      <span>估计频率倍数（默认） {report.estimated_factor.toFixed(2)}</span>
    </div>
    <details className="qim-bits">
      <summary>查看完整水印{alt?.erased ? '（? 表示缺失）' : ''}</summary>
      {rows.map(([name,bits])=><label key={name}>{name}<textarea readOnly rows={3} value={bits} onFocus={e=>e.target.select()} /></label>)}
    </details>
    <div className="qim-controls">
      <button className="button secondary" onClick={exportBits}>下载逐位对照 CSV</button>
      {wav && <button className="button secondary" disabled={busy} onClick={()=>onReuse(wav,report)}>用含水印 WAV 再次提取</button>}
    </div>
  </section>;
}
