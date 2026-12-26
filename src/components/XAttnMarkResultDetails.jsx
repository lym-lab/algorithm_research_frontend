import { useEffect, useId, useState } from 'react';
import { XAttnMarkCase } from './XAttnMarkAnalysis.jsx';
import './xattnmark-results.css';

const percent = score => (score * 100).toFixed(score > 0.99995 && score < 1 ? 5 : 2) + '%';
const validScore = value => Number.isFinite(value) && value >= 0 && value <= 1;
const validMessage = value => Number.isInteger(value) && value >= 0 && value <= 65535;
const validDetection = value => value && validScore(value.score) &&
  validScore(value.threshold) && typeof value.detected === 'boolean';

function DetectionCard({ label, detection }) {
  const { score, threshold, detected, message } = detection;
  return <article className="xattnmark-detection">
    <div className="xattnmark-detection-heading">
      <h4>{label}</h4>
      <span className={detected ? 'xattnmark-pill hit' : 'xattnmark-pill'}>
        {detected ? '检出水印' : '未检出水印'}
      </span>
    </div>
    <dl className="xattnmark-metrics">
      <div><dt>检测分数</dt><dd className="xattnmark-score">{percent(score)}</dd></div>
      <div><dt>检测阈值（identity）</dt><dd>{percent(threshold)}</dd></div>
      {detected && <div><dt>检出水印消息</dt><dd>{validMessage(message) ? message : '未能回读'}</dd></div>}
    </dl>
  </article>;
}

function Readback({ report }) {
  const { requested, output, verified, bit_matches, bit_total, strength } = report;
  const read = output.detected && validMessage(output.message);
  const showBits = read && Number.isInteger(bit_total) && bit_total > 0 &&
    Number.isInteger(bit_matches) && bit_matches >= 0 && bit_matches <= bit_total;
  return <div className="xattnmark-readback">
    <div className="xattnmark-detection-heading">
      <h4>消息回读</h4>
      <span className={verified === true ? 'xattnmark-pill hit' : 'xattnmark-pill'}>
        {verified === true ? '验证通过' : '验证未通过'}
      </span>
    </div>
    <dl className="xattnmark-metrics">
      <div><dt>写入消息</dt><dd>{validMessage(requested) ? requested : '—'}</dd></div>
      {(strength === 1 || strength === 0.5) && <div><dt>水印强度</dt><dd>{strength.toFixed(1)} 倍</dd></div>}
      <div><dt>回读消息</dt><dd>{read ? output.message : '—'}</dd></div>
      {showBits && <div><dt>位匹配</dt><dd>{bit_matches}/{bit_total}</dd></div>}
    </dl>
    {!output.detected && <p>输出未检出水印，无法确认回读消息。</p>}
  </div>;
}

export function ReportDetails({ url }) {
  const titleId = useId();
  const [report, setReport] = useState(null);
  const [failed, setFailed] = useState(false);

  useEffect(() => {
    const controller = new AbortController();
    async function loadReport() {
      try {
        const response = await fetch(url, { credentials: 'omit', signal: controller.signal });
        if (!response.ok) throw new Error('Report unavailable');
        const data = await response.json();
        if (!validDetection(data?.input) || (data.output != null && !validDetection(data.output))) {
          throw new Error('Invalid detection report');
        }
        if (!controller.signal.aborted) setReport(data);
      } catch {
        if (!controller.signal.aborted) setFailed(true);
      }
    }
    loadReport();
    return () => controller.abort();
  }, [url]);

  return <section className="xattnmark-results" aria-labelledby={titleId}>
    <h3 id={titleId}>水印检测与回读</h3>
    {!report && <p role="status">
      {failed ? '暂时无法显示检测详情。可尝试打开下方的 JSON 报告，或重新运行。' : '正在读取检测报告…'}
    </p>}
    {report && <>
      <p>分数达到阈值即判为检出。这是当前音频的模型打分，整体检测准确率另见离线评测。</p>
      <div className="xattnmark-detections">
        <DetectionCard label={report.output ? '原始输入音频' : '待检测音频'} detection={report.input} />
        {report.output && <DetectionCard label="导出的带水印 WAV" detection={report.output} />}
      </div>
      {report.output && <Readback report={report} />}
      <XAttnMarkCase report={report} />
    </>}
  </section>;
}

export default function XAttnMarkResultDetails({ artifacts }) {
  const report = artifacts.find(artifact => artifact.kind === 'json' && artifact.filename === 'report.json');
  return report && <ReportDetails key={report.url} url={report.url} />;
}
