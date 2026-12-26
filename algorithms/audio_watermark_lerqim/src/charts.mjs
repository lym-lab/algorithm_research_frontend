// Dependency-free SVG chart generation for experiment reports.

function esc(s) {
  return String(s).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/"/g, '&quot;');
}

function frame(width, height, title, subtitle, body) {
  return '<svg xmlns="http://www.w3.org/2000/svg" width="' + width + '" height="' + height + '" viewBox="0 0 ' + width + ' ' + height + '">' +
    '<rect width="100%" height="100%" fill="#ffffff"/>' +
    '<style>text{font-family:"Microsoft YaHei","Noto Sans CJK SC",Arial,sans-serif;fill:#18212f}.title{font-size:24px;font-weight:700}.sub{font-size:13px;fill:#667085}.axis{font-size:12px;fill:#475467}.label{font-size:13px;fill:#344054}.val{font-size:11px;fill:#344054;font-weight:600}.grid{stroke:#eaecf0;stroke-width:1}.axis-line{stroke:#98a2b3;stroke-width:1.2}</style>' +
    '<text x="32" y="36" class="title">' + esc(title) + '</text>' +
    '<text x="32" y="59" class="sub">' + esc(subtitle) + '</text>' + body + '</svg>';
}

function legend(x, y, series) {
  let s = '';
  series.forEach((d, i) => {
    const xx = x + i * 150;
    s += '<rect x="' + xx + '" y="' + (y - 11) + '" width="14" height="14" rx="3" fill="' + d.color + '"/>' +
      '<text x="' + (xx + 20) + '" y="' + y + '" class="label">' + esc(d.name) + '</text>';
  });
  return s;
}

export function lineChart(title, subtitle, labels, series, yMax = 0.6) {
  const w = 920, h = 470, l = 78, r = 36, t = 92, b = 76;
  const pw = w - l - r, ph = h - t - b;
  const x = i => l + (labels.length === 1 ? pw / 2 : i * pw / (labels.length - 1));
  const y = v => t + ph - Math.max(0, Math.min(1, v / yMax)) * ph;
  let body = legend(l, 82, series);
  for (let k = 0; k <= 6; k++) {
    const yy = t + ph * k / 6, val = yMax * (1 - k / 6);
    body += '<line x1="' + l + '" y1="' + yy + '" x2="' + (w - r) + '" y2="' + yy + '" class="grid"/>' +
      '<text x="' + (l - 12) + '" y="' + (yy + 4) + '" text-anchor="end" class="axis">' + val.toFixed(2) + '</text>';
  }
  body += '<line x1="' + l + '" y1="' + t + '" x2="' + l + '" y2="' + (t + ph) + '" class="axis-line"/>' +
    '<line x1="' + l + '" y1="' + (t + ph) + '" x2="' + (w - r) + '" y2="' + (t + ph) + '" class="axis-line"/>';
  labels.forEach((lab, i) => body += '<text x="' + x(i) + '" y="' + (t + ph + 25) + '" text-anchor="middle" class="axis">' + esc(lab) + '</text>');
  series.forEach(d => {
    const pts = d.values.map((v, i) => x(i).toFixed(1) + ',' + y(v).toFixed(1)).join(' ');
    body += '<polyline fill="none" stroke="' + d.color + '" stroke-width="3.2" stroke-linejoin="round" stroke-linecap="round" points="' + pts + '"/>';
    d.values.forEach((v, i) => body += '<circle cx="' + x(i) + '" cy="' + y(v) + '" r="5" fill="#fff" stroke="' + d.color + '" stroke-width="3"/>');
  });
  return frame(w, h, title, subtitle, body);
}

export function groupedBarChart(title, subtitle, categories, series, yMax = 0.6) {
  const w = Math.max(920, categories.length * 116 + 100), h = 500, l = 72, r = 34, t = 98, b = 104;
  const pw = w - l - r, ph = h - t - b;
  const groupW = pw / categories.length, barW = Math.min(30, groupW / (series.length + 1.5));
  const y = v => t + ph - Math.max(0, Math.min(1, v / yMax)) * ph;
  let body = legend(l, 84, series);
  for (let k = 0; k <= 6; k++) {
    const yy = t + ph * k / 6, val = yMax * (1 - k / 6);
    body += '<line x1="' + l + '" y1="' + yy + '" x2="' + (w - r) + '" y2="' + yy + '" class="grid"/>' +
      '<text x="' + (l - 12) + '" y="' + (yy + 4) + '" text-anchor="end" class="axis">' + val.toFixed(2) + '</text>';
  }
  categories.forEach((cat, i) => {
    const cx = l + groupW * (i + 0.5);
    series.forEach((d, j) => {
      const v = d.values[i], xx = cx - (series.length * barW) / 2 + j * barW + 1, yy = y(v), hh = Math.max(0, t + ph - yy);
      body += '<rect x="' + xx + '" y="' + yy + '" width="' + (barW - 2) + '" height="' + hh + '" rx="3" fill="' + d.color + '"/>' +
        '<text x="' + (xx + (barW - 2) / 2) + '" y="' + (yy - 5) + '" text-anchor="middle" class="val">' + v.toFixed(2) + '</text>';
    });
    String(cat).split('\n').forEach((line, li) => body += '<text x="' + cx + '" y="' + (t + ph + 24 + li * 16) + '" text-anchor="middle" class="axis">' + esc(line) + '</text>');
  });
  body += '<line x1="' + l + '" y1="' + t + '" x2="' + l + '" y2="' + (t + ph) + '" class="axis-line"/><line x1="' + l + '" y1="' + (t + ph) + '" x2="' + (w - r) + '" y2="' + (t + ph) + '" class="axis-line"/>';
  return frame(w, h, title, subtitle, body);
}

export function horizontalBarChart(title, subtitle, categories, series, xMax = 0.65) {
  const rowH = 30, w = 1040, l = 245, r = 90, t = 98, b = 50;
  const h = t + b + categories.length * rowH;
  const pw = w - l - r, x = v => l + Math.max(0, Math.min(1, v / xMax)) * pw;
  let body = legend(l, 84, series);
  for (let k = 0; k <= 5; k++) {
    const val = xMax * k / 5, xx = x(val);
    body += '<line x1="' + xx + '" y1="' + t + '" x2="' + xx + '" y2="' + (t + categories.length * rowH) + '" class="grid"/>' +
      '<text x="' + xx + '" y="' + (t + categories.length * rowH + 20) + '" text-anchor="middle" class="axis">' + val.toFixed(2) + '</text>';
  }
  categories.forEach((cat, i) => {
    const yy = t + i * rowH;
    body += '<text x="' + (l - 10) + '" y="' + (yy + 20) + '" text-anchor="end" class="label">' + esc(cat) + '</text>';
    series.forEach((d, j) => {
      const y2 = yy + 4 + j * (rowH / series.length - 2), hh = Math.max(5, rowH / series.length - 5), v = d.values[i];
      body += '<rect x="' + l + '" y="' + y2 + '" width="' + Math.max(0, x(v) - l) + '" height="' + hh + '" rx="2" fill="' + d.color + '"/>' +
        '<text x="' + (x(v) + 5) + '" y="' + (y2 + hh - 2) + '" class="val">' + v.toFixed(2) + '</text>';
    });
  });
  return frame(w, h, title, subtitle, body);
}

export function buildCharts(results) {
  const gainLabels = results.gainCurve.map(g => g.gain.toFixed(2).replace(/0$/, '').replace(/\.$/, '') + '×');
  const baselineGain = results.gainCurve.map(g => g.baseline);
  const improvedGain = results.gainCurve.map(g => g.improved);
  const colors = { baseline: '#d92d20', improved: '#039855' };

  const gain = lineChart(
    '音量缩放敏感性：BER 随增益变化',
    '4 段音频 × 3 个随机种子；Δ=0.20，改进法 log-ratio step=0.45。BER 越低越好。',
    gainLabels,
    [{ name: '论文基线（能量 QIM）', color: colors.baseline, values: baselineGain }, { name: '改进法（LER-QIM）', color: colors.improved, values: improvedGain }],
    0.6
  );

  const attackKeys = ['gain_0_7', 'gain_1_3', 'awgn_20', 'quantize_8bit', 'lowpass_4000', 'platform_proxy', 'crop_32'];
  const attackLabels = ['缩放\n0.7×', '缩放\n1.3×', '噪声\n20 dB', '8 bit\n量化', '低通\n4 kHz', '平台\n压缩代理', '裁剪\n32 样本'];
  const attack = groupedBarChart(
    '典型真实扰动下基线法与改进法对比',
    '均值越低越好；每组 n=12。改进法针对增益/响度归一化，未专门处理失步裁剪。',
    attackLabels,
    [
      { name: '论文基线', color: colors.baseline, values: attackKeys.map(k => results.robustness[k].baseline.mean) },
      { name: '改进法 LER-QIM', color: colors.improved, values: attackKeys.map(k => results.robustness[k].improved.mean) }
    ],
    0.6
  );

  const clipNames = results.meta.clips.map(c => c.id === 'real_speech_jfk' ? '真实语音\nJFK' : c.id === 'real_whistle' ? '真实器乐\n汽笛' : c.id === 'synth_speech' ? '合成\n语音' : '合成\n音乐');
  const snr = groupedBarChart(
    '不可感知性：PCM16 量化后的信噪比 SNR',
    '4 段音频、3 个随机种子；IFPI 常用参考下限为 20 dB。',
    clipNames,
    [
      { name: '论文基线', color: colors.baseline, values: results.meta.clips.map(c => results.embeddingByClip[c.id].baseline.snrDb.mean) },
      { name: '改进法 LER-QIM', color: colors.improved, values: results.meta.clips.map(c => results.embeddingByClip[c.id].improved.snrDb.mean) }
    ],
    40
  );

  const allKeys = results.meta.attacks.map(a => a.name);
  const allLabels = allKeys.map(k => results.robustness[k].label);
  const all = horizontalBarChart(
    '全部扰动场景的 BER 总览',
    '均值越低越好；n=12（4 音频 × 3 种子）。平台代理 = 0.5× 重采样 + 4 kHz 低通 + 8 bit 量化 + 1.12× 增益。',
    allLabels,
    [
      { name: '论文基线', color: colors.baseline, values: allKeys.map(k => results.robustness[k].baseline.mean) },
      { name: '改进法 LER-QIM', color: colors.improved, values: allKeys.map(k => results.robustness[k].improved.mean) }
    ],
    0.65
  );

  const ablationLabels = ['基线：缩放0.7×', '基线：缩放后还原', '改进：缩放0.7×', '改进：缩放后还原'];
  const ab = results.ablationSummary;
  const ablation = groupedBarChart(
    '机理验证：撤销增益后基线法恢复',
    '同一水印音频先乘 0.7 再除 0.7；仅“恢复增益”这一干预即可令误差消失，证明绝对能量格点漂移是主因。',
    ablationLabels,
    [
      { name: 'BER', color: '#7a5af8', values: [ab.baseline_gain_0_7.berDirect.mean, ab.baseline_gain_0_7.berRestored.mean, ab.improved_gain_0_7.berDirect.mean, ab.improved_gain_0_7.berRestored.mean] }
    ],
    0.6
  );

  return { 'gain-ber.svg': gain, 'attack-ber.svg': attack, 'snr.svg': snr, 'all-attacks.svg': all, 'ablation.svg': ablation };
}
