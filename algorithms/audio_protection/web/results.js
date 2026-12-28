const $ = selector => document.querySelector(selector);
export function el(tag, text, className) {
  const node = document.createElement(tag);
  node.textContent = text;
  if (className) node.className = className;
  return node;
}

function symbol(id) {
  const ns = 'http://www.w3.org/2000/svg';
  const svg = document.createElementNS(ns, 'svg');
  const use = document.createElementNS(ns, 'use');
  svg.setAttribute('aria-hidden', 'true');
  use.setAttribute('href', '#' + id);
  svg.append(use);
  return svg;
}

function bitDiff(original, decoded, detected) {
  $('#comparison').hidden = !decoded;
  if (!decoded) return;
  const box = $('#bitRows');
  box.replaceChildren();
  const errors = [];
  const row = (label, bits, compare) => {
    const line = el('div', '', 'bitRow');
    line.append(el('span', label));
    [...bits].forEach((bit, index) => {
      const cell = el('b', bit);
      cell.title = '第 ' + (index + 1) + ' 位';
      if (compare) {
        const match = bit === original[index];
        cell.className = match ? 'matched' : 'missed';
        if (!match) errors.push(index + 1);
      }
      line.append(cell);
    });
    box.append(line);
  };
  if (original) row('原消息', original, false);
  row('解码值', decoded, !!original);
  const legend = $('#bitLegend');
  legend.classList.toggle('mismatch', errors.length > 0);
  legend.textContent = !original
    ? '未提供原消息，无法核对解码值。'
    : errors.length
      ? '共 ' + errors.length + ' 位不同，位置为第 ' + errors.join('、') + ' 位。'
      : '全部 ' + decoded.length + ' 位一致。';
  if (detected === false) legend.textContent += ' 检出分数未超过阈值，解码值不能证明存在水印。';
}

function svgEl(tag, attrs) {
  const node = document.createElementNS('http://www.w3.org/2000/svg', tag);
  Object.entries(attrs).forEach(([key, value]) => node.setAttribute(key, value));
  return node;
}

// 保留所有码字（包括空箱）。窄屏按需横向滚动，下方表格提供精确读数。
function drawPlot(container, { labels, series, unit }) {
  const ymax = Math.max(1, ...series.flatMap(s => s.values));
  const tick = ymax <= 1 ? 0.25 : Math.ceil(ymax / 4);
  const top = 12, bottom = 184, left = 40;
  const slot = Math.max(4 + 4 * series.length, (container.clientWidth - left - 8) / labels.length);
  const width = Math.round(left + labels.length * slot + 8);
  const chart = svgEl('svg', { viewBox: '0 0 ' + width + ' 216', width, height: 216, 'aria-hidden': 'true' });
  chart.style.minWidth = width + 'px';
  const label = (x, y, value, anchor = 'middle') => {
    const t = svgEl('text', { x, y, 'text-anchor': anchor });
    t.textContent = value;
    chart.append(t);
  };
  const y = v => bottom - (bottom - top) * v / (4 * tick);
  for (let i = 0; i <= 4; i++) {
    const row = y(tick * i);
    chart.append(svgEl('line', {x1: left, x2: width - 8, y1: row, y2: row, class: 'grid'}));
    label(left - 8, row + 4, tick * i, 'end');
  }
  const interval = Math.max(1, Math.ceil((Math.max(...labels.map(s => String(s).length)) * 7 + 8) / slot));
  const bars = Math.min(slot * 0.78, 56);
  const bar = bars / series.length;
  labels.forEach((name, i) => {
    const middle = left + (i + 0.5) * slot;
    if (i % interval === 0) label(middle, bottom + 21, name);
    series.forEach(({values}, j) => {
      const v = values[i];
      if (v > 0) {
        chart.append(svgEl('rect', {
          x: middle - bars / 2 + bar * j, y: y(v), width: Math.max(1, bar - 1.5),
          height: bottom - y(v), rx: 1.5, class: 'column column-' + j
        }));
      }
    });
    const hit = svgEl('rect', { x: middle - slot / 2, y: top, width: slot, height: bottom - top, class: 'hover' });
    const title = svgEl('title', {});
    title.textContent = name + '  ' + series.map(s => s.name + ' ' + s.values[i] + unit).join('，');
    hit.append(title);
    chart.append(hit);
  });
  container.replaceChildren(chart);
}

function graph(data) {
  const box = $('#chart');
  box.hidden = !data?.labels?.length || !data?.series?.length;
  if (box.hidden) return;
  const {title, labels, series, unit = ''} = data;
  const header = el('div', '', 'row chartHeading');
  header.append(el('h3', title + (unit && !title.includes(unit) ? '（' + unit + '）' : '')));
  const legend = el('div', '', 'legend');
  series.forEach(s => legend.append(el('span', s.name)));
  header.append(legend);
  const plot = el('div', '', 'plot');
  plot.setAttribute('role', 'region');
  plot.setAttribute('aria-label', title);
  plot.tabIndex = 0;
  const details = el('details', '');
  details.append(el('summary', '查看图表数据'));
  const table = el('table', '');
  const line = table.createTHead().insertRow();
  line.append(el('th', '编号'));
  series.forEach(s => line.append(el('th', s.name)));
  const body = table.createTBody();
  labels.forEach((name, i) => {
    const row = body.insertRow();
    row.append(el('th', name));
    series.forEach(s => row.append(el('td', s.values[i] + unit)));
  });
  details.append(table);
  box.append(header, plot, details);
  const hint = el('small', '横向滑动可查看所有柱形。');
  hint.hidden = true;
  plot.after(hint);
  const observer = new ResizeObserver(() => {
    drawPlot(plot, {labels, series, unit});
    hint.hidden = plot.scrollWidth <= plot.clientWidth;
  });
  observer.observe(plot);
  return observer;
}

function audioBlob(dataUrl) {
  const header = /^data:audio\/[a-z0-9.+-]+;base64,/i.exec(dataUrl);
  if (!header) throw new Error('服务返回的音频格式无法识别。');
  const binary = atob(dataUrl.slice(header[0].length));
  const arr = new Uint8Array(binary.length);
  for (let i = 0; i < binary.length; i++) arr[i] = binary.charCodeAt(i);
  return new Blob([arr], {type: 'audio/wav'});
}

export class Results {
  constructor(player) {
    this.player = player;
  }

  clear() {
    this.chartObserver?.disconnect();
    this.player.clearOutputs();
    $('#results').hidden = true;
    $('#method').hidden = false;
    for (const id of ['#chart', '#files', '#metrics', '#bitRows', '#summary', '#remark', '#detected', '#bitLegend']) {
      $(id).replaceChildren();
    }
  }

  render(data, originalName) {
    this.clear();
    const { detected, metrics, files, summary, note, elapsed, chart, original_bits, decoded_bits } = data;
    const badge = $('#detected');
    badge.hidden = typeof detected !== 'boolean';
    if (!badge.hidden) {
      badge.classList.toggle('negative', !detected);
      badge.append(symbol(detected ? 'check' : 'info'), detected ? '检出水印' : '未检出水印');
    }
    $('#elapsed span').textContent = Number(elapsed).toFixed(2) + ' 秒';
    $('#summary').textContent = summary || '';
    $('#remark').textContent = note || '';
    $('#remark').hidden = !note;
    for (const item of metrics || []) {
      const group = el('div', '');
      group.append(el('dt', item.label), el('dd', item.value));
      $('#metrics').append(group);
    }
    $('#metrics').hidden = !metrics?.length;
    bitDiff(original_bits, decoded_bits, detected);

    const hasAudio = files.some(f => f.audio);
    $('#audition').hidden = !hasAudio;
    if (hasAudio) this.player.addRow('原始音频', originalName);
    for (const file of files) {
      if (file.audio) {
        this.player.addRow(file.label, file.name, audioBlob(file.url));
      } else if (/^data:(application\/json|text\/(plain|csv)|application\/octet-stream)[,;]/i.test(file.url)) {
        const link = el('a', file.label);
        link.prepend(symbol('download'));
        link.href = file.url;
        link.download = file.name;
        $('#files').append(link);
      }
    }
    $('#method').hidden = true;
    $('#results').hidden = false;
    this.chartObserver = graph(chart);
    $('#results').focus({preventScroll: true});
    const top = $('#results').getBoundingClientRect().top;
    if (top > window.innerHeight - 240 || top < 0) {
      $('#results').scrollIntoView({ behavior: matchMedia('(prefers-reduced-motion: reduce)').matches ? 'instant' : 'smooth' });
    }
  }
}
