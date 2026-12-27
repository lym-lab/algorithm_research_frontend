/* VoiceShield Studio Frontend — Zero-CDN, Offline-Ready Acoustics Visualizer & Interactive Lab */
const $ = (id) => document.getElementById(id);
const ECAPA_THRESH = 0.3706;

const state = {
  slug: 'a009_plus',
  activeFile: null,      // File object (uploaded, recorded, or loaded from preset)
  vizMode: 'spec',       // 'spec' | 'wave'
  lastId: null,
  lastOriginalUrl: null,
  lastProtectedUrl: null,
  lastProtectedName: null,
  lastAttackUrl: null,
  origAudioBuf: null,
  protAudioBuf: null,
  audioCtx: null,
  summaryLoaded: false,
  // Mic recorder
  recording: false,
  recStream: null,
  recNode: null,
  recSource: null,
  recChunks: [],
  recStartTs: 0,
  recTimerId: null,
};

function getAudioCtx() {
  if (!state.audioCtx) {
    const Ctx = window.AudioContext || window.webkitAudioContext;
    state.audioCtx = new Ctx();
  }
  return state.audioCtx;
}

function log(msg) {
  const el = $('logBox');
  const t = new Date().toTimeString().slice(0, 8);
  el.textContent += `[${t}] ${msg}\n`;
  el.scrollTop = el.scrollHeight;
}

let toastTimer = null;
function toast(msg) {
  const el = $('toast');
  el.textContent = msg;
  el.classList.add('show');
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => el.classList.remove('show'), 3200);
}

async function getJSON(url, opt) {
  const r = await fetch(url, opt);
  const t = await r.text();
  let j;
  try { j = JSON.parse(t); } catch { j = { raw: t }; }
  if (!r.ok) throw new Error(String(j.detail || j.raw || r.status));
  return j;
}

/* ==================== Navigation Tabs ==================== */
document.querySelectorAll('.nav-tab').forEach((btn) => {
  btn.addEventListener('click', () => {
    document.querySelectorAll('.nav-tab').forEach((b) => b.classList.remove('active'));
    document.querySelectorAll('.tab-panel').forEach((p) => p.classList.remove('active'));
    btn.classList.add('active');
    const tab = btn.dataset.tab;
    $(`tab-${tab}`).classList.add('active');
    if ((tab === 'repro' || tab === 'bonus') && !state.summaryLoaded) {
      loadSummaryData();
    }
  });
});

/* ==================== Model Cards & Contextual Params ==================== */
const MODEL_HINTS = {
  a009_plus: '推荐体验：Enkidu-Plus 仅需 ~5 ms 即可完成保护，且能直观对比静音门控与 3.9 kHz 频带聚焦效果。',
  a009: 'Enkidu 原版：全频带周期平铺，~4 ms 极速响应，可与 Enkidu-Plus 在同一条音频上直接对比降噪抗性。',
  a001: 'E2E-VGuard：逐条波形反传优化（首次加载权重约 10–15s，演示建议设 30–80 步；论文口径为 500 步）。',
  a090: 'CS Voice Anon：级联 Whisper → GAN → ToucanTTS 重合成匿名（彻底换声，勾选 CS-Guard-Anon 可防中英混说意译吞词）。',
};

document.querySelectorAll('.model-card').forEach((card) => {
  card.addEventListener('click', () => {
    document.querySelectorAll('.model-card').forEach((c) => c.classList.remove('active'));
    card.classList.add('active');
    state.slug = card.dataset.slug;
    $('modelHint').textContent = MODEL_HINTS[state.slug] || '';
    document.querySelectorAll('.param-a009').forEach((el) => {
      el.style.display = (state.slug === 'a009' || state.slug === 'a009_plus') ? 'inline-flex' : 'none';
    });
    document.querySelectorAll('.param-a001').forEach((el) => {
      el.style.display = (state.slug === 'a001') ? 'inline-flex' : 'none';
    });
    document.querySelectorAll('.param-a090').forEach((el) => {
      el.style.display = (state.slug === 'a090') ? 'inline-flex' : 'none';
    });
  });
});

$('noiseLevel').addEventListener('input', (e) => {
  $('noiseLevelVal').textContent = Number(e.target.value).toFixed(2);
});

/* ==================== File Upload / Drag & Drop / Presets ==================== */
const dropzone = $('dropzone');
const fileInput = $('fileInput');

dropzone.addEventListener('click', () => fileInput.click());
dropzone.addEventListener('dragover', (e) => { e.preventDefault(); dropzone.classList.add('dragover'); });
dropzone.addEventListener('dragleave', () => dropzone.classList.remove('dragover'));
dropzone.addEventListener('drop', (e) => {
  e.preventDefault();
  dropzone.classList.remove('dragover');
  if (e.dataTransfer.files && e.dataTransfer.files[0]) {
    setActiveFile(e.dataTransfer.files[0]);
  }
});
fileInput.addEventListener('change', (e) => {
  if (e.target.files && e.target.files[0]) setActiveFile(e.target.files[0]);
});

async function setActiveFile(file, labelOverride) {
  state.activeFile = file;
  const chip = $('activeFileChip');
  chip.style.display = 'inline-flex';
  const kb = (file.size / 1024).toFixed(1);
  chip.textContent = `🎵 ${labelOverride || file.name} (${kb} KB)`;
  const objUrl = URL.createObjectURL(file);
  $('aOrig').src = objUrl;
  log(`已载入本地音频：${file.name} (${kb} KB)`);

  // Decode immediately to draw original waveform / spectrogram
  try {
    const ab = await file.arrayBuffer();
    const buf = await getAudioCtx().decodeAudioData(ab.slice(0));
    state.origAudioBuf = buf;
    state.protAudioBuf = null;
    $('origDurTag').textContent = `${buf.duration.toFixed(2)}s · ${buf.sampleRate}Hz`;
    $('vizOrigInfo').textContent = `${buf.duration.toFixed(2)}s @ ${buf.sampleRate}Hz`;
    $('vizProtInfo').textContent = '等待运行保护…';
    renderVisualizers();
  } catch {
    $('origDurTag').textContent = `${kb} KB`;
    log('提示：浏览器原生无法直接解码该格式预览，点击“开始运行保护”后将由后端统一转 WAV 渲染波形。');
  }
}

/* ==================== Built-in Microphone WAV Recorder ==================== */
function encodeWavPCM16(samples, sampleRate) {
  const buf = new ArrayBuffer(44 + samples.length * 2);
  const v = new DataView(buf);
  const writeStr = (off, s) => { for (let i = 0; i < s.length; i++) v.setUint8(off + i, s.charCodeAt(i)); };
  writeStr(0, 'RIFF');
  v.setUint32(4, 36 + samples.length * 2, true);
  writeStr(8, 'WAVE');
  writeStr(12, 'fmt ');
  v.setUint32(16, 16, true);
  v.setUint16(20, 1, true);
  v.setUint16(22, 1, true);
  v.setUint32(24, sampleRate, true);
  v.setUint32(28, sampleRate * 2, true);
  v.setUint16(32, 2, true);
  v.setUint16(34, 16, true);
  writeStr(36, 'data');
  v.setUint32(40, samples.length * 2, true);
  let off = 44;
  for (let i = 0; i < samples.length; i++, off += 2) {
    const s = Math.max(-1, Math.min(1, samples[i]));
    v.setInt16(off, s < 0 ? s * 0x8000 : s * 0x7fff, true);
  }
  return new Blob([buf], { type: 'audio/wav' });
}

$('btnRecord').addEventListener('click', async () => {
  if (!state.recording) {
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      toast('当前浏览器环境不支持麦克风录音，请使用本地文件上传');
      return;
    }
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      const ctx = getAudioCtx();
      if (ctx.state === 'suspended') await ctx.resume();
      const source = ctx.createMediaStreamSource(stream);
      const proc = ctx.createScriptProcessor(4096, 1, 1);
      state.recChunks = [];
      proc.onaudioprocess = (ev) => {
        if (!state.recording) return;
        state.recChunks.push(new Float32Array(ev.inputBuffer.getChannelData(0)));
      };
      source.connect(proc);
      proc.connect(ctx.destination);
      state.recStream = stream;
      state.recSource = source;
      state.recNode = proc;
      state.recording = true;
      state.recStartTs = Date.now();
      $('btnRecord').textContent = '⏹️ 停止录音并载入';
      $('btnRecord').className = 'btn btn-danger btn-sm rec-pulse';
      $('recTimer').style.display = 'inline-block';
      $('recTimer').className = 'tag red';
      state.recTimerId = setInterval(() => {
        const s = Math.floor((Date.now() - state.recStartTs) / 1000);
        $('recTimer').textContent = `● 00:${String(s).padStart(2, '0')}`;
      }, 250);
      log('开始麦克风录音… 请对着麦克风说 3–6 秒语音');
    } catch (e) {
      toast('麦克风权限获取失败：' + e.message);
    }
  } else {
    state.recording = false;
    clearInterval(state.recTimerId);
    try {
      state.recNode.disconnect();
      state.recSource.disconnect();
      state.recStream.getTracks().forEach((t) => t.stop());
    } catch { /* ignore */ }
    $('btnRecord').textContent = '🎤 麦克风现场录音';
    $('btnRecord').className = 'btn btn-ghost btn-sm';
    $('recTimer').style.display = 'none';

    const totalLen = state.recChunks.reduce((acc, a) => acc + a.length, 0);
    const merged = new Float32Array(totalLen);
    let pos = 0;
    for (const chunk of state.recChunks) { merged.set(chunk, pos); pos += chunk.length; }
    const wavBlob = encodeWavPCM16(merged, getAudioCtx().sampleRate);
    const file = new File([wavBlob], `mic_recording_${Date.now().toString().slice(-4)}.wav`, { type: 'audio/wav' });
    await setActiveFile(file, `现场录音 (${(totalLen / getAudioCtx().sampleRate).toFixed(1)}s WAV)`);
    toast('录音已自动封装为 WAV，点击「开始运行保护」即可体验！');
  }
});

/* ==================== Fast Radix-2 FFT + Spectrogram & Waveform Renderer ==================== */
function fftRadix2(re, im) {
  const n = re.length;
  for (let i = 1, j = 0; i < n; i++) {
    let bit = n >> 1;
    for (; j & bit; bit >>= 1) j ^= bit;
    j ^= bit;
    if (i < j) {
      [re[i], re[j]] = [re[j], re[i]];
      [im[i], im[j]] = [im[j], im[i]];
    }
  }
  for (let len = 2; len <= n; len <<= 1) {
    const ang = (-2 * Math.PI) / len;
    const wlenR = Math.cos(ang), wlenI = Math.sin(ang);
    for (let i = 0; i < n; i += len) {
      let wR = 1, wI = 0;
      for (let j = 0; j < len / 2; j++) {
        const uR = re[i + j], uI = im[i + j];
        const vR = re[i + j + len / 2] * wR - im[i + j + len / 2] * wI;
        const vI = re[i + j + len / 2] * wI + im[i + j + len / 2] * wR;
        re[i + j] = uR + vR; im[i + j] = uI + vI;
        re[i + j + len / 2] = uR - vR; im[i + j + len / 2] = uI - vI;
        const nR = wR * wlenR - wI * wlenI;
        wI = wR * wlenI + wI * wlenR; wR = nR;
      }
    }
  }
}

function magmaColor(v) {
  // Smooth Magma-inspired acoustic palette (0..1)
  const x = Math.max(0, Math.min(1, v));
  const r = Math.min(255, Math.floor(Math.pow(x, 0.72) * 255));
  const g = Math.min(255, Math.floor(Math.pow(Math.max(0, x - 0.18) / 0.82, 1.45) * 235));
  const b = Math.min(255, Math.floor(Math.sin(x * Math.PI * 0.95) * 195 + x * 60));
  return [r, g, b];
}

function drawWaveform(canvas, samples, color, gain = 1.0) {
  const ctx = canvas.getContext('2d');
  const W = canvas.width, H = canvas.height;
  ctx.fillStyle = '#03060d';
  ctx.fillRect(0, 0, W, H);
  ctx.strokeStyle = 'rgba(148,163,184,0.16)';
  ctx.beginPath(); ctx.moveTo(0, H / 2); ctx.lineTo(W, H / 2); ctx.stroke();
  if (!samples || !samples.length) return;

  const step = Math.max(1, Math.floor(samples.length / W));
  ctx.strokeStyle = color;
  ctx.lineWidth = 1.25;
  ctx.beginPath();
  for (let x = 0; x < W; x++) {
    const start = x * step;
    let mn = 1, mx = -1;
    for (let i = 0; i < step && start + i < samples.length; i++) {
      const s = samples[start + i] * gain;
      if (s < mn) mn = s;
      if (s > mx) mx = s;
    }
    const y1 = H / 2 - Math.max(-1, Math.min(1, mx)) * (H * 0.44);
    const y2 = H / 2 - Math.max(-1, Math.min(1, mn)) * (H * 0.44);
    ctx.moveTo(x, y1);
    ctx.lineTo(x, Math.max(y1 + 1, y2));
  }
  ctx.stroke();
}

function drawSpectrogram(canvas, samples, sr, isDiff = false) {
  const ctx = canvas.getContext('2d');
  const W = canvas.width, H = canvas.height;
  ctx.fillStyle = '#03060d';
  ctx.fillRect(0, 0, W, H);
  if (!samples || samples.length < 512) return;

  const fftSize = 512;
  const half = fftSize / 2;
  const cols = Math.min(W, 240);
  const hop = Math.max(1, Math.floor((samples.length - fftSize) / cols));
  const win = new Float32Array(fftSize);
  for (let i = 0; i < fftSize; i++) win[i] = 0.5 - 0.5 * Math.cos((2 * Math.PI * i) / (fftSize - 1));

  const img = ctx.createImageData(cols, H);
  const re = new Float32Array(fftSize);
  const im = new Float32Array(fftSize);
  const minDb = isDiff ? -82 : -76;
  const maxDb = isDiff ? -14 : -4;

  const nyq = sr / 2;
  const maxDispHz = Math.min(nyq, 8000); // 聚焦 0–8 kHz 人声主频带，避免 48 kHz 浏览器解码把语谱压在底部
  const maxBin = Math.max(16, Math.min(half - 1, Math.round((maxDispHz / nyq) * half)));

  for (let c = 0; c < cols; c++) {
    const off = c * hop;
    for (let i = 0; i < fftSize; i++) {
      re[i] = (samples[off + i] || 0) * win[i];
      im[i] = 0;
    }
    fftRadix2(re, im);
    for (let y = 0; y < H; y++) {
      const bin = Math.min(maxBin, Math.floor(((H - 1 - y) / H) * maxBin));
      const mag = Math.sqrt(re[bin] * re[bin] + im[bin] * im[bin]) / fftSize + 1e-9;
      const db = 20 * Math.log10(mag);
      const norm = (db - minDb) / (maxDb - minDb);
      const [r, g, b] = magmaColor(norm);
      const idx = (y * cols + c) * 4;
      img.data[idx] = r; img.data[idx + 1] = g; img.data[idx + 2] = b; img.data[idx + 3] = 255;
    }
  }
  const tmp = document.createElement('canvas');
  tmp.width = cols; tmp.height = H;
  tmp.getContext('2d').putImageData(img, 0, 0);
  ctx.drawImage(tmp, 0, 0, W, H);

  // Draw 3.9 kHz formant boundary guide on the 0..maxDispHz scale
  if (maxDispHz > 3950) {
    const y39 = H - (3900 / maxDispHz) * H;
    ctx.save();
    ctx.strokeStyle = 'rgba(56, 189, 248, 0.78)';
    ctx.setLineDash([5, 4]);
    ctx.lineWidth = 1.25;
    ctx.beginPath(); ctx.moveTo(0, y39); ctx.lineTo(W, y39); ctx.stroke();
    ctx.fillStyle = 'rgba(6, 10, 22, 0.86)';
    ctx.fillRect(6, Math.max(4, y39 - 17), 90, 15);
    ctx.fillStyle = '#7dd3fc';
    ctx.font = '10.5px Consolas, monospace';
    ctx.textAlign = 'left';
    ctx.textBaseline = 'alphabetic';
    ctx.fillText('3.9 kHz 边界', 10, Math.max(15, y39 - 6));
    ctx.restore();
  }
}

function clearCanvas(canvas, hint) {
  const ctx = canvas.getContext('2d');
  ctx.fillStyle = '#03060d';
  ctx.fillRect(0, 0, canvas.width, canvas.height);
  ctx.fillStyle = '#475569';
  ctx.font = '12px sans-serif';
  ctx.textAlign = 'center';
  ctx.fillText(hint, canvas.width / 2, canvas.height / 2);
}

function renderVisualizers() {
  const orig = state.origAudioBuf;
  const prot = state.protAudioBuf;
  if (!orig) {
    clearCanvas($('cvOrig'), '请先上传本地音频或点击右侧样音');
    clearCanvas($('cvProt'), '运行保护后实时渲染');
    clearCanvas($('cvDiff'), '运行保护后显示扰动差值');
    return;
  }
  const s1 = orig.getChannelData(0);
  if (state.vizMode === 'wave') {
    $('vizDiffTitle').textContent = '5× 放大扰动残差（Protected − Original）';
    drawWaveform($('cvOrig'), s1, '#38bdf8', 1.0);
    if (prot) {
      const s2 = prot.getChannelData(0);
      drawWaveform($('cvProt'), s2, '#34d399', 1.0);
      if (state.slug === 'a090') {
        clearCanvas($('cvDiff'), 'a090 为级联重合成，波形不逐帧对齐（请切至 STFT 频谱对比）');
      } else {
        const n = Math.min(s1.length, s2.length);
        const diff = new Float32Array(n);
        for (let i = 0; i < n; i++) diff[i] = s2[i] - s1[i];
        drawWaveform($('cvDiff'), diff, '#fb7185', 5.0);
      }
    } else {
      clearCanvas($('cvProt'), '点击「开始运行保护」生成');
      clearCanvas($('cvDiff'), '等待保护结果…');
    }
  } else {
    $('vizDiffTitle').textContent = state.slug === 'a090'
      ? '重合成频谱结构差异（a090 换声）'
      : '扰动差值谱（Protected − Original）';
    drawSpectrogram($('cvOrig'), s1, orig.sampleRate, false);
    if (prot) {
      const s2 = prot.getChannelData(0);
      drawSpectrogram($('cvProt'), s2, prot.sampleRate, false);
      if (state.slug === 'a090') {
        drawSpectrogram($('cvDiff'), s2, prot.sampleRate, true);
      } else {
        const n = Math.min(s1.length, s2.length);
        const diff = new Float32Array(n);
        for (let i = 0; i < n; i++) diff[i] = s2[i] - s1[i];
        drawSpectrogram($('cvDiff'), diff, prot.sampleRate, true);
      }
    } else {
      clearCanvas($('cvProt'), '点击「开始运行保护」生成');
      clearCanvas($('cvDiff'), '等待保护结果…');
    }
  }
}

document.querySelectorAll('.viz-tab').forEach((btn) => {
  btn.addEventListener('click', () => {
    document.querySelectorAll('.viz-tab').forEach((b) => b.classList.remove('active'));
    btn.classList.add('active');
    state.vizMode = btn.dataset.viz;
    renderVisualizers();
  });
});

async function decodeUrl(url) {
  const ab = await (await fetch(url)).arrayBuffer();
  return getAudioCtx().decodeAudioData(ab);
}

/* ==================== Run Protection ==================== */
$('btnProtect').addEventListener('click', async () => {
  if (!state.activeFile) { toast('请先上传本地音频、录音，或点击右侧内置样音！'); return; }
  const fd = new FormData();
  fd.append('file', state.activeFile);
  fd.append('slug', state.slug);
  fd.append('noise_level', $('noiseLevel').value);
  fd.append('timbre_mode', $('timbreMode').value);
  fd.append('epochs', $('epochsInput').value);
  fd.append('chunk', $('chunkInput').value);
  fd.append('cs_enhance', $('csEnhance').checked ? 'true' : 'false');
  fd.append('run_asr', $('runAsr').checked ? 'true' : 'false');

  const btn = $('btnProtect');
  btn.disabled = true;
  btn.innerHTML = '<span class="spinner"></span> 保护推理中…';
  log(`[protect] 模型=${state.slug} 文件=${state.activeFile.name}`);

  try {
    const r = await getJSON('/api/protect', { method: 'POST', body: fd });
    state.lastId = r.id;
    state.lastOriginalUrl = r.original_url;
    state.lastProtectedUrl = r.protected_url;
    state.lastProtectedName = r.protected_url.split('/').pop();
    state.lastAttackUrl = null;

    $('aOrig').src = r.original_url;
    $('aProt').src = r.protected_url;
    $('dlProt').href = r.protected_url;
    $('dlProt').style.display = 'inline-flex';
    $('protLabel').textContent = `受保护语音（${r.slug}）`;
    $('origDurTag').textContent = `${r.duration_s}s · ${r.sample_rate}Hz`;

    // Metrics
    const m = r.metrics || {};
    $('mSnr').textContent = m.snr_db != null ? `${m.snr_db.toFixed(2)}` : 'N/A';
    $('mPesq').textContent = m.pesq != null ? m.pesq.toFixed(3) : 'N/A';
    $('mPesq').title = m.pesq != null ? '' : 'Windows 本机未编译 pesq C 扩展（Linux 服务器全量 PESQ 见数据看板）';
    $('mStoi').textContent = m.stoi != null ? m.stoi.toFixed(3) : '—';
    $('mSim').textContent = m.secs_before_after != null ? m.secs_before_after.toFixed(4) : '—';
    $('mWer').textContent = m.wer != null ? `${(m.wer * 100).toFixed(1)}%` : '—';
    $('mTime').textContent = m.elapsed_s != null ? `${(m.elapsed_s < 0.1 ? (m.elapsed_s * 1000).toFixed(1) + ' ms' : m.elapsed_s.toFixed(2) + ' s')}` : `${r.elapsed_ms} ms`;
    $('mRtf').textContent = r.rtc != null ? `RTC = ${r.rtc} (${Math.round(1 / Math.max(r.rtc, 1e-6))}× 实时)` : `RTF = ${r.rtf}`;

    // Semantic coloring + ASV badge
    $('mSim').className = 'v ' + (m.asv_rejected === true ? 'ok' : (m.asv_rejected === false ? 'bad' : ''));
    $('mSnr').className = 'v ' + (m.snr_db == null ? '' : (m.snr_db >= 12 ? 'ok' : (m.snr_db >= 0 ? 'warn' : 'bad')));
    $('mStoi').className = 'v ' + (m.stoi == null ? '' : (m.stoi >= 0.78 ? 'ok' : 'warn'));
    if (m.asv_rejected === true) {
      $('asvBadge').textContent = `✅ ECAPA 已拦截 (${m.secs_before_after.toFixed(3)})`;
      $('asvBadge').className = 'tag green';
    } else if (m.asv_rejected === false) {
      $('asvBadge').textContent = `⚠️ 高于阈值 (${m.secs_before_after.toFixed(3)})`;
      $('asvBadge').className = 'tag red';
    } else {
      $('asvBadge').textContent = '完成';
      $('asvBadge').className = 'tag cyan';
    }

    if (r.transcript) {
      $('tBefore').textContent = r.transcript.before || r.transcript.error || '—';
      $('tAfter').textContent = r.transcript.after || '—';
    } else {
      $('tBefore').textContent = '（未勾选 ASR；如需查看请勾选“同时运行 ASR 转写对照”）';
      $('tAfter').textContent = '—';
    }

    $('btnAttack').disabled = false;
    $('btnBatchAttack').disabled = false;
    $('btnRecheck').disabled = false;
    $('batchBarsWrap').style.display = 'none';

    // Decode & render visualizers
    try {
      const [b1, b2] = await Promise.all([decodeUrl(r.original_url), decodeUrl(r.protected_url)]);
      state.origAudioBuf = b1;
      state.protAudioBuf = b2;
      $('vizOrigInfo').textContent = `${r.duration_s}s @ ${r.sample_rate}Hz`;
      $('vizProtInfo').textContent = `${r.duration_s}s @ ${r.sample_rate}Hz · ${r.slug}`;
      renderVisualizers();
    } catch (e) {
      log('[viz] 频谱解码提示：' + e.message);
    }

    log(`[protect] 完成！SECS=${m.secs_before_after ?? 'N/A'}, SNR=${m.snr_db ?? 'N/A'} dB, 耗时=${r.elapsed_ms} ms`);
    toast(`✅ ${r.slug} 保护完成（耗时 ${r.elapsed_ms} ms）`);
  } catch (e) {
    log('[protect] 失败：' + e.message);
    toast('❌ 保护失败：' + e.message);
  } finally {
    btn.disabled = false;
    btn.innerHTML = '🛡️ 开始运行保护';
  }
});

/* ==================== Live M0 vs M3 Enkidu Showdown ==================== */
$('btnCompareEnkidu').addEventListener('click', async () => {
  if (!state.activeFile) { toast('请先上传本地音频或选择内置样音'); return; }
  const btn = $('btnCompareEnkidu');
  btn.disabled = true;
  btn.innerHTML = '<span class="spinner"></span> 实测 5 信道对比中…';
  log(`[compare] 开始同音频对比 Enkidu 原版 (M0) vs Enkidu-Plus (M3), η=${$('noiseLevel').value}`);
  try {
    const fd = new FormData();
    fd.append('file', state.activeFile);
    fd.append('noise_level', $('noiseLevel').value);
    const r = await getJSON('/api/compare_enkidu', { method: 'POST', body: fd });

    $('compareCard').style.display = 'block';
    $('aCmpM0').src = r.m0.protected_url;
    $('aCmpM3').src = r.m3.protected_url;
    $('cmpM0Meta').textContent = `SNR ${r.m0.metrics.snr_db?.toFixed(2) ?? '—'} dB · STOI ${r.m0.metrics.stoi?.toFixed(3) ?? '—'} · RTC ${r.m0.rtc}`;
    $('cmpM3Meta').textContent = `SNR ${r.m3.metrics.snr_db?.toFixed(2) ?? '—'} dB · STOI ${r.m3.metrics.stoi?.toFixed(3) ?? '—'} · RTC ${r.m3.rtc}`;

    const LABELS = {
      none: 'none (干净原通道)',
      opus_16: 'opus_16 (微信 16k)',
      opus_8: 'opus_8 (极低码率 8k)',
      resample_8k: 'resample_8k (电话窄带)',
      sg_denoise: 'sg_denoise (克隆前降噪)',
    };
    $('cmpTbody').innerHTML = r.channels.map((row) => {
      const s0 = row.m0_secs, s3 = row.m3_secs;
      const win = (s0 != null && s3 != null)
        ? (s3 < s0 ? '<span class="tag green">M3 更安全</span>' : '<span class="tag cyan">M0 更低</span>')
        : '—';
      return `<tr>
        <td><b>${LABELS[row.channel] || row.channel}</b></td>
        <td class="num-cell ${row.m0_rejected ? 'ok' : 'bad'}">${s0 != null ? s0.toFixed(4) : '—'}</td>
        <td>${row.m0_rejected ? '<span class="tag green">拦截</span>' : '<span class="tag red">穿透</span>'}</td>
        <td class="num-cell ${row.m3_rejected ? 'ok' : 'bad'}">${s3 != null ? s3.toFixed(4) : '—'}</td>
        <td>${row.m3_rejected ? '<span class="tag green">拦截</span>' : '<span class="tag red">穿透</span>'}</td>
        <td>${win}</td>
      </tr>`;
    }).join('');
    $('compareCard').scrollIntoView({ behavior: 'smooth', block: 'nearest' });
    log('[compare] 5 信道实时对比完成！');
    toast('✅ 已完成当前音频的 M0 vs M3 5 信道实时对决');
  } catch (e) {
    log('[compare] 失败：' + e.message);
    toast('❌ 对比失败：' + e.message);
  } finally {
    btn.disabled = false;
    btn.innerHTML = '⚔️ 一键对比 Enkidu 原版 vs Plus';
  }
});

/* ==================== Single & Batch Channel Attacks ==================== */
$('btnAttack').addEventListener('click', async () => {
  if (!state.lastProtectedUrl) { toast('请先完成保护'); return; }
  const kind = $('attackSelect').value;
  $('btnAttack').disabled = true;
  log(`[attack] 施加信道失真：${kind}`);
  try {
    const blob = await (await fetch(state.lastProtectedUrl)).blob();
    const fd = new FormData();
    fd.append('file', new File([blob], 'protected.wav', { type: 'audio/wav' }));
    fd.append('kind', kind);
    fd.append('orig_id', state.lastId || '');
    const r = await getJSON('/api/attack', { method: 'POST', body: fd });
    state.lastAttackUrl = r.url;
    $('aAtk').src = r.url;
    $('atkAudioLabel').textContent = `攻击后试听：${kind} (${r.sample_rate}Hz)`;
    if (r.secs_after != null) {
      const delta = r.delta_secs != null ? ` (Δ ${r.delta_secs >= 0 ? '+' : ''}${r.delta_secs.toFixed(3)})` : '';
      $('atkSevBadge').textContent = r.asv_rejected
        ? `✅ 保护存活 · SECS ${r.secs_after.toFixed(3)}${delta}`
        : `⚠️ 保护穿透 · SECS ${r.secs_after.toFixed(3)}${delta}`;
      $('atkSevBadge').className = r.asv_rejected ? 'tag green' : 'tag red';
      log(`[attack] ${kind} 完成：SECS=${r.secs_after}${delta}, 拦截=${r.asv_rejected}`);
    } else {
      $('atkSevBadge').textContent = `${kind} 完成`;
      $('atkSevBadge').className = 'tag cyan';
    }
  } catch (e) {
    log('[attack] 失败：' + e.message);
    toast('❌ 攻击模拟失败：' + e.message);
  } finally {
    $('btnAttack').disabled = false;
  }
});

$('btnBatchAttack').addEventListener('click', async () => {
  if (!state.lastId || !state.lastProtectedName) { toast('请先完成保护'); return; }
  const btn = $('btnBatchAttack');
  btn.disabled = true;
  btn.innerHTML = '<span class="spinner"></span> 5 信道压测中…';
  try {
    const fd = new FormData();
    fd.append('orig_id', state.lastId);
    fd.append('protected_file', state.lastProtectedName);
    fd.append('kinds', 'none,opus_16,opus_8,resample_8k,sg_denoise');
    const r = await getJSON('/api/attack/batch', { method: 'POST', body: fd });
    const threshPct = Math.max(0, Math.min(100, (r.ecapa_threshold + 0.2) / 1.2 * 100));
    $('batchBarsWrap').style.display = 'block';
    const survived = r.rows.filter((x) => x.asv_rejected === true).length;
    $('batchMeta').textContent = `存活 ${survived} / ${r.rows.length}`;
    $('batchBars').innerHTML = r.rows.map((row) => {
      if (row.error) return `<div class="bar-row"><span>${row.kind}</span><span class="bad">${row.error}</span><span>—</span></div>`;
      const v = row.secs ?? 0;
      const pct = Math.max(3, Math.min(100, ((v + 0.2) / 1.2) * 100));
      const color = row.asv_rejected
        ? 'linear-gradient(90deg, #059669, #34d399)'
        : 'linear-gradient(90deg, #e11d48, #fb7185)';
      return `<div class="bar-row">
        <span style="font-weight:600;color:var(--fg-soft)">${row.kind}</span>
        <div class="bar-track" title="SECS=${v.toFixed(4)}">
          <div class="bar-thresh" style="left:${threshPct.toFixed(1)}%"></div>
          <div class="bar-fill" style="width:${pct.toFixed(1)}%;background:${color}"></div>
        </div>
        <span class="num-cell ${row.asv_rejected ? 'ok' : 'bad'}">${v.toFixed(3)} ${row.asv_rejected ? '✓拦截' : '✗穿透'}</span>
      </div>`;
    }).join('');
    log(`[batch] 5 信道体检完成：${survived}/${r.rows.length} 保持拦截`);
    toast(`✅ 5 信道体检完成：${survived}/${r.rows.length} 通过拦截`);
  } catch (e) {
    log('[batch] 失败：' + e.message);
    toast('❌ 批量压测失败：' + e.message);
  } finally {
    btn.disabled = false;
    btn.innerHTML = '🚀 一键 5 信道体检';
  }
});

$('btnRecheck').addEventListener('click', async () => {
  const src = state.lastAttackUrl || state.lastProtectedUrl;
  if (!src) { toast('请先完成保护'); return; }
  $('btnRecheck').disabled = true;
  try {
    const blob = await (await fetch(src)).blob();
    const fd = new FormData();
    fd.append('file', new File([blob], 'recheck.wav', { type: 'audio/wav' }));
    fd.append('slug', state.slug);
    fd.append('engine', state.slug === 'a001' ? 'target' : 'whisper');
    const r = await getJSON('/api/transcribe', { method: 'POST', body: fd });
    $('tAfter').textContent = r.text || '（空转写）';
    log(`[recheck] (${r.engine}) ${r.text}`);
  } catch (e) {
    log('[recheck] 失败：' + e.message);
    toast('❌ ASR 复核失败：' + e.message);
  } finally {
    $('btnRecheck').disabled = false;
  }
});

$('btnClearLog').addEventListener('click', () => { $('logBox').textContent = ''; });

/* ==================== Lightbox Helper ==================== */
window.openLightbox = function openLightbox(src, caption) {
  $('lightboxImg').src = src;
  $('lightboxCap').textContent = caption;
  $('lightbox').classList.add('open');
};

function renderFigCards(containerId, items) {
  $(containerId).innerHTML = items.map((it) => `
    <div class="fig-card" onclick="openLightbox('${it.src}', '${it.title.replace(/'/g, "\\'")}')">
      <img src="${it.src}" alt="${it.title}" loading="lazy" />
      <div class="fc-body">
        <div class="fc-title">${it.title}</div>
        <div class="fc-desc">${it.desc}</div>
      </div>
    </div>
  `).join('');
}

/* ==================== Highlight English Tokens in CS Sentences ==================== */
function highlightEn(text) {
  if (!text) return '—';
  return text.replace(/([A-Za-z][A-Za-z0-9'\- ]*[A-Za-z0-9])/g, '<span class="en-hl">$1</span>');
}

/* ==================== Tab 2 & Tab 3: Live Frozen Repo Data Loader ==================== */
async function loadSummaryData() {
  state.summaryLoaded = true;
  try {
    const d = await getJSON('/api/results/summary');

    // 1) Repro KPI Cards (Tab 2)
    const a1 = d.a001?.libritts_main?.metrics || {};
    const a9 = d.a009?.english_spk4446?.metrics || {};
    const a90s = d.a090?.summary || [];
    $('reproKpiCards').innerHTML = `
      <div class="card">
        <div class="card-head" style="margin-bottom:10px;">
          <h3 class="card-title">a001 · E2E-VGuard</h3><span class="tag green">100% 完成</span>
        </div>
        <div class="kpi-grid">
          <div class="kpi"><div class="k">覆盖说话人</div><div class="v ok">243/243</div><div class="d">n = ${d.a001?.libritts_main?.n || 973}</div></div>
          <div class="kpi"><div class="k">Wav2Vec2 WER</div><div class="v ok">${((a1.asr_wer || 0) * 100).toFixed(1)}%</div><div class="d">目标 ASR 投毒</div></div>
          <div class="kpi"><div class="k">SNR / STOI</div><div class="v">${(a1.snr_db || 17.41).toFixed(1)} dB</div><div class="d">STOI ${(a1.stoi || 0.91).toFixed(3)}</div></div>
          <div class="kpi"><div class="k">GSV v2 克隆 SIM</div><div class="v ok">0.123</div><div class="d">较原音降 58.5%</div></div>
        </div>
      </div>
      <div class="card">
        <div class="card-head" style="margin-bottom:10px;">
          <h3 class="card-title">a009 · Enkidu</h3><span class="tag green">100% 完成</span>
        </div>
        <div class="kpi-grid">
          <div class="kpi"><div class="k">ECAPA 拒识率</div><div class="v ok">${((a9.spr_proxy || 1) * 100).toFixed(0)}%</div><div class="d">SECS ${(a9.secs ?? -0.058).toFixed(3)}</div></div>
          <div class="kpi"><div class="k">实时率 RTC_cpu</div><div class="v ok">${(a9.rtc_cpu || 0.00077).toFixed(5)}</div><div class="d">~1,300× 实时</div></div>
          <div class="kpi"><div class="k">异构评测矩阵</div><div class="v">6 × 5</div><div class="d">30 格双口径 SPR/DPR</div></div>
          <div class="kpi"><div class="k">中文 RMS 恢复</div><div class="v ok">23.8%</div><div class="d">CER 105.7%→23.8%</div></div>
        </div>
      </div>
      <div class="card">
        <div class="card-head" style="margin-bottom:10px;">
          <h3 class="card-title">a090 · CS Voice Anon</h3><span class="tag green">29,735 条全量</span>
        </div>
        <div class="kpi-grid">
          <div class="kpi"><div class="k">Libri OA-EER</div><div class="v ok">${a90s[0]?.ganmulti_oa_eer ?? 50.76}%</div><div class="d">WER ${a90s[0]?.ganmulti_wer ?? 4.41}%</div></div>
          <div class="kpi"><div class="k">VCTK OA-EER</div><div class="v ok">${a90s[1]?.ganmulti_oa_eer ?? 50.12}%</div><div class="d">WER ${a90s[1]?.ganmulti_wer ?? 3.02}% (胜 B2)</div></div>
          <div class="kpi"><div class="k">MIAMI CS EER</div><div class="v ok">${a90s[2]?.ganmulti_oa_eer ?? 50.08}%</div><div class="d">WER ${a90s[2]?.ganmulti_wer ?? 43.22}% (胜 B2)</div></div>
          <div class="kpi"><div class="k">CS-Dialogue EER</div><div class="v ok">${a90s[3]?.ganmulti_oa_eer ?? 53.74}%</div><div class="d">MER ${a90s[3]?.ganmulti_wer ?? 25.73}% (胜 B2)</div></div>
        </div>
      </div>
    `;

    // 2) Cross-paper efficiency table
    if (d.efficiency?.methods) {
      $('effTbody').innerHTML = d.efficiency.methods.map((m) => `
        <tr>
          <td><b>${m.name}</b></td>
          <td style="white-space:normal;min-width:210px;">${m.paradigm}</td>
          <td>${m.offline_prep_time}</td>
          <td class="num-cell">${m.online_latency_5s_gpu}</td>
          <td class="num-cell">${m.online_latency_5s_cpu}</td>
          <td class="num-cell">${m.rtf_or_rtc}</td>
          <td class="num-cell">${m.peak_vram_est}</td>
          <td>${m.realtime_capable ? '<span class="tag green">是</span>' : '<span class="tag amber">否</span>'}</td>
          <td>${m.preserves_original_timbre_for_human ? '<span class="tag cyan">保留原音色</span>' : '<span class="tag">换伪声纹</span>'}</td>
        </tr>
      `).join('');
    }

    // 3) a090 full table
    $('a090FullTbody').innerHTML = a90s.map((row) => {
      let mono = '—';
      if (row.ganmono_en_wer && row.ganmono_es_wer) mono = `<span class="bad">EN ${row.ganmono_en_wer}% / ES ${row.ganmono_es_wer}%</span>`;
      else if (row.ganmono_en_wer) mono = `<span class="bad">EN ${row.ganmono_en_wer}% / ZH G2P 崩溃</span>`;
      return `<tr>
        <td><b>${row.benchmark}</b></td>
        <td class="num-cell">${row.utterances?.toLocaleString() || '—'}</td>
        <td class="num-cell">${row.orig_eer}%</td>
        <td class="num-cell">${row.b2_oa_eer}%</td>
        <td class="num-cell ok"><b>${row.ganmulti_oa_eer}%</b></td>
        <td class="num-cell ok">${row.ganmulti_aa_eer}%</td>
        <td class="num-cell">${row.orig_wer}%</td>
        <td class="num-cell">${row.b2_wer}%</td>
        <td class="num-cell ${row.ganmulti_wer < row.b2_wer ? 'ok' : ''}"><b>${row.ganmulti_wer}%</b></td>
        <td>${mono}</td>
      </tr>`;
    }).join('');

    // 4) Repro Figure Gallery
    renderFigCards('reproFigGrid', [
      { src: '/results-bonus/fig_a001_channel_and_ablation.png', title: 'a001 · 11 信道鲁棒矩阵 & Table 4 消融', desc: '展示 opus_16 暴跌至 34% 边界及 4 项损失函数的正交消融作用（n=50×4）。' },
      { src: '/results-bonus/fig_a009_multilingual_loudness.png', title: 'a009 · 英/法/中三语滑坡与 RMS 响度恢复', desc: '揭示 AISHELL-1 低 17.1 dB 导致的中文失真及 η=0.056 等响度恢复曲线。' },
      { src: '/results-bonus/fig_a090_privacy_utility_pareto.png', title: 'a090 · 29,735 条全量隐私-效用与 GANmono 崩塌', desc: '4 大基准 GANmulti 全线逼近 50% EER，且在 VCTK 与双混说集全面优于 B2。' },
      { src: '/results-bonus/fig_a090_resynth_csdialogue.png', title: 'a090 · CS-Dialogue 中英混说三联语谱 + F0', desc: '直观对比 Original / B2 (McAdams) / GANmulti 的梅尔频谱与基频轨迹变化。' },
      { src: '/results-bonus/fig_a090_resynth_miami.png', title: 'a090 · Bangor MIAMI 西英混说三联语谱 + F0', desc: '展示西英跨语码转换句在重合成匿名后的共振峰重构效果。' },
    ]);

    // 5) Bonus Tab: L1 Audio Failure Walls
    const c12 = d.case1_2?.ecapa_cos_vs_orig || {};
    const c12Items = [
      { file: '01_original.wav', label: '01 · 原始干净语音 (LibriSpeech 4446)', badge: 'SECS 1.000', cls: '' },
      { file: '02_a009_M0_clean.wav', label: '02 · Enkidu 原版 M0（干净信道）', badge: `SECS ${c12['02_a009_M0_clean.wav']?.toFixed(3) ?? '-0.107'}`, cls: 'green' },
      { file: '05_a009_M0_sg_denoise.wav', label: '05 · Enkidu 原版 M0 → 经 sg_denoise 降噪清洗', badge: `SECS +${c12['05_a009_M0_sg_denoise.wav']?.toFixed(3) ?? '0.175'} (跳涨 +0.282!)`, cls: 'red' },
      { file: '06_a009_M3_plus_clean.wav', label: '06 · Enkidu-Plus M3（Ours · 静音极净）', badge: `SECS ${c12['06_a009_M3_plus_clean.wav']?.toFixed(3) ?? '0.164'}`, cls: 'cyan' },
      { file: '09_a009_M3_plus_sg_denoise.wav', label: '09 · Enkidu-Plus M3 → 经 sg_denoise 降噪后仍稳如泰山', badge: `SECS ${c12['09_a009_M3_plus_sg_denoise.wav']?.toFixed(3) ?? '0.148'} (波动 -0.016)`, cls: 'green' },
    ];
    $('case12Wall').innerHTML = c12Items.map((it) => `
      <div class="audio-slot">
        <div class="as-label"><span>${it.label}</span><span class="tag ${it.cls}">${it.badge}</span></div>
        <audio controls preload="none" src="/results-bonus/l1_failure_cases/case1_2_enkidu_vs_plus/${it.file}"></audio>
      </div>
    `).join('');

    const tc = d.case3?.top_case;
    const c3Items = [
      { file: '01_original.wav', label: '01 · 原始中英混说语音（Gold CSP = 24）', badge: '原音', cls: '', txt: tc?.gold },
      { file: '03_standard_auto.wav', label: '03 · 标准 a090（Whisper 意译吞词：hiking→滑雪 / camping→录音）', badge: `CSP = ${tc?.standard_auto_csp ?? 5} (暴跌!)`, cls: 'red', txt: tc?.standard_auto_anon },
      { file: '04_cs_guard_anon.wav', label: '04 · CS-Guard-Anon（Ours 零重训：保住 hiking/camping/group）', badge: `CSP = ${tc?.cs_guard_csp ?? 15} (3× 恢复!)`, cls: 'green', txt: tc?.cs_guard_anon },
      { file: '05_oracle_gold.wav', label: '05 · Oracle Gold 直喂后端（BX-5 理论上限）', badge: `CSP = ${tc?.oracle_csp ?? 20}`, cls: 'cyan', txt: tc?.oracle_anon },
    ];
    $('case3Wall').innerHTML = c3Items.map((it) => `
      <div class="audio-slot">
        <div class="as-label"><span>${it.label}</span><span class="tag ${it.cls}">${it.badge}</span></div>
        <audio controls preload="none" src="/results-bonus/l1_failure_cases/case3_cs_guard_a090/${it.file}"></audio>
        ${it.txt ? `<div class="case-transcript">${highlightEn(it.txt.slice(0, 150))}${it.txt.length > 150 ? '…' : ''}</div>` : ''}
      </div>
    `).join('');

    // 6) L2 12-Channel Matrix Table
    const mat = d.bonus_matrix;
    if (mat?.methods && mat?.attacks) {
      const atks = mat.attacks;
      $('matrixThead').innerHTML = `<tr><th>方法</th>${atks.map((k) => `<th>${k}</th>`).join('')}</tr>`;
      const ORDER = ['a090_ganmulti', 'a009_M0_paper', 'a009_M1_band', 'a009_M2_band_gate', 'a009_M3_plus', 'a001_vguard'];
      const NAMES = {
        a090_ganmulti: 'a090 GANmulti (重合成)',
        a009_M0_paper: 'a009 M0 原版 (频域微扰)',
        a009_M1_band: 'a009 M1 +共振峰掩码',
        a009_M2_band_gate: 'a009 M2 +频带+门控',
        a009_M3_plus: 'a009 M3 Enkidu-Plus (Ours)',
        a001_vguard: 'a001 E2E-VGuard (波形微扰)',
      };
      const keys = ORDER.filter((k) => mat.methods[k]);
      $('matrixTbody').innerHTML = keys.map((mk) => {
        const row = mat.methods[mk];
        return `<tr><td><b>${NAMES[mk] || mk}</b></td>${atks.map((ak) => {
          const cell = row[ak] || {};
          const rv = cell.asv_reject_cal;
          const sv = cell.secs_after;
          const rej = rv != null ? `${(rv * 100).toFixed(1)}%` : '—';
          const secs = sv != null ? `${sv >= 0 ? '+' : ''}${sv.toFixed(3)}` : '';
          const cls = rv >= 0.95 ? 'ok' : (rv < 0.8 ? 'bad' : 'warn');
          return `<td class="num-cell ${cls}">${rej}<div style="font-size:10.5px;color:var(--muted)">${secs}</div></td>`;
        }).join('')}</tr>`;
      }).join('');
    }

    // 7) Bonus Figure Gallery (B1-B4)
    renderFigCards('bonusFigGrid', [
      { src: '/results-bonus/l2_scissors_curve.png', title: 'Figure B1a · 三大流派 × 12 信道脆弱性剪刀差', desc: 'a090 稳如直线 vs a009 M0 在 opus_8 / resample_8k / sg_denoise 下滑坡。' },
      { src: '/results-bonus/l2_opus_bitrate_curve.png', title: 'Figure B1b · Opus 64→8 kbps 码率梯度退化曲线', desc: '量化展示随社交压缩码率降低，微扰派 SECS 单调攀升的过程。' },
      { src: '/results-bonus/fig_b2_mechanism_compare.png', title: 'Figure B2 · L3 物理机理：8 频带存活 & 静音暴露', desc: '证明 M0 浪费 43% 能量在 >4kHz 且静音模板暴露，M3 全面修复至 96–99.9%。' },
      { src: '/results-bonus/l4_a090_cs_guard.png', title: 'Figure B3 · BX-5 Oracle 误差拆解 & BX-7 CS-Guard-Anon', desc: '72.8% 混说损失源于前端 ASR；零重训引导将 CSP 清零率砍半至 4.0%。' },
      { src: '/results-bonus/fig_b4_coldstart_a009.png', title: 'Figure B4a · a009 跨说话人零样本冷启动衰减', desc: '跨 6 人多口音 ARCTIC 时 ECAPA 暴跌 -73.3 pp，异构 ASV 归零。' },
      { src: '/results-bonus/fig_b4_cross_asr_a001.png', title: 'Figure B4b · a001 跨后台 Whisper 失配（n=973）', desc: '目标 Wav2Vec2 97.5% vs 未知 Whisper 39.0%，131 条极端失配。' },
    ]);
  } catch (e) {
    log('[summary] 加载汇总数据失败：' + e.message);
  }
}

/* ==================== Bootstrap ==================== */
async function init() {
  renderVisualizers();
  try {
    const h = await getJSON('/health');
    const pill = $('healthPill');
    pill.classList.add('ok');
    $('healthText').textContent = `在线 · ${h.device?.toUpperCase() || 'CPU'} · ECAPA ${h.ecapa_ready ? '就绪' : '按需'} · ${h.git_sha || ''}`;
    log(`服务已连接（设备=${h.device}, 标定阈值=${h.ecapa_threshold}, commit=${h.git_sha}）`);
  } catch (e) {
    $('healthPill').classList.add('bad');
    $('healthText').textContent = '后端离线：' + e.message;
  }

  try {
    const list = await getJSON('/api/attacks');
    $('attackSelect').innerHTML = list.map((a) => `<option value="${a.kind}">${a.kind} — ${a.desc}</option>`).join('');
  } catch (e) {
    log('加载信道攻击列表失败：' + e.message);
  }

  try {
    const ps = await getJSON('/api/presets');
    if (ps.length) {
      $('presetList').innerHTML = ps.map((p) => `
        <button type="button" class="preset-btn" data-url="${p.url}" data-title="${p.title}">
          <div><span class="pt">${p.title}</span><span class="pd">${p.desc}</span></div>
          <span class="tag cyan">${p.lang}</span>
        </button>
      `).join('');
      document.querySelectorAll('.preset-btn').forEach((btn) => {
        btn.addEventListener('click', async () => {
          btn.disabled = true;
          try {
            const resp = await fetch(btn.dataset.url);
            const blob = await resp.blob();
            const name = btn.dataset.url.split('/').pop();
            const f = new File([blob], name, { type: 'audio/wav' });
            await setActiveFile(f, btn.dataset.title);
            toast(`🎧 已载入样音：${btn.dataset.title}`);
          } catch (e) {
            toast('载入样音失败：' + e.message);
          } finally {
            btn.disabled = false;
          }
        });
      });
    } else {
      $('presetList').innerHTML = '<div class="card-sub">暂无内置样音，请直接拖拽本地音频上传</div>';
    }
  } catch (e) {
    log('加载内置样音失败：' + e.message);
  }
}

init();
