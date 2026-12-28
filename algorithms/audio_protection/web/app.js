import { Player } from './player.js';
import { Results, el } from './results.js';

const $ = selector => document.querySelector(selector);
const tabs = [...document.querySelectorAll('[role=tab]')];
const form = $('#settings');
const player = new Player(showError);
const results = new Results(player);
const state = {
  method: 'latent', ready: false, busy: false, loading: false,
  samples: [], file: null, sample: '', serial: 0, sourceValid: false,
  messages: { embed: $('#bits').defaultValue, detect: '' }
};

const papers = {
  latent: {
    name: '潜空间水印',
    title: 'Latent Audio Watermarking for Robustness to Neural Codec Resynthesis',
    source: 'Brulec、Karawade 与 Kinzinger，arXiv:2609.25830，2026。',
    method: '冻结 EnCodec，在量化前的连续潜表示中加入由 16 位消息映射得到的扰动，再用原解码器生成水印音频。重编码测试会对水印音频执行额外的有损编解码。',
    limit: '检测头判断是否存在水印，提取器给出消息位。按完整的 3 秒窗口平均判决，尾部不足一窗的部分不投票。短于 3 秒的音频按整段检测。检出水印和恢复完整消息是两个指标。低码率、重复编码或音频过短都可能影响结果，单条音频的检测分数不能当作总体检出率。',
    embed: [
      ['编码音频', 'EnCodec 将 24 kHz 单声道音频编码为连续潜表示。'],
      ['嵌入消息', '把 16 位消息映射为扰动，叠加到潜表示并解码为音频。'],
      ['检测与核对', '可模拟不同码率的重编码，查看检出分数和消息差异。']
    ],
    detect: [
      ['读取输入', '直接分析上传的音频，不添加新水印。'],
      ['检测水印', '用训练好的检测头对潜空间水印打分。'],
      ['读取消息', '查看解码结果。填入已知原消息后可对照差异。']
    ]
  },
  porcupine: {
    name: '说话人隐私',
    title: 'Privacy PORCUPINE: Anonymization of Speaker Attributes Using Occurrence Normalization for Space-Filling Vector Quantization',
    source: 'Vali 与 Bäckström，Interspeech 2024，2230–2234。',
    method: '把校准样本投影到空间填充向量量化（SFVQ）的相邻线段上，沿曲线按出现频率分组并重新取均值。上传语音的说话人向量在该码本上按最近邻规则量化，同时给出普通向量量化（VQ）对照。',
    limit: '整体频率分布来自独立的留出样本，上传文件只产生单条结果。码字是离散编号，无法由此判断某人的身份或计算个人匿名概率。换用其他人群、语言或录音环境，分布可能改变。',
    embed: [
      ['提取说话人向量', '使用 ECAPA-TDNN 将语音映射为 192 维表示。'],
      ['比较两种量化', '分别在普通码本和频率归一化码本中查找最近码字。'],
      ['查看分布', '比较独立留出样本的码字频次，观察稀有和空置码字。']
    ]
  }
};

function showError(message = '') {
  $('#error').textContent = message;
  $('#error').hidden = !message;
}
function clearResult() {
  results.clear();
  showError();
  $('#progress').hidden = true;
}
function isPrivate() { return state.method === 'porcupine'; }
function mode() { return isPrivate() ? 'embed' : form.elements.mode.value; }
function detectOnly() { return mode() === 'detect'; }

function pipeline() {
  const paper = papers[state.method];
  $('#methodName').textContent = paper.name + '的处理流程';
  $('#pipeline').replaceChildren();
  paper[mode()].forEach(([title, intro], i) => {
    const item = el('li', '');
    item.dataset.step = String(i + 1).padStart(2, '0');
    item.append(el('h3', title), el('p', intro));
    $('#pipeline').append(item);
  });
}

function refresh() {
  $('#watermark').hidden = isPrivate();
  $('#privacy').hidden = !isPrivate();
  $('#detectHelp').hidden = !detectOnly();
  $('#attackField').hidden = detectOnly();
  $('#bitsHint').textContent = detectOnly() ? '可留空' : '16 位二进制';
  $('#bits').placeholder = detectOnly() ? '可选，输入已知的 16 位消息' : '输入 16 个 0 或 1';
  $('#random').hidden = detectOnly();
  const depth = Number(form.elements.depth.value);
  $('#depthHelp').textContent = '当前码本容量为 ' + (2 ** depth) + '。' + (depth === 4
    ? '归一化后有 14 个不同中心。可切换位宽，比较不同码本的使用频率。'
    : '实际命中的码字数取决于样本分布。可切换位宽，比较不同码本的使用频率。');
  const bits = $('#bits').value;
  const ok = isPrivate() || (detectOnly() && !bits) || /^[01]{16}$/.test(bits);
  $('#bitsError').hidden = ok;
  $('#bits').setAttribute('aria-invalid', String(!ok));
  $('#run').disabled = state.busy || state.loading || !state.ready || !state.sourceValid || !ok;
  $('#run').classList.toggle('running', state.busy);
  if (!state.busy) $('#run span').textContent = '运行实验';
  $('#params').disabled = state.busy;
  $('#settings [type=reset]').disabled = state.busy;
  $('#samples').disabled = state.busy || !state.samples.length;
  $('#upload').disabled = state.busy;
  for (const tab of tabs) tab.disabled = state.busy;
}

function method(tab) {
  if (state.busy || state.method === tab.id) return;
  state.method = tab.id;
  tabs.forEach(button => {
    button.setAttribute('aria-selected', String(button === tab));
    button.tabIndex = button === tab ? 0 : -1;
  });
  $('#experiment').setAttribute('aria-labelledby', tab.id);
  clearResult();
  pipeline();
  refresh();
}

tabs.forEach((tab, i) => {
  tab.onclick = () => method(tab);
  tab.onkeydown = e => {
    const next = {ArrowRight: (i + 1) % tabs.length, ArrowLeft: (i + tabs.length - 1) % tabs.length, Home: 0, End: tabs.length - 1}[e.key];
    if (next == null || state.busy) return;
    e.preventDefault();
    tabs[next].focus();
    method(tabs[next]);
  };
});

form.oninput = e => {
  if (e.target.name === 'mode') {
    $('#bits').value = state.messages[form.elements.mode.value];
    pipeline();
  }
  if (e.target.id === 'bits') state.messages[form.elements.mode.value] = $('#bits').value;
  clearResult();
  refresh();
};
form.onreset = e => {
  e.preventDefault();
  if (state.busy) return;
  form.elements.mode.value = 'embed';
  form.elements.depth.value = '4';
  $('#attack').value = 'clean';
  $('#bits').value = $('#bits').defaultValue;
  state.messages = { embed: $('#bits').value, detect: '' };
  clearResult();
  pipeline();
  refresh();
};
$('#random').onclick = () => {
  const bytes = crypto.getRandomValues(new Uint16Array(1));
  $('#bits').value = bytes[0].toString(2).padStart(16, '0');
  $('#bits').dispatchEvent(new Event('input', {bubbles: true}));
};

function details(topic) {
  const paper = papers[state.method];
  $('#detailsTitle').textContent = topic ? paper.name + '的原理与局限' : '使用说明';
  $('#guideBody').hidden = topic;
  $('#paperBody').hidden = !topic;
  if (topic) {
    $('#paperBody').replaceChildren(
      el('h3', '研究论文'), el('p', paper.title), el('p', paper.source),
      el('h3', '实现方法'), el('p', paper.method), el('h3', '结果解读'), el('p', paper.limit)
    );
  }
  $('#details').showModal();
  $('#details').scrollTop = 0;
}
$('#guide').onclick = () => details(false);
$('#paper').onclick = () => details(true);
$('#resultPaper').onclick = () => details(true);
$('#dismiss').onclick = () => $('#details').close();
$('#details').onclick = event => {
  if (event.target !== $('#details')) return;
  const r = $('#details').getBoundingClientRect();
  if (event.clientX < r.left || event.clientX > r.right || event.clientY < r.top || event.clientY > r.bottom) {
    $('#details').close();
  }
};

function fileDescription(file, audio) {
  const size = file.size < 1048576 ? Math.ceil(file.size / 1024) + ' KB' : (file.size / 1048576).toFixed(1) + ' MB';
  if (!audio) return size;
  const channels = audio.channels === 1 ? '单声道' : audio.channels === 2 ? '双声道' : audio.channels + ' 声道';
  return channels + ' · ' + size;
}

async function loadSource(file, sample = '') {
  if (state.busy) return;
  const serial = ++state.serial;
  state.loading = true;
  clearResult();
  refresh();
  try {
    if (!file) {
      const item = state.samples.find(s => s.url === sample);
      if (!item) return;
      const url = new URL(item.url, location.href);
      if (url.origin !== location.origin) throw new Error('示例音频不在当前服务上。');
      const response = await fetch(url);
      if (!response.ok) throw new Error('示例未能载入，请重新选择或上传音频。');
      const blob = await response.blob();
      const name = decodeURIComponent(url.pathname.split('/').pop());
      file = new File([blob], name, {type: blob.type});
    }
    if (serial !== state.serial) return;
    if (!/\.(wav|mp3|flac|ogg)$/i.test(file.name)) throw new Error('仅支持 WAV、MP3、FLAC 或 OGG 格式。');
    if (!file.size || file.size > 12 * 1024 * 1024) throw new Error('请选择非空且不超过 12 MB 的音频。');
    state.file = file;
    state.sample = sample;
    state.sourceValid = false;
    $('#samples').value = sample;
    $('#filename').textContent = file.name;
    $('.fileMeta').title = file.name;
    $('#fileinfo').textContent = fileDescription(file);
    const audio = await player.setInput(file);
    if (serial !== state.serial) return;
    if (audio && (audio.duration < 0.999 || audio.duration > 30.001)) {
      throw new Error('音频时长应为 1–30 秒，当前为 ' + audio.duration.toFixed(2) + ' 秒。');
    }
    $('#fileinfo').textContent = fileDescription(file, audio);
    // 个别浏览器无法预览 OGG 或 FLAC，仍可交由服务端按真实内容校验。
    if (!audio && /\.(wav|mp3)$/i.test(file.name)) {
      throw new Error('无法读取音频，请检查文件格式与内容。');
    }
    state.sourceValid = true;
  } catch (e) {
    if (serial !== state.serial) return;
    state.file = null;
    state.sourceValid = false;
    state.sample = '';
    $('#samples').value = '';
    $('#filename').textContent = '请重新选择音频';
    $('.fileMeta').title = '';
    $('#fileinfo').textContent = '';
    player.clearInput(e instanceof TypeError ? '音频未能载入，请检查服务连接。' : e.message);
  } finally {
    if (serial === state.serial) {
      state.loading = false;
      refresh();
    }
  }
}

$('#file').onchange = e => {
  const file = e.target.files[0];
  if (file) loadSource(file);
  e.target.value = '';
};
$('#upload').onclick = () => $('#file').click();
$('#samples').onchange = e => {
  if (e.target.value) loadSource(null, e.target.value);
};
const source = $('#source');
document.addEventListener('dragover', e => e.preventDefault());
document.addEventListener('drop', e => e.preventDefault());
source.ondragover = e => {
  if (!state.busy && e.dataTransfer.types.includes('Files')) source.classList.add('dragging');
};
source.ondragleave = e => {
  if (!source.contains(e.relatedTarget)) source.classList.remove('dragging');
};
source.ondrop = e => {
  source.classList.remove('dragging');
  if (state.busy) return;
  const files = e.dataTransfer.files;
  if (files.length === 1) loadSource(files[0]);
  else showError('请一次拖入一段音频。');
};

async function connect() {
  $('#retry').hidden = false;
  $('#retry').disabled = true;
  $('#status').className = 'status';
  $('#status').textContent = '连接中';
  $('#connection').hidden = true;
  try {
    const response = await fetch('/api/info', {cache: 'no-store'});
    if (!response.ok) throw new Error();
    const info = await response.json();
    state.ready = info.ready === true;
    state.samples = info.samples || [];
    const select = $('#samples');
    const placeholder = new Option('内置示例', '');
    placeholder.disabled = true;
    select.replaceChildren(placeholder);
    state.samples.forEach(item => select.add(new Option('示例 · ' + item.name, item.url)));
    select.value = state.sample;
    $('#status').className = 'status ' + (state.ready ? 'ready' : 'offline');
    $('#status').textContent = state.ready ? info.device + ' 就绪' : '待配置';
    if (!state.ready) {
      $('#connection span').textContent = '模型文件未就绪。请按 README 配置所需文件。' + (info.missing || []).join('、');
      $('#connection').hidden = false;
    }
    if (!state.file && !state.loading && state.samples.length) {
      select.value = state.samples[0].url;
      await loadSource(null, select.value);
    }
  } catch {
    state.ready = false;
    $('#status').className = 'status offline';
    $('#status').textContent = '未连接';
    $('#connection span').textContent = '未连接到推理服务。请启动项目后通过服务地址访问网页。';
    $('#connection').hidden = false;
  } finally {
    $('#retry').disabled = false;
    refresh();
  }
}

form.onsubmit = async event => {
  event.preventDefault();
  refresh();
  if ($('#run').disabled) return;
  const request = new FormData();
  request.append('file', state.file);
  request.append('method', state.method);
  request.append('mode', mode());
  request.append('bits', isPrivate() ? '' : $('#bits').value);
  request.append('attack', isPrivate() || detectOnly() ? 'clean' : $('#attack').value);
  request.append('depth', form.elements.depth.value);
  state.busy = true;
  player.stop();
  clearResult();
  refresh();
  const started = performance.now();
  const wait = () => { $('#run span').textContent = '运行中 · ' + ((performance.now() - started) / 1000).toFixed(1) + ' 秒'; };
  const timer = setInterval(wait, 200);
  wait();
  $('#progress').textContent = '正在处理音频，首次运行时需要加载模型。';
  $('#progress').hidden = false;
  try {
    const response = await fetch('/api/run', {method: 'POST', body: request});
    const data = await response.json().catch(() => null);
    if (!response.ok || !data) {
      throw new Error(data?.error || '服务暂时无法完成实验，请检查运行环境后重试。');
    }
    $('#progress').hidden = true;
    results.render(data, state.file.name);
  } catch (e) {
    results.clear();
    showError(e instanceof TypeError ? '请求未完成，请检查推理服务连接及返回结果。' : e.message);
  } finally {
    state.busy = false;
    clearInterval(timer);
    $('#progress').hidden = true;
    refresh();
  }
};

$('#retry').onclick = connect;
pipeline();
refresh();
connect();
