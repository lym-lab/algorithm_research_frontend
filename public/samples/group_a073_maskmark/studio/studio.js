'use strict';
(() => {
  const $ = selector => document.querySelector(selector);
  const $$ = selector => [...document.querySelectorAll(selector)];
  const text = (selector, value) => { $(selector).textContent = value; };
  const show = (selector, visible) => { $(selector).hidden = !visible; };
  const icon = (selector, id) => $(selector + ' use').setAttribute('href', '#' + id);
  const dsp = globalThis.MaskMarkAudio;
  const method = 'group_a073_maskmark';
  const api = 'http://127.0.0.1:8000';
  // Fetch complete audio byte ranges, as the native media player does. Some Windows media handlers
  // return a bodyless 204 for an ordinary .wav request.
  async function loadWave(url,signal) {
    let response = await fetch(url,{signal,headers:{Range:'bytes=0-'}});
    if (!response.ok || response.status === 204) response = await fetch(url,{signal});
    if (response.status === 204) throw Error('音频请求没有返回内容，请重试或手动选择音频文件。');
    return response;
  }
  const standalone = location.protocol === 'file:';
  const sample = document.querySelector('script[type="audio/wav"]')?.textContent || (standalone ? api + '/samples/' + method + '/input.wav' : '../input.wav');
  if (standalone) $('#platform').href = api + '/#/methods/' + method;
  const definitions = {
    embed: {
      title:'嵌入水印', tip:'选择语音和密钥，生成带有 512 位水印的音频。',
      out:'带印音频', wait:'等待嵌入水印', next:'生成后可试听、下载，或直接送去变换。', icon:'mark',
      action:'嵌入水印', busy:'正在嵌入水印', route:['transform','detect'], buttons:['送去变换','直接检测']
    },
    transform: {
      title:'音频变换', out:'变换结果', icon:'channel-symbol', route:['detect','embed'], buttons:['送去检测','送去加印']
    },
    detect: {
      title:'检测水印', tip:'逐个窗口比对密钥，判断语音中是否含有指定水印。',
      out:'检测结果', wait:'等待检测水印', next:'检测后将显示最高匹配率和判定结果。', icon:'detect',
      action:'检测水印', busy:'正在检测水印', route:['transform','embed'], buttons:['送去变换','送去加印']
    }
  };
  const newPage = () => ({ input:null, result:null, key:0, threshold:'0.73', task:null, warning:'' });
  const fresh = () => ({
    embed:newPage(), transform:{...newPage(), mode:'experiment', condition:'mp3'}, detect:newPage()
  });
  let states = fresh(), page = 'embed', online = false, offlineMessage = '', healthVersion = 0;
  let previousInputs = [];
  const percent = value => (value * 100).toFixed(2).replace(/\.00$/, '');
  const digits = value => String(value).padStart(2,'0');
  const seconds = amount => Math.floor(amount / 60) + ':' + digits(Math.floor(amount % 60));
  const bits = threshold => Math.ceil(Number(threshold) * 512);
  for (let i = 0; i < 64; i++) $('#key-id').add(new Option(i + ' 号密钥', String(i)));

  const parameterNotes = {
    lowpass:'截止 4 kHz', highpass:'截止 500 Hz', noise:'20–35 dB 内随机',
    dropout:'丢失概率 0.1%', reverb:'随机房间响应', pitch:'±1 半音内随机',
    speed:'±5% 内随机', gate:'相对峰值 −40 dB'
  };
  const conditions = {
    mp3:['目标码率','96 kb/s','用 MP3 压缩音频，解码后保存为 WAV 供试听和检测。'],
    ogg:['目标码率','96 kb/s','用 Ogg Vorbis 压缩音频，解码后保存为 WAV 供试听和检测。'],
    mulaw:['量化级数','256 级','先对较弱的声音作放大处理，再量化、还原。'],
    compression:['压缩比','4∶1','以约 10 ms 的窗口估计响度，压低超过阈值的部分。'],
    phase:['偏移范围','−π 至 π','随机选取一个角度，给各频率分量加上相同的相位偏移。'],
    clip:['限幅阈值','绝对幅度的第 95 百分位','截去超过阈值的正负波峰。'],
    eq:['各频段增益','−1 至 +1 dB','将声音分成 6 个频段，分别随机调节增益。'],
    silence:['静音阈值','相对最强帧 −40 dB','每 20 ms 为一帧，去掉能量过低的帧。'],
    stretch:['时长比例','0.9 或 1.1 倍','随机缩短或拉长录音，尽量保持音调。'],
    lowpass:['截止频率','3 kHz','滤掉高于 3 kHz 的声音成分。'],
    highpass:['截止频率','800 Hz','滤掉低于 800 Hz 的声音成分。'],
    noise:['信噪比','10 dB','加入随机噪声，使信号功率为噪声功率的 10 倍。'],
    dropout:['丢失概率','0.5%','独立地将部分采样点的数值置零。'],
    reverb:['房间响应','随机生成，时长 0.5 秒','模拟声音在房间内多次反射形成的混响。'],
    pitch:['移调范围','−2 至 +2 半音','随机升高或降低音调，保持语音时长。'],
    speed:['速度范围','原速的 90% 至 110%','通过重采样随机改变语速和音调，再补齐或截到原长。'],
    gate:['门限','相对每帧峰值 −25 dB','衰减每帧中幅度较低的频率成分。'],
    clean:['处理方式','保留输入文件','直接沿用本页输入，可与其他条件的检测结果比较。']
  };
  for (const [group, count] of [['训练外变换',9],['训练内变换',8],['无变换对照',1]]) {
    const options = document.createElement('optgroup');
    options.label = group + '（' + count + ' 项）';
    for (const [id, label] of Object.entries(dsp.conditions)) {
      if (dsp.category(id) !== group) continue;
      const caption = id === 'clean' ? '无变换对照' : label + ' · ' + conditions[id][1];
      options.append(new Option(caption,id));
    }
    $('#condition').append(options);
  }
  function transformSpec(state) {
    if (state.mode === 'training') return {
      tip:'从 8 种训练变换中不重复地抽取 3 种，每种候选独立以 25% 的概率启用。',
      action:state.result ? '重新抽取并变换' : '随机抽取并变换', busy:'正在应用训练变换',
      wait:'等待抽取变换', next:'处理后可查看本轮候选、实际启用的变换和输出音频。'
    };
    const clean = state.condition === 'clean', random = state.condition === 'random';
    return {
      tip:'从 17 种变换中手动选择或随机抽取一种。之后可在变换结果上继续添加，也可从输入音频重做。',
      action:clean ? '生成对照' : canAppend(state) ? '从输入重做' : random ? '随机变换' : '应用变换',
      busy:clean ? '正在生成对照' : random ? '正在随机变换' : '正在应用' + dsp.conditions[state.condition],
      wait:clean ? '等待生成对照' : '等待应用变换',
      next:'处理后可试听、下载，或直接送去检测。'
    };
  }
  function canAppend(state) {
    return state.mode === 'experiment' && state.condition !== 'clean' && !!state.result?.plan.applied.length;
  }
  function renderHistory(plan) {
    const rows = $('#steps');
    rows.replaceChildren();
    text('#history .plan-title span',plan.applied.length > 3 ? '变换顺序 · 可滚动查看' : '变换顺序');
    text('#step-count','已应用 ' + plan.applied.length + ' 步');
    for (const step of plan.steps) {
      for (const name of step.applied) {
        const row = document.createElement('li');
        row.dataset.name = name;
        const label = document.createElement('strong');
        label.textContent = dsp.conditions[name];
        const setting = document.createElement('span');
        const training = step.mode !== 'experiment';
        setting.textContent = training ? parameterNotes[name] : step.durationRatio
          ? '时长 × ' + step.durationRatio : conditions[name][1];
        const source = document.createElement('small');
        source.textContent = (training || step.random ? '随机 · ' : '') + (Object.hasOwn(dsp.labels,name) ? '训练内' : '训练外');
        row.append(label,setting,source);
        rows.append(row);
      }
    }
  }
  function renderTransform(state) {
    const experiment = state.mode === 'experiment', random = state.condition === 'random';
    $('#experiment').setAttribute('aria-pressed',String(experiment));
    $('#training').setAttribute('aria-pressed',String(!experiment));
    show('#category',experiment); show('#draw-label',!experiment);
    show('#experiment-control',experiment); show('#pool',!experiment);
    $('#condition').value = state.condition;
    text('#category',random ? '随机选 1 种' : dsp.category(state.condition));
    const plan = state.result?.plan, full = state.result?.clip.plan;
    const stacked = experiment && full?.applied.length > 1;
    show('#experiment-result',experiment && !!plan && !stacked);
    show('#history',stacked);
    show('#plan',!experiment && !!plan);
    if (!experiment) return renderPlan(plan);
    if (stacked) return renderHistory(full);
    if (!plan) return;
    const name = plan.condition;
    const [field,value] = conditions[name];
    text('#exp-label',plan.random ? '随机抽中' : '实验条件');
    text('#exp-name',dsp.conditions[name]);
    text('#exp-field',name === 'stretch' ? '实际时长' : field);
    text('#exp-value',name === 'stretch' ? '输入的 ' + plan.durationRatio + ' 倍' : value);
    text('#exp-category',dsp.category(name));
  }
  function changeTransform(field,value) {
    const state = states.transform;
    if (state.task || state[field] === value) return;
    state[field] = value;
    // Selecting the next condition must not discard the last successful output.
    if (field === 'mode') state.result = null;
    state.warning = '';
    render();
  }
  $('#experiment').onclick = () => changeTransform('mode','experiment');
  $('#training').onclick = () => changeTransform('mode','training');
  $('#condition').onchange = e => changeTransform('condition',e.target.value);

  const pool = Object.entries(dsp.labels).map(([id,label]) => {
    const item = document.createElement('li');
    item.dataset.name = id; item.textContent = label; item.title = parameterNotes[id];
    $('#pool').append(item);
    return item;
  });
  function renderPlan(plan) {
    for (const item of pool) item.classList.toggle('drawn',!!plan?.candidates.includes(item.dataset.name));
    text('#draw-label',plan ? '已抽取 3 种' : '每次抽取 3 种');
    const target = $('#outcomes');
    target.replaceChildren();
    if (!plan) return;
    const {candidates,applied} = plan;
    text('#decision',applied.length ? '实际施加 ' + applied.length + ' 种' : '未施加变换 · 音频保持原样');
    $('#decision').classList.toggle('unchanged',!applied.length);
    for (const name of candidates) {
      const order = applied.indexOf(name);
      const row = document.createElement('li');
      const status = document.createElement('b');
      const title = document.createElement('strong');
      const note = document.createElement('span');
      const glyph = document.createElementNS('http://www.w3.org/2000/svg','svg');
      const use = document.createElementNS(glyph.namespaceURI,'use');
      use.setAttribute('href',order < 0 ? '#minus' : '#check');
      glyph.append(use); glyph.setAttribute('aria-hidden','true');
      row.dataset.name = name;
      row.classList.toggle('enabled',order >= 0);
      title.textContent = dsp.labels[name];
      note.textContent = parameterNotes[name];
      status.textContent = order < 0 ? '未启用' : '已施加';
      row.append(glyph,title,note,status);
      target.append(row);
    }
  }

  async function health() {
    const version = ++healthVersion;
    try {
      const response = await fetch(api + '/health', { cache:'no-store', signal:AbortSignal.timeout(4000) });
      const info = await response.json();
      if (version !== healthVersion) return online;
      if (!response.ok || info.method_id !== method) throw Error('wrong');
      online = info.checkpoint_loaded === true;
      offlineMessage = online ? '' : '服务未加载训练权重。请关闭未训练的服务，使用“启动水印演示.cmd”启动正式模型。';
    } catch (error) {
      if (version !== healthVersion) return online;
      online = false;
      offlineMessage = error.message === 'wrong' ? '本机 8000 端口不是 MaskMark 服务，请检查启动窗口。'
        : '本机模型尚未连接。请先运行“启动水印演示.cmd”，再点击右上角重试。';
    }
    $('#connection').dataset.state = online ? 'ok' : 'off';
    text('#status', online ? '模型已连接' : '重新连接');
    text('#offline', offlineMessage);
    show('#offline', !online);
    updateButton();
    return online;
  }
  $('#connection').onclick = health;
  setInterval(() => { if (!online && !document.hidden) health(); }, 8000);

  // The background trace is decorative. Once a file exists, the players show its actual peaks.
  function prepare(canvas) {
    const ratio = Math.min((window.devicePixelRatio || 1) * (parseFloat(getComputedStyle(document.body).zoom) || 1), 3);
    const w = canvas.clientWidth, h = canvas.clientHeight;
    if (!w || !h) return null;
    canvas.width = Math.floor(w * ratio);
    canvas.height = Math.floor(h * ratio);
    const ctx = canvas.getContext('2d');
    ctx.scale(ratio, ratio);
    return { ctx, w, h };
  }
  function drawRibbon() {
    const target = prepare($('#ribbon'));
    if (!target) return;
    const {ctx:c,w,h} = target;
    const half = h / 2;
    const glow = c.createLinearGradient(0,0,w,0);
    ['#61e8c100','#52d3d1','#96ffcd','#4fbecd','#61e8c100'].forEach((color,i) => glow.addColorStop(i/4,color));
    c.strokeStyle = glow;
    for (let layer = 0; layer < 46; layer++) {
      const z = (layer - 22) / 22;
      c.globalAlpha = .13 + .7 * Math.pow(Math.abs(z), 6);
      c.lineWidth = layer % 15 === 0 ? 1.5 : .85;
      c.beginPath();
      for (let x = 0; x <= w; x++) {
        const t = x / w;
        const a = Math.exp(-31 * (t-.51) ** 2);
        const b = Math.exp(-55 * (t-.28) ** 2) + .75*Math.exp(-43 * (t-.73) ** 2);
        const offset = .78 * a * Math.sin(24*t + z*1.55 + 1.1) + .29 * b * Math.sin(23*t - z*.9) + .08 * Math.sin(t*17 + z*3);
        c.lineTo(x,half + half * offset);
      }
      c.stroke();
    }
  }
  new ResizeObserver(drawRibbon).observe($('#ribbon'));

  const players = [];
  function stopPlayback() {
    for (const p of players) p.audio.pause();
  }
  function player(target, clip, label) {
    const host = $(target);
    host.append($('#player').content.cloneNode(true));
    const audio = host.querySelector('audio'), canvas = host.querySelector('canvas');
    const seek = host.querySelector('input'), btn = host.querySelector('.play'), time = host.querySelector('time');
    const url = URL.createObjectURL(clip.file);
    const length = clip.samples.length / dsp.rate;
    const style = getComputedStyle(host.querySelector('.player'));
    const idle = style.getPropertyValue('--idle'), active = style.getPropertyValue('--accent');
    let peaks, context;
    function paint() {
      const p = Math.min(1, audio.currentTime / length);
      seek.value = String(audio.currentTime);
      time.textContent = seconds(audio.currentTime) + ' / ' + length.toFixed(2) + ' 秒';
      if (!context) return;
      const {ctx:c,w,h} = context;
      c.clearRect(0,0,w,h);
      c.lineWidth = 2.45;
      c.lineCap = 'round';
      for (let i = 0; i < peaks.length; i++) {
        const x = (i+.5)*w/peaks.length, a = Math.max(.55, peaks[i]*(h-6)/2);
        c.strokeStyle = x / w < p ? active : idle;
        c.globalAlpha = x / w < p ? 1 : .85;
        c.beginPath(); c.moveTo(x,h/2-a); c.lineTo(x,h/2+a); c.stroke();
      }
      if (p > 0 && p < 1) {
        c.globalAlpha = 1; c.fillStyle = active;
        c.fillRect(p * w, 0, 2, h);
      }
    }
    const observer = new ResizeObserver(() => {
      context = prepare(canvas);
      if (context) peaks = dsp.envelope(clip.samples, Math.max(1,Math.floor(context.w / 4)));
      paint();
    });
    observer.observe(canvas);
    seek.max = String(length);
    seek.oninput = () => { audio.currentTime = Number(seek.value); paint(); };
    const caption = host.querySelector('.description');
    caption.textContent = clip.description;
    caption.title = clip.description;
    audio.src = url;
    function sync() {
      btn.querySelector('use').setAttribute('href', audio.paused ? '#play' : '#pause');
      btn.setAttribute('aria-label',(audio.paused ? '播放' : '暂停') + label);
    }
    audio.ontimeupdate = paint;
    audio.onplay = audio.onpause = sync;
    audio.onended = () => { audio.currentTime = 0; sync(); paint(); };
    btn.onclick = async () => {
      if (!audio.paused) return audio.pause();
      stopPlayback();
      try { await audio.play(); } catch (error) {
        if (error.name !== 'AbortError') warn('试听失败，请检查音频格式或下载后播放。');
      }
    };
    sync(); paint();
    players.push({audio, close(){
      observer.disconnect(); audio.pause(); audio.removeAttribute('src'); audio.load();
      URL.revokeObjectURL(url); host.replaceChildren();
    }});
  }

  function setInput(state, clip) {
    state.input = clip; state.result = null; state.warning = '';
    if (clip && Number.isInteger(clip.key)) state.key = clip.key;
  }
  function warn(value) {
    states[page].warning = value;
    text('#warning',value); show('#warning',Boolean(value));
  }
  function navigate(dest) {
    if (dest === 'noise') dest = 'transform'; // Accept previously bookmarked links.
    if (!Object.hasOwn(definitions,dest)) dest = 'embed';
    page = dest;
    if (location.hash !== '#' + dest) history.replaceState(null,'','#' + dest);
    render();
    window.scrollTo(0,0);
  }
  function send(dest) {
    const src = states[page], target = states[dest];
    if (target.task) return warn('目标页还有任务正在运行，请稍后再传入音频。');
    // A detection produces a report, not a new watermark. Forward the exact clip that was checked.
    const clip = src.result.clip;
    setInput(target,clip);
    location.hash = dest;
  }
  function updateButton() {
    const state = states[page];
    $('#append').disabled = !canAppend(state) || !!state.task || !online;
    $('#quick-random').disabled = !!state.task || !online;
    $('#apply').disabled = !state.input || !!state.task || !online ||
      (page === 'detect' && !$('#threshold').validity.valid);
  }
  function hints() {
    const state = states[page];
    if (page === 'transform') {
      const random = state.condition === 'random';
      text('#hint',state.mode === 'training' ? '每轮启用 0～3 种。重新抽取时沿用输入音频。'
        : random ? '每次独立抽取一种并立即应用，不含无变换对照。' : conditions[state.condition][2]);
    } else if (page === 'embed') {
      text('#hint','共 64 把密钥。检测时请选择相同的编号。');
    } else {
      text('#hint', $('#threshold').validity.valid
        ? '任一窗口的 512 位中至少匹配 ' + bits(state.threshold) + ' 位，即判为检出。'
        : '阈值应在 0.50 到 1.00 之间，步长为 0.01。');
    }
    updateButton();
  }
  function renderReport(report) {
    $('#report').classList.toggle('miss', !report.detected);
    icon('.verdict',report.detected ? 'check' : 'minus');
    text('#answer',report.detected ? '已检出水印' : '未检出水印');
    text('#score',percent(report.score));
    text('#count',Math.round(report.score * 512) + ' / 512 位匹配');
    $('#bar').style.width = (report.score * 100) + '%';
    $('#marker').style.left = (report.threshold * 100) + '%';
    text('#limit','阈值 ' + percent(report.threshold) + '% · ' + bits(report.threshold) + ' 位');
    const scores = report.window_scores, best = scores.indexOf(Math.max(...scores));
    text('#window-label',report.key_id + ' 号密钥 · ' + scores.length + ' 个窗口');
    text('#windows',scores.length <= 3 ? scores.map(x => percent(x) + '%').join('  /  ') : '第 ' + (best+1) + ' 个窗口最高');
  }
  function render() {
    while (players.length) players.pop().close();
    const state = states[page], result = state.result, ready = !!result && !state.task;
    const spec = page === 'transform' ? {...definitions.transform,...transformSpec(state)} : definitions[page];
    document.title = spec.title + ' · MaskMark';
    for (const a of $$('nav a')) {
      if (a.hash === '#' + page) a.setAttribute('aria-current','page');
      else a.removeAttribute('aria-current');
    }
    text('#heading',spec.title); text('#tip',spec.tip); text('#output-heading',spec.out);
    show('#selected',!!state.input); show('#drop',!state.input);
    $('.grid').classList.toggle('channel',page === 'transform');
    show('#key-control',page !== 'transform'); show('#transform-control',page === 'transform'); show('#threshold-control',page === 'detect');
    $('#key-id').value = String(state.key);
    show('#features',page === 'embed');
    if (page === 'transform') renderTransform(state);
    else { show('#plan',false); show('#experiment-result',false); show('#history',false); }
    $('#threshold').value = state.threshold;
    $('#threshold').disabled = page !== 'detect';
    previousInputs = [];
    const choices = [ [states.embed.input?.key != null || states.embed.input?.plan != null ? '加印页输入' : '原始音频',states.embed.input], ['带印音频',states.embed.result?.clip],
      ['变换页输出',states.transform.result?.clip], ['变换页输入',states.transform.input], ['检测页输入',states.detect.input] ];
    const source = $('#source');
    source.replaceChildren(new Option('选择本次音频',''));
    source.options[0].disabled = true;
    for (const [name,clip] of choices) {
      if (!clip || clip === state.input || previousInputs.includes(clip)) continue;
      source.add(new Option(name + ' · ' + clip.file.name, String(previousInputs.push(clip) - 1)));
    }
    show('#source-label',previousInputs.length > 0);
    if (state.input) {
      text('#input-name',state.input.file.name);
      $('#input-name').title = state.input.file.name;
      player('#input-player',state.input,'输入音频');
    }
    for (const element of $$('#form button, #form select, #form input')) {
      element.disabled = !!state.task || (element.id === 'threshold' && page !== 'detect');
    }
    $('#reset').disabled = Object.values(states).some(s => s.task);
    hints(); warn(state.warning);
    show('#empty',!ready); show('#generated',ready && page !== 'detect');
    show('#report',ready && page === 'detect'); show('#save',ready); show('.next',ready);
    const adding = page === 'transform' && canAppend(state) && !state.task;
    show('#append',adding);
    text('#append span',state.condition === 'random' ? '随机追加一种' : '追加变换');
    icon('#append',state.condition === 'random' ? 'shuffle' : 'plus');
    $('.apply-row').classList.toggle('split',adding);
    show('#quick-random',ready && page === 'embed');
    icon('#apply',adding ? 'refresh' : state.condition === 'random' && state.mode === 'experiment' ? 'shuffle' : spec.icon);
    text('#apply span',state.task || spec.action);
    text('#waiting',state.task || spec.wait);
    text('#next-tip',state.task ? '正在本机处理，请稍候…' : spec.next);
    if (!ready) return;
    text('#save span',page === 'detect' ? '下载报告' : '下载音频');
    if (page === 'detect') renderReport(result.report);
    else {
      text('#output-name',result.clip.file.name);
      player('#output-player',result.clip,'输出音频');
      if (page === 'transform' && result.plan.mode === 'experiment') {
        const passthrough = result.plan.condition === 'clean';
        const codec = ['mp3','ogg'].includes(result.plan.condition);
        text('#output-player .description',passthrough ? '与输入相同' : codec ? '解码后音频 · WAV' : '变换后音频 · WAV');
        if (result.clip.plan.steps) $('#steps').scrollTop = $('#steps').scrollHeight;
      }
      const list = $('#features');
      list.replaceChildren();
      for (const [term,desc] of result.metrics || []) {
        const div = document.createElement('div');
        const dt = document.createElement('dt'), dd = document.createElement('dd');
        dt.textContent = term; dd.textContent = desc;
        div.append(dt,dd); list.append(div);
      }
    }
    text('.onward span',spec.buttons[0]); text('.secondary',spec.buttons[1]);
  }
  async function run(label, action) {
    const id = page, state = states[id];
    if (state.task) return;
    state.task = label; state.warning = ''; render();
    try {
      await action(state,id);
    } catch (error) { state.warning = error.message || '处理失败，请重试。'; }
    finally {
      state.task = null;
      if (page === id) {
        render();
        if (!state.warning && state.result) {
          text('#message',id === 'detect' ? $('#answer').textContent : id === 'transform'
            ? (state.mode === 'training' ? $('#decision').textContent + '。' : '') + state.result.clip.description : definitions[id].out + '已生成');
          if (matchMedia('(max-width:919px)').matches) $('.output').scrollIntoView({block:'center'});
        }
      } else $('#reset').disabled = Object.values(states).some(s => s.task);
    }
  }
  async function readFile(file, name) {
    if (!file) return;
    return run('正在读取音频',async state => {
      const samples = await dsp.decode(file);
      setInput(state, {file, samples, description:name || '本地文件'});
    });
  }
  async function model(clip, id, key, threshold) {
    const params = {mode:id,key_id:key,threshold,attack_type:'none'};
    const body = new FormData();
    body.append('audio',clip.file); body.append('method_id',method);
    body.append('parameters',JSON.stringify(params));
    const signal = AbortSignal.timeout(120000);
    try {
      const response = await fetch(api + '/process',{method:'POST',body,signal});
      if (!response.ok) throw Error(response.status === 413 ? '音频过大，请缩短录音。' : '模型未能处理这段音频，请检查文件或本地服务。');
      const data = await response.json();
      async function artifact(kind) {
        const item = data.artifacts.find(a => a.kind === kind);
        if (!item) throw Error('模型没有返回所需文件。');
        const url = new URL(item.url, api);
        if (url.origin !== api) throw Error('结果地址与本机服务不符。');
        const response = kind === 'audio' ? await loadWave(url,signal) : await fetch(url,{signal});
        if (!response.ok) throw Error('结果文件不可用，请重新运行。');
        return response;
      }
      const report = await (await artifact('json')).json();
      if (!report.checkpoint_loaded || report.mode !== id || report.key_id !== key || report.attack_type !== 'none') {
        throw Error('模型未加载训练权重或报告与当前任务不符，请检查本机服务。');
      }
      if (id === 'detect') {
        if (!report.window_scores?.length || !Number.isFinite(report.score) ||
            report.score !== Math.max(...report.window_scores) || report.threshold !== threshold ||
            report.detected !== (report.score >= threshold)) throw Error('返回的检测数据不完整。');
        // /process performs no additional attacks. Keep the input's prior transforms in a separate field.
        return {clip,report:clip.plan ? {...report,input_transform:clip.plan} : report};
      }
      const file = new File([await (await artifact('audio')).blob()],'带印语音_密钥' + key + '.wav',{type:'audio/wav'});
      const samples = await dsp.decode(file);
      return {clip:{file,samples,key,description:'带印语音 · ' + key + ' 号密钥'}, report,
        metrics:[['密钥编号',key + ' 号'],['水印长度','512 位'],['嵌入信噪比',report.snr_db.toFixed(2) + ' dB']]};
    } catch (error) {
      if (error.name === 'TimeoutError') throw Error('处理超时，请换一段短语音重试。');
      if (error instanceof TypeError) { void health(); throw Error('无法取得本机推理结果，请检查启动窗口并重试。'); }
      throw error;
    }
  }
  async function transform(clip, mode, selected) {
    const random = mode === 'experiment' && selected === 'random';
    const condition = random ? dsp.randomCondition() : selected;
    const body = new FormData();
    body.append('mode',mode);
    if (mode === 'experiment') body.append('condition',condition);
    body.append('audio',clip.file);
    let response;
    try {
      response = await fetch(api + '/studio/transform',{method:'POST',body,signal:AbortSignal.timeout(120000)});
    } catch (error) {
      void health();
      throw Error(error.name === 'TimeoutError' ? '变换超时，请换一段较短的音频。' : '本机变换服务未连接，请重新运行“启动水印演示.cmd”。');
    }
    if (response.status === 404 || response.status === 405) {
      throw Error('当前服务不支持音频变换。请先关闭旧版服务，再运行新版“启动水印演示.cmd”。');
    }
    if (!response.ok) {
      const problem = await response.json().catch(() => ({}));
      throw Error(problem.error || problem.detail || '变换失败，请检查输入音频。');
    }
    const details = JSON.parse(response.headers.get('X-MaskMark-Plan'));
    const plan = mode === 'experiment' ? dsp.validateExperiment(details,condition) : dsp.validatePlan(details);
    if (random) plan.random = true;
    if (!plan.applied.length) {
      // A bypass retains the source bytes and any transformations already present on the input.
      const description = mode === 'experiment' ? '无变换对照 · 保持原样' : '本轮未变换 · 保持原样';
      return {plan,clip:{...clip,plan:dsp.combinePlans(clip.plan,plan),description}};
    }
    const blob = await response.blob();
    const samples = await dsp.decode(blob,true);
    if (mode === 'experiment' && condition === 'stretch') {
      plan.durationRatio = Number((samples.length / clip.samples.length).toFixed(1));
    }
    const full = dsp.combinePlans(clip.plan,plan);
    const names = full.applied.map(name => dsp.conditions[name]);
    const stem = names.length <= 3 ? names.join('_') : names.length + '步变换_最后一步_' + names.at(-1);
    const filename = stem + (clip.key != null ? '_密钥'+clip.key : '') + '.wav';
    const file = new File([blob],filename,{type:'audio/wav'});
    const codec = mode === 'experiment' && ['mp3','ogg'].includes(condition);
    const description = names.length === 1 && codec ? names[0] + ' · ' + conditions[condition][1] : names.join(' → ');
    return {plan,clip:{file,samples,key:clip.key,plan:full,description}};
  }
  function applyTransform(append) {
    const state = states.transform;
    if (page !== 'transform' || !state.input || state.task || (append && !canAppend(state))) return;
    const input = append ? state.result.clip : state.input;
    // Commit only after decoding and checking the new output. On error the old clip remains playable.
    return run(transformSpec(state).busy,async () => {
      state.result = await transform(input,state.mode,state.condition);
    });
  }
  $('#append').onclick = () => applyTransform(true);
  $('#quick-random').onclick = () => {
    const state = states.transform;
    if (state.task) return warn('变换页还有任务正在运行，请稍后再试。');
    setInput(state,states.embed.result.clip);
    state.mode = 'experiment';
    state.condition = 'random';
    history.pushState(null,'','#transform');
    navigate('transform');
    applyTransform(false);
  };
  $('#form').onsubmit = event => {
    event.preventDefault();
    if ($('#apply').disabled) return;
    if (page === 'transform') return applyTransform(false);
    states[page].result = null;
    run(definitions[page].busy, async (state,id) => {
      if (!(await health())) throw Error('请连接已加载权重的模型后再试。');
      state.result = await model(state.input,id,state.key,Number(state.threshold));
    });
  };
  $('#example').onclick = () => run('正在载入示例',async state => {
    let response;
    try { response = sample.startsWith('data:audio/wav') ? await fetch(sample) : await loadWave(sample,AbortSignal.timeout(7000)); } catch {}
    if (!response?.ok) throw Error('示例未载入，请运行“启动水印演示.cmd”或手动选择音频。');
    const file = new File([await response.blob()],'原始语音_p225.wav',{type:'audio/wav'});
    setInput(state,{file,samples:await dsp.decode(file),description:'VCTK · p225'});
  });
  $('#drop').onclick = $('#change').onclick = () => $('#file-picker').click();
  $('#file-picker').onchange = event => { const f=event.target.files[0];event.target.value='';readFile(f); };
  $('#remove').onclick = () => {setInput(states[page],null);render();};
  ['dragover','drop'].forEach(name => window.addEventListener(name, e => e.preventDefault()));
  const zone = $('#drop-zone');
  zone.ondragover = () => zone.classList.add('drag');
  zone.ondragleave = () => zone.classList.remove('drag');
  zone.ondrop = event => {zone.classList.remove('drag');readFile(event.dataTransfer.files[0]);};
  $('#source').onchange = e => {setInput(states[page],previousInputs[Number(e.target.value)]);render();};
  function adjust(name,value) {
    const s = states[page];
    s[name] = value;
    if (s.result) { s.result = null; render(); }
    else { warn(''); hints(); }
  }
  $('#key-id').onchange = e => adjust('key',Number(e.target.value));
  $('#random-key').onclick = () => {
    const sel = $('#key-id');
    sel.value = String((states[page].key + 1 + Math.floor(63 * Math.random())) % 64);
    adjust('key',Number(sel.value));
  };
  $('#threshold').oninput = e => adjust('threshold',e.target.value);
  $('.onward').onclick = () => send(definitions[page].route[0]);
  $('.secondary').onclick = () => send(definitions[page].route[1]);
  $('#save').onclick = () => {
    const result = states[page].result;
    const file = page === 'detect' ? new File([JSON.stringify(result.report,null,2)],'水印检测报告_密钥'+result.report.key_id+'.json',{type:'application/json'}) : result.clip.file;
    const link = document.createElement('a');
    link.href = URL.createObjectURL(file); link.download = file.name; link.click();
    setTimeout(() => URL.revokeObjectURL(link.href),30000);
  };
  $('#reset').onclick = () => {stopPlayback();$('#confirm').returnValue='';$('#confirm').showModal();};
  $('#confirm').onclose = () => {if ($('#confirm').returnValue === 'ok') {states=fresh();navigate('embed');}};
  window.addEventListener('hashchange',() => navigate(location.hash.slice(1)));
  navigate(location.hash.slice(1));
  health();
})();
