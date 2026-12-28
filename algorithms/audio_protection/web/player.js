// 一段音频可以同时有主波形和紧凑波形，二者复用同一解码与播放实例。
const $ = (selector, root = document) => root.querySelector(selector);

function timestamp(seconds) {
  const tenths = Math.max(0, Math.floor(seconds * 10 + 0.0001));
  const mm = String(Math.floor(tenths / 600)).padStart(2, '0');
  const ss = String(Math.floor(tenths / 10) % 60).padStart(2, '0');
  return mm + ':' + ss + '.' + tenths % 10;
}

function icon(button, id, label) {
  $('use', button).setAttribute('href', '#' + id);
  button.setAttribute('aria-label', label);
  button.title = label;
}

// 按真实音频各声道的峰值绘制包络。仅显示时归一化，上传文件不经过此处理。
function envelope(buffer) {
  const bins = new Float32Array(Math.min(buffer.length, 4000));
  for (let channel = 0; channel < buffer.numberOfChannels; channel++) {
    const samples = buffer.getChannelData(channel);
    for (let i = 0; i < samples.length; i++) {
      const j = Math.floor(i * bins.length / samples.length);
      bins[j] = Math.max(bins[j], Math.abs(samples[i]));
    }
  }
  const peak = Math.max(...bins) || 1;
  return bins.map(x => x / peak);
}

function draw(canvas, full, track, seconds) {
  const width = canvas.clientWidth;
  const height = canvas.clientHeight;
  if (!width || !height) return;
  const ratio = window.devicePixelRatio || 1;
  const w = Math.round(width * ratio);
  const h = Math.round(height * ratio);
  if (canvas.width !== w || canvas.height !== h) {
    canvas.width = w;
    canvas.height = h;
  }
  const ctx = canvas.getContext('2d');
  ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
  ctx.clearRect(0, 0, width, height);
  if (!track.peaks || !track.duration) return;
  const bottom = full ? height - 24 : height;
  const mid = Math.floor(bottom / 2);
  const progress = Math.min(1, seconds / track.duration);
  const cursor = Math.min(width - 1, Math.round(progress * width));
  if (full) {
    const intervals = width > 520 ? 6 : width > 340 ? 4 : 3;
    ctx.font = '12px Consolas, monospace';
    for (let j = 0; j <= intervals; j++) {
      const x = Math.min(width - 1, Math.round(width * j / intervals));
      ctx.fillStyle = '#29494a';
      ctx.fillRect(x, 8, 1, bottom - 16);
      ctx.fillStyle = '#abc5c0';
      ctx.textAlign = !j ? 'left' : j === intervals ? 'right' : 'center';
      const seconds = track.duration * j / intervals;
      ctx.fillText(seconds.toFixed(1) + 's', x, height - 5);
    }
  }
  ctx.fillStyle = full ? '#43625c' : '#c0d3ce';
  ctx.fillRect(0, mid, width, 1);
  const stride = full && width >= 460 ? 3 : 2;
  const bars = Math.floor(width / stride);
  const peaks = track.peaks;
  for (let i = 0; i < bars; i++) {
    let peak = 0;
    const start = Math.floor(i * peaks.length / bars);
    const end = Math.ceil((i + 1) * peaks.length / bars);
    for (let j = start; j < end; j++) peak = Math.max(peak, peaks[j]);
    const amplitude = Math.min(mid - 2, Math.round(peak * (mid - 2)));
    const x = i * stride;
    ctx.fillStyle = full
      ? (x < cursor ? '#f5fffa' : '#84f1bc')
      : (x < cursor ? '#0b5246' : '#30917e');
    ctx.fillRect(x, mid - amplitude, stride - 0.8, 2 * amplitude + 1);
  }
  ctx.fillStyle = full ? '#f9fffd' : '#174f45';
  ctx.fillRect(cursor, 2, 1.5, bottom - 3);
  if (full) {
    ctx.beginPath();
    ctx.moveTo(cursor - 5, 1);
    ctx.lineTo(cursor + 5, 1);
    ctx.lineTo(cursor, 8);
    ctx.fill();
  }
}

class Track {
  constructor(player, blob) {
    this.player = player;
    this.url = URL.createObjectURL(blob);
    this.audio = new Audio(this.url);
    this.audio.preload = 'metadata';
    this.duration = 0;
    this.peaks = null;
    this.views = [];
    this.controller = new AbortController();
    this.audio.addEventListener('ended', () => player.finish(this), { signal: this.controller.signal });
    this.audio.addEventListener('pause', () => player.paused(this), { signal: this.controller.signal });
    this.ready = this.decode(blob);
  }

  async decode(blob) {
    try {
      // 小体积的压缩文件也可能很长，优先用媒体头阻止超长文件整段解码。
      const seconds = await new Promise(resolve => {
        let timer;
        const done = () => {
          clearTimeout(timer);
          resolve(this.audio.duration);
        };
        if (this.audio.readyState >= 1) return done();
        this.audio.addEventListener('loadedmetadata', done, {once: true, signal: this.controller.signal});
        this.audio.addEventListener('error', done, {once: true, signal: this.controller.signal});
        this.controller.signal.addEventListener('abort', done, {once: true});
        timer = setTimeout(done, 1500);
      });
      if (this.controller.signal.aborted) return null;
      if (Number.isFinite(seconds) && seconds > 31) return {duration: seconds};
      // 离线解码不请求麦克风，不修改系统音量。
      const context = new OfflineAudioContext(1, 1, 24000);
      const buffer = await context.decodeAudioData(await blob.arrayBuffer());
      if (this.controller.signal.aborted) return null;
      this.peaks = envelope(buffer);
      this.duration = buffer.duration;
      return { duration: this.duration, channels: buffer.numberOfChannels };
    } catch {
      this.unavailable = true;
      return null;
    } finally {
      if (!this.controller.signal.aborted) this.player.update();
    }
  }

  attach(root, label, full = false) {
    const button = $('.play', root);
    const seek = $('.seek', root);
    const canvas = $('canvas', root);
    const controller = new AbortController();
    const { signal } = controller;
    const view = { button, seek, canvas, full, label, controller, root };
    this.views.push(view);
    seek.setAttribute('aria-label', label + '播放位置');
    seek.addEventListener('input', () => this.player.seek(Number(seek.value)), { signal });
    seek.addEventListener('keydown', e => {
      if (!['ArrowLeft', 'ArrowRight', 'ArrowUp', 'ArrowDown'].includes(e.key)) return;
      e.preventDefault();
      const step = ['ArrowRight', 'ArrowUp'].includes(e.key) ? 0.1 : -0.1;
      this.player.seek(Number(seek.value) + step);
    }, { signal });
    button.addEventListener('click', () => this.player.toggle(this), { signal });
    const observer = new ResizeObserver(() => draw(canvas, full, this, this.player.position));
    observer.observe(canvas);
    signal.addEventListener('abort', () => observer.disconnect(), { once: true });
    this.paint(this.player.position);
  }

  paint(position) {
    const seconds = Math.min(position, this.duration);
    const playing = this.player.active === this && !this.audio.paused;
    for (const view of this.views) {
      const { button, seek, canvas, full, root, label } = view;
      if (view.playing !== playing || view.duration !== this.duration || view.failed !== this.unavailable) {
        view.playing = playing;
        view.duration = this.duration;
        view.failed = this.unavailable;
        seek.max = this.duration || 1;
        button.disabled = seek.disabled = !this.duration;
        if (full) $('.rewind', root).disabled = !this.duration;
        button.classList.toggle('active', playing);
        icon(button, playing ? 'pause' : 'play', (playing ? '暂停' : '播放') + label);
        $('.end', root).textContent = timestamp(this.duration);
        $('.preview', root).textContent = this.unavailable ? '浏览器无法试听' : this.duration ? '' : '正在解析音频…';
      }
      const time = timestamp(seconds);
      if (view.lastTime !== time) {
        view.lastTime = time;
        $('.now', root).textContent = time;
        seek.setAttribute('aria-valuetext', time + '，共 ' + timestamp(this.duration));
      }
      seek.value = seconds;
      draw(canvas, full, this, seconds);
    }
  }

  detachMini() {
    this.views = this.views.filter(view => {
      if (!view.full) view.controller.abort();
      return view.full;
    });
  }

  dispose() {
    this.controller.abort();
    this.views.forEach(view => view.controller.abort());
    this.audio.pause();
    this.audio.removeAttribute('src');
    this.audio.load();
    URL.revokeObjectURL(this.url);
  }
}

export class Player {
  constructor(onError) {
    this.onError = onError;
    this.volume = Number($('#volumeLevel').value) / 100;
    this.muted = false;
    this.position = 0;
    this.outputs = [];
    this.active = null;
    $('.rewind').onclick = () => this.seek(0);
    $('.mute').onclick = () => {
      if (!this.volume) {
        this.volume = 0.85;
        $('#volumeLevel').value = 85;
        this.muted = false;
      } else this.muted = !this.muted;
      this.setVolume();
    };
    $('#volumeLevel').oninput = e => {
      this.volume = Number(e.target.value) / 100;
      this.muted = false;
      this.setVolume();
    };
  }

  setVolume() {
    const mute = this.muted || !this.volume;
    icon($('.mute'), mute ? 'mute' : 'volume', mute ? '取消静音' : '静音');
    if (this.active) {
      this.active.audio.muted = mute;
      this.active.audio.volume = this.volume;
    }
  }

  update() {
    this.input?.paint(this.position);
    this.outputs.forEach(track => track.paint(this.position));
  }

  seek(value) {
    this.position = Math.max(0, Math.min(value, this.input?.duration || 0));
    if (this.active) this.active.audio.currentTime = this.position;
    this.update();
  }

  paused(track) {
    if (this.active !== track) return;
    cancelAnimationFrame(this.frame);
    this.position = track.audio.currentTime;
    this.active = null;
    this.update();
  }

  finish(track) {
    if (this.active && this.active !== track) return;
    this.paused(track);
    this.seek(0);
  }

  stop() {
    if (!this.active) return;
    this.active.audio.pause();
    this.paused(this.active);
  }

  async toggle(track) {
    const alreadyPlaying = this.active === track;
    this.stop();
    if (alreadyPlaying) return;
    this.active = track;
    this.setVolume();
    try {
      track.audio.currentTime = this.position >= track.duration - 0.01 ? 0 : this.position;
      await track.audio.play();
      const tick = () => {
        if (this.active !== track || track.audio.paused) return;
        this.position = track.audio.currentTime;
        this.update();
        this.frame = requestAnimationFrame(tick);
      };
      if (this.active === track) {
        cancelAnimationFrame(this.frame);
        tick();
      }
    } catch (e) {
      if (this.active !== track) return;
      this.paused(track);
      this.onError('浏览器未能播放这段音频，请下载后使用本机播放器试听。');
    }
  }

  clearInput(message) {
    this.stop();
    this.clearOutputs();
    this.input?.dispose();
    this.input = null;
    this.position = 0;
    const root = $('#inputTrack');
    $('.preview', root).textContent = message;
    const canvas = $('canvas', root);
    canvas.getContext('2d').clearRect(0, 0, canvas.width, canvas.height);
    $('.now', root).textContent = $('.end', root).textContent = timestamp(0);
    $('.play', root).disabled = $('.rewind', root).disabled = $('.seek', root).disabled = true;
    icon($('.play', root), 'play', '播放输入音频');
  }

  setInput(file) {
    this.clearInput('');
    this.input = new Track(this, file);
    this.input.attach($('#inputTrack'), '输入音频', true);
    return this.input.ready;
  }

  addRow(label, name, blob) {
    const track = blob ? new Track(this, blob) : this.input;
    if (blob) this.outputs.push(track);
    const row = $('#miniTrack').content.firstElementChild.cloneNode(true);
    $('.trackName', row).textContent = label;
    const download = $('a', row);
    download.download = name;
    download.href = track.url;
    download.setAttribute('aria-label', '下载' + label);
    $('#tracks').append(row);
    track.attach(row, label);
  }

  clearOutputs() {
    if (this.active && this.active !== this.input) this.stop();
    this.input?.detachMini();
    this.outputs.forEach(track => track.dispose());
    this.outputs = [];
    $('#tracks').replaceChildren();
  }
}
