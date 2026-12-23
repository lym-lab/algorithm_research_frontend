'use strict';
// The studio and the model share a mono, 48 kHz time base. No browser plug-ins.
globalThis.MaskMarkAudio = (() => {
  const rate = 48000;
  const maxBytes = 25 * 1024 * 1024;

  async function decode(file, allowSilence = false) {
    if (!file.size) throw Error('文件为空，请选择一段可播放的语音。');
    if (file.size > maxBytes) throw Error('文件超过 25 MB，请选择较短的音频。');
    const context = new OfflineAudioContext(1, 1, rate);
    let audio;
    try { audio = await context.decodeAudioData(await file.arrayBuffer()); }
    catch { throw Error('浏览器无法解码这段音频，请换用有效的 WAV、MP3、FLAC 或 OGG 文件。'); }
    if (audio.length < 1024) throw Error('录音过短，建议选择至少 1 秒的语音。');
    const mono = new Float32Array(audio.length);
    for (let ch = 0; ch < audio.numberOfChannels; ch++) {
      const src = audio.getChannelData(ch);
      for (let i = 0; i < mono.length; i++) mono[i] += src[i] / audio.numberOfChannels;
    }
    if ((!allowSilence && !mono.some(v => Math.abs(v) > 1e-8)) || !mono.every(Number.isFinite)) {
      throw Error('未读到有效的声音信号，请更换录音。');
    }
    return mono;
  }

  // The local server returns the executed transform plan together with the audio bytes.
  const labels = Object.freeze({
    lowpass:'低通滤波', highpass:'高通滤波', noise:'添加噪声', dropout:'采样点丢失',
    reverb:'混响', pitch:'移调', speed:'变速', gate:'频谱门控'
  });
  // The training channel and evaluation suite share names, but use different parameters.
  const extra = {
    mp3:'MP3 压缩', ogg:'Ogg Vorbis 压缩', mulaw:'μ 律量化', compression:'动态范围压缩',
    phase:'随机相位偏移', clip:'削波', eq:'均衡', silence:'去静音', stretch:'时间伸缩'
  };
  const conditions = Object.freeze({...extra, ...labels, clean:'无变换'});
  const category = id => id === 'clean' ? '无变换对照' : Object.hasOwn(labels,id) ? '训练内变换' : '训练外变换';
  const randomPool = Object.keys(conditions).filter(id => id !== 'clean');
  function randomCondition(random = Math.random) {
    return randomPool[Math.floor(random() * randomPool.length)];
  }
  // Keep each server-confirmed step once. The history contains metadata only, never old WAVs.
  function combinePlans(previous, current) {
    if (!previous?.applied.length) return current;
    const steps = [...(previous.steps || [previous]), current];
    return {
      mode:steps.every(step => step.mode === 'experiment') ? 'experiment' : 'combined',
      applied:steps.flatMap(step => step.applied),
      steps
    };
  }
  function validateExperiment(plan, condition) {
    if (typeof condition !== 'string' || !Object.hasOwn(conditions,condition) ||
        plan?.mode !== 'experiment' || plan.condition !== condition || !Array.isArray(plan.applied) ||
        (condition === 'clean' ? plan.applied.length !== 0 :
          plan.applied.length !== 1 || plan.applied[0] !== condition)) {
      throw Error('服务返回的变换与所选实验条件不符，请重启新版“启动水印演示.cmd”。');
    }
    return plan;
  }
  function validatePlan(plan) {
    const c = plan?.candidates, a = plan?.applied;
    if (plan?.mode === 'experiment' || !Array.isArray(c) || c.length !== 3 || new Set(c).size !== 3 ||
        c.some(x => typeof x !== 'string' || !Object.hasOwn(labels,x)) ||
        !Array.isArray(a) || a.length > c.length ||
        a.some((x,i) => !c.includes(x) || (i && c.indexOf(x) <= c.indexOf(a[i-1])))) {
      throw Error('变换记录不完整，请重新抽取。');
    }
    return plan;
  }

  function envelope(samples, width) {
    const peaks = new Float32Array(width);
    const step = samples.length / width;
    let peak = 0;
    for (let i = 0; i < width; i++) {
      const end = Math.floor((i + 1) * step);
      for (let j = Math.floor(i * step); j < end; j++) {
        peaks[i] = Math.max(peaks[i], Math.abs(samples[j]));
      }
      peak = Math.max(peak, peaks[i]);
    }
    if (peak) for (let i = 0; i < width; i++) peaks[i] /= peak;
    return peaks;
  }
  return { rate, maxBytes, decode, labels, conditions, category, randomCondition, combinePlans, validatePlan, validateExperiment, envelope };
})();
