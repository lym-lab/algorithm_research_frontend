// Deterministic attack / channel simulation for robustness tests.

import { resampleRoundTrip } from './audio.mjs';

function clamp(v) { return Math.max(-1, Math.min(1, v)); }

export function applyGain(samples, factor) {
  return Float64Array.from(samples, v => v * factor);
}

export function addAwgn(samples, snrDb, seed = 2026) {
  let rms = 0;
  for (let i = 0; i < samples.length; i++) rms += samples[i] * samples[i];
  rms = Math.sqrt(rms / Math.max(1, samples.length));
  const sigma = rms / Math.max(1e-12, Math.pow(10, snrDb / 20));
  let state = seed >>> 0 || 1;
  const rand = () => { state ^= state << 13; state ^= state >>> 17; state ^= state << 5; state >>>= 0; return (state + 0.5) / 0x100000000; };
  const out = new Float64Array(samples.length);
  for (let i = 0; i < samples.length; i++) {
    const u1 = Math.max(1e-12, rand()), u2 = rand();
    const g = sigma * Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
    out[i] = samples[i] + g;
  }
  return out;
}

export function lowPassZeroPhase(samples, sampleRate, cutoffHz) {
  const fc = Math.max(20, Math.min(cutoffHz, sampleRate * 0.45));
  const alpha = 1 - Math.exp(-2 * Math.PI * fc / sampleRate);
  const forward = new Float64Array(samples.length);
  let y = 0;
  for (let i = 0; i < samples.length; i++) { y += alpha * (samples[i] - y); forward[i] = y; }
  const backward = new Float64Array(samples.length);
  y = 0;
  for (let i = samples.length - 1; i >= 0; i--) { y += alpha * (forward[i] - y); backward[i] = y; }
  return backward;
}

export function quantizeBits(samples, bits) {
  const max = (2 ** (bits - 1)) - 1;
  return Float64Array.from(samples, v => Math.round(clamp(v) * max) / max);
}

export function hardClip(samples) {
  return Float64Array.from(samples, clamp);
}

export function platformCompressionProxy(samples, sampleRate) {
  let out = resampleRoundTrip(samples, sampleRate, 0.5);
  out = lowPassZeroPhase(out, sampleRate, Math.min(4000, sampleRate * 0.28));
  out = quantizeBits(out, 8);
  // Many platforms apply loudness normalisation/gain; include a mild common gain.
  out = applyGain(out, 1.12);
  return hardClip(out);
}

export const ATTACKS = Object.freeze({
  none: { label: '无攻击', category: 'reference', run: s => Float64Array.from(s) },
  gain_0_5: { label: '音量缩放 ×0.5', category: 'gain', run: s => applyGain(s, 0.5) },
  gain_0_7: { label: '音量缩放 ×0.7', category: 'gain', run: s => applyGain(s, 0.7) },
  gain_0_85: { label: '音量缩放 ×0.85', category: 'gain', run: s => applyGain(s, 0.85) },
  gain_1_15: { label: '音量缩放 ×1.15', category: 'gain', run: s => applyGain(s, 1.15) },
  gain_1_3: { label: '音量缩放 ×1.3', category: 'gain', run: s => applyGain(s, 1.3) },
  gain_1_6: { label: '音量缩放 ×1.6', category: 'gain', run: s => applyGain(s, 1.6) },
  awgn_30: { label: '高斯噪声 30 dB', category: 'noise', run: s => addAwgn(s, 30) },
  awgn_20: { label: '高斯噪声 20 dB', category: 'noise', run: s => addAwgn(s, 20) },
  awgn_15: { label: '高斯噪声 15 dB', category: 'noise', run: s => addAwgn(s, 15) },
  quantize_8bit: { label: '8 bit 重量化', category: 'quantization', run: s => quantizeBits(s, 8) },
  resample_half: { label: '降采样 0.5× 再还原', category: 'resample', run: s => resampleRoundTrip(s, 16000, 0.5) },
  lowpass_4000: { label: '低通 4 kHz', category: 'filter', run: (s, sr) => lowPassZeroPhase(s, sr, 4000) },
  lowpass_2000: { label: '低通 2 kHz', category: 'filter', run: (s, sr) => lowPassZeroPhase(s, sr, 2000) },
  platform_proxy: { label: '平台二次压缩代理', category: 'composite', run: (s, sr) => platformCompressionProxy(s, sr) },
  crop_32: { label: '裁剪开头 32 样本', category: 'desync', run: s => Float64Array.from(s.subarray(32)) },
  crop_64: { label: '裁剪开头 64 样本', category: 'desync', run: s => Float64Array.from(s.subarray(64)) }
});

export function runAttack(name, samples, sampleRate) {
  const attack = ATTACKS[name];
  if (!attack) throw new Error('未知攻击: ' + name);
  return attack.run(samples, sampleRate);
}
