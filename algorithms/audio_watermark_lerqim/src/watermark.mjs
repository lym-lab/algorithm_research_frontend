// Core watermarking: DWT -> DTMT -> energy QIM, plus the scale-invariant LER-QIM improvement.

import { dwtForward, dwtInverse, dtmtForward, dtmtInverse } from './transforms.mjs';
import { mlncmlKeystream, xorWithKeystream } from './mlncml.mjs';

export const PAPER_ALGORITHM = 'baseline';
export const IMPROVED_ALGORITHM = 'improved';

export const DEFAULT_OPTIONS = Object.freeze({
  algorithm: PAPER_ALGORITHM,
  frameLength: 512,
  levels: 4,
  delta: 0.20,
  logRatioStep: 0.45
});

function normalizeOptions(options = {}) {
  const o = { ...DEFAULT_OPTIONS, ...options };
  o.frameLength = Number(o.frameLength);
  o.levels = Number(o.levels);
  o.delta = Number(o.delta);
  o.logRatioStep = Number(o.logRatioStep);
  if (!['baseline', 'improved'].includes(o.algorithm)) throw new Error('未知算法: ' + o.algorithm);
  if (!Number.isInteger(o.frameLength) || o.frameLength < 32) throw new Error('frameLength 必须为不小于 32 的整数');
  if (o.frameLength % (2 ** o.levels) !== 0) throw new Error('frameLength 必须能被 2^levels 整除');
  const approxLen = o.frameLength / (2 ** o.levels);
  if (approxLen < 8 || approxLen > 96) throw new Error('DWT 后近似系数长度应在 8~96 之间，请调整帧长或层数');
  if (!(o.delta > 0)) throw new Error('delta 必须大于 0');
  if (!(o.logRatioStep > 0)) throw new Error('logRatioStep 必须大于 0');
  return o;
}

function analyzeFrame(frame, o) {
  const dwt = dwtForward(frame, o.levels);
  return { dwt, moments: dtmtForward(dwt.approx) };
}

function synthesizeFrame(dwt, moments, o) {
  return dwtInverse({ approx: dtmtInverse(moments), details: dwt.details });
}

export function embedFrameBaseline(frame, bit, options = {}) {
  const o = normalizeOptions({ ...options, algorithm: 'baseline' });
  const { dwt, moments } = analyzeFrame(frame, o);
  let energy = 0;
  for (let k = 0; k < moments.length; k++) energy += moments[k] * moments[k];
  energy = Math.sqrt(energy);
  const q = Math.floor(energy / o.delta);
  const target = (q + (bit ? 0.75 : 0.25)) * o.delta;
  const outMoments = new Float64Array(moments.length);
  if (energy < 1e-10) {
    // A silent frame has no direction to rescale; place a small low-order moment.
    outMoments[0] = target;
  } else {
    const scale = target / energy;
    for (let k = 0; k < moments.length; k++) outMoments[k] = moments[k] * scale;
  }
  return synthesizeFrame(dwt, outMoments, o);
}

export function extractFrameBaseline(frame, options = {}) {
  const o = normalizeOptions({ ...options, algorithm: 'baseline' });
  const { moments } = analyzeFrame(frame, o);
  let energy = 0;
  for (let k = 0; k < moments.length; k++) energy += moments[k] * moments[k];
  energy = Math.sqrt(energy);
  const remainder = energy - Math.floor(energy / o.delta) * o.delta;
  return remainder >= o.delta / 2 ? 1 : 0;
}

function groupEnergies(moments) {
  let even = 0, odd = 0;
  for (let k = 0; k < moments.length; k++) {
    if (k & 1) odd += moments[k] * moments[k];
    else even += moments[k] * moments[k];
  }
  return { even, odd };
}

export function embedFrameImproved(frame, bit, options = {}) {
  const o = normalizeOptions({ ...options, algorithm: 'improved' });
  const { dwt, moments } = analyzeFrame(frame, o);
  let { even, odd } = groupEnergies(moments);
  // Stabilize nearly silent frames so that the scale-invariant ratio is well-defined.
  if (even < 1e-14) { moments[0] += 0.03; even += 0.0009; }
  if (odd < 1e-14) { moments[1] += 0.03; odd += 0.0009; }
  ({ even, odd } = groupEnergies(moments));
  const logRatio = 0.5 * Math.log(even / odd); // equal to ln(norm_even / norm_odd)
  const bin = Math.floor(logRatio / o.logRatioStep);
  const targetLogRatio = (bin + (bit ? 0.75 : 0.25)) * o.logRatioStep;
  const desiredEnergyRatio = Math.exp(2 * targetLogRatio); // even / odd
  const total = even + odd;
  const targetEven = total * desiredEnergyRatio / (1 + desiredEnergyRatio);
  const targetOdd = total - targetEven;
  const scaleEven = Math.sqrt(targetEven / even);
  const scaleOdd = Math.sqrt(targetOdd / odd);
  for (let k = 0; k < moments.length; k++) moments[k] *= (k & 1) ? scaleOdd : scaleEven;
  return synthesizeFrame(dwt, moments, o);
}

export function extractFrameImproved(frame, options = {}) {
  const o = normalizeOptions({ ...options, algorithm: 'improved' });
  const { moments } = analyzeFrame(frame, o);
  const { even, odd } = groupEnergies(moments);
  if (even <= 1e-30 || odd <= 1e-30) return 0;
  const logRatio = 0.5 * Math.log(even / odd);
  const remainder = logRatio - Math.floor(logRatio / o.logRatioStep) * o.logRatioStep;
  return remainder >= o.logRatioStep / 2 ? 1 : 0;
}

export function embedBits(samples, bits, options = {}) {
  const o = normalizeOptions(options);
  const frameCount = Math.min(bits.length, Math.floor(samples.length / o.frameLength));
  const out = Float64Array.from(samples);
  const frame = new Float64Array(o.frameLength);
  for (let f = 0; f < frameCount; f++) {
    const start = f * o.frameLength;
    for (let i = 0; i < o.frameLength; i++) frame[i] = samples[start + i];
    const watermarked = o.algorithm === 'improved'
      ? embedFrameImproved(frame, bits[f] & 1, o)
      : embedFrameBaseline(frame, bits[f] & 1, o);
    for (let i = 0; i < o.frameLength; i++) {
      let v = watermarked[i];
      if (v > 1) v = 1; else if (v < -1) v = -1;
      out[start + i] = v;
    }
  }
  return out;
}

export function extractBits(samples, frameCount, options = {}) {
  const o = normalizeOptions(options);
  const available = Math.floor(samples.length / o.frameLength);
  const count = Math.min(frameCount, available);
  const bits = new Uint8Array(count);
  const frame = new Float64Array(o.frameLength);
  for (let f = 0; f < count; f++) {
    const start = f * o.frameLength;
    for (let i = 0; i < o.frameLength; i++) frame[i] = samples[start + i];
    bits[f] = o.algorithm === 'improved'
      ? extractFrameImproved(frame, o)
      : extractFrameBaseline(frame, o);
  }
  return bits;
}

export function capacityInfo(samples, options = {}) {
  const o = normalizeOptions(options);
  const frames = Math.floor(samples.length / o.frameLength);
  const overheadBits = 32; // 16-bit UTF-8 byte length + CRC-16
  return {
    frames,
    maxTextBytes: Math.max(0, Math.floor((frames - overheadBits) / 8)),
    bitsPerFrame: 1
  };
}

export function crc16(bytes) {
  let crc = 0xffff;
  for (let i = 0; i < bytes.length; i++) {
    crc ^= bytes[i] << 8;
    for (let b = 0; b < 8; b++) crc = (crc & 0x8000) ? ((crc << 1) ^ 0x1021) & 0xffff : (crc << 1) & 0xffff;
  }
  return crc & 0xffff;
}

function bytesToBits(bytes) {
  const bits = new Uint8Array(bytes.length * 8);
  for (let i = 0; i < bytes.length; i++) for (let b = 0; b < 8; b++) bits[i * 8 + b] = (bytes[i] >> (7 - b)) & 1;
  return bits;
}

function bitsToBytes(bits) {
  const out = new Uint8Array(Math.floor(bits.length / 8));
  for (let i = 0; i < out.length; i++) {
    let v = 0;
    for (let b = 0; b < 8; b++) v = (v << 1) | (bits[i * 8 + b] & 1);
    out[i] = v;
  }
  return out;
}

export function buildPayloadBits(text, capacityBits, key = '') {
  const data = new TextEncoder().encode(String(text));
  const used = 16 + data.length * 8 + 16;
  if (used > capacityBits) {
    throw new Error('水印文本过长：需要 ' + used + ' bit，当前容量仅 ' + capacityBits + ' bit（约 ' + Math.max(0, Math.floor((capacityBits - 32) / 8)) + ' 字节）');
  }
  const crc = crc16(data);
  const raw = new Uint8Array(capacityBits);
  const header = [];
  for (let b = 15; b >= 0; b--) header.push((data.length >> b) & 1);
  raw.set(header, 0);
  raw.set(bytesToBits(data), 16);
  const crcBits = [];
  for (let b = 15; b >= 0; b--) crcBits.push((crc >> b) & 1);
  raw.set(crcBits, 16 + data.length * 8);
  if (capacityBits > used) {
    const pad = mlncmlKeystream(String(key) + '|padding', capacityBits - used);
    raw.set(pad, used);
  }
  return raw;
}

export function parsePayloadBits(bits) {
  if (bits.length < 32) return { valid: false, reason: '容量不足', text: '' };
  let length = 0;
  for (let b = 0; b < 16; b++) length = (length << 1) | (bits[b] & 1);
  const maxBytes = Math.floor((bits.length - 32) / 8);
  if (length > maxBytes) return { valid: false, reason: '长度字段校验失败', text: '', length };
  const dataBits = bits.slice(16, 16 + length * 8);
  const data = bitsToBytes(dataBits);
  let expected = 0;
  for (let b = 0; b < 16; b++) expected = (expected << 1) | (bits[16 + length * 8 + b] & 1);
  const actual = crc16(data);
  if (actual !== expected) return { valid: false, reason: 'CRC-16 校验失败', text: '', length, expected, actual };
  const text = new TextDecoder('utf-8', { fatal: false }).decode(data);
  return { valid: true, reason: 'CRC-16 通过', text, length, expected, actual };
}

export function protectSamples(samples, text, key = 'audio-secret', options = {}) {
  const o = normalizeOptions(options);
  const frameCount = Math.floor(samples.length / o.frameLength);
  const rawBits = buildPayloadBits(text, frameCount, key);
  const encryptedBits = xorWithKeystream(rawBits, key, 'watermark-encryption');
  const watermarked = embedBits(samples, encryptedBits, o);
  return { samples: watermarked, frameCount, capacityBits: frameCount, rawBits, encryptedBits, options: o };
}

export function extractFromSamples(samples, key = 'audio-secret', options = {}, expectedFrameCount = null) {
  const o = normalizeOptions(options);
  const frames = expectedFrameCount == null ? Math.floor(samples.length / o.frameLength) : Math.min(expectedFrameCount, Math.floor(samples.length / o.frameLength));
  const extractedEncrypted = extractBits(samples, frames, o);
  const decrypted = xorWithKeystream(extractedEncrypted, key, 'watermark-encryption');
  const parsed = parsePayloadBits(decrypted);
  return { ...parsed, frameCount: frames, extractedEncrypted, decrypted };
}

export function berBits(a, b) {
  const n = Math.min(a.length, b.length);
  if (!n) return 1;
  let errors = 0;
  for (let i = 0; i < n; i++) errors += (a[i] & 1) ^ (b[i] & 1);
  return errors / n;
}

export function randomBits(length, seed = 1) {
  let state = (seed >>> 0) || 1;
  const bits = new Uint8Array(length);
  for (let i = 0; i < length; i++) {
    state ^= state << 13; state ^= state >>> 17; state ^= state << 5; state >>>= 0;
    bits[i] = state & 1;
  }
  return bits;
}
