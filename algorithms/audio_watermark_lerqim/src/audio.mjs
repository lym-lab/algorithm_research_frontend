// Pure-Node audio I/O and analysis helpers. No external dependencies.

function asUint8(input) {
  if (input instanceof Uint8Array) return input;
  if (input instanceof ArrayBuffer || Object.prototype.toString.call(input) === '[object ArrayBuffer]') return new Uint8Array(input);
  if (ArrayBuffer.isView(input)) return new Uint8Array(input.buffer, input.byteOffset || 0, input.byteLength);
  if (input && input.buffer && input.byteLength != null) return new Uint8Array(input.buffer, input.byteOffset || 0, input.byteLength);
  throw new TypeError('Expected Buffer, Uint8Array, or ArrayBuffer');
}

function textAt(bytes, offset, length) {
  let s = '';
  for (let i = 0; i < length; i++) s += String.fromCharCode(bytes[offset + i]);
  return s;
}

function clamp(v, lo = -1, hi = 1) {
  return Math.max(lo, Math.min(hi, v));
}

export function decodeWav(input) {
  const bytes = asUint8(input);
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  if (textAt(bytes, 0, 4) !== 'RIFF' || textAt(bytes, 8, 4) !== 'WAVE') {
    throw new Error('仅支持标准 RIFF/WAVE PCM 文件');
  }
  let offset = 12;
  let fmt = null;
  let dataOffset = -1;
  let dataLength = 0;
  while (offset + 8 <= bytes.length) {
    const id = textAt(bytes, offset, 4);
    const size = view.getUint32(offset + 4, true);
    const body = offset + 8;
    if (id === 'fmt ') {
      let formatTag = view.getUint16(body, true);
      const channels = view.getUint16(body + 2, true);
      const sampleRate = view.getUint32(body + 4, true);
      const byteRate = view.getUint32(body + 8, true);
      const blockAlign = view.getUint16(body + 12, true);
      const bitsPerSample = view.getUint16(body + 14, true);
      if (formatTag === 0xfffe && size >= 40) formatTag = view.getUint16(body + 24, true);
      fmt = { formatTag, channels, sampleRate, byteRate, blockAlign, bitsPerSample };
    } else if (id === 'data') {
      dataOffset = body;
      dataLength = Math.min(size, bytes.length - body);
    }
    offset = body + size + (size & 1);
  }
  if (!fmt || dataOffset < 0) throw new Error('WAV 缺少 fmt 或 data 块');
  if (fmt.channels < 1) throw new Error('WAV 声道数无效');
  if (![1, 3].includes(fmt.formatTag)) throw new Error('仅支持整数 PCM 或 IEEE float WAV');
  const bytesPerSample = fmt.bitsPerSample / 8;
  if (bytesPerSample !== 1 && bytesPerSample !== 2 && bytesPerSample !== 3 && bytesPerSample !== 4) {
    throw new Error('不支持的 WAV 位深: ' + fmt.bitsPerSample);
  }
  const frameCount = Math.floor(dataLength / (bytesPerSample * fmt.channels));
  const samples = new Float64Array(frameCount);
  let p = dataOffset;
  for (let i = 0; i < frameCount; i++) {
    let sum = 0;
    for (let c = 0; c < fmt.channels; c++) {
      let v = 0;
      if (fmt.formatTag === 3 && fmt.bitsPerSample === 32) {
        v = view.getFloat32(p, true);
      } else if (fmt.bitsPerSample === 8) {
        v = (view.getUint8(p) - 128) / 128;
      } else if (fmt.bitsPerSample === 16) {
        v = view.getInt16(p, true) / 32768;
      } else if (fmt.bitsPerSample === 24) {
        let x = view.getUint8(p) | (view.getUint8(p + 1) << 8) | (view.getUint8(p + 2) << 16);
        if (x & 0x800000) x |= 0xff000000;
        v = x / 8388608;
      } else if (fmt.bitsPerSample === 32) {
        v = view.getInt32(p, true) / 2147483648;
      }
      sum += v;
      p += bytesPerSample;
    }
    samples[i] = sum / fmt.channels;
  }
  return {
    sampleRate: fmt.sampleRate,
    channels: fmt.channels,
    bitsPerSample: fmt.bitsPerSample,
    formatTag: fmt.formatTag,
    duration: frameCount / fmt.sampleRate,
    samples
  };
}

export function encodeWav(samples, sampleRate, bitDepth = 16) {
  if (![8, 16, 24, 32].includes(bitDepth)) throw new Error('bitDepth must be 8, 16, 24, or 32');
  const bytesPerSample = bitDepth / 8;
  const dataLength = samples.length * bytesPerSample;
  const out = new Uint8Array(44 + dataLength);
  const view = new DataView(out.buffer);
  const writeText = (off, s) => { for (let i = 0; i < s.length; i++) out[off + i] = s.charCodeAt(i); };
  writeText(0, 'RIFF'); view.setUint32(4, 36 + dataLength, true); writeText(8, 'WAVE');
  writeText(12, 'fmt '); view.setUint32(16, 16, true); view.setUint16(20, 1, true);
  view.setUint16(22, 1, true); view.setUint32(24, sampleRate, true);
  view.setUint32(28, sampleRate * bytesPerSample, true); view.setUint16(32, bytesPerSample, true);
  view.setUint16(34, bitDepth, true); writeText(36, 'data'); view.setUint32(40, dataLength, true);
  let p = 44;
  const maxPos = bitDepth === 8 ? 127 : (2 ** (bitDepth - 1)) - 1;
  const minNeg = bitDepth === 8 ? -128 : -(2 ** (bitDepth - 1));
  for (let i = 0; i < samples.length; i++) {
    const q = Math.max(minNeg, Math.min(maxPos, Math.round(clamp(samples[i]) * maxPos)));
    if (bitDepth === 8) view.setUint8(p, q + 128);
    else if (bitDepth === 16) view.setInt16(p, q, true);
    else if (bitDepth === 24) {
      view.setUint8(p, q & 0xff); view.setUint8(p + 1, (q >> 8) & 0xff); view.setUint8(p + 2, (q >> 16) & 0xff);
    } else view.setInt32(p, q, true);
    p += bytesPerSample;
  }
  return out;
}

export function quantizePcm16(samples) {
  const out = new Float64Array(samples.length);
  for (let i = 0; i < samples.length; i++) out[i] = Math.round(clamp(samples[i]) * 32767) / 32768;
  return out;
}

export function resampleLinear(samples, srcRate, dstRate) {
  if (srcRate === dstRate) return Float64Array.from(samples);
  const outLen = Math.max(1, Math.round(samples.length * dstRate / srcRate));
  const out = new Float64Array(outLen);
  if (samples.length === 1) return out.fill(samples[0]);
  const scale = (samples.length - 1) / Math.max(1, outLen - 1);
  for (let i = 0; i < outLen; i++) {
    const pos = i * scale;
    const a = Math.floor(pos), b = Math.min(samples.length - 1, a + 1), t = pos - a;
    out[i] = samples[a] * (1 - t) + samples[b] * t;
  }
  return out;
}

export function normalizePeak(samples, targetPeak = 0.95) {
  let peak = 0;
  for (let i = 0; i < samples.length; i++) peak = Math.max(peak, Math.abs(samples[i]));
  if (peak < 1e-12) return Float64Array.from(samples);
  const g = targetPeak / peak;
  return Float64Array.from(samples, v => v * g);
}

export function rms(samples) {
  let s = 0;
  for (let i = 0; i < samples.length; i++) s += samples[i] * samples[i];
  return Math.sqrt(s / Math.max(1, samples.length));
}

export function db(value) {
  return 20 * Math.log10(Math.max(1e-15, value));
}

export function distortionMetrics(original, modified) {
  const n = Math.min(original.length, modified.length);
  let sig = 0, err = 0, peak = 0;
  for (let i = 0; i < n; i++) {
    sig += original[i] * original[i];
    const d = original[i] - modified[i];
    err += d * d;
    peak = Math.max(peak, Math.abs(original[i]), Math.abs(modified[i]));
  }
  const mse = err / Math.max(1, n);
  const rmsScale = Math.max(1e-12, peak || 1);
  return {
    mse,
    rmse: Math.sqrt(mse),
    snrDb: err < 1e-20 ? 99 : 10 * Math.log10(Math.max(1e-20, sig) / err),
    psnrDb: mse < 1e-20 ? 99 : 10 * Math.log10((rmsScale * rmsScale) / mse)
  };
}

export function fftMagnitude(realInput) {
  const n = realInput.length;
  if (n < 2 || (n & (n - 1)) !== 0) throw new Error('FFT length must be a power of two');
  const re = Float64Array.from(realInput), im = new Float64Array(n);
  let j = 0;
  for (let i = 1; i < n; i++) {
    let bit = n >> 1;
    for (; j & bit; bit >>= 1) j ^= bit;
    j ^= bit;
    if (i < j) { const t = re[i]; re[i] = re[j]; re[j] = t; }
  }
  for (let len = 2; len <= n; len <<= 1) {
    const ang = -2 * Math.PI / len, wlenRe = Math.cos(ang), wlenIm = Math.sin(ang);
    for (let i = 0; i < n; i += len) {
      let wr = 1, wi = 0;
      for (let k = 0; k < len / 2; k++) {
        const uR = re[i + k], uI = im[i + k];
        const vR = re[i + k + len / 2] * wr - im[i + k + len / 2] * wi;
        const vI = re[i + k + len / 2] * wi + im[i + k + len / 2] * wr;
        re[i + k] = uR + vR; im[i + k] = uI + vI;
        re[i + k + len / 2] = uR - vR; im[i + k + len / 2] = uI - vI;
        const nw = wr * wlenRe - wi * wlenIm; wi = wr * wlenIm + wi * wlenRe; wr = nw;
      }
    }
  }
  const mag = new Float64Array(n / 2);
  for (let k = 0; k < n / 2; k++) mag[k] = Math.hypot(re[k], im[k]);
  return mag;
}

export function averageSpectrum(samples, sampleRate, bins = 64, fftSize = 1024) {
  let size = 1;
  while (size * 2 <= fftSize && size * 2 <= samples.length) size *= 2;
  size = Math.max(64, size);
  const acc = new Float64Array(size / 2);
  const hop = Math.max(1, Math.floor((samples.length - size) / 24) || 1);
  let count = 0;
  for (let start = 0; start + size <= samples.length && count < 32; start += hop) {
    const frame = new Float64Array(size);
    for (let i = 0; i < size; i++) {
      const w = 0.5 - 0.5 * Math.cos(2 * Math.PI * i / (size - 1));
      frame[i] = samples[start + i] * w;
    }
    const mag = fftMagnitude(frame);
    for (let k = 0; k < mag.length; k++) acc[k] += mag[k] * mag[k];
    count++;
  }
  let max = 0;
  for (let k = 0; k < acc.length; k++) { acc[k] = Math.sqrt(acc[k] / Math.max(1, count)); max = Math.max(max, acc[k]); }
  const edges = [];
  for (let b = 0; b <= bins; b++) edges.push(Math.floor((b / bins) * acc.length));
  const values = new Array(bins).fill(0), frequencies = new Array(bins).fill(0);
  for (let b = 0; b < bins; b++) {
    const a = edges[b], z = Math.max(a + 1, edges[b + 1]);
    let s = 0, c = 0;
    for (let k = a; k < z && k < acc.length; k++) { s += acc[k]; c++; }
    values[b] = Number((20 * Math.log10(Math.max(1e-12, (s / Math.max(1, c)) / Math.max(1e-12, max)))).toFixed(2));
    frequencies[b] = Math.round((((a + z - 1) / 2) / size) * sampleRate);
  }
  return { frequencies, values };
}

export function waveformEnvelope(samples, bins = 240) {
  const mins = new Array(bins).fill(0), maxs = new Array(bins).fill(0), rmss = new Array(bins).fill(0);
  const step = samples.length / bins;
  for (let b = 0; b < bins; b++) {
    const a = Math.floor(b * step), z = Math.max(a + 1, Math.min(samples.length, Math.floor((b + 1) * step)));
    let mn = 0, mx = 0, s = 0;
    for (let i = a; i < z; i++) { mn = Math.min(mn, samples[i]); mx = Math.max(mx, samples[i]); s += samples[i] * samples[i]; }
    mins[b] = Number(mn.toFixed(4)); maxs[b] = Number(mx.toFixed(4)); rmss[b] = Number(Math.sqrt(s / Math.max(1, z - a)).toFixed(4));
  }
  return { min: mins, max: maxs, rms: rmss };
}

export function resampleRoundTrip(samples, sampleRate, factor = 0.5) {
  const lowRate = Math.max(1000, Math.round(sampleRate * factor));
  const low = resampleLinear(samples, sampleRate, lowRate);
  return resampleLinear(low, lowRate, sampleRate);
}
