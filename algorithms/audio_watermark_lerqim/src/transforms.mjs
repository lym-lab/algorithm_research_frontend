// Orthonormal 4-tap Daubechies-2 DWT and normalized 1-D Tchebichef moment transform.

export const D4_LOW = Object.freeze([0.4829629131445341, 0.8365163037378079, 0.2241438680420134, -0.1294095225512604]);
export const D4_HIGH = Object.freeze([-0.1294095225512604, -0.2241438680420134, 0.8365163037378079, -0.4829629131445341]);

function dwtStep(x) {
  const n = x.length;
  if (n < 8 || (n & 1)) throw new Error('DWT 输入长度必须为不小于 8 的偶数');
  const half = n / 2;
  const out = new Float64Array(n);
  for (let i = 0; i < half; i++) {
    let a = 0, d = 0;
    for (let j = 0; j < 4; j++) {
      const v = x[(2 * i + j) % n];
      a += D4_LOW[j] * v;
      d += D4_HIGH[j] * v;
    }
    out[i] = a;
    out[half + i] = d;
  }
  return out;
}

function idwtStep(packed) {
  const n = packed.length, half = n / 2;
  const out = new Float64Array(n);
  // The periodic QMF analysis matrix is orthogonal, so synthesis is its transpose.
  for (let i = 0; i < half; i++) {
    const a = packed[i], d = packed[half + i];
    for (let j = 0; j < 4; j++) {
      out[(2 * i + j) % n] += D4_LOW[j] * a + D4_HIGH[j] * d;
    }
  }
  return out;
}

export function dwtForward(samples, levels = 4) {
  if (!Number.isInteger(levels) || levels < 1) throw new Error('levels 必须为正整数');
  let current = Float64Array.from(samples);
  const details = [];
  for (let level = 0; level < levels; level++) {
    if (current.length < 8) throw new Error('帧长不足以执行 ' + levels + ' 级 DWT');
    const transformed = dwtStep(current);
    const half = transformed.length / 2;
    current = transformed.slice(0, half);
    details.push(transformed.slice(half));
  }
  return { approx: current, details };
}

export function dwtInverse(decomposition) {
  let current = Float64Array.from(decomposition.approx);
  const details = decomposition.details;
  for (let level = details.length - 1; level >= 0; level--) {
    const d = details[level];
    const n = current.length + d.length;
    const packed = new Float64Array(n);
    packed.set(current, 0);
    packed.set(d, current.length);
    current = idwtStep(packed);
  }
  return current;
}

const matrixCache = new Map();

export function dtmtMatrix(n) {
  if (!Number.isInteger(n) || n < 2) throw new Error('DTMT 长度必须为不小于 2 的整数');
  if (matrixCache.has(n)) return matrixCache.get(n);
  const rows = [];
  const normalize = (v) => {
    let sum = 0;
    for (let i = 0; i < n; i++) sum += v[i] * v[i];
    const inv = 1 / Math.sqrt(Math.max(sum, 1e-30));
    return Float64Array.from(v, x => x * inv);
  };
  const p0 = new Float64Array(n).fill(1);
  rows.push(normalize(p0));
  if (n > 1) {
    const t1 = Float64Array.from({ length: n }, (_, x) => (2 * x + 1 - n) / n);
    const p1 = Float64Array.from(t1);
    rows.push(normalize(p1));
    let prev2 = p0, prev = p1;
    for (let k = 2; k < n; k++) {
      const cur = new Float64Array(n);
      const c1 = (k - 1) * (1 - ((k - 1) * (k - 1)) / (n * n));
      for (let x = 0; x < n; x++) {
        cur[x] = ((2 * k - 1) * t1[x] * prev[x] - c1 * prev2[x]) / k;
      }
      // Modified Gram-Schmidt removes accumulated round-off for high orders.
      for (let r = 0; r < rows.length; r++) {
        let dot = 0;
        for (let x = 0; x < n; x++) dot += cur[x] * rows[r][x];
        for (let x = 0; x < n; x++) cur[x] -= dot * rows[r][x];
      }
      rows.push(normalize(cur));
      prev2 = prev;
      prev = cur;
    }
  }
  const matrix = Object.freeze(rows.map(r => Object.freeze(Array.from(r))));
  matrixCache.set(n, matrix);
  return matrix;
}

export function dtmtForward(vector) {
  const n = vector.length, matrix = dtmtMatrix(n);
  const out = new Float64Array(n);
  for (let k = 0; k < n; k++) {
    let s = 0;
    const row = matrix[k];
    for (let i = 0; i < n; i++) s += row[i] * vector[i];
    out[k] = s;
  }
  return out;
}

export function dtmtInverse(moments) {
  const n = moments.length, matrix = dtmtMatrix(n);
  const out = new Float64Array(n);
  for (let k = 0; k < n; k++) {
    const row = matrix[k], m = moments[k];
    for (let i = 0; i < n; i++) out[i] += row[i] * m;
  }
  return out;
}
