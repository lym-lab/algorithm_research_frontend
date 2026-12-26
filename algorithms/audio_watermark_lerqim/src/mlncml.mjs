// MLNCML-style mixed linear/nonlinear coupled map lattice keystream.
// The paper uses MLNCML for chaotic watermark encryption. Its proprietary parameter table is not
// publicly available, so this reproducible implementation derives all constants from the key.

import { createHash } from 'node:crypto';

const frac = x => x - Math.floor(x);
const TAU = Math.PI * 2;

function paramsFromKey(key) {
  const digest = createHash('sha256').update(String(key), 'utf8').digest();
  const u = i => digest.readUInt32LE((i * 4) % 28) / 0x100000000;
  const sites = 16;
  const x = new Float64Array(sites);
  for (let i = 0; i < sites; i++) x[i] = 0.08 + 0.84 * u(i);
  return {
    x,
    epsilon: 0.06 + 0.16 * u(8),
    mu: 3.72 + 0.27 * u(9),
    linearA: 0.83 + 0.14 * u(10),
    linearB: 0.11 + 0.27 * u(11),
    phase: 0.05 + 0.35 * u(12),
    sites
  };
}

function latticeStep(x, p, step) {
  const sites = p.sites;
  const mixed = new Float64Array(sites);
  for (let i = 0; i < sites; i++) {
    const v = x[i];
    const nonlinear = p.mu * v * (1 - v); // logistic nonlinear map
    const linear = frac(p.linearA * v + p.linearB * Math.sin(TAU * v + i * 0.61803398875) + p.phase * Math.sin(step * 0.017 + i));
    mixed[i] = frac(0.68 * nonlinear + 0.32 * linear);
  }
  for (let i = 0; i < sites; i++) {
    const left = mixed[(i + sites - 1) % sites];
    const right = mixed[(i + 1) % sites];
    x[i] = frac((1 - p.epsilon) * mixed[i] + p.epsilon * 0.25 * (left + 2 * mixed[i] + right));
  }
}

export function mlncmlKeystream(key, length, warmup = 160) {
  const p = paramsFromKey(key);
  let step = 0;
  for (; step < warmup; step++) latticeStep(p.x, p, step);
  const stream = new Uint8Array(length);
  for (let j = 0; j < length; j++) {
    latticeStep(p.x, p, step++);
    const a = Math.floor(p.x[0] * 0x100000000) >>> 0;
    const b = Math.floor(p.x[7] * 0x100000000) >>> 0;
    stream[j] = (a ^ (b >>> 11) ^ (a >>> 7)) & 1;
  }
  return stream;
}

export function xorWithKeystream(bits, key, domain = 'bits') {
  const stream = mlncmlKeystream(String(key) + '|' + domain, bits.length);
  const out = new Uint8Array(bits.length);
  for (let i = 0; i < bits.length; i++) out[i] = (bits[i] & 1) ^ stream[i];
  return out;
}
