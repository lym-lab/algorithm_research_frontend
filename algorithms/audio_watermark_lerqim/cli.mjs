#!/usr/bin/env node
import fs from 'node:fs/promises';
import path from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';
import { decodeWav, encodeWav, distortionMetrics, normalizePeak, waveformEnvelope, averageSpectrum } from './src/audio.mjs';
import { dwtForward, dwtInverse, dtmtForward, dtmtInverse } from './src/transforms.mjs';
import { DEFAULT_OPTIONS, protectSamples, extractFromSamples, embedBits, extractBits, berBits, randomBits, capacityInfo } from './src/watermark.mjs';
import { applyGain, runAttack } from './src/attacks.mjs';
import { runAllExperiments, resultsToCsv } from './src/experiment.mjs';
import { buildCharts } from './src/charts.mjs';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

function parseArgs(argv) {
  const positional = [], flags = {};
  for (let i = 0; i < argv.length; i++) {
    const a = argv[i];
    if (a.startsWith('--')) {
      const key = a.slice(2);
      const next = argv[i + 1];
      if (next == null || next.startsWith('--')) flags[key] = true;
      else { flags[key] = next; i++; }
    } else positional.push(a);
  }
  return { positional, flags };
}

function numericFlag(flags, name, fallback) {
  return flags[name] == null ? fallback : Number(flags[name]);
}

function optionsFromFlags(flags) {
  return {
    algorithm: flags.algo || flags.algorithm || DEFAULT_OPTIONS.algorithm,
    frameLength: numericFlag(flags, 'frame', DEFAULT_OPTIONS.frameLength),
    levels: numericFlag(flags, 'levels', DEFAULT_OPTIONS.levels),
    delta: numericFlag(flags, 'delta', DEFAULT_OPTIONS.delta),
    logRatioStep: numericFlag(flags, 'step', DEFAULT_OPTIONS.logRatioStep)
  };
}

export async function commandEmbed(inputPath, text, flags = {}) {
  const wav = decodeWav(await fs.readFile(inputPath));
  const options = optionsFromFlags(flags);
  const result = protectSamples(wav.samples, text, flags.key || 'course-demo-key', options);
  const outPath = flags.out || inputPath.replace(/\.[^.]+$/, '') + '.watermarked.wav';
  const pcm = encodeWav(result.samples, wav.sampleRate, 16);
  await fs.mkdir(path.dirname(path.resolve(outPath)), { recursive: true });
  await fs.writeFile(outPath, pcm);
  const quantized = decodeWav(pcm).samples;
  const metrics = distortionMetrics(wav.samples, quantized);
  const info = capacityInfo(wav.samples, options);
  const summary = {
    input: path.resolve(inputPath), output: path.resolve(outPath), algorithm: options.algorithm,
    sampleRate: wav.sampleRate, durationSeconds: wav.duration, frameLength: options.frameLength,
    frameCount: result.frameCount, capacityBps: result.frameCount / wav.duration, maxTextBytes: info.maxTextBytes,
    textUtf8Bytes: new TextEncoder().encode(text).length, snrDb: metrics.snrDb, psnrDb: metrics.psnrDb
  };
  console.log(JSON.stringify(summary, null, 2));
  return summary;
}

export async function commandExtract(inputPath, flags = {}) {
  const wav = decodeWav(await fs.readFile(inputPath));
  const options = optionsFromFlags(flags);
  const result = extractFromSamples(wav.samples, flags.key || 'course-demo-key', options);
  const summary = { input: path.resolve(inputPath), algorithm: options.algorithm, valid: result.valid, reason: result.reason, text: result.text, frameCount: result.frameCount };
  console.log(JSON.stringify(summary, null, 2));
  if (flags.out) await fs.writeFile(flags.out, JSON.stringify(summary, null, 2));
  return summary;
}

export async function commandExperiment(outDir, quick = false) {
  const root = __dirname;
  const resultsDir = outDir ? path.resolve(outDir) : path.join(root, 'results');
  const results = await runAllExperiments({ projectRoot: root, seeds: quick ? [11] : [11, 29, 47], onProgress: p => process.stderr.write('experiment ' + p.done + '/' + p.total + ' ' + p.clip + ' ' + p.algorithm + '\n') });
  await fs.mkdir(path.join(resultsDir, 'charts'), { recursive: true });
  await fs.writeFile(path.join(resultsDir, 'experiment-results.json'), JSON.stringify(results, null, 2));
  await fs.writeFile(path.join(resultsDir, 'experiment-summary.csv'), resultsToCsv(results));
  const charts = buildCharts(results);
  for (const [name, svg] of Object.entries(charts)) await fs.writeFile(path.join(resultsDir, 'charts', name), svg);
  console.log('实验已完成: ' + resultsDir);
  return results;
}

export async function commandDemo(resultsDir) {
  const dir = resultsDir ? path.resolve(resultsDir) : path.join(__dirname, 'results', 'samples');
  await fs.mkdir(dir, { recursive: true });
  const input = path.join(__dirname, 'results', 'samples', 'jfk.wav');
  const wav = decodeWav(await fs.readFile(input));
  const key = 'course-demo-key';
  const text = 'JFK-2026';
  const report = { generatedAt: new Date().toISOString(), source: 'jfk.wav', text, keyHint: 'course-demo-key' };
  for (const algorithm of ['baseline', 'improved']) {
    const opts = { ...DEFAULT_OPTIONS, algorithm };
    const r = protectSamples(wav.samples, text, key, opts);
    const name = 'jfk_' + algorithm + '.wav';
    await fs.writeFile(path.join(dir, name), encodeWav(r.samples, wav.sampleRate, 16));
    const got = extractFromSamples(decodeWav(await fs.readFile(path.join(dir, name))).samples, key, opts);
    report[algorithm] = { file: name, valid: got.valid, extractedText: got.text, snrDb: distortionMetrics(wav.samples, decodeWav(await fs.readFile(path.join(dir, name))).samples).snrDb };
  }
  const base = protectSamples(wav.samples, text, key, { ...DEFAULT_OPTIONS, algorithm: 'baseline' }).samples;
  const gained = applyGain(base, 0.7);
  await fs.writeFile(path.join(dir, 'jfk_baseline_gain0.7.wav'), encodeWav(gained, wav.sampleRate, 16));
  const bad = extractFromSamples(decodeWav(await fs.readFile(path.join(dir, 'jfk_baseline_gain0.7.wav'))).samples, key, { ...DEFAULT_OPTIONS, algorithm: 'baseline' });
  report.baselineGain07 = { file: 'jfk_baseline_gain0.7.wav', valid: bad.valid, reason: bad.reason, extractedText: bad.text };
  const improved = protectSamples(wav.samples, text, key, { ...DEFAULT_OPTIONS, algorithm: 'improved' }).samples;
  const improvedGain = applyGain(improved, 0.7);
  const goodGain = extractFromSamples(improvedGain, key, { ...DEFAULT_OPTIONS, algorithm: 'improved' });
  report.improvedGain07 = { valid: goodGain.valid, reason: goodGain.reason, extractedText: goodGain.text };
  const platformBase = runAttack('platform_proxy', base, wav.sampleRate);
  const platformBad = extractFromSamples(platformBase, key, { ...DEFAULT_OPTIONS, algorithm: 'baseline' });
  report.baselinePlatformProxy = { valid: platformBad.valid, reason: platformBad.reason, extractedText: platformBad.text };
  const platformImpr = runAttack('platform_proxy', improved, wav.sampleRate);
  const platformGood = extractFromSamples(platformImpr, key, { ...DEFAULT_OPTIONS, algorithm: 'improved' });
  report.improvedPlatformProxy = { valid: platformGood.valid, reason: platformGood.reason, extractedText: platformGood.text };
  await fs.writeFile(path.join(dir, 'demo-report.json'), JSON.stringify(report, null, 2));
  console.log(JSON.stringify(report, null, 2));
  return report;
}

export async function commandVerify() {
  const checks = [];
  const frame = Float64Array.from({ length: 512 }, (_, i) => 0.4 * Math.sin(i * 0.13) + 0.1 * Math.cos(i * 0.31));
  const rec = dwtInverse(dwtForward(frame, 4));
  const dwtErr = Math.max(...Array.from(frame, (v, i) => Math.abs(v - rec[i])));
  checks.push(['DWT 完美重构 < 1e-12', dwtErr < 1e-12, dwtErr]);
  const ap = dwtForward(frame, 4).approx;
  const ap2 = dtmtInverse(dtmtForward(ap));
  const dtmtErr = Math.max(...Array.from(ap, (v, i) => Math.abs(v - ap2[i])));
  checks.push(['DTMT 正交重构 < 1e-10', dtmtErr < 1e-10, dtmtErr]);
  const bits = randomBits(60, 19);
  const testSignal = new Float64Array(512 * 60);
  for (let i = 0; i < testSignal.length; i++) testSignal[i] = frame[i % 512] * (0.55 + 0.25 * Math.sin(i / 1700));
  const wb = embedBits(testSignal, bits, { algorithm: 'baseline' });
  const wi = embedBits(testSignal, bits, { algorithm: 'improved' });
  const berBase = berBits(bits, extractBits(wb, 60, { algorithm: 'baseline' }));
  const berImpr = berBits(bits, extractBits(wi, 60, { algorithm: 'improved' }));
  checks.push(['基线无攻击 BER = 0', berBase === 0, berBase]);
  checks.push(['改进法无攻击 BER = 0', berImpr === 0, berImpr]);
  const baseGain = berBits(bits, extractBits(applyGain(wb, 0.7), 60, { algorithm: 'baseline' }));
  const imprGain = berBits(bits, extractBits(applyGain(wi, 0.7), 60, { algorithm: 'improved' }));
  checks.push(['基线在 0.7× 增益下显著失效 (BER > 0.30)', baseGain > 0.30, baseGain]);
  checks.push(['改进法在 0.7× 增益下保持 BER < 0.02', imprGain < 0.02, imprGain]);
  let ok = true;
  for (const [name, pass, value] of checks) { console.log((pass ? 'PASS' : 'FAIL') + '  ' + name + '  [' + Number(value).toExponential(3) + ']'); if (!pass) ok = false; }
  return { ok, checks };
}

async function main() {
  const { positional, flags } = parseArgs(process.argv.slice(2));
  const cmd = positional[0];
  if (cmd === 'embed') {
    if (!positional[1] || !positional[2]) throw new Error('用法: node cli.mjs embed <input.wav> <水印文本> [--algo baseline|improved] [--key ...] [--out ...]');
    await commandEmbed(positional[1], positional[2], flags);
  } else if (cmd === 'extract') {
    if (!positional[1]) throw new Error('用法: node cli.mjs extract <watermarked.wav> [--algo ...] [--key ...]');
    await commandExtract(positional[1], flags);
  } else if (cmd === 'experiment') {
    await commandExperiment(flags.out, !!flags.quick);
  } else if (cmd === 'demo') {
    await commandDemo(flags.out);
  } else if (cmd === 'verify') {
    const r = await commandVerify(); if (!r.ok) process.exitCode = 1;
  } else {
    console.log('Audio Watermark Course Project CLI\n  node cli.mjs verify\n  node cli.mjs embed <input.wav> "watermark text" --algo baseline|improved --key secret --out out.wav\n  node cli.mjs extract <watermarked.wav> --algo baseline|improved --key secret\n  node cli.mjs demo\n  node cli.mjs experiment [--out results] [--quick]');
  }
}

if (typeof process !== 'undefined' && process.argv && process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) {
  main().catch(err => { console.error(err.stack || err.message || err); process.exitCode = 1; });
}
