// Reproducible experiment runner used by CLI and the dashboard.

import fs from 'node:fs/promises';
import path from 'node:path';
import { decodeWav, quantizePcm16, normalizePeak, distortionMetrics } from './audio.mjs';
import { embedBits, extractBits, berBits, randomBits, DEFAULT_OPTIONS } from './watermark.mjs';
import { ATTACKS, runAttack, applyGain } from './attacks.mjs';

export const ATTACK_ORDER = [
  'none', 'gain_0_5', 'gain_0_7', 'gain_0_85', 'gain_1_15', 'gain_1_3', 'gain_1_6',
  'awgn_30', 'awgn_20', 'awgn_15', 'quantize_8bit', 'resample_half',
  'lowpass_4000', 'lowpass_2000', 'platform_proxy', 'crop_32', 'crop_64'
];
export const GAIN_FACTORS = [0.5, 0.7, 0.85, 1.0, 1.15, 1.3, 1.6];

function mulberry32(seed) {
  let a = seed >>> 0;
  return function() {
    a |= 0; a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

export function generateSyntheticSpeech(seconds = 12, sampleRate = 16000, seed = 101) {
  const n = Math.round(seconds * sampleRate);
  const out = new Float64Array(n);
  const rand = mulberry32(seed);
  let phase = 0;
  for (let i = 0; i < n; i++) {
    const t = i / sampleRate;
    const pos = (t % 0.31) / 0.31;
    const syllable = Math.pow(Math.max(0, Math.sin(Math.PI * pos)), 1.3);
    const phrase = 0.55 + 0.45 * Math.sin(2 * Math.PI * 0.23 * t + 0.3) ** 2;
    const f0 = 128 + 24 * Math.sin(2 * Math.PI * 1.7 * t) + 9 * Math.sin(2 * Math.PI * 4.1 * t);
    phase += 2 * Math.PI * f0 / sampleRate;
    const f1 = 650 + 180 * Math.sin(2 * Math.PI * 0.7 * t);
    const f2 = 1250 + 260 * Math.cos(2 * Math.PI * 0.5 * t);
    let voiced = 0;
    for (let k = 1; k <= 14; k++) {
      const f = k * f0;
      const w = 1 / Math.pow(k, 1.15) * (1 + 2.1 * Math.exp(-((f - f1) ** 2) / 90000) + 1.35 * Math.exp(-((f - f2) ** 2) / 220000));
      voiced += w * Math.sin(k * phase + 0.16 * k);
    }
    out[i] = 0.168 * syllable * phrase * voiced + 0.0045 * (rand() * 2 - 1) * (0.4 + syllable);
  }
  return normalizePeak(out, 0.86);
}

export function generateSyntheticMusic(seconds = 12, sampleRate = 16000, seed = 202) {
  const n = Math.round(seconds * sampleRate);
  const out = new Float64Array(n);
  const rand = mulberry32(seed);
  const chords = [[220, 277.18, 329.63], [196, 246.94, 293.66], [174.61, 220, 261.63], [196, 246.94, 293.66]];
  let phaseBass = 0;
  for (let i = 0; i < n; i++) {
    const t = i / sampleRate;
    const chordIndex = Math.floor(t / 1.5) % chords.length;
    const local = (t % 1.5) / 1.5;
    const chordEnv = Math.exp(-1.35 * local) * (1 - Math.exp(-80 * local));
    let v = 0;
    for (let c = 0; c < 3; c++) {
      const f = chords[chordIndex][c];
      for (let h = 1; h <= 4; h++) v += Math.sin(2 * Math.PI * f * h * t + c) / (h * h * 2.2);
    }
    const beat = t % 0.375;
    const kick = Math.exp(-38 * beat) * Math.sin(2 * Math.PI * (78 * beat + 44 * (1 - Math.exp(-25 * beat)))) * 0.5;
    const hat = (t % 0.1875) < 0.018 ? (rand() * 2 - 1) * 0.12 : 0;
    const bassF = chords[chordIndex][0] / 2;
    phaseBass += 2 * Math.PI * bassF / sampleRate;
    v += 0.24 * Math.sin(phaseBass) + 0.10 * Math.sin(2 * phaseBass);
    out[i] = 0.14 * chordEnv * v + kick + hat;
  }
  return normalizePeak(out, 0.86);
}

async function readRealClip(filePath, id, name, type, attribution, maxSeconds = 12) {
  const buf = await fs.readFile(filePath);
  const wav = decodeWav(buf);
  const limit = Math.min(wav.samples.length, Math.floor(maxSeconds * wav.sampleRate));
  const samples = normalizePeak(wav.samples.subarray(0, limit), 0.86);
  return { id, name, type, source: 'real', attribution, sampleRate: wav.sampleRate, samples };
}

export async function loadClips(samplesDir) {
  const clips = [];
  const jfk = path.join(samplesDir, 'jfk.wav');
  const whistle = path.join(samplesDir, 'whistle.wav');
  try { clips.push(await readRealClip(jfk, 'real_speech_jfk', '真实语音：JFK 演讲片段', 'speech', 'whisper.cpp/samples/jfk.wav')); } catch {}
  try { clips.push(await readRealClip(whistle, 'real_whistle', '真实器乐/汽笛：Steam Train Whistle', 'instrument', 'torchaudio tutorial-assets/steam-train-whistle-daniel_simon.wav')); } catch {}
  clips.push({ id: 'synth_speech', name: '合成语音（谐波+共振峰）', type: 'speech', source: 'synthetic', attribution: '项目内生成', sampleRate: 16000, samples: generateSyntheticSpeech(12, 16000) });
  clips.push({ id: 'synth_music', name: '合成音乐（和弦+打击）', type: 'music', source: 'synthetic', attribution: '项目内生成', sampleRate: 16000, samples: generateSyntheticMusic(12, 16000) });
  return clips;
}

export function summarize(values) {
  const a = values.filter(Number.isFinite);
  if (!a.length) return { mean: 0, std: 0, min: 0, max: 0, n: 0 };
  const mean = a.reduce((s, v) => s + v, 0) / a.length;
  const variance = a.length > 1 ? a.reduce((s, v) => s + (v - mean) ** 2, 0) / (a.length - 1) : 0;
  return { mean, std: Math.sqrt(variance), min: Math.min(...a), max: Math.max(...a), n: a.length };
}

export async function runAllExperiments(options = {}) {
  const projectRoot = options.projectRoot || process.cwd();
  const samplesDir = options.samplesDir || path.join(projectRoot, 'results', 'samples');
  const seeds = options.seeds || [11, 29, 47];
  const progress = options.onProgress || (() => {});
  const clips = await loadClips(samplesDir);
  if (!clips.length) throw new Error('未找到实验音频素材');
  const runs = [];
  const ablation = [];
  const total = clips.length * seeds.length * 2;

  for (let ci = 0; ci < clips.length; ci++) {
    const clip = clips[ci];
    const frameCount = Math.floor(clip.samples.length / DEFAULT_OPTIONS.frameLength);
    for (let si = 0; si < seeds.length; si++) {
      const seed = seeds[si];
      const bits = randomBits(frameCount, seed);
      for (const algorithm of ['baseline', 'improved']) {
        const opts = { ...DEFAULT_OPTIONS, algorithm };
        const watermarkedFloat = embedBits(clip.samples, bits, opts);
        const watermarked = quantizePcm16(watermarkedFloat);
        const distortion = distortionMetrics(clip.samples, watermarked);
        const ber = {};
        for (const attackName of ATTACK_ORDER) {
          const attacked = runAttack(attackName, watermarked, clip.sampleRate);
          const extracted = extractBits(attacked, frameCount, opts);
          ber[attackName] = berBits(bits, extracted);
        }
        for (const gain of [0.7, 1.3]) {
          const shifted = applyGain(watermarked, gain);
          const direct = berBits(bits, extractBits(shifted, frameCount, opts));
          const restoredFloat = applyGain(shifted, 1 / gain);
          const restored = berBits(bits, extractBits(restoredFloat, frameCount, opts));
          ablation.push({ clipId: clip.id, seed, algorithm, gain, berDirect: direct, berRestored: restored });
        }
        runs.push({
          clipId: clip.id,
          seed,
          algorithm,
          frameCount,
          duration: clip.samples.length / clip.sampleRate,
          capacityBps: frameCount / (clip.samples.length / clip.sampleRate),
          snrDb: distortion.snrDb,
          psnrDb: distortion.psnrDb,
          ber
        });
        progress({ done: runs.length, total, clip: clip.id, algorithm, seed });
      }
    }
  }

  const embeddingByClip = {};
  for (const clip of clips) {
    embeddingByClip[clip.id] = {};
    for (const algorithm of ['baseline', 'improved']) {
      const rr = runs.filter(r => r.clipId === clip.id && r.algorithm === algorithm);
      embeddingByClip[clip.id][algorithm] = {
        snrDb: summarize(rr.map(r => r.snrDb)),
        psnrDb: summarize(rr.map(r => r.psnrDb)),
        frameCount: rr[0]?.frameCount || 0,
        duration: rr[0]?.duration || 0,
        capacityBps: rr[0]?.capacityBps || 0
      };
    }
  }

  const robustness = {};
  for (const attackName of ATTACK_ORDER) {
    const base = runs.filter(r => r.algorithm === 'baseline').map(r => r.ber[attackName]);
    const impr = runs.filter(r => r.algorithm === 'improved').map(r => r.ber[attackName]);
    let wins = 0, ties = 0;
    for (const br of runs.filter(r => r.algorithm === 'baseline')) {
      const ir = runs.find(r => r.algorithm === 'improved' && r.clipId === br.clipId && r.seed === br.seed);
      if (ir.ber[attackName] + 1e-12 < br.ber[attackName]) wins++;
      else if (Math.abs(ir.ber[attackName] - br.ber[attackName]) < 1e-12) ties++;
    }
    robustness[attackName] = {
      label: ATTACKS[attackName].label,
      category: ATTACKS[attackName].category,
      baseline: summarize(base),
      improved: summarize(impr),
      improvedWins: wins,
      ties,
      pairs: base.length
    };
  }

  const gainCurve = GAIN_FACTORS.map(gain => {
    const key = gain === 1 ? 'none' : 'gain_' + String(gain).replace('.', '_');
    return {
      gain,
      baseline: robustness[key]?.baseline.mean ?? 0,
      improved: robustness[key]?.improved.mean ?? 0,
      baselineStd: robustness[key]?.baseline.std ?? 0,
      improvedStd: robustness[key]?.improved.std ?? 0
    };
  });

  const ablationSummary = {};
  for (const algorithm of ['baseline', 'improved']) {
    for (const gain of [0.7, 1.3]) {
      const rr = ablation.filter(r => r.algorithm === algorithm && r.gain === gain);
      ablationSummary[algorithm + '_gain_' + String(gain).replace('.', '_')] = {
        algorithm, gain, berDirect: summarize(rr.map(r => r.berDirect)), berRestored: summarize(rr.map(r => r.berRestored))
      };
    }
  }

  return {
    meta: {
      generatedAt: new Date().toISOString(),
      paper: 'Yamni et al., Efficient watermarking algorithm for digital audio/speech signal, Digital Signal Processing 120 (2022) 103251',
      note: '公开资料可确认 DWT + DTMT + MLNCML + 能量量化；闭源参数表按等价可复现实现设置。',
      seeds,
      attacks: ATTACK_ORDER.map(name => ({ name, label: ATTACKS[name].label, category: ATTACKS[name].category })),
      options: { baseline: { ...DEFAULT_OPTIONS, algorithm: 'baseline' }, improved: { ...DEFAULT_OPTIONS, algorithm: 'improved' } },
      clips: clips.map(c => ({ id: c.id, name: c.name, type: c.type, source: c.source, attribution: c.attribution, sampleRate: c.sampleRate, samples: c.samples.length, duration: c.samples.length / c.sampleRate }))
    },
    embeddingByClip,
    robustness,
    gainCurve,
    ablationSummary,
    runs,
    ablation
  };
}

export function resultsToCsv(results) {
  const header = ['attack','label','category','baseline_mean_ber','baseline_std','improved_mean_ber','improved_std','improved_wins','pairs'];
  const rows = [header.join(',')];
  for (const [name, r] of Object.entries(results.robustness)) {
    rows.push([name, JSON.stringify(r.label), r.category, r.baseline.mean, r.baseline.std, r.improved.mean, r.improved.std, r.improvedWins, r.pairs].join(','));
  }
  return rows.join('\n') + '\n';
}
