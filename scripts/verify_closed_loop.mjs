/**
 * A045 阶段 4：网页闭环验证（上传 → 调用 → 返回 → 预览 → 下载）。
 *
 * 这个脚本不是模拟：它直接 import 助教前端在生产代码里使用的同一批模块
 * （src/lib/contract.js 的 validateManifest / defaultsFor / validateFile /
 * validateParameters，以及 src/services/algorithms.js 的 runAlgorithm），
 * 用 Workbench.jsx 中「用样例试一试 → 开始处理 → 下载结果」相同的调用顺序
 * 去打真实的算法服务，因此它验证的是助教代码本身的契约，而不是另写一份客户端。
 *
 * 与真实浏览器的差别（脚本会在证据里如实写出）：
 *   1. 素材由 vite preview 静态服务取回，等价于页面上的 assetUrl 请求；
 *   2. 「预览」在这一层是 <audio src=结果地址>，脚本改为按同样的 URL 取回字节并
 *      解析 WAV 头，验证它是可解码、时长与输入一致、采样率合法的音频；
 *      界面渲染与人耳试听仍需人工点一次。
 *
 * 用法（两个服务都要先起来）：
 *   A045_APP_URL=http://127.0.0.1:4173 \
 *   A045_SERVICE_URL=http://127.0.0.1:8100/process \
 *   node scripts/verify_closed_loop.mjs
 */
import { createHash } from 'node:crypto';
import { mkdir, writeFile, rm } from 'node:fs/promises';
import { readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { dirname } from 'node:path';
import { validateManifest, defaultsFor, validateFile, validateParameters } from '../src/lib/contract.js';
import { runAlgorithm } from '../src/services/algorithms.js';

const APP = (process.env.A045_APP_URL || 'http://127.0.0.1:4173').replace(/\/$/, '');
const PROCESS_URL = process.env.A045_SERVICE_URL || 'http://127.0.0.1:8100/process';
const EVIDENCE = process.env.A045_EVIDENCE
  || fileURLToPath(new URL('../docs/deployment/a045_closed_loop.json', import.meta.url));
const A045_IDS = ['audio_seal', 'perth', 'parallel_ap', 'masknet_at_p', 'patfm'];
const sha256 = bytes => createHash('sha256').update(bytes).digest('hex');
const problems = [];
const check = (label, condition, detail) => {
  if (!condition) problems.push(`${label}：${detail}`);
  return !!condition;
};

async function get(url, init) {
  const response = await fetch(url, init);
  if (!response.ok) throw new Error(`GET ${url} 返回 HTTP ${response.status}`);
  return response;
}

function parseWav(bytes) {
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const text = (offset, length) => new TextDecoder().decode(bytes.subarray(offset, offset + length));
  if (text(0, 4) !== 'RIFF' || text(8, 4) !== 'WAVE') throw new Error('结果不是 RIFF/WAVE 容器');
  const blocks = {};
  for (let offset = 12; offset + 8 <= bytes.length;) {
    const size = view.getUint32(offset + 4, true);
    blocks[text(offset, 4)] = { at: offset + 8, size };
    offset += 8 + size + (size % 2);
  }
  const fmt = blocks['fmt '];
  const data = blocks['data'];
  if (!fmt || !data) throw new Error('WAV 缺少 fmt 或 data 块');
  const channels = view.getUint16(fmt.at + 2, true);
  const sampleRate = view.getUint32(fmt.at + 4, true);
  const bits = view.getUint16(fmt.at + 14, true);
  return {
    format: view.getUint16(fmt.at, true), channels, sample_rate: sampleRate, bit_depth: bits,
    data_offset: data.at, data_bytes: data.size, frames: Math.floor(data.size / (channels * bits / 8)),
    seconds: data.size / (channels * bits / 8) / sampleRate,
  };
}

// 跨进程推理的浮点舍入可能带来 ±1 LSB 的 PCM 差异；逐字节一致作为事实记录，验收要求格式一致且最大绝对差 ≤1。
function comparePcm16(outputBytes, referenceBytes) {
  const output = parseWav(outputBytes);
  const reference = parseWav(referenceBytes);
  const compatible = output.format === reference.format
    && output.channels === reference.channels
    && output.sample_rate === reference.sample_rate
    && output.bit_depth === 16 && reference.bit_depth === 16
    && output.frames === reference.frames;
  if (!compatible) return { compatible: false, output, reference };
  const a = new DataView(outputBytes.buffer, outputBytes.byteOffset + output.data_offset, output.data_bytes);
  const b = new DataView(referenceBytes.buffer, referenceBytes.byteOffset + reference.data_offset, reference.data_bytes);
  const samples = output.data_bytes / 2;
  let differing = 0;
  let maxAbs = 0;
  for (let index = 0; index < samples; index += 1) {
    const diff = Math.abs(a.getInt16(index * 2, true) - b.getInt16(index * 2, true));
    if (diff !== 0) {
      differing += 1;
      if (diff > maxAbs) maxAbs = diff;
    }
  }
  return { compatible: true, samples, differing_samples: differing, max_abs_diff: maxAbs };
}

// strict JSON: reject NaN/Infinity the way a serving page eventually will.
function parseJsonStrict(text) {
  return JSON.parse(text, (key, value) => {
    if (typeof value === 'number' && !Number.isFinite(value)) throw new Error(`结果 JSON 含非有限数值 ${key}=${value}`);
    return value;
  });
}

const evidence = {
  schema_version: '1.0',
  created_utc: new Date().toISOString(),
  purpose: 'A045 阶段 4 验收项⑤：在助教前端代码路径上完成一次真实的上传→调用→返回→预览→下载闭环。',
  app_url: APP,
  process_url: PROCESS_URL,
  method: '脚本 import 助教的 contract.js 与 algorithms.js，按 Workbench.jsx 的顺序调用；未复制一份平行实现。',
  not_covered: [
    'React 界面渲染与人耳试听：本环境没有浏览器，未做人工点击验收。',
    'HTTPS：本轮通过 SSH 端口转发访问 127.0.0.1，正式验收仍需 HTTPS。',
  ],
};

// ---------------------------------------------------------------- 1. 服务与目录
const health = await (await get(PROCESS_URL.replace(/\/process$/, '/healthz'))).json();
check('算法服务', health.status === 'ok' && health.pipeline_mode === 'real',
  `pipeline_mode=${health.pipeline_mode}，必须是 real（stub 结果不得用于验收）`);
evidence.service_health = { status: health.status, pipeline_mode: health.pipeline_mode, service_version: health.service_version, methods: health.methods, limits: health.limits };

const manifestIndex = await (await get(`${APP}/methods/index.json`)).json();
const catalog = [];
const methods = {};
for (const name of manifestIndex) {
  const method = await (await get(`${APP}/methods/${name}`)).json();
  let error = '';
  try { validateManifest(method); } catch (problem) { error = problem.message; }
  check(`目录项 ${name}`, !error, error || 'validateManifest 未通过');
  catalog.push({ file: name, id: method.id, adapter: method.adapter?.type, valid: !error, error });
  methods[method.id] = method;
}
evidence.catalog = { served_from: `${APP}/methods/index.json`, entries: catalog };
check('方法数量', A045_IDS.every(id => methods[id]), `缺少方法：${A045_IDS.filter(id => !methods[id]).join(', ')}`);
check('后端方法表一致', JSON.stringify([...health.methods].sort()) === JSON.stringify([...A045_IDS].sort()),
  `前端 ${A045_IDS.join(',')} / 后端 ${health.methods.join(',')}`);

// ------------------------------------------------------- 2. 样例素材（页面同源取回）
const sampleSrc = methods.audio_seal.examples[0].input.src;
const sampleResponse = await get(`${APP}/${sampleSrc}`);
const sampleBytes = new Uint8Array(await sampleResponse.arrayBuffer());
const sample = parseWav(sampleBytes);
const sampleFile = new File([sampleBytes], sampleSrc.split('/').pop(), { type: sampleResponse.headers.get('content-type') || 'audio/wav' });
evidence.input_sample = {
  served_from: `${APP}/${sampleSrc}`, http_status: sampleResponse.status,
  content_type: sampleResponse.headers.get('content-type'), bytes: sampleBytes.length,
  sha256: sha256(sampleBytes), wav: sample,
};
check('输入素材', sample.format === 1 && sample.channels === 1 && sample.sample_rate === 16000,
  `期望 PCM 单声道 16 kHz，实际 format=${sample.format} ch=${sample.channels} sr=${sample.sample_rate}`);

const publicRoot = new URL('../public/', import.meta.url);
const expectedSha = {};
const publicSampleBytes = {};
for (const id of A045_IDS) {
  const provenance = JSON.parse(readFileSync(new URL(`samples/${id}/provenance.json`, publicRoot), 'utf8'));
  const output = provenance.files.find(item => item.role === 'output');
  check(`${id} 样例 provenance`, output?.file === 'output.wav' && /^[0-9a-f]{64}$/.test(output?.sha256 || ''),
    JSON.stringify(output));
  if (!output?.file) continue;
  expectedSha[id] = output.sha256;
  publicSampleBytes[id] = new Uint8Array(await (await get(`${APP}/samples/${id}/${output.file}`)).arrayBuffer());
}

// ------------------------------------------------------------------- 3. 每个方法跑一遍
const runs = [];
for (const id of A045_IDS) {
  const method = methods[id];
  const example = method.examples[0];
  const values = { ...defaultsFor(method), ...example.parameters };   // 页面「用样例试一试」的赋值
  const files = {};
  const fieldErrors = validateParameters(method, values);
  for (const input of method.inputs) {
    const message = validateFile(input, files[input.name] = sampleFile);
    if (message) fieldErrors[input.name] = message;
  }
  check(`${id} 表单校验`, Object.keys(fieldErrors).length === 0, JSON.stringify(fieldErrors));

  const record = { method_id: id, title: method.title, version: method.version, endpoint: method.adapter.endpoint, values };
  const started = Date.now();
  try {
    record.result = await runAlgorithm(method, files, values, new AbortController().signal);
  } catch (problem) {
    record.error = problem.message;
    problems.push(`${id} 调用失败：${problem.message}`);
    runs.push(record);
    continue;
  }
  record.wall_seconds = Number(((Date.now() - started) / 1000).toFixed(3));

  const artifacts = record.result.artifacts;
  record.request_check = {
    artifact_count: artifacts.length,
    kinds: artifacts.map(artifact => artifact.kind),
    labels: artifacts.map(artifact => artifact.label),
    urls: artifacts.map(artifact => artifact.url),
    message: record.result.message,
  };
  check(`${id} 结果数量`, artifacts.length === 2, `期望 2 个 artifacts，实际 ${artifacts.length}`);
  check(`${id} 结果类型`, artifacts.some(a => a.kind === 'audio') && artifacts.some(a => a.kind === 'json'),
    record.request_check.kinds.join(','));
  check(`${id} 地址已由前端解析为绝对 URL`, artifacts.every(a => /^https?:\/\/|^\/\//.test(a.url) && a.url.startsWith('http')),
    record.request_check.urls.join(' '));
  check(`${id} 非 stub`, !record.result.message.startsWith('[STUB'), record.result.message.slice(0, 60));

  // 「预览 + 下载」：页面用同一个 URL 交给 <audio src>，点击「下载结果」时才 fetch。
  const downloads = [];
  for (const artifact of artifacts) {
    const response = await get(artifact.url, { credentials: 'omit' });
    const bytes = new Uint8Array(await response.arrayBuffer());
    const saved = {
      kind: artifact.kind, label: artifact.label, filename: artifact.filename, url: artifact.url,
      http_status: response.status, content_type: response.headers.get('content-type'),
      content_disposition: response.headers.get('content-disposition'),
      cross_origin_resource_policy: response.headers.get('cross-origin-resource-policy'),
      bytes: bytes.length, sha256: sha256(bytes),
    };
    if (artifact.kind === 'audio') {
      saved.wav = parseWav(bytes);
      saved.audio_matches_input = saved.wav.frames === sample.frames && saved.wav.sample_rate === sample.sample_rate;
      saved.sha256_equals_public_sample = expectedSha[id] ? saved.sha256 === expectedSha[id] : null;
      saved.public_sample_comparison = publicSampleBytes[id] ? comparePcm16(bytes, publicSampleBytes[id]) : null;
      saved.matches_public_sample_within_1lsb = saved.public_sample_comparison
        ? saved.public_sample_comparison.compatible && saved.public_sample_comparison.max_abs_diff <= 1 : null;
      saved.differs_from_input = saved.sha256 !== evidence.input_sample.sha256;
    } else {
      const report = parseJsonStrict(new TextDecoder().decode(bytes));
      saved.report_keys = Object.keys(report);
      const selected = report.scores.selected;
      saved.report_headline = {
        selected_column: report.method.selected_column, task_id: report.task_id,
        pipeline_mode: report.provenance?.pipeline_mode,
        scores: { A: selected.A, P: selected.P }, controls_present: Object.keys(report.scores.controls).sort(),
        snr_db: report.objective?.snr_db, clip_fraction: report.objective?.clip_fraction,
        total_seconds: report.timings_seconds?.total,
        peak_mb: report.memory_mb?.process_peak_since_start,
        weights: Object.keys(report.provenance?.weights_sha256 || {}).length,
        caliber_thresholds_used: report.caliber?.thresholds_used,
      };
      check(`${id} 四列对照`, JSON.stringify(Object.keys(report.scores.controls).sort()) === JSON.stringify(['A_only', 'P_only', 'Parallel', 'clean']),
        Object.keys(report.scores.controls).sort().join(','));
      check(`${id} 无阈值口径`, report.caliber?.thresholds_used === false && report.caliber?.rates_reported === false,
        JSON.stringify(report.caliber || {}).slice(0, 120));
      check(`${id} 真实管线`, report.provenance?.pipeline_mode === 'real', String(report.provenance?.pipeline_mode));
      saved.report_objective_snr = report.objective?.snr_db;
    }
    downloads.push(saved);
  }
  record.downloads = downloads;

  const audio = downloads.find(item => item.kind === 'audio');
  check(`${id} 音频可播（时长/帧数与输入一致）`, audio?.audio_matches_input === true, JSON.stringify(audio?.wav));
  check(`${id} 音频确被改动`, audio?.differs_from_input === true, '输出与输入 SHA256 相同');
  check(`${id} 与仓库内公开样例一致（PCM 允许 ±1 LSB 跨进程舍入）`, audio?.matches_public_sample_within_1lsb === true,
    `sha 相等=${audio?.sha256_equals_public_sample}，对比=${JSON.stringify(audio?.public_sample_comparison)}`);

  // 同一请求重放一次：证明服务对同一输入+参数是确定性的，且每次都给出新的任务号。
  const replay = await runAlgorithm(method, files, values, new AbortController().signal);
  const replayAudio = replay.artifacts.find(artifact => artifact.kind === 'audio');
  const replaySha = sha256(new Uint8Array(await (await get(replayAudio.url, { credentials: 'omit' })).arrayBuffer()));
  const replayJson = parseJsonStrict(await (await get(replay.artifacts.find(artifact => artifact.kind === 'json').url, { credentials: 'omit' })).text());
  record.replay = { audio_sha256: replaySha, task_id: replayJson.task_id, deterministic: replaySha === audio.sha256 };
  check(`${id} 重复请求结果一致`, record.replay.deterministic, `${audio.sha256} vs ${replaySha}`);
  check(`${id} 重复请求任务号不同`, replayJson.task_id !== downloads.find(d => d.kind === 'json').report_headline?.task_id,
    `${replayJson.task_id} 与首次相同，结果可能互相覆盖`);

  record.service_message = record.result.message;
  runs.push(record);
  const headline = downloads.find(item => item.kind === 'json')?.report_headline;
  console.log(`${id.padEnd(13)} ${String(record.wall_seconds).padStart(6)} s  A=${headline?.scores.A.toFixed(4)}  P=${headline?.scores.P.toFixed(4)}`
    + `  SNR=${headline?.snr_db.toFixed(2)} dB  wav=${audio.sha256.slice(0, 12)}  ${record.result.message.slice(0, 24)}…`);
}

// ------------------------------------------------------------- 4. 失败路径也要有真实错误
const badRequests = [];
async function expectFailure(label, form, status) {
  const response = await fetch(PROCESS_URL, { method: 'POST', body: form, credentials: 'omit' });
  const body = await response.text();
  let message = '';
  try { message = JSON.parse(body).error || ''; } catch { message = body.slice(0, 200); }
  badRequests.push({ case: label, http_status: response.status, expected_status: status, error: message.slice(0, 240) });
  check(`失败路径 ${label}`, response.status === status && message.length > 0, `HTTP ${response.status} ${message.slice(0, 120)}`);
}
const audioFile = new File([sampleBytes], 'original.wav', { type: 'audio/wav' });
const form = extra => { const f = new FormData(); f.append('audio', audioFile, 'original.wav'); f.append('method_id', 'audio_seal'); f.append('parameters', '{}'); Object.entries(extra).forEach(([key, value]) => f.append(key, value)); return f; };
await expectFailure('未知方法 ID', form({ method_id: 'a045_ghost' }), 400);
await expectFailure('参数不是 JSON', form({ parameters: 'rho=0.5' }), 400);
await expectFailure('非 WAV 内容', (() => { const f = new FormData(); f.append('audio', new File([new Uint8Array(4096)], 'note.wav', { type: 'audio/wav' }), 'note.wav'); f.append('method_id', 'audio_seal'); f.append('parameters', '{}'); return f; })(), 400);
await expectFailure('越界参数', (() => { const f = new FormData(); f.append('audio', audioFile, 'original.wav'); f.append('method_id', 'patfm'); f.append('parameters', JSON.stringify({ rho: 4 })); return f; })(), 400);
evidence.failure_paths = badRequests;
const after = await (await get(PROCESS_URL.replace(/\/process$/, '/healthz'))).json();
evidence.service_after_run = { status: after.status, jobs_completed: after.jobs_completed, errors: after.errors, pipeline_mode: after.pipeline_mode };
check('失败请求后服务仍可用', after.status === 'ok', JSON.stringify(after).slice(0, 160));

// ------------------------------------------------------------------------ 5. 写证据
evidence.runs = runs;
evidence.summary = {
  methods_verified: runs.filter(record => !record.error).length,
  checks_failed: problems.length,
  wall_seconds: runs.map(record => record.wall_seconds).filter(Boolean),
};
evidence.caliber_note = '本页所有分数都是检测器/解码器的原始连续值，未使用任何阈值，也不构成检出率或 TPR@1%FPR；PerTh 一列为生成器自带解码器的代理分数，历史 MaskNet 权重不等于论文最终版本，PA-TFM 为本项目自设常数的实现。样例音频为 LibriSpeech dev-clean 真实语音（utterance 7850-286674-0003，OpenSLR SLR12，CC BY 4.0）的 PCM_16 转码副本。';

const scratch = new URL('./.closed_loop_scratch/', import.meta.url);
await rm(scratch, { recursive: true, force: true });
if (problems.length) {
  evidence.problems = problems;
  console.error('\n闭环校验未通过：');
  for (const problem of problems) console.error(' -', problem);
}
await mkdir(dirname(EVIDENCE), { recursive: true });
await writeFile(EVIDENCE, JSON.stringify({ ...evidence, problems }, null, 2) + '\n');
console.log(`\n证据已写入 ${EVIDENCE}`);
console.log(problems.length ? `未通过 ${problems.length} 项` : '闭环校验全部通过');
process.exit(problems.length ? 1 : 0);
