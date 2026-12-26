#!/usr/bin/env node
// Zero-dependency HTTP service: static front-end + watermark API.
import http from 'node:http';
import fs from 'node:fs/promises';
import path from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';
import { decodeWav, encodeWav, distortionMetrics, waveformEnvelope, averageSpectrum, normalizePeak } from './src/audio.mjs';
import { protectSamples, extractFromSamples, DEFAULT_OPTIONS, capacityInfo } from './src/watermark.mjs';
import { ATTACKS, runAttack } from './src/attacks.mjs';
import { processPlatformRequest, getArtifact } from './src/platform-adapter.mjs';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const CORS = { 'Access-Control-Allow-Origin': '*', 'Access-Control-Allow-Methods': 'GET, POST, OPTIONS', 'Access-Control-Allow-Headers': 'Content-Type' };
const MIME = { '.html': 'text/html; charset=utf-8', '.js': 'text/javascript; charset=utf-8', '.css': 'text/css; charset=utf-8', '.json': 'application/json; charset=utf-8', '.svg': 'image/svg+xml', '.png': 'image/png', '.wav': 'audio/wav', '.md': 'text/markdown; charset=utf-8', '.csv': 'text/csv; charset=utf-8' };

function sendJson(res, status, obj) {
  const body = Buffer.from(JSON.stringify(obj));
  res.writeHead(status, { ...CORS, 'Content-Type': 'application/json; charset=utf-8', 'Content-Length': body.length, 'Cache-Control': 'no-store' });
  res.end(body);
}

async function readBuffer(req, limitBytes = 50 * 1024 * 1024) {
  const chunks = []; let total = 0;
  for await (const chunk of req) {
    total += chunk.length;
    if (total > limitBytes) throw Object.assign(new Error('请求体过大（上限 50 MB）'), { status: 413 });
    chunks.push(chunk);
  }
  return Buffer.concat(chunks);
}
async function readJson(req, limitBytes = 50 * 1024 * 1024) {
  try { return JSON.parse((await readBuffer(req, limitBytes)).toString('utf8') || '{}'); }
  catch { throw Object.assign(new Error('请求体不是合法 JSON'), { status: 400 }); }
}

function parseOptions(body) {
  return {
    algorithm: body.algorithm || DEFAULT_OPTIONS.algorithm,
    frameLength: body.frameLength == null ? DEFAULT_OPTIONS.frameLength : Number(body.frameLength),
    levels: body.levels == null ? DEFAULT_OPTIONS.levels : Number(body.levels),
    delta: body.delta == null ? DEFAULT_OPTIONS.delta : Number(body.delta),
    logRatioStep: body.logRatioStep == null ? DEFAULT_OPTIONS.logRatioStep : Number(body.logRatioStep)
  };
}

function wavFromBase64(b64) {
  if (typeof b64 !== 'string' || !b64) throw Object.assign(new Error('缺少 wavBase64'), { status: 400 });
  const clean = b64.replace(/^data:audio\/[^;]+;base64,/, '');
  return new Uint8Array(Buffer.from(clean, 'base64'));
}

function analysisBundle(samples, sampleRate, bins = 180) {
  return { waveform: waveformEnvelope(samples, bins), spectrum: averageSpectrum(samples, sampleRate, 64) };
}

function bitPreview(bits, max = 128) {
  return Array.from(bits.subarray(0, Math.min(bits.length, max))).join('');
}

export function createAppServer(options = {}) {
  const projectRoot = options.projectRoot || __dirname;
  const publicDir = path.join(projectRoot, 'public');
  return http.createServer(async (req, res) => {
    try {
      const url = new URL(req.url, 'http://localhost');
      if (req.method === 'OPTIONS') {
        res.writeHead(204, { ...CORS, 'Access-Control-Max-Age': '86400' });
        return res.end();
      }
      if (req.method === 'POST' && url.pathname === '/platform/process') {
        const raw = await readBuffer(req, 30 * 1024 * 1024);
        const result = processPlatformRequest(raw, req.headers['content-type'] || '');
        return sendJson(res, 200, result);
      }
      if (req.method === 'GET' && url.pathname.startsWith('/artifacts/')) {
        const segments = url.pathname.split('/');
        const id = segments[2];
        const filename = decodeURIComponent(segments.slice(3).join('/'));
        const artifact = id ? getArtifact(id, filename) : null;
        if (!artifact) return sendJson(res, 404, { error: '结果不存在或已过期。' });
        res.writeHead(200, { ...CORS, 'Content-Type': artifact.contentType, 'Content-Length': artifact.buffer.length, 'Content-Disposition': 'inline; filename="' + artifact.filename + '"' });
        return res.end(artifact.buffer);
      }
      if (req.method === 'GET' && url.pathname === '/api/health') {
        return sendJson(res, 200, { ok: true, service: 'audio-watermark-assignment', paper: 'Yamni et al., DSP 120 (2022) 103251', time: new Date().toISOString() });
      }
      if (req.method === 'GET' && url.pathname === '/api/demo-audio') {
        try {
          const bytes = await fs.readFile(path.join(projectRoot, 'results', 'samples', 'jfk.wav'));
          return sendJson(res, 200, { success: true, name: 'jfk.wav', mimeType: 'audio/wav', wavBase64: bytes.toString('base64') });
        } catch { return sendJson(res, 404, { success: false, error: '演示音频不存在' }); }
      }
      if (req.method === 'GET' && url.pathname === '/api/config') {
        return sendJson(res, 200, { defaults: DEFAULT_OPTIONS, attacks: Object.entries(ATTACKS).map(([id, a]) => ({ id, label: a.label, category: a.category })) });
      }
      if (req.method === 'GET' && url.pathname === '/api/experiments') {
        try {
          const json = await fs.readFile(path.join(projectRoot, 'results', 'experiment-results.json'), 'utf8');
          return sendJson(res, 200, JSON.parse(json));
        } catch { return sendJson(res, 404, { error: '实验数据尚未生成，请先运行 npm run experiment' }); }
      }
      if (req.method === 'POST' && url.pathname === '/api/embed') {
        const t0 = performance.now();
        const body = await readJson(req);
        const wav = decodeWav(wavFromBase64(body.wavBase64));
        const opts = parseOptions(body);
        const key = String(body.key || 'course-demo-key');
        const text = String(body.text || '').trim();
        if (!text) throw Object.assign(new Error('水印文本不能为空'), { status: 400 });
        const source = body.normalizePeak ? normalizePeak(wav.samples, 0.9) : wav.samples;
        const info = capacityInfo(source, opts);
        const result = protectSamples(source, text, key, opts);
        const wavBytes = encodeWav(result.samples, wav.sampleRate, 16);
        const quantizedWav = decodeWav(wavBytes);
        const verify = extractFromSamples(quantizedWav.samples, key, opts);
        const dist = distortionMetrics(source, quantizedWav.samples);
        const summary = {
          success: true, audioBase64: Buffer.from(wavBytes).toString('base64'), mimeType: 'audio/wav',
          metrics: {
            algorithm: opts.algorithm, snrDb: dist.snrDb, psnrDb: dist.psnrDb, durationSeconds: wav.duration,
            frameCount: result.frameCount, capacityBps: result.frameCount / wav.duration, maxTextBytes: info.maxTextBytes,
            textUtf8Bytes: new TextEncoder().encode(text).length, processingMs: performance.now() - t0
          },
          extraction: { valid: verify.valid, reason: verify.reason, text: verify.text },
          analysis: { original: analysisBundle(source, wav.sampleRate), watermarked: analysisBundle(quantizedWav.samples, wav.sampleRate) }
        };
        return sendJson(res, 200, summary);
      }
      if (req.method === 'POST' && url.pathname === '/api/extract') {
        const t0 = performance.now();
        const body = await readJson(req);
        const wavBytes = wavFromBase64(body.wavBase64);
        const wav = decodeWav(wavBytes);
        const opts = parseOptions(body);
        const key = String(body.key || 'course-demo-key');
        const result = extractFromSamples(wav.samples, key, opts);
        return sendJson(res, 200, {
          success: true, valid: result.valid, reason: result.reason, text: result.valid ? result.text : '', frameCount: result.frameCount,
          bitPreview: bitPreview(result.decrypted, 128), processingMs: performance.now() - t0,
          metrics: { algorithm: opts.algorithm, durationSeconds: wav.duration, capacityBps: result.frameCount / Math.max(1e-9, wav.duration) },
          analysis: analysisBundle(wav.samples, wav.sampleRate)
        });
      }
      if (req.method === 'POST' && url.pathname === '/api/attack') {
        const body = await readJson(req);
        const wavBytes = wavFromBase64(body.wavBase64);
        const wav = decodeWav(wavBytes);
        const attack = String(body.attack || 'none');
        if (!ATTACKS[attack]) throw Object.assign(new Error('未知扰动: ' + attack), { status: 400 });
        const opts = parseOptions(body);
        const key = String(body.key || 'course-demo-key');
        const attacked = runAttack(attack, wav.samples, wav.sampleRate);
        const attackedBytes = encodeWav(attacked, wav.sampleRate, 16);
        const decodedAttack = decodeWav(attackedBytes);
        const extraction = extractFromSamples(decodedAttack.samples, key, opts);
        return sendJson(res, 200, {
          success: true, attack, attackLabel: ATTACKS[attack].label, audioBase64: Buffer.from(attackedBytes).toString('base64'),
          valid: extraction.valid, reason: extraction.reason, text: extraction.valid ? extraction.text : '',
          analysis: analysisBundle(decodedAttack.samples, wav.sampleRate)
        });
      }
      if (req.method === 'GET') {
        let rel = decodeURIComponent(url.pathname);
        if (rel === '/') rel = '/index.html';
        let baseDir = publicDir;
        if (rel.startsWith('/results/')) { baseDir = path.join(projectRoot, 'results'); rel = rel.slice('/results'.length); }
        else if (rel === '/README.md') { baseDir = projectRoot; rel = '/README.md'; }
        const filePath = path.resolve(baseDir, '.' + rel);
        if (!filePath.startsWith(path.resolve(baseDir) + path.sep)) return sendJson(res, 403, { error: 'Forbidden' });
        try {
          const data = await fs.readFile(filePath);
          const ext = path.extname(filePath).toLowerCase();
          res.writeHead(200, { ...CORS, 'Content-Type': MIME[ext] || 'application/octet-stream', 'Content-Length': data.length, 'Cache-Control': ext === '.html' ? 'no-store' : 'public, max-age=300' });
          return res.end(data);
        } catch { return sendJson(res, 404, { error: 'Not found' }); }
      }
      return sendJson(res, 405, { error: 'Method not allowed' });
    } catch (err) {
      const status = err.status || 400;
      return sendJson(res, status, { success: false, error: err.message || String(err) });
    }
  });
}

if (typeof process !== 'undefined' && process.argv && process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) {
  const port = Number(process.env.PORT || 3000);
  const host = process.env.HOST || '0.0.0.0';
  const server = createAppServer();
  server.listen(port, host, () => console.log('Audio watermark server: http://localhost:' + port + ' (listening on ' + host + ')'));
}
