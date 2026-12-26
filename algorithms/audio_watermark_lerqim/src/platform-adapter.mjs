import { randomUUID } from 'node:crypto';
import { decodeWav, encodeWav, distortionMetrics } from './audio.mjs';
import { protectSamples, extractFromSamples, DEFAULT_OPTIONS } from './watermark.mjs';

export const PLATFORM_METHOD_ID = 'audio_watermark_lerqim';
function httpError(message, status = 422) { return Object.assign(new Error(message), { status }); }
function findBuffer(haystack, needle, start = 0) { return haystack.indexOf(needle, start); }
export function parseMultipart(body, contentType) {
  const match = /boundary=(?:"([^"]+)"|([^;]+))/i.exec(contentType || '');
  const boundary = match && (match[1] || match[2]);
  if (!boundary) throw httpError('Content-Type 不是合法的 multipart/form-data。', 400);
  const delimiter = Buffer.from('--' + boundary);
  const separator = Buffer.from('\r\n--' + boundary);
  const parts = new Map();
  let pos = findBuffer(body, delimiter, 0);
  while (pos >= 0) {
    pos += delimiter.length;
    if (body[pos] === 45 && body[pos + 1] === 45) break;
    if (body[pos] === 13 && body[pos + 1] === 10) pos += 2;
    const headerEnd = findBuffer(body, Buffer.from('\r\n\r\n'), pos);
    if (headerEnd < 0) break;
    const headers = body.subarray(pos, headerEnd).toString('utf8');
    const next = findBuffer(body, separator, headerEnd + 4);
    if (next < 0) break;
    const data = body.subarray(headerEnd + 4, next);
    const disposition = /Content-Disposition:([^\r\n]+)/i.exec(headers)?.[1] || '';
    const name = /name="([^"]+)"/i.exec(disposition)?.[1];
    const filename = /filename="([^"]*)"/i.exec(disposition)?.[1] || null;
    const partType = /Content-Type:\s*([^\r\n]+)/i.exec(headers)?.[1]?.trim() || 'application/octet-stream';
    if (name) parts.set(name, { name, filename, contentType: partType, data });
    pos = findBuffer(body, delimiter, next + 2);
  }
  return parts;
}
function integerParam(params, name, fallback, min, max) { const value = params[name] == null || params[name] === '' ? fallback : Number(params[name]); if (!Number.isInteger(value) || value < min || value > max) throw httpError(name + ' 必须是 ' + min + '–' + max + ' 的整数。', 422); return value; }
function numberParam(params, name, fallback, min, max) { const value = params[name] == null || params[name] === '' ? fallback : Number(params[name]); if (!Number.isFinite(value) || value < min || value > max) throw httpError(name + ' 必须在 ' + min + '–' + max + ' 之间。', 422); return value; }
export function validatePlatformRequest(fields, parts) {
  const methodId = fields.get('method_id')?.data.toString('utf8') || PLATFORM_METHOD_ID;
  if (methodId !== PLATFORM_METHOD_ID) throw httpError('method_id 与当前算法不一致。', 400);
  const audioPart = parts.get('audio');
  if (!audioPart || !audioPart.data?.length) throw httpError('缺少 audio 音频文件。', 400);
  let params = {};
  try { params = JSON.parse(fields.get('parameters')?.data.toString('utf8') || '{}'); }
  catch { throw httpError('parameters 不是合法 JSON。', 400); }
  const algorithm = String(params.algorithm || 'improved');
  if (!['baseline', 'improved'].includes(algorithm)) throw httpError('algorithm 只能是 baseline 或 improved。', 422);
  const watermarkText = String(params.watermark_text ?? 'JFK-2026').trim();
  if (!watermarkText) throw httpError('watermark_text 不能为空。', 422);
  if (new TextEncoder().encode(watermarkText).length > 240) throw httpError('watermark_text 超过 240 字节。', 422);
  const key = String(params.key ?? 'course-demo-key');
  if (!key) throw httpError('key 不能为空。', 422);
  if (key.length > 128) throw httpError('key 长度不能超过 128 个字符。', 422);
  const frameLength = integerParam(params, 'frame_length', DEFAULT_OPTIONS.frameLength, 64, 4096);
  const levels = integerParam(params, 'dwt_levels', DEFAULT_OPTIONS.levels, 1, 7);
  if (frameLength % (2 ** levels) !== 0) throw httpError('frame_length 必须能被 2^dwt_levels 整除。', 422);
  const delta = numberParam(params, 'delta', DEFAULT_OPTIONS.delta, 0.05, 0.8);
  const logRatioStep = numberParam(params, 'log_ratio_step', DEFAULT_OPTIONS.logRatioStep, 0.15, 1.2);
  return { methodId, audioPart, params, algorithm, watermarkText, key, options: { algorithm, frameLength, levels, delta, logRatioStep } };
}
const ARTIFACT_TTL_MS = 10 * 60 * 1000;
const artifactStore = new Map();
function cleanupArtifacts() { const now = Date.now(); for (const [key, value] of artifactStore) if (value.expiresAt <= now) artifactStore.delete(key); }
setInterval(cleanupArtifacts, 60 * 1000).unref?.();
export function storeArtifact(data, contentType, filename) { cleanupArtifacts(); const id = randomUUID(); const key = id + '/' + filename; const buffer = Buffer.isBuffer(data) ? data : Buffer.from(data); artifactStore.set(key, { buffer, contentType, filename, expiresAt: Date.now() + ARTIFACT_TTL_MS }); return { id, path: '/artifacts/' + id + '/' + encodeURIComponent(filename) }; }
export function getArtifact(id, filename) { cleanupArtifacts(); return artifactStore.get(id + '/' + filename) || null; }
export function processPlatformRequest(buffer, contentType) {
  const t0 = performance.now();
  const parts = parseMultipart(buffer, contentType);
  const { methodId, audioPart, params, algorithm, watermarkText, key, options } = validatePlatformRequest(parts, parts);
  const inputWav = decodeWav(audioPart.data);
  if (inputWav.duration > 90) throw httpError('音频时长不能超过 90 秒。', 422);
  const result = protectSamples(inputWav.samples, watermarkText, key, options);
  const wavBytes = encodeWav(result.samples, inputWav.sampleRate, 16);
  const outputWav = decodeWav(wavBytes);
  const verification = extractFromSamples(outputWav.samples, key, options);
  const distortion = distortionMetrics(inputWav.samples, outputWav.samples);
  const report = { method_id: methodId, paper: 'Yamni et al., Efficient watermarking algorithm for digital audio/speech signal, Digital Signal Processing 120 (2022) 103251', implementation: 'DWT + DTMT + MLNCML + QIM equivalent reproduction; LER-QIM improvement', algorithm, parameters: { frame_length: options.frameLength, dwt_levels: options.levels, delta: options.delta, log_ratio_step: options.logRatioStep }, input: { filename: audioPart.filename || 'input.wav', sample_rate: inputWav.sampleRate, duration_seconds: Number(inputWav.duration.toFixed(4)), samples: inputWav.samples.length }, watermark: { text_bytes: new TextEncoder().encode(watermarkText).length, frame_count: result.frameCount, capacity_bps: Number((result.frameCount / inputWav.duration).toFixed(4)) }, metrics: { snr_db: Number(distortion.snrDb.toFixed(4)), psnr_db: Number(distortion.psnrDb.toFixed(4)), processing_ms: Number((performance.now() - t0).toFixed(2)) }, extraction: { valid: verification.valid, reason: verification.reason, text: verification.valid ? verification.text : '' }, note: 'MLNCML parameters are derived from the supplied key; the key is not returned. Artifacts are kept in memory for 10 minutes.' };
  const audioArtifact = storeArtifact(wavBytes, 'audio/wav', 'watermarked.wav');
  const reportBytes = Buffer.from(JSON.stringify(report, null, 2));
  const reportArtifact = storeArtifact(reportBytes, 'application/json; charset=utf-8', 'watermark_report.json');
  return { message: verification.valid ? '水印处理完成，盲提取与 CRC-16 校验通过。' : '水印处理完成，但 CRC-16 校验未通过。', artifacts: [ { kind: 'audio', label: '水印音频', filename: 'watermarked.wav', url: audioArtifact.path }, { kind: 'json', label: '提取验证报告', filename: 'watermark_report.json', url: reportArtifact.path } ] };
}
