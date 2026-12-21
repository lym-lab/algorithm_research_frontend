// Run with Node 22+ against a running course service.
import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import { runAlgorithm } from '../src/services/algorithms.js';

const base = new URL(process.argv[2] || 'http://127.0.0.1:8765');
const origin = 'http://localhost:5173';
const input = path => readFile(new URL('../public/' + path, import.meta.url));

async function call(id, data, params) {
  const method = JSON.parse(await input('methods/' + id + '.json'));
  method.adapter.endpoint = new URL('/process', base).href;
  const files = { audio: new File([data], '自选录音.wav', { type: 'audio/wav' }) };
  const response = await runAlgorithm(method, files, params, new AbortController().signal);

  const output = {};
  for (const artifact of response.artifacts) {
    const result = await fetch(artifact.url, { headers: { Origin: origin } });
    assert.equal(result.status, 200);
    assert.equal(result.headers.get('Access-Control-Allow-Origin'), origin);
    const bytes = Buffer.from(await result.arrayBuffer());
    if (artifact.kind === 'json') output.report = JSON.parse(bytes);
    if (artifact.kind === 'audio') assert.equal(bytes.toString('ascii', 0, 4), 'RIFF');
    if (artifact.kind === 'image') assert.equal(bytes.toString('ascii', 1, 4), 'PNG');
    output[artifact.filename] = bytes;
  }
  assert.deepEqual(output.report.parameters, params);
  console.log(id, response.message);
  return output;
}

async function verifyDear() {
  const id = 'a054_dear';
  const samples = 'samples/a054_dear/field/';
  const library = JSON.parse(await input(samples + 'manifest.json'));
  // Direct references exercise the upload path without distributing private recordings.
  for (const ref of library.items) {
    const content = await input(samples + ref.filename);
    const { report } = await call(id, content, {
      operation: 'field_' + ref.key,
      payload: ref.payload,
      channel: 'clean',
    });
    assert.equal(report.reference_sha256, ref.sha256);
    assert.equal(report.checks.length, 2);
    assert.ok(report.matches >= 95);
  }

  const audio = await input('samples/a054_dear/source.wav');
  const original = { operation: 'embed', payload: 'A054-DeAR', channel: 'noise' };
  const output = await call(id, audio, original);
  assert.equal(output.report.checks.length, 2);
  assert.ok(output.report.checks[0].matches >= 95);
  assert.ok(output['channel.wav']);

  const extract = { operation: 'extract', channel: 'clean' };
  const result = await call(id, output['dear.wav'], extract);
  assert.equal(result.report.expected, null);
  assert.deepEqual(result.report.checks[0].bits, output.report.checks[0].bits);
  const control = await call(id, output['dear.wav'], { ...extract, payload: 'wrong' });
  assert.ok(control.report.checks[0].matches < 95);
}

async function verifyAudioMarkNet() {
  const id = 'a014_audiomarknet';
  const source = await input('samples/a014_audiomarknet/pauses.wav');
  const output = await call(id, source, { operation: 'embed', model: 'compare', code: 'p238' });
  for (const [i, model] of ['release', 'quiet'].entries()) {
    const expected = output.report.results[i];
    assert.equal(expected.model, model);
    assert.ok(expected.target_hits > 0);
    const params = { operation: 'detect', model, code: 'p238' };
    const result = await call(id, output[model + '.wav'], params);
    assert.deepEqual(result.report.results[0].decoded, expected.decoded);
  }

  const swapped = await call(id, source, { operation: 'embed', model: 'strong', code: 'p225' });
  assert.ok(swapped.report.results[0].target_hits > 0);
}

async function verifyErrors(enabled) {
  const cases = [
    ['unknown', {}, 404],
    ['a054_dear', { operation: 'bad' }, 422],
    ['a014_audiomarknet', { operation: 'embed', model: 'quiet', code: 'p238' }, 422],
  ];
  for (const [key, params, status] of cases) {
    if (key !== 'unknown' && !enabled.includes(key)) continue;
    const body = new FormData();
    body.append('method_id', key);
    body.append('parameters', JSON.stringify(params));
    body.append('audio', new File(['invalid audio'], 'bad.wav', { type: 'audio/wav' }));
    const response = await fetch(new URL('/process', base), {
      method: 'POST',
      body,
      headers: { Origin: origin },
    });
    assert.equal(response.status, status);
    assert.ok((await response.json()).error);
  }

  const expired = await fetch(new URL('/files/expired/old.wav', base));
  assert.equal(expired.status, 404);
  const denied = await fetch(new URL('/process', base), {
    method: 'POST',
    headers: { Origin: 'https://invalid.example' },
  });
  assert.equal(denied.status, 403);
}

const health = await fetch(new URL('/health', base));
assert.equal(health.status, 200);
const { methods } = await health.json();
assert.ok(methods.some(id => ['a054_dear', 'a014_audiomarknet'].includes(id)));
if (methods.includes('a054_dear')) await verifyDear();
if (methods.includes('a014_audiomarknet')) await verifyAudioMarkNet();
await verifyErrors(methods);
console.log('Watermark API PASS', methods);
