import test from 'node:test';
import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import { defaultsFor, validateManifest, validateParameters, validateFile } from '../src/lib/contract.js';
import { runAlgorithm } from '../src/services/algorithms.js';

const asset = path => readFile(new URL('../public/' + path, import.meta.url));
const method = JSON.parse(await asset('methods/group_a073_maskmark.json'));
const defaults = { mode: 'embed_and_verify', key_id: 0, threshold: 0.73, attack_type: 'none' };

test('MaskMark 目录、音频样例和默认值符合平台契约', async () => {
  const index = JSON.parse(await asset('methods/index.json'));
  assert.equal(index.filter(name => name === 'group_a073_maskmark.json').length, 1);
  assert.equal(validateManifest(method), method);
  assert.deepEqual(defaultsFor(method), defaults);
  assert.deepEqual(validateParameters(method, defaultsFor(method)), {});
  assert.equal(method.examples.length, 1);
  const { input, output, parameters } = method.examples[0];
  assert.deepEqual(parameters, defaults);
  for (const item of [input, output]) {
    assert.equal(item.kind, 'audio');
    assert.equal((await asset(item.src)).toString('ascii', 8, 12), 'WAVE');
  }
  assert.ok(validateFile(method.inputs[0], null));
  assert.ok(validateFile(method.inputs[0], { type: 'audio/wav', size: 25 * 1024 ** 2 + 1 }));
});

test('MaskMark 限制密钥编号、阈值、模式和变换', () => {
  const choices = name => method.parameters.find(p => p.name === name).options.map(o => o.value);
  assert.deepEqual(choices('mode'), ['embed_and_verify', 'embed', 'detect']);
  assert.deepEqual(choices('attack_type'), [
    'none', 'lowpass', 'highpass', 'noise', 'dropout', 'reverb', 'pitch',
    'speed', 'gate', 'mulaw', 'clip', 'eq', 'ogg', 'mp3'
  ]);
  for (const [name, values] of Object.entries({
    key_id: ['', -1, 1.5, 64], threshold: ['', 0.49, 1.01], mode: ['bad'], attack_type: ['bad']
  })) {
    for (const value of values) assert.ok(validateParameters(method, { ...defaults, [name]: value })[name]);
  }
});

test('MaskMark 发送实际音频和 JSON 参数，解析 FastAPI 文件地址及错误', async t => {
  const audio = new File([await asset(method.examples[0].input.src)], 'input.wav', { type: 'audio/wav' });
  const signal = new AbortController().signal;
  const job = 'a'.repeat(32);
  const artifacts = [
    ['audio', 'Processed audio', 'output.wav'],
    ['image', 'MaskMark analysis', 'analysis.png'],
    ['json', 'Watermark report', 'report.json']
  ].map(([kind, label, filename]) => ({ kind, label, filename, url: `/files/${job}/${filename}` }));
  const message = 'Processing complete';
  const mock = t.mock.method(globalThis, 'fetch', async () => Response.json({ message, artifacts }));
  const result = await runAlgorithm(method, { audio }, { ...defaults, key_id: '0', threshold: '0.73' }, signal);
  const [url, request] = mock.mock.calls[0].arguments;
  assert.equal(url, 'http://127.0.0.1:8000/process');
  assert.equal(request.method, 'POST');
  assert.equal(request.signal, signal);
  assert.ok(request.body instanceof FormData);
  assert.deepEqual([...request.body.keys()].sort(), ['audio', 'method_id', 'parameters']);
  assert.equal(request.body.get('method_id'), 'group_a073_maskmark');
  assert.deepEqual(JSON.parse(request.body.get('parameters')), defaults);
  const upload = request.body.get('audio');
  assert.equal(upload.name, audio.name);
  assert.deepEqual(await upload.arrayBuffer(), await audio.arrayBuffer());
  assert.equal(result.message, message);
  assert.deepEqual(result.artifacts, artifacts.map(a => ({ ...a, url: 'http://127.0.0.1:8000' + a.url })));
  mock.mock.mockImplementation(async () => Response.json({ error: 'Unsupported mode' }, { status: 400 }));
  await assert.rejects(runAlgorithm(method, { audio }, defaults, signal), /Unsupported mode/);
});
