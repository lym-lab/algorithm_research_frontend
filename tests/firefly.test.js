import test from 'node:test';
import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import {
  defaultsFor, normalizeParameters, validateFile, validateManifest, validateParameters,
} from '../src/lib/contract.js';

const asset = path => readFile(new URL('../public/' + path, import.meta.url));
const json = async path => JSON.parse(await asset(path));
const method = await json('methods/group_n037_firefly_audio.json');

test('语音水印入口唯一，配置、实际样例与参数一致', async () => {
  validateManifest(method);
  assert.equal(method.id, 'group_n037_firefly_audio');
  assert.ok(method.team.includes('N037'));
  const index = await json('methods/index.json');
  assert.equal(index.filter(name => name === method.id + '.json').length, 1);
  const configs = await Promise.all(index.map(file => json('methods/' + file)));
  assert.equal(new Set(configs.map(config => config.id)).size, configs.length);
  const example = method.examples[0];
  assert.deepEqual(defaultsFor(method), example.parameters);
  for (const item of [example.input, example.output]) {
    assert.ok(item.src.startsWith('samples/' + method.id + '/'));
    const wav = await asset(item.src);
    assert.equal(wav.subarray(0, 4).toString(), 'RIFF');
    assert.equal(wav.subarray(8, 12).toString(), 'WAVE');
    assert.equal(wav.readUInt32LE(24), 16000);
  }
  const report = await json('samples/' + method.id + '/report.json');
  assert.equal(report.seed, example.parameters.seed);
  assert.equal(report.selection, example.parameters.selection);
  assert.equal(report.optimization_history.length, 20);
  assert.ok(report.changed_samples > 0);
  assert.deepEqual(report.original_bits, report.recovered_bits);
});

test('水印方法校验随机种子、提取方式和音频格式', () => {
  const values = { seed: '37123', selection: 'reselect' };
  assert.deepEqual(validateParameters(method, values), {});
  assert.deepEqual(normalizeParameters(method, values), { seed: 37123, selection: 'reselect' });
  for (const seed of [-1, 0.5, 2147483648, '']) assert.ok(validateParameters(method, { ...values, seed }).seed);
  assert.ok(validateParameters(method, { ...values, selection: 'other' }).selection);
  assert.ok(validateFile(method.inputs[0], new File(['bad'], 'test.mp3', { type: 'audio/mpeg' })));
  assert.ok(validateFile(method.inputs[0], { size: 4 * 1024 ** 2 + 1, type: 'audio/wav' }));
});
