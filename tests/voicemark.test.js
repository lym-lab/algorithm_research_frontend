import test from 'node:test';
import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import { validateManifest, validateParameters, validateFile } from '../src/lib/contract.js';
import { runAlgorithm } from '../src/services/algorithms.js';

const asset = name => readFile(new URL('../public/' + name, import.meta.url));
const config = JSON.parse(await asset('methods/voicemark_a021.json'));
const file = async item => new File([await asset(item.src)], item.src.split('/').at(-1), { type: 'audio/wav' });

test('VoiceMark 目录、样例、表单、音频头与参数', async () => {
  const names = JSON.parse(await asset('methods/index.json'));
  assert.equal(names.filter(n => n === config.id + '.json').length, 1);
  assert.equal(validateManifest(config), config);
  assert.equal(config.adapter.type, 'http');
  assert.equal(config.examples.length, 2);
  for (const sample of config.examples) {
    assert.deepEqual(validateParameters(config, sample.parameters), {});
    assert.equal(validateFile(config.inputs[0], await file(sample.input)), '');
    assert.match(sample.parameters.bits, /^[01]{16}$/);
    const a = await asset(sample.input.src);
    const b = await asset(sample.output.src);
    assert.notDeepEqual(a, b);
    for (const data of [a, b]) {
      assert.equal(data.toString('ascii', 0, 4), 'RIFF');
      assert.equal(data.toString('ascii', 8, 12), 'WAVE');
      assert.equal(data.readUInt32LE(24), 16000);
    }
  }
});

test('VoiceMark HTTP 写入、下载、独立检测、编号校验', { skip: !process.env.VM_LIVE }, async () => {
  const submit = (audio, params) => runAlgorithm(config, {audio}, params, AbortSignal.timeout(120000));
  const read = async (result, kind) => {
    const item = result.artifacts.find(a => a.kind === kind);
    const r = await fetch(item.url, {headers: {Origin:'http://127.0.0.1:5173'}});
    assert.equal(r.status, 200);
    assert.equal(r.headers.get('access-control-allow-origin'), 'http://127.0.0.1:5173');
    return kind === 'json' ? r.json() : new File([await r.blob()], 'download.wav', {type:'audio/wav'});
  };
  for (const [i, example] of config.examples.entries()) {
    const params = example.parameters;
    const result = await submit(await file(example.input), params);
    const [wav, report] = await Promise.all([read(result, 'audio'), read(result, 'json')]);
    assert.equal(report.mode, 'embed');
    assert.equal(report.correct, [16, 14][i]);
    assert.equal(report.registry_row, [2, 0][i]);
    const detected = await submit(wav, {...params, action:'detect'});
    assert.equal(detected.artifacts.length, 1);
    const check = await read(detected, 'json');
    assert.equal(check.mode, 'detect');
    assert.equal(check.bits, report.bits);
    assert.equal(check.registry_row, report.registry_row);
    assert.equal(check.expected, params.bits);
  }
  const input = await file(config.examples[0].input);
  await assert.rejects(submit(input, {action:'embed', bits:'10'}), /16/);
  await assert.rejects(submit(new File(['invalid'],'bad.wav'), {action:'detect'}), /WAV/);
});
