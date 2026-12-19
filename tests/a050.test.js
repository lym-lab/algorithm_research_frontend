import test from 'node:test';
import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import { createHash } from 'node:crypto';
import { validateManifest, defaultsFor, validateFile, validateParameters } from '../src/lib/contract.js';
import { runAlgorithm } from '../src/services/algorithms.js';

const read = name => readFile(new URL('../public/' + name, import.meta.url));
const config = JSON.parse(await read('methods/a050_speech_watermark.json'));
const sample = config.examples[0];
const input = await read(sample.input.src);
const sha256 = data => createHash('sha256').update(data).digest('hex');
const wav = new File([input], 'speech.wav', { type: 'audio/wav' });

test('A050 方法已登记，默认值、样例与素材约束一致', async () => {
  validateManifest(config);
  const index = JSON.parse(await read('methods/index.json'));
  assert.equal(index.filter(name => name === config.id + '.json').length, 1);
  assert.equal(validateFile(config.inputs[0], wav), '');
  assert.deepEqual(defaultsFor(config), sample.parameters);
  assert.deepEqual(validateParameters(config, sample.parameters), {});
  assert.ok(validateParameters(config, { ...sample.parameters, text: 'a'.repeat(65) }).text);
});

test('A050 原始 WAV 与输出 WAV 对应已记录的样例', async () => {
  const output = await read(sample.output.src);
  const report = JSON.parse(await read('samples/a050_speech_watermark/report.json'));
  for (const buf of [input, output]) assert.equal(buf.toString('ascii', 8, 12), 'WAVE');
  assert.notEqual(sha256(input), sha256(output));
  assert.equal(sha256(input), report.input_sha256);
  assert.equal(sha256(output), report.output_sha256);
  assert.equal(report.extracted_text, sample.parameters.text);
  assert.equal(report.error_bits, 0);
});

// Opt in explicitly so ordinary offline tests do not need model files.
if (process.env.A050_LIVE === '1') {
  test('A050 平台真实请求、三种干扰和下载', async () => {
    for (const attack of ['none', 'lowpass', 'noise', 'drop']) {
      const result = await runAlgorithm(config, { input_file: wav },
        { ...sample.parameters, attack }, new AbortController().signal);
      assert.deepEqual(result.artifacts.map(a => a.kind),
        attack === 'none' ? ['audio', 'json'] : ['audio', 'audio', 'json']);
      for (const item of result.artifacts) {
        const response = await fetch(item.url);
        assert.ok(response.ok);
        if (item.kind === 'audio') {
          const data = Buffer.from(await response.arrayBuffer());
          assert.equal(data.toString('ascii', 8, 12), 'WAVE');
          assert.notEqual(sha256(input), sha256(data));
        } else {
          const report = await response.json();
          assert.equal(report.attack, attack);
          assert.equal(report.model, sample.parameters.model);
          assert.equal(report.block_count, 5);
          assert.equal(report.ber_percent, report.error_bits / 512 * 100);
          if (attack === 'none') assert.equal(report.extracted_text, sample.parameters.text);
        }
      }
    }
  });

  test('A050 拒绝格式错误和超长的 UTF-8 消息', async () => {
    await assert.rejects(runAlgorithm(config, { input_file: wav },
      { ...sample.parameters, text: '中'.repeat(22) }), /64/);
    await assert.rejects(runAlgorithm(config, {
      input_file: new File(['invalid'], 'fake.wav', { type: 'audio/wav' })
    }, sample.parameters), /WAV/);
  });
}
