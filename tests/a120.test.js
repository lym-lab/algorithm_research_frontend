import test from 'node:test';
import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import { validateManifest, validateParameters, defaultsFor } from '../src/lib/contract.js';
import { runAlgorithm } from '../src/services/algorithms.js';

const get = path => readFile(new URL('../public/' + path, import.meta.url));
const method = validateManifest(JSON.parse(await get('methods/a120_voice.json')));

test('A120: 两个模型均有实际输入与输出，样例参数与平台契约一致', async () => {
  const index = JSON.parse(await get('methods/index.json'));
  assert.equal(index.filter(x => x === method.id + '.json').length, 1);
  assert.deepEqual(new Set(method.examples.map(e => e.parameters.model)), new Set(['facodec', 'diffhiervc']));
  for (const example of method.examples) {
    assert.deepEqual(validateParameters(method, { ...defaultsFor(method), ...example.parameters }), {});
    const input = await get(example.input.src);
    const output = await get(example.output.src);
    assert.equal(output.toString('ascii', 0, 4), 'RIFF');
    assert.equal(output.readUInt32LE(24), 16000);
    assert.equal(input.length, output.length);
    assert.notDeepEqual(input, output);
  }
});

test('A120: 实际截取两秒人声，平台提交、推理并下载全部结果', { skip: !process.env.A120_LIVE }, async () => {
  for (const example of method.examples) {
    if (!['both', example.parameters.model].includes(process.env.A120_LIVE)) continue;
    const wav = (await get(example.input.src)).subarray(0, 44 + 2 * 16000 * 2);
    wav.writeUInt32LE(wav.length - 8, 4);
    wav.writeUInt32LE(wav.length - 44, 40);
    const audio = new File([wav], 'two_seconds.wav', { type: 'audio/wav' });
    const result = await runAlgorithm(method, { audio }, { ...defaultsFor(method), model: example.parameters.model });
    console.log(result.message);
    const [baseline, changed, plot] = await Promise.all(result.artifacts.map(async a => {
      const r = await fetch(a.url);
      assert.equal(r.status, 200);
      return Buffer.from(await r.arrayBuffer());
    }));
    assert.equal(wav.length, changed.length);
    assert.equal(wav.length, baseline.length);
    assert.notDeepEqual(baseline, changed);
    assert.equal(plot.toString('ascii', 1, 4), 'PNG');
  }
});
