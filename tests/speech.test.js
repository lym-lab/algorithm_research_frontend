import test from 'node:test';
import assert from 'node:assert/strict';
import { readFile, stat } from 'node:fs/promises';
import { defaultsFor, validateManifest, validateParameters, normalizeParameters, validateFile } from '../src/lib/contract.js';

const dir = new URL('../public/', import.meta.url);
const read = async path => JSON.parse(await readFile(new URL(path, dir), 'utf8'));
const ids = ['speech_latent_watermark', 'speech_privacy_porcupine'];

test('目录保留平台示例，每个课程方法只登记一次', async () => {
  const names = await read('methods/index.json');
  const list = await Promise.all(names.map(file => read('methods/' + file)));
  assert.equal(new Set(list.map(m => m.id)).size, names.length);
  for (const id of ['image_watermark','audio_marker',...ids]) assert.ok(names.includes(id + '.json'));
  for (const [i, m] of list.entries()) assert.equal(names[i], m.id + '.json');
});

for (const id of ids) test(id + ' 的配置、样例和默认参数符合平台契约', async () => {
  const method = validateManifest(await read('methods/' + id + '.json'));
  assert.equal(method.id, id);
  assert.equal(method.adapter.type, 'http');
  assert.equal(method.inputs[0].name, 'input_file');
  assert.deepEqual(validateParameters(method, defaultsFor(method)), {});
  for (const example of method.examples) {
    const values = { ...defaultsFor(method), ...example.parameters };
    assert.deepEqual(validateParameters(method, values), {});
    const p = normalizeParameters(method, values);
    if (p.mode === 'detect') assert.ok(!('bits' in p));
    if (p.mode === 'embed') assert.match(p.bits, /^[01]{16}$/);
    for (const item of [example.input, example.output]) {
      assert.ok(item.src.startsWith('samples/' + id + '/'));
      assert.ok((await stat(new URL(item.src, dir))).size > 0);
    }
    const data = await readFile(new URL(example.input.src, dir));
    assert.equal(validateFile(method.inputs[0], new File([data], 'test.wav', { type:'audio/wav' })), '');
  }
});
