import test from 'node:test';
import assert from 'node:assert/strict';
import { access, readFile } from 'node:fs/promises';
import { validateManifest, validateParameters, validateFile, normalizeParameters, defaultsFor } from '../src/lib/contract.js';

const readJson = async path => JSON.parse(await readFile(new URL(path, import.meta.url), 'utf8'));

test('A092 DiffVC+ 方法配置、索引条目与样例文件符合平台契约', async () => {
  const index = await readJson('../public/methods/index.json');
  assert.ok(index.includes('a092_diffvc_plus.json'), 'index.json 应包含 a092_diffvc_plus.json');

  const method = await readJson('../public/methods/a092_diffvc_plus.json');
  assert.equal(validateManifest(method), method);
  assert.equal(method.id, 'a092_diffvc_plus');
  assert.equal(method.category, '主动防御');
  assert.deepEqual(validateParameters(method, defaultsFor(method)), {});

  for (const example of method.examples) {
    assert.deepEqual(validateParameters(method, { ...defaultsFor(method), ...example.parameters }), {});
    for (const item of [example.input, example.output]) {
      await access(new URL(`../public/${item.src}`, import.meta.url));
    }
  }
  await access(new URL('../public/samples/a092_diffvc_plus/reference_p228_006.wav', import.meta.url));
  await access(new URL('../public/samples/a092_diffvc_plus/output_light_cloud_stream.wav', import.meta.url));

  const modeValues = method.parameters.find(p => p.name === 'mode').options.map(o => o.value);
  assert.deepEqual(modeValues, ['cloud-reference', 'cloud-generated', 'light-reference', 'light-stream', 'baseline'], '线上配置应仅包含 5 个正式/官方模型');

  const normalized = normalizeParameters(method, { mode: 'cloud-reference', steps: '30', seed: '3700' });
  assert.deepEqual(normalized, { mode: 'cloud-reference', steps: 30, seed: 3700 });
  assert.equal(validateFile(method.inputs[0], new File(['RIFF'], 'src.wav', { type: 'audio/wav' })), '');
  assert.equal(validateFile(method.inputs[1], null), '');
  assert.match(validateFile(method.inputs[0], null), /上传/);
});
