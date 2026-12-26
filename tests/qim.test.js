import test from 'node:test';
import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import { defaultsFor, validateManifest, validateParameters } from '../src/lib/contract.js';

const read = name => readFile(new URL('../public/' + name, import.meta.url));
const json = async name => JSON.parse(await read(name));

test('QIM 配置、索引和输入输出样例彼此一致', async () => {
  const config = validateManifest(await json('methods/qim_desync.json'));
  const catalog = await json('methods/index.json');
  assert.equal(catalog.filter(file => file === config.id + '.json').length, 1);
  assert.equal(config.adapter.type, 'http');
  assert.deepEqual(validateParameters(config, defaultsFor(config)), {});
  const example = config.examples[0];
  assert.deepEqual(validateParameters(config, example.parameters), {});
  const before = await read(example.input.src);
  const after = await read(example.output.src);
  assert.equal(after.toString('ascii', 0, 4), 'RIFF');
  assert.equal(before.length, after.length);
  assert.ok(!before.equals(after));
  const report = await json('samples/qim_desync/report.json');
  assert.equal(report.method, config.id);
  assert.equal(report.reference.length, 180);
  assert.equal(report.extracted, report.reference);
  assert.equal(report.ber, 0);
});

test('QIM 六个演示预设均有可播放的音频和有效参数', async () => {
  const { examples, ...config } = validateManifest(await json('methods/qim_desync.json'));
  assert.deepEqual(examples.map(e => e.parameters.attack), ['none', 'noise', 'crop', 'tempo', 'pitch', 'cascade']);
  assert.deepEqual(examples.map(e=>e.parameters.attack).sort(),
    config.parameters.find(p=>p.name==='attack').options.map(o=>o.value).sort());
  assert.equal(new Set(examples.map(e=>e.output.src)).size, examples.length);
  for (const e of examples) {
    assert.deepEqual(validateParameters(config, e.parameters), {});
    const audio = await read(e.output.src);
    assert.equal(audio.toString('ascii', 0, 4), 'RIFF');
    assert.ok(audio.length > 1000);
  }
});
