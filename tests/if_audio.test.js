import test from 'node:test';
import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import { validateManifest, validateParameters, defaultsFor } from '../src/lib/contract.js';

const read = path => readFile(new URL('../public/' + path, import.meta.url));
const entries = JSON.parse(await read('methods/index.json'));
for (const id of ['if_audio_watermark', 'if_audio_custom']) {
  test(id + ' 已登记、参数可用且样例文件有效', async () => {
    assert.equal(entries.filter(entry => entry === id + '.json').length, 1);
    const method = JSON.parse(await read('methods/' + id + '.json'));
    assert.equal(method.id, id);
    validateManifest(method);
    assert.deepEqual(validateParameters(method, defaultsFor(method)), {});
    assert.equal(method.adapter.endpoint, 'http://127.0.0.1:18541/process');
    assert.deepEqual(method.inputs.map(x => x.name), id.endsWith('custom') ? ['audio', 'logo'] : ['audio']);
    for (const example of method.examples) {
      assert.deepEqual(validateParameters(method, example.parameters), {});
      for (const asset of [example.input, example.output]) {
        assert.ok(asset.src.startsWith('samples/' + id + '/'));
        const bytes = await read(asset.src);
        if (asset.kind === 'audio') {
          assert.equal(bytes.toString('ascii', 0, 4), 'RIFF');
          assert.equal(bytes.readUInt32LE(24), 44100);
          assert.equal(bytes.readUInt16LE(22), 1);
          assert.equal(bytes.readUInt16LE(34), 16);
        } else {
          assert.equal(bytes.toString('ascii', 1, 4), 'PNG');
          const side = example.parameters.codec.endsWith('128') ? 128 : 64;
          assert.equal(bytes.readUInt32BE(16), side);
          assert.equal(bytes.readUInt32BE(20), side);
        }
      }
    }
  });
}
