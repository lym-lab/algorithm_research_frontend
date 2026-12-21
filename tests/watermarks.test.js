import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { readFile } from 'node:fs/promises';
import test from 'node:test';
import {
  defaultsFor,
  validateFile,
  validateManifest,
  validateParameters,
} from '../src/lib/contract.js';

const load = path => readFile(new URL('../public/' + path, import.meta.url));
const sha256 = data => createHash('sha256').update(data).digest('hex');

for (const id of ['a054_dear', 'a014_audiomarknet']) {
  test(id + ' catalog, audio fixtures and readback records', async () => {
    const index = JSON.parse(await load('methods/index.json'));
    assert.equal(index.filter(name => name === id + '.json').length, 1);

    const method = validateManifest(JSON.parse(await load('methods/' + id + '.json')));
    assert.equal(method.id, id);
    assert.equal(method.adapter.type, 'http');
    assert.deepEqual(validateParameters(method, defaultsFor(method)), {});

    for (const example of method.examples) {
      assert.deepEqual(validateParameters(method, example.parameters), {});
      const source = await load(example.input.src);
      const output = await load(example.output.src);
      const file = new File([source], 'source.wav', { type: 'audio/wav' });
      assert.equal(validateFile(method.inputs[0], file), '');
      assert.equal(output.toString('ascii', 0, 4), 'RIFF');
      assert.notDeepEqual(source, output);

      const report = JSON.parse(await load(example.output.src.replace('.wav', '.json')));
      if (id === 'a054_dear') {
        assert.equal(report.checks[0].bits.length, 100);
        assert.ok(report.checks[0].matches >= 95);
      } else {
        assert.equal(report.results[0].model, example.parameters.model);
        assert.equal(report.target, example.parameters.code);
        assert.equal(report.results[0].decoded.length, 4);
      }
    }
  });
}

test('A054 fixed references and release checksums', async () => {
  const base = 'samples/a054_dear/field/';
  const library = JSON.parse(await load(base + 'manifest.json'));
  const schema = validateManifest(JSON.parse(await load('methods/a054_dear.json')));
  assert.equal(library.items.length, 2);
  for (const item of library.items) {
    assert.equal(sha256(await load(base + item.filename)), item.sha256);
    const params = { operation: 'field_' + item.key, payload: item.payload, channel: 'clean' };
    assert.deepEqual(validateParameters(schema, params), {});
  }

  const manifest = new URL('../algorithms/evidence/freeze.json', import.meta.url);
  const freeze = JSON.parse(await readFile(manifest));
  assert.equal(freeze.checkpoint, library.checkpoint_sha256);
  for (const [path, hash] of Object.entries(freeze.hashes)) {
    const bytes = await readFile(new URL('../' + path, import.meta.url));
    // Text has canonical LF endings. Audio checksums cover the exact WAV bytes.
    const data = path.endsWith('.wav') ? bytes : bytes.toString('utf8').replaceAll('\r\n', '\n');
    assert.equal(sha256(data), hash, path);
  }
});
