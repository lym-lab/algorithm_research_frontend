import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import { validateManifest } from '../src/lib/contract.js';

test('A059 is indexed and its examples are available from the repository', async () => {
  const path = '../public/methods/';
  const index = JSON.parse(await readFile(new URL(path + 'index.json', import.meta.url), 'utf8'));
  assert.ok(index.includes('group_a059_io_rae.json'));
  const method = validateManifest(JSON.parse(await readFile(new URL(path + 'group_a059_io_rae.json', import.meta.url), 'utf8')));
  assert.equal(method.inputs.length, 1);
  for (const example of method.examples) {
    for (const file of [example.input, example.output]) {
      const payload = await readFile(new URL('../public/' + file.src, import.meta.url));
      const expected = file.src.endsWith('.flac') ? 'fLaC' : 'RIFF';
      assert.equal(payload.toString('ascii', 0, 4), expected);
    }
  }
});
