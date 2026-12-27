import test from 'node:test';
import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import { withRuntimeEndpoint } from '../src/lib/runtimeConfig.js';
import { validateManifest } from '../src/lib/contract.js';

test('A076 local mode changes the API without changing the checked-in configuration', async () => {
  const method = JSON.parse((await readFile(new URL('../public/methods/a076_audio_watermark.json', import.meta.url), 'utf8')).replace(/^\uFEFF/, ''));
  const original = structuredClone(method);
  const local = withRuntimeEndpoint(method, 'http://127.0.0.1:8000/process');
  assert.equal(validateManifest(local), local);
  assert.equal(local.adapter.endpoint, 'http://127.0.0.1:8000/process');
  assert.deepEqual(method, original);
  assert.equal(withRuntimeEndpoint(method, ''), method);
  const other = { ...method, id: 'another_method' };
  assert.equal(withRuntimeEndpoint(other, 'http://127.0.0.1:8000/process'), other);
  assert.throws(() => withRuntimeEndpoint(method, 'javascript:alert(1)'));
});
