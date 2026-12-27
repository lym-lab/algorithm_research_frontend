// Validate the group's method manifest with the platform's own contract module.
import { readFile } from 'node:fs/promises';
import { validateManifest, validateParameters, defaultsFor, normalizeParameters, validateFile } from '../src/lib/contract.js';

const method = JSON.parse(await readFile(new URL('../public/methods/ssvr_tfjf_speech_watermark.json', import.meta.url), 'utf8'));
const index = JSON.parse(await readFile(new URL('../public/methods/index.json', import.meta.url), 'utf8'));

let failed = 0;
const check = (label, fn) => {
  try {
    fn();
    console.log(`  [OK]   ${label}`);
  } catch (err) {
    failed++;
    console.log(`  [FAIL] ${label} -> ${err.message}`);
  }
};

console.log('[manifest] ssvr_tfjf_speech_watermark.json');
check('validateManifest passes', () => {
  const out = validateManifest(method);
  if (out !== method) throw new Error('validateManifest did not return the same object');
});
check('defaults validate', () => {
  const errors = validateParameters(method, defaultsFor(method));
  if (Object.keys(errors).length) throw new Error(JSON.stringify(errors));
});
check('index lists the config file', () => {
  if (!index.includes('ssvr_tfjf_speech_watermark.json')) throw new Error('missing in index.json');
});
check('index keeps the platform entries', () => {
  for (const name of ['image_watermark.json', 'audio_marker.json']) {
    if (!index.includes(name)) throw new Error(`platform entry ${name} was dropped`);
  }
});
check('method id matches the config file name', () => {
  if (method.id !== 'ssvr_tfjf_speech_watermark') throw new Error(`unexpected id ${method.id}`);
});
check('example parameters validate against the schema', () => {
  for (const [i, example] of method.examples.entries()) {
    const errors = validateParameters(method, example.parameters ?? {});
    if (Object.keys(errors).length) throw new Error(`example ${i}: ${JSON.stringify(errors)}`);
    const normalized = normalizeParameters(method, example.parameters ?? {});
    if (typeof normalized.sampling_interval !== 'number') throw new Error(`example ${i}: sampling_interval not numeric`);
  }
});
check('every example source is a resolvable public path', () => {
  for (const [i, example] of method.examples.entries()) {
    for (const item of [example.input, example.output]) {
      if (!item.src.startsWith('samples/ssvr_tfjf_speech_watermark/')) throw new Error(`example ${i}: unexpected src ${item.src}`);
      if (item.src.includes('..')) throw new Error(`example ${i}: path traversal`);
    }
  }
});
check('accept list is consistent with the input kind', () => {
  for (const input of method.inputs) {
    for (const mime of input.accept) {
      if (!mime.startsWith(`${input.kind}/`)) throw new Error(`${mime} does not match kind ${input.kind}`);
    }
  }
});
check('uploaded wav is accepted by the frontend validator', () => {
  const err = validateFile(method.inputs[0], new File(['x'], 'a.wav', { type: 'audio/wav' }));
  if (err) throw new Error(err);
});
check('adapter is an http endpoint without credentials', () => {
  if (method.adapter.type !== 'http') throw new Error('adapter.type must be http');
  if (!/^https?:\/\//.test(method.adapter.endpoint)) throw new Error('endpoint must be absolute');
  if (method.adapter.endpoint.includes('@')) throw new Error('endpoint must not contain credentials');
});
check('manifest carries no secret-like values', () => {
  const raw = JSON.stringify(method);
  for (const bad of ['api_key', 'secret', 'password', 'token', 'Authorization']) {
    if (raw.includes(bad)) throw new Error(`manifest mentions ${bad}`);
  }
});

console.log(failed ? `[FAILED] ${failed} check(s) failed` : '[PASSED] method manifest satisfies the platform contract');
process.exit(failed ? 1 : 0);
