import test from 'node:test';
import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { readFileSync } from 'node:fs';
import { defaultsFor, validateManifest, validateParameters, validateFile } from '../src/lib/contract.js';

const id = 'group_a042_watermark';
const read = path => readFileSync('public/' + path);
const manifest = JSON.parse(read('methods/' + id + '.json'));
const sample = manifest.examples[0];

test('A042 method is registered exactly once with valid sample parameters', () => {
  const index = JSON.parse(read('methods/index.json'));
  assert.equal(index.filter(filename => filename === id + '.json').length, 1);
  assert.equal(validateManifest(manifest).id, id);
  assert.deepEqual(defaultsFor(manifest), sample.parameters);
  assert.deepEqual(validateParameters(manifest, sample.parameters), {});
  const input = new File([read(sample.input.src)], 'input.wav', {type: 'audio/wav'});
  assert.equal(validateFile(manifest.inputs[0], input), '');
});

test('A042 example links the WAVs to the recorded WavMark run', () => {
  const sha = data => createHash('sha256').update(data).digest('hex');
  const output = read(sample.output.src);
  const result = JSON.parse(read('samples/' + id + '/result.json'));
  assert.equal(result.audio_info.input_file_sha256, sha(read(sample.input.src)));
  assert.equal(output.toString('ascii', 0, 4), 'RIFF');
  let pos = 12;
  while (pos + 8 <= output.length && output.toString('ascii', pos, pos + 4) !== 'data') {
    const size = output.readUInt32LE(pos + 4);
    pos += 8 + size + size % 2;
  }
  assert.equal(output.readUInt32LE(pos + 4), 8 * 16000 * 4);
  assert.equal(result.audio_sha256, sha(output.subarray(pos + 8)));
  assert.equal(result.backend, 'wavmark');
  assert.equal(result.seed, sample.parameters.seed);
  assert.equal(result.attacks[0].name, sample.parameters.attack);
  assert.deepEqual(result.request.messages, [sample.parameters.message_a, sample.parameters.message_b]);
  assert.equal(result.messages.length, 2);
  for (const row of result.messages) assert.deepEqual(row.learned, row.truth);
});
