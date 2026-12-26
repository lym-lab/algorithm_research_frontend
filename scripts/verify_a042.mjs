import assert from 'node:assert/strict';
import { readFile, writeFile } from 'node:fs/promises';
import { validateManifest, validateFile, defaultsFor, validateParameters } from '../src/lib/contract.js';
import { runAlgorithm } from '../src/services/algorithms.js';

const method = validateManifest(JSON.parse(await readFile('public/methods/group_a042_watermark.json')));
const origin = 'http://127.0.0.1:5173';
const sample = method.examples[0];
const audio = new File([await readFile('public/' + sample.input.src)], 'input.wav', {type: 'audio/wav'});
assert.equal(validateFile(method.inputs[0], audio), '');
const defaults = defaultsFor(method);
assert.deepEqual(defaults, sample.parameters);
const base = new URL(method.adapter.endpoint).origin;
const status = await fetch(base + '/health', { headers: { origin } });
assert.equal(status.status, 200, '先启动本机接口并备齐三个模型');
assert.equal(status.headers.get('access-control-allow-origin'), origin);
for (const [params, file] of [[{ message_a: 'abc' }, audio], [{seed: -1}, audio], [{task: 'unknown'}, audio], [{}, new File(['not wav'], 'bad.wav')], [{task: 'origin'}, audio.slice(0, 16044)]]) {
  const body = new FormData();
  body.append('audio', file, 'input.wav');
  body.append('method_id', method.id);
  body.append('parameters', JSON.stringify(params));
  const res = await fetch(method.adapter.endpoint, {method: 'POST', body, headers: {origin}});
  assert.equal(res.status, 422);
  console.log('422', (await res.json()).error);
}
for (const task of ['multiplex', 'origin', 'single']) {
  const values = {...defaults, task};
  assert.deepEqual(validateParameters(method, values), {});
  const start = performance.now();
  const result = await runAlgorithm(method, {audio}, values, AbortSignal.timeout(600000));
  console.log(task, result.message, Math.round(performance.now()-start), 'ms');
  const files = {};
  for (const item of result.artifacts) {
    const response = await fetch(item.url, {headers: {origin}});
    assert.equal(response.status, 200);
    assert.equal(response.headers.get('access-control-allow-origin'), origin);
    files[item.filename] = Buffer.from(await response.arrayBuffer());
    if (item.kind === 'audio') assert.equal(files[item.filename].toString('ascii',0,4),'RIFF');
  }
  const report = JSON.parse(files['result.json']);
  if (task === 'origin') {
    assert.equal(report.conditions.edit_zero.selected_samples, 2560);
    assert.equal(report.conditions.native_pause.selected_samples, 0);
    assert.equal(report.conditions.edit_zero.arms.v2_guard.correct_bits_out_of_32, 32);
    console.log(JSON.stringify(report.conditions));
  } else {
    assert.equal(report.task, task);
    assert.equal(report.attacks[0].name, 'median');
    assert.equal(report.joint_exact.learned, true);
    assert.equal(report.messages.length, task === 'single' ? 1 : 2);
    assert.ok(files['watermarked.wav']);
    assert.ok(files['processed.wav']);
    if (task === 'multiplex' && process.argv.includes('--export-sample')) {
      await writeFile('public/' + sample.output.src, files['processed.wav']);
      await writeFile('public/samples/' + method.id + '/result.json', files['result.json']);
    }
  }
}
console.log('A042 integration passed');
