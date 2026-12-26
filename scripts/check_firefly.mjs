// Live check through the same method configuration and adapter used in the browser.
// Start the Python server and the Vite dev server before running this script.
import assert from 'node:assert/strict';
import { validateManifest } from '../src/lib/contract.js';
import { runAlgorithm } from '../src/services/algorithms.js';

const base = 'http://127.0.0.1:5173/';
async function get(path) {
  const response = await fetch(new URL(path, base), {signal: AbortSignal.timeout(10000)});
  assert.ok(response.ok, path + ' ' + response.status);
  return response;
}
const filename = 'group_n037_firefly_audio.json';
assert.ok((await (await get('methods/index.json')).json()).includes(filename));
const method = validateManifest(await (await get('methods/' + filename)).json());
const example = method.examples[0];
const blob = await (await get(example.input.src)).blob();
const input = new File([blob], 'input.wav', {type: blob.type});
const files = {[method.inputs[0].name]: input};
const result = await runAlgorithm(method, files, example.parameters, AbortSignal.timeout(30000));
assert.deepEqual(result.artifacts.map(item => item.kind).sort(), ['audio', 'image', 'json']);
for (const item of result.artifacts) {
  const response = await fetch(item.url, {headers: {Origin: new URL(base).origin}, signal: AbortSignal.timeout(5000)});
  assert.equal(response.status, 200);
  assert.equal(response.headers.get('access-control-allow-origin'), new URL(base).origin);
  if (item.kind === 'json') {
    const report = await response.json();
    assert.equal(report.seed, example.parameters.seed);
    assert.equal(report.selection, example.parameters.selection);
    assert.equal(report.optimization_history.length, 20);
    assert.equal(report.correct_bits, 150);
    assert.ok(report.changed_samples > 0);
  } else {
    const bytes = Buffer.from(await response.arrayBuffer());
    if (item.kind === 'audio') assert.equal(bytes.toString('ascii', 0, 4), 'RIFF');
    if (item.kind === 'image') assert.equal(bytes.toString('ascii', 1, 4), 'PNG');
  }
}
console.log(result.message);
