// Run after starting the local API. Uses the same request builder as the frontend.
import { readFile } from 'node:fs/promises';
import assert from 'node:assert/strict';
import { runAlgorithm } from '../../src/services/algorithms.js';
import { validateManifest } from '../../src/lib/contract.js';

const root = new URL('../../public/', import.meta.url);
const method = validateManifest(JSON.parse(await readFile(new URL('methods/uniap.json', root))));
const example = method.examples[0];
const audio = new File([await readFile(new URL(example.input.src, root))], 'input.wav', { type: 'audio/wav' });
const endpoint = new URL(method.adapter.endpoint);
const health = await fetch(new URL('/health', endpoint));
assert.ok(health.ok, '请检查权重 ZIP 解压位置和模型文件');
const options = method.parameters.find(p => p.name === 'checkpoint').options.map(o => o.value);
assert.deepEqual((await health.json()).checkpoints, options);
const selected = process.argv.includes('--all') ? options : [example.parameters.checkpoint];
for (const checkpoint of selected) {
  const parameters = { ...example.parameters, checkpoint };
  const result = await runAlgorithm(method, { audio }, parameters, AbortSignal.timeout(120000));
  assert.deepEqual(result.artifacts.map(a => a.filename), ['clean.wav', 'protected.wav', 'report.json']);
  for (const artifact of result.artifacts) {
    const res = await fetch(artifact.url, { headers: { Origin: 'http://127.0.0.1:5173' } });
    assert.equal(res.status, 200);
    assert.equal(res.headers.get('access-control-allow-origin'), 'http://127.0.0.1:5173');
    if (artifact.kind === 'audio') {
      const data = Buffer.from(await res.arrayBuffer());
      assert.equal(data.toString('ascii', 0, 4), 'RIFF');
      assert.ok(data.length > 44);
    } else {
      const report = await res.json();
      assert.equal(report.checkpoint, checkpoint);
      assert.equal(report.reference, parameters.reference);
      assert.ok(report.clean.length && report.protected.length);
      assert.ok(Number.isFinite(report.metrics['基线 CER']) && Number.isFinite(report.metrics['攻击后 WER']));
      if (checkpoint === 'Base · seed 0') assert.ok(Math.abs(report.metrics['SNR (dB)'] - 22.766) < 0.01);
      console.log(checkpoint, result.message);
    }
  }
}
