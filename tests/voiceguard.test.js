import test from 'node:test';
import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import { resolveBuiltin } from '../src/lib/catalog.js';
import { defaultsFor, validateManifest } from '../src/lib/contract.js';
import { runAlgorithm } from '../src/services/algorithms.js';

const method = validateManifest(JSON.parse(await readFile(new URL('../public/methods/group_a036_voice_guard.json', import.meta.url), 'utf8')));

test('A036 本地运行时上传、进度和下载均使用本机地址', async (t) => {
  const local = resolveBuiltin(method, '127.0.0.1');
  const requests = [];
  t.mock.method(globalThis, 'fetch', async (url, options) => {
    requests.push(String(url));
    if (options.method === 'POST') {
      const token = options.body.get('progress_token');
      assert.match(token, /^[a-f0-9]{32}$/);
      assert.equal(JSON.parse(options.body.get('parameters')).method, 'vg-fast');
      await new Promise(resolve => setTimeout(resolve, 1100));
      assert.deepEqual(requests, ['http://127.0.0.1:8020/process', `http://127.0.0.1:8020/progress/${token}`]);
      return Response.json({artifacts: [{kind: 'audio', url: './files/task/defended.wav'}]});
    }
    return Response.json({stage: '谱投影'});
  });
  const stages = [];
  const result = await runAlgorithm(local, {}, {...defaultsFor(local), method: 'vg-fast'}, new AbortController().signal, name => stages.push(name));
  assert.deepEqual(stages, ['谱投影']);
  assert.equal(result.artifacts[0].url, 'http://127.0.0.1:8020/files/task/defended.wav');
});

test('本地地址替换只影响 A036，线上配置和其他组保持原样', () => {
  for (const name of ['localhost', '[::1]']) assert.equal(resolveBuiltin(method, name).adapter.endpoint, 'http://127.0.0.1:8020/process');
  assert.equal(resolveBuiltin(method, 'miruikediyikeai.github.io').adapter.endpoint, 'https://121.36.97.231/api/process');
  const other = { ...method, id: 'another_method' };
  assert.equal(resolveBuiltin(other, 'localhost'), other);
});

test('A036 自定义云端地址覆盖本机默认值，进度与结果保留同一代理前缀', () => {
  const target = 'https://lab.example.edu/voice/api/process';
  const cloud = resolveBuiltin(method, 'localhost', target);
  assert.equal(cloud.adapter.endpoint, target);
  assert.equal(new URL('./progress/test', target).href, 'https://lab.example.edu/voice/api/progress/test');
  assert.equal(new URL('./files/job/audio.wav', target).href, 'https://lab.example.edu/voice/api/files/job/audio.wav');
  assert.equal(resolveBuiltin(method, 'localhost', 'http://127.0.0.1:18020/process').adapter.endpoint, 'http://127.0.0.1:18020/process');
  assert.equal(resolveBuiltin(method, 'localhost', '/api/process').adapter.endpoint, 'http://localhost/api/process');
  for (const invalid of ['https://example.com/api', 'file:///process', '//example.com/process', 'https://user:password@example.com/process']) {
    assert.throws(() => resolveBuiltin(method, 'localhost', invalid));
  }
});
