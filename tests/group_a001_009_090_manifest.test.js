import test from 'node:test';
import assert from 'node:assert/strict';
import { existsSync } from 'node:fs';
import { readFile } from 'node:fs/promises';
import { validateManifest, validateParameters, defaultsFor } from '../src/lib/contract.js';

const GROUP_METHODS = [
  'group_a001_009_090_e2e_vguard.json',
  'group_a001_009_090_enkidu_plus.json',
  'group_a001_009_090_cs_guard_anon.json',
];

const readJson = async relPath => JSON.parse(await readFile(new URL(relPath, import.meta.url), 'utf8'));

test('第 A001-009-090 组 3 份方法配置均已注册、符合平台契约且样例文件齐全', async () => {
  const index = await readJson('../public/methods/index.json');
  for (const filename of GROUP_METHODS) {
    assert.ok(index.includes(filename), `index.json 缺少 ${filename}`);
    const method = await readJson(`../public/methods/${filename}`);
    assert.equal(validateManifest(method), method);
    assert.deepEqual(validateParameters(method, defaultsFor(method)), {});
    for (const ex of method.examples) {
      for (const side of ['input', 'output']) {
        const samplePath = new URL(`../public/${ex[side].src}`, import.meta.url);
        assert.ok(existsSync(samplePath), `样例文件缺失: public/${ex[side].src}`);
      }
    }
  }
});

test('第 A001-009-090 组自包含后端与算法核心文件存在于 Fork 仓库内', () => {
  const requiredFiles = [
    '../algorithms/group_a001_009_090_voice_privacy/README.md',
    '../algorithms/group_a001_009_090_voice_privacy/run_all.py',
    '../algorithms/group_a001_009_090_voice_privacy/setup_third_party.py',
    '../algorithms/group_a001_009_090_voice_privacy/start_backend.py',
    '../algorithms/group_a001_009_090_voice_privacy/requirements.txt',
    '../algorithms/group_a001_009_090_voice_privacy/app/backend/main.py',
    '../algorithms/group_a001_009_090_voice_privacy/src/plugins/a001/adapter.py',
    '../algorithms/group_a001_009_090_voice_privacy/src/plugins/a009/adapter.py',
    '../algorithms/group_a001_009_090_voice_privacy/src/plugins/a090/adapter.py',
  ];
  for (const rel of requiredFiles) {
    assert.ok(existsSync(new URL(rel, import.meta.url)), `缺失自包含工程文件: ${rel}`);
  }
});
