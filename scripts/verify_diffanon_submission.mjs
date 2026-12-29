import { existsSync, readFileSync, readdirSync, statSync } from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const fail = message => { throw new Error(message); };
const readJson = relative => JSON.parse(readFileSync(path.join(root, relative), 'utf8'));

const index = readJson('public/methods/index.json');
const candidates = index.filter(name => /^(?:group_(?:xx|\d+)|a097)_diffanon\.json$/.test(name));
if (candidates.length !== 1) fail(`方法索引应包含一个 DiffAnon 配置，实际为：${candidates.join(', ')}`);
const manifestName = candidates[0];
const methodId = manifestName.replace(/\.json$/, '');
const method = readJson(`public/methods/${manifestName}`);
if (method.id !== methodId) fail(`方法 ID ${method.id} 与文件名 ${manifestName} 不一致`);
if (method.adapter?.type !== 'http' || !/^https?:\/\//.test(method.adapter.endpoint || '')) fail('DiffAnon 必须配置完整 HTTP 接口');
if (!Array.isArray(method.examples) || method.examples.length < 3) fail('DiffAnon 应提供基础、归因和对话三组样例');

let sampleBytes = 0;
for (const example of method.examples) {
  for (const role of ['input', 'output']) {
    const item = example[role];
    if (item?.kind !== 'audio' || typeof item.src !== 'string') fail(`${example.title} 的 ${role} 不是音频样例`);
    const relative = item.src.replace(/^\/+/, '');
    const absolute = path.join(root, 'public', relative);
    if (!existsSync(absolute)) fail(`样例不存在：public/${relative}`);
    const bytes = readFileSync(absolute);
    if (bytes.length < 44 || bytes.subarray(0, 4).toString() !== 'RIFF' || bytes.subarray(8, 12).toString() !== 'WAVE') fail(`样例不是有效 WAV：public/${relative}`);
    sampleBytes += bytes.length;
  }
}
if (sampleBytes > 20 * 1024 * 1024) fail(`前端样例超过建议的 20 MB：${sampleBytes}`);

const required = [
  `algorithms/${methodId}/server.py`,
  `algorithms/${methodId}/prepare_models.py`,
  `algorithms/${methodId}/models_manifest.json`,
  `algorithms/${methodId}/diffanon/model.py`,
  `docs/${methodId}/PROJECT_REPORT.md`,
  `docs/${methodId}/DiffAnon_项目报告.docx`,
  `docs/${methodId}/PR_BODY_TEMPLATE.md`,
  'slides/DiffAnon_课程大作业答辩.pptx',
  'README.md',
];
for (const relative of required) if (!existsSync(path.join(root, relative))) fail(`缺少必要文件：${relative}`);

for (const relative of [`docs/${methodId}/DiffAnon_项目报告.docx`, 'slides/DiffAnon_课程大作业答辩.pptx']) {
  const header = readFileSync(path.join(root, relative)).subarray(0, 2).toString();
  if (header !== 'PK') fail(`OOXML 文件无效：${relative}`);
}

const ignoredDirectories = new Set(['.git', 'node_modules', 'dist', '.venv', 'models', 'outputs', '__pycache__']);
const forbiddenSuffixes = new Set(['.pt', '.pth', '.safetensors', '.npz']);
let files = 0;
let bytes = 0;

function walk(directory) {
  for (const name of readdirSync(directory)) {
    const absolute = path.join(directory, name);
    const info = statSync(absolute);
    if (info.isDirectory()) {
      if (!ignoredDirectories.has(name)) walk(absolute);
      continue;
    }
    const relative = path.relative(root, absolute).replaceAll('\\', '/');
    if (forbiddenSuffixes.has(path.extname(name).toLowerCase())) fail(`提交目录含模型权重：${relative}`);
    if (info.size >= 100 * 1024 * 1024) fail(`文件达到 GitHub 100 MB 限制：${relative}`);
    files += 1;
    bytes += info.size;
  }
}

walk(root);
const models = readJson(`algorithms/${methodId}/models_manifest.json`);
if (Object.keys(models.files || {}).sort().join(',') !== 'codec.pt,diffusion.pt,mpm.pt,pseudo_pool.npz,speaker.pt') fail('模型清单不完整');

const finalizedMarker = path.join(root, '.diffanon_submission_finalized.json');
if (existsSync(finalizedMarker)) {
  for (const relative of [
    'README.md',
    `public/methods/${manifestName}`,
    `algorithms/${methodId}/server.py`,
    `docs/${methodId}/PR_BODY_TEMPLATE.md`,
  ]) {
    const content = readFileSync(path.join(root, relative), 'utf8');
    if (/group_xx|第\s*XX\s*组|YOUR_ACCOUNT/.test(content)) fail(`最终化后仍有占位符：${relative}`);
  }
} else {
  console.warn('[WARN] 尚未填写实际组号、成员和 GitHub 账号；提交前运行 finalize_diffanon_submission.mjs。');
}

console.log(`[OK] DiffAnon 平台提交结构完整：${files} 个文件，${(bytes / 1024 / 1024).toFixed(2)} MB，前端 WAV ${(sampleBytes / 1024 / 1024).toFixed(2)} MB`);
