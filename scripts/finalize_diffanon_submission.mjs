import { existsSync, readFileSync, readdirSync, renameSync, statSync, writeFileSync } from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const scriptPath = fileURLToPath(import.meta.url);
const root = path.resolve(path.dirname(scriptPath), '..');
const marker = path.join(root, '.diffanon_submission_finalized.json');
const immutableScripts = new Set([
  scriptPath,
  path.join(root, 'scripts', 'verify_diffanon_submission.mjs'),
]);

function usage(message) {
  if (message) console.error(message);
  console.error('用法：node scripts/finalize_diffanon_submission.mjs --group 12 --team "姓名与分工" --account GitHub账号 [--dry-run]');
  process.exit(2);
}

const values = {};
let dryRun = false;
for (let index = 2; index < process.argv.length; index += 1) {
  const token = process.argv[index];
  if (token === '--dry-run') {
    dryRun = true;
    continue;
  }
  if (!['--group', '--team', '--account'].includes(token) || index + 1 >= process.argv.length) usage(`未知或缺少参数：${token}`);
  values[token.slice(2)] = process.argv[++index];
}

if (!/^\d+$/.test(values.group || '')) usage('group 必须是实际数字组号。');
if (!values.team?.trim()) usage('team 必须填写成员与分工。');
if (!/^[A-Za-z0-9-]+$/.test(values.account || '')) usage('account 必须是有效 GitHub 用户名。');
if (existsSync(marker)) usage('此仓库已经完成小组信息最终化；请检查 .diffanon_submission_finalized.json。');

const oldId = 'group_xx_diffanon';
const newId = `group_${values.group}_diffanon`;
const oldBranch = 'group_XX_submission';
const newBranch = `group_${values.group}_submission`;
const renames = [
  [`public/methods/${oldId}.json`, `public/methods/${newId}.json`],
  [`public/samples/${oldId}`, `public/samples/${newId}`],
  [`algorithms/${oldId}`, `algorithms/${newId}`],
  [`docs/${oldId}`, `docs/${newId}`],
];

for (const [from, to] of renames) {
  const source = path.join(root, from);
  const destination = path.join(root, to);
  if (!existsSync(source)) usage(`缺少待重命名路径：${from}`);
  if (existsSync(destination)) usage(`目标路径已经存在：${to}`);
  console.log(`${dryRun ? '[预览]' : '[重命名]'} ${from} -> ${to}`);
}

if (dryRun) {
  console.log(`[预览] 方法 ID：${newId}`);
  console.log(`[预览] 分支：${newBranch}`);
  console.log(`[预览] 团队：第${values.group}组（${values.team}）`);
  console.log(`[预览] GitHub：https://github.com/${values.account}/algorithm_research_frontend`);
  process.exit(0);
}

for (const [from, to] of renames) renameSync(path.join(root, from), path.join(root, to));

const textExtensions = new Set(['.md', '.json', '.js', '.jsx', '.mjs', '.py', '.toml', '.yml', '.yaml', '.txt']);
const skipDirectories = new Set(['.git', 'node_modules', 'dist', '.venv', 'models', 'outputs']);
const files = [];

function collect(directory) {
  for (const name of readdirSync(directory)) {
    const absolute = path.join(directory, name);
    const relative = path.relative(root, absolute).replaceAll('\\', '/');
    const info = statSync(absolute);
    if (info.isDirectory()) {
      if (!skipDirectories.has(name)) collect(absolute);
      continue;
    }
    if (immutableScripts.has(absolute)) continue;
    if (name === '.gitignore' || textExtensions.has(path.extname(name))) files.push({ absolute, relative });
  }
}

collect(root);
const replacements = [
  [oldId, newId],
  [oldBranch, newBranch],
  ['第XX组（提交前填写成员）', `第${values.group}组（${values.team.trim()}）`],
  ['第XX组', `第${values.group}组`],
  ['第 XX 组', `第 ${values.group} 组`],
  ['| 成员与分工 | 待填写 |', `| 成员与分工 | ${values.team.trim()} |`],
  ['YOUR_ACCOUNT', values.account],
];

let changed = 0;
for (const file of files) {
  let content = readFileSync(file.absolute, 'utf8');
  const original = content;
  for (const [from, to] of replacements) content = content.replaceAll(from, to);
  if (file.relative === 'README.md') {
    content = content.replace(
      /> 提交前只剩小组信息需要填写。[\s\S]*?> 可一次性替换组号、团队、仓库链接并重命名方法目录；请把示例参数改成真实信息。\r?\n\r?\n/,
      `> 已完成第${values.group}组提交信息最终化；方法 ID 为 \`${newId}\`，提交分支为 \`${newBranch}\`。\n\n`,
    );
  }
  if (content !== original) {
    writeFileSync(file.absolute, content, 'utf8');
    changed += 1;
  }
}

const metadata = {
  group: values.group,
  team: values.team.trim(),
  account: values.account,
  method_id: newId,
  branch: newBranch,
  finalized_at: new Date().toISOString(),
};
writeFileSync(marker, `${JSON.stringify(metadata, null, 2)}\n`, 'utf8');
console.log(`完成：重命名 ${renames.length} 个路径，更新 ${changed} 个文本文件。`);
console.log(`建议下一步：git switch -c ${newBranch} && npm test && npm run build && git add -A`);
