#!/usr/bin/env node
import fs from 'node:fs/promises';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { runLargeValidation } from './src/large_validation.mjs';

const root = path.dirname(fileURLToPath(import.meta.url));
const t0 = Date.now();
const result = await runLargeValidation({ projectRoot: root, onProgress: p => { if (p.done % 20 === 0 || p.done === p.total) console.error('large validation ' + p.done + '/' + p.total); } });
await fs.writeFile(path.join(root, 'results', 'large-validation-results.json'), JSON.stringify(result, null, 2));
const rows = [['scenario','baseline_mean_ber','baseline_std','improved_mean_ber','improved_std','paired_wins','ties','paired_losses']];
for (const name of result.summary.attacks) { const x = result.summary.byAttack[name]; rows.push([name, x.baseline.mean, x.baseline.std, x.improved.mean, x.improved.std, x.wins, x.ties, x.losses]); }
await fs.writeFile(path.join(root, 'results', 'large-validation-summary.csv'), rows.map(r => r.join(',')).join('\n') + '\n');
console.log(JSON.stringify({ clips: result.meta.clips.length, runs: result.meta.totalRuns, evaluations: result.meta.totalAttackEvaluations, elapsedSeconds: (Date.now()-t0)/1000 }, null, 2));
