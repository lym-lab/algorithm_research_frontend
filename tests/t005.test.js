import { cmwPath, cmwRoute, coverage } from '../src/lib/cmw.js';
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import { validateManifest, validateParameters } from '../src/lib/contract.js';
import { resolveMethod } from '../src/lib/voiceNavigation.js';

const read = path => readFile('public/' + path);
const json = async path => JSON.parse(await read(path));

test('两项水印方法的配置、路由与音视频样例一致', async () => {
  const index = await json('methods/index.json');
  for (const id of ['t005_embed', 't005_recover']) {
    assert.equal(index.filter(x => x === id + '.json').length, 1);
    const method = await json('methods/' + id + '.json');
    validateManifest(method);
    assert.equal(resolveMethod('/methods/' + id).id, method.id);
    const example = method.examples[0];
    assert.deepEqual(validateParameters(method, example.parameters), {});
    for (const item of [example.input, example.output]) {
      const bytes = await read(item.src);
      if (item.kind === 'video') assert.equal(bytes.toString('ascii', 4, 8), 'ftyp');
      else assert.equal(bytes.toString('ascii', 0, 4), 'RIFF');
    }
  }
});

test('替换区间与定位报告逐窗对应', async () => {
  const report = await json('samples/t005_recover/intervals.json');
  assert.equal(report.scores.length, 500);
  assert.equal(report.score_stride_ms, 10);
  const marked = report.scores.map(x => x >= report.threshold);
  assert.equal(marked.filter(Boolean).length, 118);
  assert.equal(marked.slice(150, 300).filter(Boolean).length, 118);
  for (const [i, hit] of marked.entries()) {
    assert.equal(hit, report.intervals_seconds.some(([a,b]) => a <= i/100 && i/100 < b));
  }
});


test('两条水印入口均支持试听、处理和方法介绍，保留原方法编号', () => {
  for (const id of ['t005_embed','t005_recover']) {
    for (const section of ['', 'process', 'paper']) {
      const route = cmwPath(id,section).slice(1);
      assert.deepEqual(cmwRoute(route),{id,section});
    }
  }
  assert.equal(cmwRoute('/methods/n019'),null);
  assert.equal(cmwRoute('/methods/t005_embed/unknown'),null);
});

test('三组样例的时间轴、IoU 和音频长度与定位结果匹配', async () => {
  const data = JSON.parse(await readFile('src/pages/cmw-audio.json'));
  const cases = [
    ['same', 't005_recover/intervals.json', [150,300], 118, 118/150],
    ['cross', 'cmw/cross.json', [75,275], 173, .865],
    ['clean', 'cmw/clean.json', null, 0, null]
  ];
  for (const [name,path,range,detected,iou] of cases) {
    const report = await json('samples/'+path);
    const values = data[name];
    assert.equal(report.score_stride_ms,10);
    assert.deepEqual(values.hits,report.scores.map(score=>Number(score>=report.threshold)));
    assert.deepEqual(coverage(values.hits,range),{detected,iou});
    for (const series of [data.original,values.voice,values.output,values.hits]) {
      assert.equal(series.length,500);
    }
    const output=name==='same'?'t005_recover/recovered.wav':'cmw/'+name+'-out.wav';
    for (const file of ['cmw/original.wav','cmw/'+name+'.wav',output]) {
      const content=await read('samples/'+file);
      assert.equal(content.readUInt32LE(24),16000);
      assert.equal(content.readUInt32LE(content.indexOf('data')+4),160000);
    }
    const video=name==='same'?'t005_recover/changed.mp4':'cmw/'+name+'.mp4';
    assert.equal((await read('samples/'+video)).toString('ascii',4,8),'ftyp');
  }
});
