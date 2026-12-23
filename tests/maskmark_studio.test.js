import test from 'node:test';
import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import '../public/samples/group_a073_maskmark/studio/audio.js';

const { validatePlan, labels, envelope } = globalThis.MaskMarkAudio;
test('MaskMark 分步演示入口和三页资源齐全', async () => {
  const base = new URL('../public/', import.meta.url);
  const method = JSON.parse(await readFile(new URL('methods/group_a073_maskmark.json',base)));
  assert.equal(method.step_by_step,true);
  const folder = new URL('samples/'+method.id+'/studio/',base);
  const html = await readFile(new URL('index.html',folder),'utf8');
  for (const name of ['embed','transform','detect']) assert.ok(html.includes('href="#'+name+'"'));
  for (const name of ['studio.css','audio.js','studio.js']) {
    assert.ok(html.includes('"'+name+'"'));
    assert.ok((await readFile(new URL(name,folder))).length > 0);
  }
});

test('变换记录必须含三种不同的训练候选，实际施加的变换须保留候选次序', () => {
  assert.deepEqual(Object.keys(labels), ['lowpass','highpass','noise','dropout','reverb','pitch','speed','gate']);
  const candidates = ['noise','gate','speed'];
  for (const applied of [[], ['gate'], ['noise','speed'], candidates]) {
    const plan = {candidates,applied};
    assert.equal(validatePlan(plan),plan);
  }
  for (const applied of [['lowpass'], ['gate','noise'], ['gate','gate'], ['mp3'], undefined]) {
    assert.throws(()=>validatePlan({candidates,applied}),/变换记录/);
  }
  for (const list of [[], ['noise','noise','speed'], ['lowpass','gate','mp3'], null]) {
    assert.throws(()=>validatePlan({candidates:list,applied:[]}),/变换记录/);
  }
});

test('变换后的播放器按实际波形生成峰值，兼容静音',()=>{
  assert.deepEqual(Array.from(envelope([0,-2,0,.5],2)),[1,.25]);
  assert.deepEqual(Array.from(envelope([0,0,0,0],2)),[0,0]);
});

test('实验模式包含 1 项对照、8 项训练内和 9 项训练外条件，每次只接受选定的一项', () => {
  const { conditions, category, validateExperiment } = globalThis.MaskMarkAudio;
  const names = Object.keys(conditions);
  assert.equal(names.length,18);
  assert.equal(category('clean'),'无变换对照');
  assert.deepEqual(names.filter(n => category(n) === '训练内变换'),Object.keys(labels));
  assert.deepEqual(names.filter(n => category(n) === '训练外变换'),
    ['mp3','ogg','mulaw','compression','phase','clip','eq','silence','stretch']);
  for (const condition of names) {
    const plan = {mode:'experiment',condition,applied:condition === 'clean' ? [] : [condition]};
    assert.equal(validateExperiment(plan,condition),plan);
    assert.throws(()=>validatePlan(plan));
    assert.throws(()=>validateExperiment(plan,condition === 'mp3' ? 'noise' : 'mp3'));
    assert.throws(()=>validateExperiment({...plan,applied:[condition,'noise']},condition));
  }
  assert.throws(()=>validateExperiment({candidates:['noise','pitch','gate'],applied:['noise']},'noise'));
  assert.throws(()=>validateExperiment({mode:'experiment',condition:'clean',applied:['clean']},'clean'));
  assert.throws(()=>validateExperiment({mode:'experiment',condition:'fake',applied:['fake']},'fake'));
});

test('随机变换等概率覆盖 17 种实际变换，排除无变换对照', () => {
  const { randomCondition, conditions } = globalThis.MaskMarkAudio;
  const pool = Object.keys(conditions).filter(id => id !== 'clean');
  assert.equal(pool.length, 17);
  assert.deepEqual(pool.map((_,i) => randomCondition(() => (i + .5) / 17)),pool);
  assert.equal(randomCondition(() => 0),pool[0]);
  assert.equal(randomCondition(() => 1 - Number.EPSILON),pool.at(-1));
});

test('连续变换记录每步实际条件、随机来源和重复项，保留旧记录', () => {
  const { combinePlans } = globalThis.MaskMarkAudio;
  const mp3 = {mode:'experiment',condition:'mp3',applied:['mp3']};
  const noise = {mode:'experiment',condition:'noise',applied:['noise'],random:true};
  const original = {mode:'experiment',condition:'clean',applied:[]};
  const two = combinePlans(mp3,noise);
  const three = combinePlans(two,mp3);
  assert.deepEqual(two.applied,['mp3','noise']);
  assert.deepEqual(three.applied,['mp3','noise','mp3']);
  assert.deepEqual(three.steps,[mp3,noise,mp3]);
  assert.equal(three.mode,'experiment');
  assert.equal(combinePlans(original,noise),noise);
  assert.equal(combinePlans(undefined,mp3),mp3);
  assert.deepEqual(combinePlans(three,original).applied,three.applied);
  const training = {candidates:['gate','speed','reverb'],applied:['speed','reverb']};
  const mixed = combinePlans(training,noise);
  assert.deepEqual(mixed.applied,['speed','reverb','noise']);
  assert.deepEqual(mixed.steps,[training,noise]);
  assert.equal(mixed.mode,'combined');
});
