import test from 'node:test';
import assert from 'node:assert/strict';
import {readFile} from 'node:fs/promises';
import {validateManifest, validateParameters, defaultsFor} from '../src/lib/contract.js';
import {runAlgorithm} from '../src/services/algorithms.js';

const read = path => readFile(new URL('../public/' + path, import.meta.url));
const method = JSON.parse(await read('methods/speechguard.json'));
const example = method.examples[0];
test('SpeechGuard 配置、索引和音频样例', async () => {
  validateManifest(method);
  const full = method.examples[1];
  assert.deepEqual(validateParameters(method, full.parameters), {});
  assert.ok((await read(full.output.src)).length > 1000);
  assert.deepEqual(validateParameters(method, defaultsFor(method)), {});
  assert.deepEqual(validateParameters(method, example.parameters), {});
  assert.ok(JSON.parse(await read('methods/index.json')).includes(method.id + '.json'));
  for (const item of [example.input, example.output])
    assert.equal((await read(item.src)).subarray(0,4).toString(), 'RIFF');
});
test('SpeechGuard 真机接口与下载', {skip: !process.env.SG_LIVE}, async () => {
  const audio = new File([await read(example.input.src)], 'test.wav', {type:'audio/wav'});
  const res = await runAlgorithm(method, {audio}, example.parameters, AbortSignal.timeout(30000));
  const response = await fetch(res.artifacts[0].url);
  assert.ok(response.ok);
  const actual = Buffer.from(await response.arrayBuffer());
  const expected = await read(example.output.src);
  assert.equal(actual.length, expected.length);
  for (let i=44; i<actual.length; i+=2)
    assert.ok(Math.abs(actual.readInt16LE(i)-expected.readInt16LE(i))<=1);
});

test('分角色样例含真实频谱、掩码和恢复音轨', async () => {
  const get = name => read('samples/speechguard/' + name);
  const report = JSON.parse(await get('report.json'));
  const [collab, admin] = await Promise.all(['collab.wav','admin.wav'].map(get));
  assert.ok(report.masks.length);
  assert.equal(collab.length,admin.length);
  for (const [a,b] of report.masks) {
    const from = 44 + 2*Math.round(a*16000), to = 44 + 2*Math.round(b*16000);
    assert.ok(collab.subarray(from,to).every(byte => !byte));
    assert.ok(admin.subarray(from,to).some(Boolean));
  }
  assert.equal((await get('spectra.png')).readUInt32BE(20),864);
});
test('真实分角色请求、手动补充与公开版隔离', {skip: !process.env.SG_FULL}, async () => {
  const audio = new File([await read(example.input.src)], 'test.wav', {type:'audio/wav'});
  const run = (mode,ranges='') => runAlgorithm(method,{audio},{...example.parameters,mode,ranges},AbortSignal.timeout(240000));
  await assert.rejects(run('lab','0-99'),/时长/);
  const lab = await run('lab','0.4-0.5');
  assert.deepEqual(lab.artifacts.map(a=>a.filename),['public.mp3','voice.wav','masked.wav','collab.wav','admin.wav','encrypted.mp3','spectra.png','report.json']);
  for(const item of lab.artifacts) {
    const res = await fetch(item.url,{headers:{Origin:'http://127.0.0.1:4173'}});
    assert.equal(res.headers.get('Access-Control-Allow-Origin'),'http://127.0.0.1:4173');
    assert.ok(res.ok);
    if (item.filename==='encrypted.mp3') assert.match(res.headers.get('content-disposition'),/^attachment/);
    if (item.kind==='json') {
      const r = await res.json();
      assert.ok(r.hits.some(h=>h.category==='manual'));
      assert.ok(r.masks.some(([a,b])=>a<=.4&&b>=.5));
    } else assert.ok((await res.arrayBuffer()).byteLength > 1000);
  }
  const pub = await run('full');
  assert.deepEqual(pub.artifacts.map(a=>a.filename),['public.mp3']);
  assert.equal((await fetch(new URL('admin.wav',pub.artifacts[0].url))).status,404);
});

import {capture} from './microphone.js';
import {encodeWav} from '../src/services/algorithms.js';
test('麦克风 · 样例经采集器和 WAV 编码后生成分角色结果',{skip:!process.env.SG_FULL},async()=>{
  const base=new URL('../public/',import.meta.url);
  const method=JSON.parse(await readFile(new URL('methods/speechguard.json',base)));
  const wav=await readFile(new URL('samples/speechguard/input.wav',base));
  const offset=wav.indexOf('data')+8;
  const samples=Float32Array.from({length:(wav.length-offset)/2},(_,i)=>wav.readInt16LE(offset+i*2)/32768);
  const file=new File([encodeWav([capture(samples,16000)],16000)],'recording.wav',{type:'audio/wav'});
  const res=await runAlgorithm(method,{audio:file},{mode:'lab',level:'standard',demo:false,ranges:'0.4-0.6'},AbortSignal.timeout(240000));
  assert.ok(res.artifacts.some(a=>a.filename==='admin.wav'));
  const report=await (await fetch(res.artifacts.find(a=>a.filename==='report.json').url)).json();
  assert.ok(report.masks.some(([a,b])=>a<=.4&&b>=.6));
});

test('密文试听与静音版不同，试听只衰减保护区间',async()=>{
  const get = name => read('samples/speechguard/' + name);
  const [wav,voice,raw,quiet] = await Promise.all(['masked.wav','lab-voice.wav','encrypted.mp3','lab-public.mp3'].map(get));
  const {masks,encrypted_mp3} = JSON.parse(await get('report.json'));
  assert.equal(encrypted_mp3,true);
  assert.notDeepEqual(raw,quiet);
  assert.equal(raw.length,quiet.length);
  let peak=0;
  for(let pos=44;pos<wav.length;pos+=2){
    const t=(pos-44)/32000;
    if(masks.some(([a,b])=>t>=a && t<b)) peak=Math.max(peak,Math.abs(wav.readInt16LE(pos)));
    else assert.equal(wav.readInt16LE(pos),voice.readInt16LE(pos));
  }
  assert.ok(peak>0 && peak<=1475);
});
