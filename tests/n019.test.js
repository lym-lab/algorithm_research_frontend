import test from 'node:test';
import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import { createHash } from 'node:crypto';
import { validateManifest,validateFile,validateParameters } from '../src/lib/contract.js';
import { runAlgorithm } from '../src/services/algorithms.js';
const json=async p=>JSON.parse(await readFile('public/'+p,'utf8'));
const sha=b=>createHash('sha256').update(b).digest('hex');
test('N019 离线验证样例、种子、请求与双结果',async t=>{
  const id='n019', m=await json('methods/'+id+'.json');
  validateManifest(m);
  assert.equal(m.english,'DU-orig-nt');
  assert.doesNotMatch([m.title,m.summary,m.description,m.english].join(' '),/n019/i);
  assert.equal(m.id,id);
  assert.equal((await json('methods/index.json')).filter(x=>x===id+'.json').length,1);
  const audit=await json('samples/'+id+'/provenance.json');
  assert.ok(validateFile(m.inputs[0],null));
  for(const seed of [-1,1.5,2147483648]) assert.ok(validateParameters(m,{seed}).seed);
  assert.equal(m.parameters.find(p=>p.name==='scenario').options.length,8);
  const params={seed:42,scenario:'DU-ecapa-nt',candidates:4};
  assert.deepEqual(validateParameters(m,params),{});
  assert.ok(validateParameters(m,{...params,candidates:3}).candidates);
  assert.ok(validateParameters(m,{...params,scenario:'DU-orig-nt'}).candidates);
  const mock=t.mock.method(globalThis,'fetch',async(url,opt)=>{
    assert.equal(url,m.adapter.endpoint);
    assert.equal(opt.method,'POST');
    assert.equal(opt.body.get('method_id'),id);
    assert.equal(sha(Buffer.from(await opt.body.get('input_file').arrayBuffer())),audit.input);
    return Response.json({artifacts:[{kind:'audio',url:'/files/demo.wav'},{kind:'json',url:'/files/demo.json'}]});
  });
  for(const e of m.examples){
    const input=await readFile('public/'+e.input.src), out=await readFile('public/'+e.output.src);
    assert.equal(sha(input),audit.input);
    assert.equal(sha(out),audit.outputs.find(x=>x.seed===e.parameters.seed).sha256);
    assert.equal(out.readUInt32LE(24),16000);
    assert.equal(out.readUInt16LE(22),1);
    const file=new File([input],'input.wav',{type:'audio/wav'});
    assert.equal(validateFile(m.inputs[0],file),'');
    const r=await runAlgorithm(m,{input_file:file},{...e.parameters,seed:String(e.parameters.seed)});
    assert.deepEqual(JSON.parse(mock.mock.calls.at(-1).arguments[1].body.get('parameters')),e.parameters);
    assert.deepEqual(r.artifacts.map(a=>a.kind),['audio','json']);
  }
});

import { resolveMethod, voiceId, voiceRoutes, switchPosition } from '../src/lib/voiceNavigation.js';

test('论文页三个分区、旧链接和原课程路由互不冲突',()=>{
  for(const [section,route] of voiceRoutes.entries()){
    assert.deepEqual(resolveMethod(route),{id:voiceId,section});
  }
  assert.deepEqual(resolveMethod('/methods/n019'),{id:'n019',section:0});
  assert.equal(resolveMethod('/methods/du-orig-nt').id,'n019');
  assert.equal(resolveMethod('/methods/audio_marker').id,'audio_marker');
  assert.equal(resolveMethod('/methods/n019/unknown').id,undefined);
});
test('在匿名轨末尾切换时保持进度',()=>{
  assert.equal(switchPosition(14.8,14.82),14.8);
  assert.ok(switchPosition(14.84,14.82)>14.81);
  assert.equal(switchPosition(0,14.82),0);
});
