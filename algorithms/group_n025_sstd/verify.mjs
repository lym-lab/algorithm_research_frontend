import assert from 'node:assert/strict';
import fs from 'node:fs';
import {validateManifest,defaultsFor} from '../../src/lib/contract.js';
import {runAlgorithm} from '../../src/services/algorithms.js';
const read = path => fs.readFileSync(new URL('../../public/'+path,import.meta.url));
const m = validateManifest(JSON.parse(read('methods/group_n025_sstd.json')));
assert(JSON.parse(read('methods/index.json')).includes(m.id+'.json'));
for(const ex of m.examples) for (const item of [ex.input,ex.output]) read(item.src);
const input = (name,type) => new File([read('samples/group_n025_sstd/'+name)],name,{type});
const files = {audio:input('input.wav','audio/wav'),watermark:input('watermark.png','image/png')};
const params=defaultsFor(m);
const origin='http://127.0.0.1:5173';
const result=await runAlgorithm(m,files,params);
assert.equal(result.artifacts.length,6);
for(const file of result.artifacts){
 const r=await fetch(file.url,{headers:{Origin:origin}});
 assert(r.ok);
 assert.equal(r.headers.get('access-control-allow-origin'),origin);
 const data=Buffer.from(await r.arrayBuffer());
 assert(data.length>20);
 if(file.kind==='json'){
  const scores=JSON.parse(data);
  assert.equal(scores.baseline.ber,0);
  assert(scores.direct.ber>0);
  assert.equal(scores.corrected.ber,0);
  console.log(scores);
 }else assert(['RIFF','PNG'].includes(data.subarray(0,4).toString('ascii').replace(/^./,x=>x==='R'?x:'')));
}
const control=await runAlgorithm(m,files,{...params,gain:1});
const report=await (await fetch(control.artifacts.find(a=>a.kind==='json').url)).json();
assert.equal(report.direct.ber,0);
await assert.rejects(runAlgorithm(m,{...files,audio:new File(['bad'],'bad.wav',{type:'audio/wav'})},params),/解码/);
for(const args of [{...params,gain:-1},params]){
 const body=new FormData();
 body.set('method_id',m.id);body.set('parameters',JSON.stringify(args));body.set('audio',files.audio);
 if(args.gain<0)body.set('watermark',files.watermark);
 const r=await fetch(m.adapter.endpoint,{method:'POST',body,headers:{Origin:origin}});
 assert.equal(r.status,400);assert((await r.json()).error);
}
console.log('SS-TD integration OK');
