import test from 'node:test';
import assert from 'node:assert/strict';
import {readFile} from 'node:fs/promises';
import {validateManifest,defaultsFor,validateParameters} from '../src/lib/contract.js';
test('A088方法配置、索引和样例可访问且遵循契约',async()=>{
 const method=JSON.parse(await readFile('public/methods/group_a088_easy.json','utf8'));
 validateManifest(method);assert.deepEqual(validateParameters(method,defaultsFor(method)),{});
 const index=JSON.parse(await readFile('public/methods/index.json','utf8'));
 assert.equal(index.filter(x=>x==='group_a088_easy.json').length,1);
 for(const ex of method.examples)for(const media of [ex.input,ex.output]){
  const data=await readFile('public/'+media.src);assert.equal(data.subarray(0,4).toString(),'RIFF');
 }
 assert.match(method.description,/自主改版/);assert.equal(method.adapter.endpoint,'http://127.0.0.1:8765/process');
});
