import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import { createHash } from 'node:crypto';

const read = path => fs.readFileSync(new URL('../'+path,import.meta.url));
const config = JSON.parse(read('public/methods/soundprint.json'));
const sample = file => read('public/samples/soundprint/'+file);
const hash = bytes => createHash('sha256').update(bytes).digest('hex');

test('Soundprint catalog, example and 12 unique model digests', () => {
  assert.equal(JSON.parse(read('public/methods/index.json')).filter(f=>f==='soundprint.json').length,1);
  const result=JSON.parse(sample('report.json'));
  assert.equal(hash(sample('input.wav')),result.input_sha256);
  assert.deepEqual(config.examples[0].parameters,result.parameters);
  const runs=JSON.parse(read('docs/soundprint/CPU-check.json'));
  assert.equal(new Set(runs.map(r=>r.sha256)).size,12);
  for(const r of runs) assert.deepEqual(r.cpu,r.cloud);
  assert.deepEqual(config.parameters[0].options.map(o=>o.value).sort(),
    runs.map(r=>[r.codec,r.length,r.epoch].join('_')).sort());
  assert.equal(result.weight_sha256,runs.find(r=>r.codec===result.codec&&r.length===10&&r.epoch===result.epoch).sha256);
  assert.deepEqual(result.correct_bits,result.decoded.map(s=>[...s].filter((v,i)=>v===result.message[i]).length));
  for(const name of ['marked.wav','compressed.wav']) assert.equal(sample(name).toString('ascii',0,4),'RIFF');
});

for(const codec of ['dac','encodec']) test(codec+' independent holdout, all 10-bit branches',()=>{
  const rows=read('docs/soundprint/'+codec+'.jsonl').toString().trim().split(/\r?\n/).map(s=>JSON.parse(s));
  assert.equal(rows.length,1310);
  assert.equal(new Set(rows.map(x=>x.name)).size,1310);
  const checks=read('docs/soundprint/results.csv').toString().trim().split(/\r?\n/).map(s=>s.split(',')).filter(r=>r[0]==='10'&&r[1]===codec);
  assert.equal(checks.length,10);
  for(const r of checks){
    let bits=0,exact=0,gained=0,lost=0;
    for(const {decoded,expected} of rows){
      const s=decoded[r[2]];
      assert.match(s,/^[01]{10}$/);
      bits += [...s].filter((b,i)=>b===expected[i]).length;
      exact += s===expected;
      gained += s===expected&&decoded.direct!==expected;
      lost += s!==expected&&decoded.direct===expected;
    }
    assert.deepEqual([bits,exact,gained,lost],[4,6,8,9].map(i=>Number(r[i])));
  }
});

test('paired recordings, paper comparison inputs and case transitions',()=>{
  const load = codec => read('docs/soundprint/'+codec+'.jsonl').toString().trim().split(/\r?\n/).map(s=>JSON.parse(s)).map(r=>[r.name,r]);
  const dac=new Map(load('dac')), enc=new Map(load('encodec'));
  assert.deepEqual(new Set(dac.keys()),new Set(enc.keys()));
  for(const [name,before,after] of [['LJ001-0039.wav','1001011000','1001111000'],['LJ002-0301.wav','1111000000','1111000100']]){
    const {decoded}=dac.get(name);
    assert.deepEqual([decoded.direct,decoded.l1_16_mix25],[before,after]);
  }
  for(const [key,expected] of [['l1_20_pure',[883,171,147,109]],['l1_20_mix25',[976,78,32,224]]]){
    const counts=[0,0,0,0];
    for(const {decoded,expected:target} of dac.values()) counts[2*(decoded.direct===target)+(decoded[key]===target)]++;
    assert.deepEqual(counts,expected);
  }
});

test('52 training epochs, two validation views per checkpoint',()=>{
  const rows=read('docs/soundprint/curves.csv').toString().trim().split(/\r?\n/).slice(1);
  const keys=new Set(rows.map(s=>s.split(',').slice(0,4).join()));
  assert.equal(keys.size,104);
  assert.equal(rows.length,104);
  for(const c of ['dac','encodec']) for(let epoch=1;epoch<=20;epoch++){
    for(const b of (epoch<=14?['l1']:['l1','joint'])) for(const v of ['restored','blend25']){
      assert.ok(keys.has([c,epoch,b,v].join()));
    }
  }
});

test('30-bit training ledger counts independent epochs, not evaluation passes',()=>{
  const rows=read('docs/soundprint/epochs30.csv').toString().trim().split(/\r?\n/).slice(1);
  const expected=new Set();
  for(const [codec,last] of [['encodec',27],['dac',20]]){
    for(let e=1;e<=last;e++) expected.add([codec,'l1',e].join());
    for(let e=1;e<=5;e++) expected.add([codec,'cnn',e].join());
    for(const e of [6,7]) expected.add([codec,'joint',e].join());
  }
  for(let e=1;e<=5;e++) expected.add(['both','shared',e].join());
  assert.equal(rows.length,66);
  for(const line of rows){
    const [c,b,e,file,digest]=line.split(',');
    assert.ok(expected.delete([c,b,e].join()));
    assert.ok(file.endsWith('.json'));
    assert.match(digest,/^[a-f0-9]{64}$/);
  }
  assert.equal(expected.size,0);
});

for(const codec of ['dac','encodec']) test(codec+' 30-bit holdout, eight paths',()=>{
  const load = file=>read('docs/soundprint/'+file+'.jsonl').toString().trim().split(/\r?\n/).map(s=>JSON.parse(s));
  const rows=load(codec+'30');
  assert.equal(rows.length,1310);
  assert.deepEqual(new Set(rows.map(r=>r.name)),new Set(load(codec).map(r=>r.name)));
  const paths=read('docs/soundprint/results.csv').toString().trim().split(/\r?\n/).map(s=>s.split(',')).filter(r=>r[0]==='30'&&r[1]===codec);
  assert.equal(paths.length,8);
  for(const r of paths){
    let hits=0,exact=0;
    for(const {expected,decoded} of rows){
      const seq=decoded[r[2]];
      assert.match(expected,/^[01]{30}$/);
      assert.match(seq,/^[01]{30}$/);
      hits += [...seq].filter((v,i)=>v===expected[i]).length;
      exact += seq===expected;
    }
    assert.deepEqual([hits,exact],[+r[4],+r[6]]);
  }
});
