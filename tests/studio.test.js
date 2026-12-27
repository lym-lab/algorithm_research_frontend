import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { createHash } from 'node:crypto';

test('八个场景的目标、版本、WAV 指纹与波形一致',()=>{
  const root='public/samples/n019/';
  const manifest=JSON.parse(readFileSync(root+'studio.json'));
  const peaks=JSON.parse(readFileSync('src/components/n019-peaks.json'));
  const sha=name=>createHash('sha256').update(readFileSync(root+name)).digest('hex');
  assert.equal(sha('input.wav'),manifest.input);
  assert.equal(manifest.outputs.length,16);
  const seen=new Set();
  for(const voice of ['nt','ecapa'])for(const rhythm of ['orig','pred','nt','ecapa']){
    for(const seed of [42,73]){
      const scenario='DU-'+rhythm+'-'+voice;
      const file=scenario+'-'+seed+'.wav';
      const item=manifest.outputs.find(r=>r.scenario===scenario&&r.seed===seed);
      assert.equal(item.generator_step,voice==='nt'?6000:410000);
      assert.equal(item.target_speaker,seed===42?'8536':'1569');
      assert.equal(sha(file),item.sha256);
      assert.equal(peaks[file].length,720);
      seen.add(item.sha256);
    }
  }
  assert.equal(seen.size,16);
});

test('候选筛选按最小帧差选择，保留抽样顺序',()=>{
  const root='public/samples/n019/';
  const rows=JSON.parse(readFileSync(root+'studio.json')).enhanced;
  assert.equal(rows.length,16);
  for(const row of rows){
    const s=row.selection;
    const diffs=s.frames.map(n=>Math.abs(n-s.reference_frames));
    assert.equal(s.selected_index,diffs.indexOf(Math.min(...diffs)));
    assert.equal(row.target_speaker,s.candidate_ids[s.selected_index]);
    assert.equal(new Set(s.candidate_ids).size,row.candidates);
    assert.equal(row.output_duration_seconds,s.frames[s.selected_index]/50);
    const name=row.scenario+'-'+row.seed+'-k'+row.candidates+'.wav';
    assert.equal(createHash('sha256').update(readFileSync(root+name)).digest('hex'),row.sha256);
  }
});
