import {test} from 'node:test';
import assert from 'node:assert/strict';
import vm from 'node:vm';
import {readFile} from 'node:fs/promises';
import {encodeWav} from '../src/services/algorithms.js';

const code = await readFile(new URL('../src/services/microphone.worklet.js',import.meta.url),'utf8');
export function capture(samples,rate) {
  let Processor;
  const clips = [];
  vm.runInNewContext(code,{
    sampleRate:rate,
    AudioWorkletProcessor:class {port={postMessage:({pcm})=>{if(pcm) clips.push(pcm);}}},
    registerProcessor:(name,cls)=>{Processor=cls;}
  });
  const node = new Processor();
  for(let i=0;i<samples.length;i+=128) {
    if(!node.process([[samples.subarray(i,i+128)]])) break;
  }
  node.port.onmessage();
  assert.equal(clips.length,1);
  return clips[0];
}
test('麦克风 · 手动停止与 15 秒自动截断只输出一次',()=>{
  for (const n of [12345,48000*16]) {
    const clip=capture(new Float32Array(n).fill(.3),48000);
    assert.equal(clip.length,Math.min(n,48000*15));
    const wav=Buffer.from(encodeWav([clip],48000));
    assert.equal(wav.readUInt32LE(24),48000);
    assert.equal(wav.readUInt32LE(40),clip.length*2);
  }
});
