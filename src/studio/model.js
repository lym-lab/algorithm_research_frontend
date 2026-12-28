import { assetUrl } from '../lib/catalog.js';
export const WATERMARK='speech_latent_watermark';
export const PRIVACY='speech_privacy_porcupine';
export const DEMO_BITS='1100010000100110';

export function initialOptions(method, example=0) {
  return {...method.examples[example].parameters};
}
export function verifyOptions(opts) {
  if (opts.depth) return '';
  if(!opts.bits && opts.mode==='detect') return '';
  return /^[01]{16}$/.test(opts.bits)?'':'请填满 16 位消息，每位可选 0 或 1。';
}
export function acceptFile(item) {
  if(item.type) return item;
  const type={wav:'wav',mp3:'mpeg',ogg:'ogg',flac:'flac'}[item.name.split('.').pop().toLowerCase()];
  return type?new File([item],item.name,{type:'audio/'+type}):item;
}
export async function getFile(url,signal) {
  const result=await fetch(url,{signal,credentials:'omit'});
  if(!result.ok) throw new Error('文件无法读取或已过期，请重新处理。');
  return result.blob();
}
export function sampleReport(method,index) {
  const wm=method.id===WATERMARK;
  const spec=wm?(index?['blind.json']:['latent.json','marked.wav','ec6.wav']):['porcupine.json','code.json'];
  return spec.map(filename=>({kind:filename.endsWith('.json')?'json':'audio',filename,
    url:assetUrl('samples/'+method.id+'/'+filename)}));
}
export async function withReport(artifacts,signal) {
  const source=artifacts.find(a=>/^(latent|blind|porcupine)\.json$/.test(a.filename));
  if(!source) throw new Error('缺少实验报告，请重试。');
  const blob=await getFile(source.url,signal);
  const record=JSON.parse(await blob.text());
  if(!['latent','porcupine'].includes(record.method)) throw new Error('报告格式有误。');
  return {artifacts:artifacts.map(a=>a===source?{...a,blob}:a),record};
}
export const labels={
  'ec6.wav':'重编码','marked.wav':'水印音频','latent.json':'检测报告','blind.json':'盲检报告',
  'porcupine.json':'量化报告','code.json':'量化码字'
};
export function timeLabel(t,decimals=true) {
  t=Number.isFinite(t)?Math.max(0,t):0;
  const tenths=Math.floor(t*10);
  return String(Math.floor(tenths/600)).padStart(2,'0')+':'+String(Math.floor(tenths/10)%60).padStart(2,'0')+(decimals?'.'+tenths%10:'');
}
