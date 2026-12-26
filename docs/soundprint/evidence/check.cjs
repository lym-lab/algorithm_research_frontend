const fs=require('node:fs'),assert=require('node:assert/strict')
const lines=f=>fs.readFileSync(__dirname+'/'+f,'utf8').trim().split(/\r?\n/)
const sum=(a,f)=>a.reduce((s,x)=>s+Number(f(x)),0)
const pct=n=>n.toFixed(2)
let ids
for(const file of ['rates-verified','cascade-verified','recheck-paired']){
 const [header,...rows]=lines(file+'.csv'), keys=header.split(','), paired=file==='recheck-paired'
 const groups=Object.groupBy(rows.map(line=>{
  const v=line.split(',');assert.equal(v.length,keys.length)
  return Object.fromEntries(keys.map((k,i)=>[k,v[i]]))
 }),r=>r.condition||r.codec)
 assert.equal(Object.keys(groups).length,paired?2:file.startsWith('rates')?5:4)
 let subset
 for(const [k,a] of Object.entries(groups)){
  const names=a.map(r=>r.audio||r.source).sort(),n=a.length
  assert.equal(n,paired?256:1310);assert.equal(new Set(names).size,n)
  if(!paired){ids??=names;assert.deepEqual(names,ids)}
  else {subset??=names;assert.deepEqual(names,subset);assert(names.every(x=>ids.includes(x)))}
  const fields=paired?['original_extended','new_extended']:['compressed','full','auto']
  const scores=fields.map(f=>a.map(r=>{const x=+r[f];assert(Number.isInteger(x)&&x>=0&&x<=30);return x}))
  const means=scores.map(b=>sum(b,x=>x)/(n*.3))
  const x=scores[0],y=scores.at(-1)
  const count=f=>x.filter((v,i)=>f(v,y[i])).length
  console.log([k,...means.map(pct),pct(means.at(-1)-means[0]),...scores.map(b=>b.filter(v=>v===30).length),...(paired?[count((v,w)=>v===30&&w===30),count((v,w)=>v<30&&w===30),count((v,w)=>v===30&&w<30),count((v,w)=>v<30&&w<30)]:[count((v,w)=>w>v),count((v,w)=>w===v),count((v,w)=>w<v)])].join('|'))
 }
}
const a=lines('alignment.jsonl').map(s=>JSON.parse(s))
assert.equal(a.length,64);assert.equal(new Set(a.map(r=>r.name)).size,64)
console.log('误差均值、正确位总数、误差下降、位数下降、持平、零延迟、相差一点、重采样正确位、重压一致数')
console.log(...['before','after'].map(k=>sum(a,r=>r[k])/64),...['direct','restored'].map(k=>sum(a,r=>r[k])),...[r=>r.after<r.before,r=>r.direct>r.restored,r=>r.direct===r.restored,r=>r.lag===0,r=>Math.abs(r.lag)===1,r=>r.resampled||0,r=>r.fresh===r.direct].map(f=>sum(a,f)))
