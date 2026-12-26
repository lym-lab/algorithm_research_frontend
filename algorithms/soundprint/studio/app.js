'use strict'
const el=id=>document.getElementById(id), all=s=>[...document.querySelectorAll(s)]
const records=JSON.parse(el('record').textContent),names={encodec:'EnCodec',dac:'DAC'}
const audio=el('audio'),wave=el('wave'),controls=el('controls'),charts=document.querySelector('.charts')
const labels=['目标水印','嵌入后','压缩后','恢复后','扩展解码']
const token=name=>getComputedStyle(document.documentElement).getPropertyValue('--'+name).trim()
const clamp=(v,a,b)=>Math.max(a,Math.min(b,v))
const text=(id,v)=>el(id).textContent=v
const pct=(n,total)=>(100*n/total).toFixed(2)+'%'
let model='dac',lengthBits=10,dirty=false
let result,resultName,selectedFile,previewURL,pcm,duration,zoom=1,start=0,frame,probeX=0,probeY=0,bit=0,comparison,waiting=false,recorded,example='LJ001-0010.wav'
function status(msg,state=''){text('status',msg);el('status').dataset.state=state}
function error(msg){text('notice',msg);status('请检查实验设置','error')}
function changed(){
 if(waiting)return
 dirty=true
 status('参数已变更，结果待更新')
 text('notice','')
 el('export').disabled=true
}
function draw(){
 if(!pcm)return
 const W=wave.clientWidth,H=wave.clientHeight,ratio=devicePixelRatio||1
 wave.width=Math.round(W*ratio);wave.height=Math.round(H*ratio)
 const ctx=wave.getContext('2d');ctx.scale(ratio,ratio)
 const span=duration/zoom,mid=(H+20)/2
 ctx.font='11px '+token('mono')
 const ideal=span*72/W,base=10**Math.floor(Math.log10(ideal))
 const step=base*[1,2,5,10].find(v=>v*base>=ideal)
 const ms=step<.1,unit=ms?' ms':' s'
 const label=t=>ms?Math.round(t*1000)+unit:Number(t.toFixed(2))+unit
 const last=label(start+span)
 ctx.textAlign='right';ctx.fillStyle=token('sub');ctx.fillText(last,W,12)
 const stop=W-ctx.measureText(last).width-12
 for(let t=Math.ceil(start/step)*step;t<start+span;t+=step){
  const x=Math.round((t-start)*W/span)
  ctx.fillStyle=token('line');ctx.fillRect(x,20,1,H-20)
  ctx.fillStyle=token('sub');ctx.textAlign='left'
  if(x+ctx.measureText(label(t)).width<stop)ctx.fillText(label(t),x,12)
 }
 for(let i=0;i<=4;i++){
  ctx.fillStyle=token(i===2?'edge':'line');ctx.fillRect(0,Math.round(20+i*(H-21)/4),W,1)
 }
 if(result.timing?.pad_samples){
  const x=((result.samples-result.timing.pad_samples)/result.sample_rate-start)*W/span
  if(x>=0&&x<W){ctx.save();ctx.setLineDash([3,4]);ctx.strokeStyle=token('sub');ctx.beginPath();ctx.moveTo(x,20);ctx.lineTo(x,H);ctx.stroke();ctx.restore()}
 }
 ctx.fillStyle=token('wave')
 for(let x=0;x<W;x++){
  let min=32767,max=-32768
  const end=Math.min(pcm.length,Math.ceil((start+(x+1)*span/W)*result.sample_rate))
  for(let i=Math.floor((start+x*span/W)*result.sample_rate);i<end;i++){min=Math.min(min,pcm[i]);max=Math.max(max,pcm[i])}
  const scale=(H-21)/65536
  ctx.fillRect(x,mid-max*scale,1,Math.max(1,(max-min)*scale))
 }
}
function update(){
 if(!result)return
 const t=audio.currentTime,span=duration/zoom
 if(t<start||t>start+span){start=clamp(t-span*.2,0,duration-span);draw()}
 el('cursor').style.left=clamp((t-start)/span*100,0,100)+'%'
 text('time',t.toFixed(2)+' / '+duration.toFixed(2)+' s')
 el('seek').style.setProperty('--progress',100*t/duration+'%')
 el('seek').value=t/duration*10000
 el('seek').setAttribute('aria-valuetext',t.toFixed(2)+' 秒')
}
function refresh(){cancelAnimationFrame(frame);update();if(!audio.paused)frame=requestAnimationFrame(refresh)}
function magnify(value){
 zoom=value;const span=duration/zoom
 start=clamp(audio.currentTime-span/2,0,duration-span)
 el('less').disabled=zoom===1;el('more').disabled=zoom===16
 text('zoom',zoom+'×');draw();update()
}
el('less').onclick=()=>magnify(zoom/2)
el('more').onclick=()=>magnify(zoom*2)
new ResizeObserver(draw).observe(wave)
function play(){audio.play().catch(e=>{if(e.name!=='AbortError')error('音频播放失败，请重新选择音轨。')})}
function track(key,reset=false){
 const time=reset?0:audio.currentTime,resume=!reset&&!audio.paused
 audio.pause()
 const raw=Uint8Array.from(atob(result[key]),c=>c.charCodeAt(0))
 pcm=new Int16Array(raw.buffer,raw.byteLength-result.samples*2)
 audio.src='data:audio/wav;base64,'+result[key]
 audio.currentTime=time
 all('[data-audio]').forEach(b=>b.setAttribute('aria-pressed',b.dataset.audio===key))
 if(reset)magnify(1);else draw()
 audio.onloadedmetadata=()=>{audio.currentTime=time;update()}
 if(resume)play()
}
all('[data-audio]').forEach(b=>b.onclick=()=>track(b.dataset.audio))
el('play').onclick=()=>audio.paused?play():audio.pause()
audio.onplay=()=>{el('preview').pause();text('play','Ⅱ');el('play').ariaLabel='暂停';refresh()}
audio.onpause=()=>{text('play','▶');el('play').ariaLabel='播放';refresh()}
el('preview').onplay=()=>audio.pause()
audio.ontimeupdate=update
el('seek').oninput=e=>{audio.currentTime=duration*e.target.value/10000;update()}
wave.onclick=e=>{audio.currentTime=start+duration/zoom*e.offsetX/wave.clientWidth;update()}

// The service returns 320 × 128 area-averaged magnitude bins encoded on a shared 8-bit dB scale.
const palette=token('magma').split(',').map(hex=>[1,3,5].map(i=>parseInt(hex.trim().slice(i,i+2),16)))
const lut=Array.from({length:256},(_,v)=>{
 const f=v*(palette.length-1)/255,k=Math.min(palette.length-2,Math.floor(f))
 return [...palette[k].map((a,j)=>Math.round(a+(f-k)*(palette[k+1][j]-a))),255]
})
let spectra=[],factor=1,px=0,py=0,focusX=160,focusY=64
const plots=all('figure')
const diffOn=()=>el('diff').ariaPressed==='true'
function inspect(x,y){
 probeX=clamp(x,px,px+320/factor-1);probeY=clamp(y,py,py+128/factor-1)
 focusX=probeX;focusY=probeY
 charts.style.setProperty('--x',(probeX+.5-px)*factor/3.2+'%')
 charts.style.setProperty('--y',(probeY+.5-py)*factor/1.28+'%')
 charts.classList.add('inspect')
 const values=spectra.map(a=>a[probeY*320+probeX]*95/255-65)
 plots.forEach((p,i)=>p.querySelector('output').textContent='≈'+(i===2&&diffOn()?Math.abs(values[2]-values[1]):values[i]).toFixed(1)+' dB')
 text('readout',((probeX+.5)*duration/320).toFixed(2)+' s   '+((127.5-probeY)*result.sample_rate/256000).toFixed(2)+' kHz   Δ '+(values[2]-values[1]).toFixed(1)+' dB')
}
function clearProbe(){
 charts.classList.remove('inspect')
 plots.forEach(p=>p.querySelector('output').textContent='')
 text('readout','')
}
function ticks(top,bottom,height){
 const span=top-bottom,ideal=span/Math.max(2,Math.floor(height/42)),base=10**Math.floor(Math.log10(ideal))
 const step=base*[1,2,5,10].find(v=>v*base>=ideal)
 const values=[top]
 for(let v=Math.floor(top/step)*step;v>bottom;v-=step)
  if(Math.min(top-v,v-bottom)*height/span>=26)values.push(v)
 return [...values,bottom].map((v,i)=>'<span style="position:absolute;top:'+(top-v)*100/span+'%">'+(i?'':'kHz<br>')+Number(v.toFixed(3))+'</span>').join('')
}
function paint(){
 clearProbe()
 const w=320/factor,h=128/factor
 const max=result.sample_rate/2000
 plots.forEach((p,i)=>{
  const diff=i===2&&diffOn()
  p.querySelector('figcaption').firstChild.nodeValue=diff?'|Δ| · 0–95 dB':['嵌入水印后','压缩后','恢复后'][i]
  p.classList.toggle('difference',diff)
  const c=p.querySelector('canvas')
  c.width=w;c.height=h
  const ctx=c.getContext('2d'),im=ctx.createImageData(w,h)
  for(let j=0;j<w*h;j++){
   const k=(py+Math.floor(j/w))*320+px+j%w
   im.data.set(lut[diff?Math.abs(spectra[2][k]-spectra[1][k]):spectra[i][k]],j*4)
  }
  ctx.putImageData(im,0,0)
  p.querySelector('.freq').innerHTML=ticks(max*(1-py/128),max*(1-(py+h)/128),c.clientHeight)
  const line=p.querySelector('.padline'),pad=result.timing?.pad_samples
  const x=((1-pad/result.samples)*320-px)/w
  line.hidden=!(pad>0&&x>0&&x<1)
  if(!line.hidden)line.style.left=x*100+'%'
  p.querySelector('.axis').innerHTML=[0,.5,1].map(v=>'<span>'+((px+w*v)*duration/320).toFixed(2)+(v===1?' s':'')+'</span>').join('')
 })
 text('factor',factor+'×')
 el('out').disabled=factor===1;el('in').disabled=factor===8
}
function resizePlot(f){
 factor=clamp(f,1,8)
 px=clamp(Math.round(focusX-160/factor),0,320-320/factor)
 py=clamp(Math.round(focusY-64/factor),0,128-128/factor)
 paint()
}
function setupPlots(){
 spectra=result.spectra.map(v=>Uint8Array.from(atob(v),c=>c.charCodeAt(0)))
 focusX=probeX=160;focusY=probeY=64
 text('range','预测谱权重 '+result.blend*100+'%'+(result.timing?.pad_samples?' · 虚线后为输入补齐区':''))
 el('range').title='网络处理前 512 个频点，最高中心频率 '+(511*result.sample_rate/1024000).toFixed(3)+' kHz；奈奎斯特频点沿用压缩谱。'
 plots.forEach((p,i)=>{
  p.innerHTML='<figcaption>图<output></output></figcaption><div class="plane" tabindex="0" aria-label="频谱，方向键定位，双击放大"><canvas></canvas><i class="padline" hidden></i><div class="freq"></div></div><div class="axis"></div>'
  const area=p.querySelector('.plane')
  area.onpointermove=e=>{const r=area.getBoundingClientRect();inspect(px+Math.floor((e.clientX-r.left)*320/r.width/factor),py+Math.floor((e.clientY-r.top)*128/r.height/factor))}
  area.onpointerdown=area.onpointermove
  area.ondblclick=()=>resizePlot(factor===8?1:factor*2)
  area.onpointerleave=area.onblur=clearProbe
  area.onfocus=()=>inspect(probeX,probeY)
  area.onkeydown=e=>{
   if(e.key==='Escape')return resizePlot(1)
   if(e.key==='Enter')return area.ondblclick()
   const d={ArrowLeft:[-1,0],ArrowRight:[1,0],ArrowUp:[0,-1],ArrowDown:[0,1]}[e.key]
   if(d){e.preventDefault();inspect(probeX+d[0],probeY+d[1])}
  }
 })
 resizePlot(1)
}
new ResizeObserver(()=>{if(spectra.length)paint()}).observe(charts)
el('in').onclick=()=>resizePlot(factor*2)
el('out').onclick=()=>resizePlot(factor/2)
for(const id of ['normal','diff'])el(id).onclick=()=>{
 el('diff').ariaPressed=String(id==='diff')
 el('normal').ariaPressed=String(id==='normal')
 paint()
}
let pinned=null
const groups=all('[data-group]')
function highlight(key){
 const set=key?comparison[key]:[]
 all('#bits b').forEach(b=>b.classList.toggle('marked',set.includes(Number(b.dataset.index)+1)))
 groups.forEach(b=>b.ariaPressed=String(pinned===b.dataset.group))
 if(key)text('bitInfo',groups.find(b=>b.dataset.group===key).title+' · '+set.join('、'))
 else {
  const detail=(label,a)=>label+' '+a.length+' 位'+(a.length&&a.length<=3?'（'+a.join('、')+'）':'')
  text('bitInfo',detail('修正',comparison.fixed)+' · '+detail('新增错误',comparison.added))
 }
}
for(const btn of groups){
 const key=btn.dataset.group
 btn.title=btn.getAttribute('aria-label')
 btn.onmouseenter=btn.onfocus=()=>{if(!btn.disabled)highlight(key)}
 btn.onmouseleave=btn.onblur=()=>highlight(pinned)
 btn.onclick=()=>{pinned=pinned===key?null:key;highlight(pinned)}
}
function markBit(index){
 bit=clamp(index,0,result.message.length-1)
 all('#bits b').forEach(b=>b.classList.toggle('marked',Number(b.dataset.index)===bit))
 const kind=comparison.fixed.includes(bit+1)?'已修正':comparison.added.includes(bit+1)?'新增错误':result.decoded[2][bit]===result.message[bit]?'正确':'未修正'
 text('bitInfo','第 '+(bit+1)+' 位 · 目标 '+result.message[bit]+' · 恢复 '+result.decoded[2][bit]+' · '+kind)
}
function unmark(){highlight(pinned)}
el('bits').onkeydown=e=>{
 if(['ArrowLeft','ArrowRight','ArrowUp','ArrowDown'].includes(e.key)){
 e.preventDefault()
 const cols=getComputedStyle(document.querySelector('.indices')).gridTemplateColumns.split(' ').length
 markBit(bit+({ArrowLeft:-1,ArrowRight:1,ArrowUp:-cols,ArrowDown:cols}[e.key]))
 }
}
el('bits').onfocus=()=>markBit(bit)
el('bits').onmouseleave=el('bits').onblur=unmark
function analyze(data){
 const n=data.message.length,errors=[],added=[],fixed=[],kept=[],remaining=[]
 const counts=data.decoded.map(s=>[...s].filter((v,i)=>v===data.message[i]).length)
 for(let i=0;i<n;i++){
 const was=data.decoded[1][i]===data.message[i],now=data.decoded[2][i]===data.message[i]
 if(!now)errors.push(i+1)
 if(was===now)(now?kept:remaining).push(i+1)
 if(was&&!now)added.push(i+1)
 if(!was&&now)fixed.push(i+1)
 }
 if(kept.length+remaining.length+added.length+fixed.length!==n||counts[2]-counts[1]!==fixed.length-added.length)throw Error('迁移统计与水印不一致。')
 return {counts,errors,added,fixed,kept,remaining,ber:(n-counts[2])/n,gain_pp:100*(counts[2]-counts[1])/n,exact:counts[2]===n}
}
function explain({fixed,added}){
 const net=fixed.length-added.length
 if(!fixed.length&&!added.length)return '本次恢复未改变解码序列。'
 if(fixed.length===1&&!added.length)return '第 '+fixed[0]+' 位已修正，未引入新错误。'
 if(!fixed.length&&added.length===1)return '第 '+added[0]+' 位由正确变为错误。'
 return '修正 '+fixed.length+' 位，新增 '+added.length+' 位错误，'+(net?'正确位净'+(net>0?'增':'减')+' '+Math.abs(net)+' 位。':'位准确率不变，错误位置发生变化。')
}
function show(data,file,isSample){
 const n=data.message.length
 if(![10,30].includes(n)||data.decoded.length!==(n===10?3:4)||data.decoded.some(m=>m.length!==n||/[^01]/.test(m))||data.spectra.length!==3||data.spectra.some(v=>atob(v).length!==40960))throw Error('返回数据不完整，请重新运行。')
 document.body.classList.remove('empty')
 dirty=!isSample;result=data;resultName=file;recorded=isSample;duration=data.samples/data.sample_rate
 comparison=analyze(data)
 const {counts,errors,added,fixed,gain_pp,exact}=comparison
 text('sourceName',file);el('sourceName').title=file
 text('mode',names[data.codec]+' · '+n+' 位 · '+data.blend*100+'%')
 for(const [i,id] of [[1,'before'],[2,'after']]){
 text(id,pct(counts[i],n));text(id+'Hits',counts[i]+' / '+n+' 位正确')
 }
 text('delta',(gain_pp>0?'+':'')+gain_pp.toFixed(2));el('delta').className=gain_pp<0?'negative':gain_pp>0?'positive':''
 text('outcome',exact?'完整读回':'有 '+errors.length+' 位错误');el('outcome').className=exact?'positive':'negative'
 text('ber',pct(errors.length,n))
 text('summary',explain(comparison))
 text('actual',names[data.selected]+' · L1 第 '+data.epoch+' 轮')
 pinned=null
 for(const btn of groups){
  const total=comparison[btn.dataset.group].length
  btn.textContent=total
  btn.setAttribute('aria-label',btn.title+' '+total+' 位')
  btn.disabled=!total;btn.ariaPressed='false'
 }
 text('extended',counts.length===4?counts[3]+'/'+n+(counts[3]===n?' · 全对':' · '+pct(counts[3],n)):'不适用')
 const full=n===10
 text('routeLabel',full?'模型选择':'压缩器识别置信度')
 text('expert',full?'按测试压缩器匹配':pct(data.probability,1))
 const t=data.timing
 text('meta',data.sample_rate.toLocaleString('en-US')+' Hz · 单声道 · '+(t?'原长 '+(t.original_frames/t.original_rate).toFixed(2)+' s · ':'')+'输入 '+duration.toFixed(2)+' s'+(t?.pad_samples?' · 补齐 '+(t.pad_samples/data.sample_rate).toFixed(2)+' s':t?.trim_samples?' · 取前段':''))
 text('runInfo',(isSample?'样例记录':'推理用时 '+data.elapsed+' s')+' · '+data.device.toUpperCase())
 const bits=el('bits');bits.replaceChildren();bit=0
 bits.style.setProperty('--cols',n===10?10:15);bits.style.setProperty('--n',n)
 const indices=document.createElement('div');indices.className='bitrow indices'
 for(let i=0;i<n;i++){const idx=document.createElement('i');idx.textContent=i+1;indices.append(idx)}
 bits.append(indices)
 ;[data.message,...data.decoded].forEach((str,i)=>{
 const row=document.createElement('div');row.className='bitrow'
 row.innerHTML='<span>'+labels[i]+'</span><em>'+(i?counts[i-1]:n)+'/'+n+'</em>'
 ;[...str].forEach((v,j)=>{
 const b=document.createElement('b'),correct=v===data.message[j]
 b.dataset.index=j;b.textContent=v;b.className=i?(correct?'hit':'miss'):''
 if(i===3&&fixed.includes(j+1))b.classList.add('fixed')
 b.title=labels[i]+'第 '+(j+1)+' 位，'+v+(i?(correct?'，正确':'，错误'):'')
 b.setAttribute('aria-label',b.title)
 b.onpointerenter=b.onclick=()=>markBit(j)
 row.append(b)
 })
 bits.append(row)
 })
 unmark();setupPlots();track('source',true)
 text('notice','');el('play').disabled=false;el('export').disabled=false
 status(isSample?'样例已载入':'推理完成','ok')
}
let available={'10':{dac:[20,16,6],encodec:[20,14]},'30':{dac:[5],encodec:[5]}}
function versions(){
 const v=el('version')
 const items=available[lengthBits][model],base=lengthBits===10?20:5
 v.hidden=location.protocol==='file:'
 v.replaceChildren(...[...items].sort((a,b)=>b-a).map(e=>new Option('L1 · 第 '+e+' 轮'+(e===base?'（默认）':''),e,false,e===base)))
}
function selectPreset(nextModel,nextLength,force=false){
 const i=records.findIndex(r=>r.codec===nextModel&&r.message.length===nextLength)
 if(i<0&&records.length)return error('没有对应样例。')
 const resized=lengthBits!==nextLength
 model=nextModel;lengthBits=nextLength;versions()
 all('[data-model]').forEach(b=>b.ariaPressed=String(b.dataset.model===model))
 all('[data-size]').forEach(b=>b.ariaPressed=String(+b.dataset.size===lengthBits))
 el('message').maxLength=lengthBits
 if(!records.length){
  el('codec').value=model
  if(resized)el('message').value=''
  if(result){changed();return}
  document.body.classList.add('empty')
  text('sourceName','请选择输入音频')
  status('等待音频');el('export').disabled=true;el('reset').disabled=true
  return
 }
 if(!force&&(dirty||selectedFile)){
  if(resized)el('message').value=records[i].message
  el('codec').value=model
  changed();return
 }
 dirty=false
 const d=records[i]
 if(!d){status('暂无记录');el('export').disabled=true;el('play').disabled=true;return}
 selectedFile=null;el('file').value='';el('preview').pause();el('preview').removeAttribute('src');el('preview').hidden=true
 if(previewURL)URL.revokeObjectURL(previewURL)
 text('filename','选择或拖入音频')
 el('message').value=d.message
 el('codec').value=d.codec;el('blend').value=d.blend
 show(d,d.filename||example,true)
}
all('[data-model]').forEach(b=>b.onclick=()=>selectPreset(b.dataset.model,lengthBits))
all('[data-size]').forEach(b=>b.onclick=()=>selectPreset(model,+b.dataset.size))
el('reset').onclick=()=>selectPreset(model,lengthBits,true)
function choose(f){
 if(!f||waiting)return
 if(!/\.(wav|flac)$/i.test(f.name)||!f.size||f.size>12582912)return error('请选择 12 MB 以内的 WAV 或 FLAC 音频。')
 changed();selectedFile=f;text('filename',f.name)
 if(previewURL)URL.revokeObjectURL(previewURL)
 previewURL=URL.createObjectURL(f);el('preview').src=previewURL;el('preview').hidden=false
}
const upload=el('upload')
upload.onclick=()=>el('file').click()
el('file').onchange=e=>choose(e.target.files[0])
upload.ondragover=e=>{e.preventDefault();upload.classList.add('drag')}
upload.ondragleave=()=>upload.classList.remove('drag')
upload.ondrop=e=>{e.preventDefault();upload.ondragleave();choose(e.dataTransfer.files[0])}
el('shuffle').onclick=()=>{el('message').value=[...crypto.getRandomValues(new Uint8Array(lengthBits))].map(x=>x%2).join('');changed()}
controls.oninput=e=>{
 if(e.target.id==='codec'){
  model=e.target.value;versions()
  all('[data-model]').forEach(b=>b.ariaPressed=String(b.dataset.model===model))
 }
 if(e.target.id!=='file')changed()
}
el('export').onclick=()=>{
 const {source,marked,compressed,spectra,...fields}=result
 const data={filename:resultName,...fields,correct_bits:comparison.counts,stages:['marked','compressed','restored','enhanced'].slice(0,result.decoded.length),analysis:comparison,recorded}
 const link=document.createElement('a');link.download='watermark-'+result.codec+'.json'
 link.href=URL.createObjectURL(new Blob([JSON.stringify(data,null,2)],{type:'application/json'}));link.click()
 setTimeout(()=>URL.revokeObjectURL(link.href),1000)
}
el('run').onclick=async()=>{
 if(location.protocol==='file:')return error('请用“启动本地推理”打开工作台。')
 if(!records.length&&!selectedFile)return error('请先选择音频。')
 const msg=el('message').value,n=lengthBits
 if(!/^[01]+$/.test(msg)||msg.length!==n){el('message').focus();return error('请输入 '+n+' 位二进制水印。')}
 const start=Date.now(),previous=el('export').disabled
 waiting=true;controls.disabled=true;el('export').disabled=true;audio.pause();el('preview').pause()
 text('notice','');text('run','正在推理…');status('正在提交')
 const timer=setInterval(()=>status('等待结果 · '+Math.floor((Date.now()-start)/1000)+' s'),1000)
 try{
 const response=await fetch('/api/run',{method:'POST',headers:{'X-Lab-Request':'1','X-Codec':el('codec').value,'X-Message':msg,'X-Blend':el('blend').value,'X-Epoch':el('version').value},body:selectedFile,signal:AbortSignal.timeout(240000)})
 const data=await response.json()
 if(!response.ok)throw Error(data.error||'推理失败，请重试。')
 if(data.epoch!==Number(el('version').value))throw Error('服务返回的轮次与所选模型不符。')
 show(data,selectedFile?.name||data.filename||example,false)
 }catch(e){
 el('export').disabled=previous
 error(e.name==='TimeoutError'?'等待超时，请检查服务状态。':/[\u4e00-\u9fff]/.test(e.message)?e.message:'服务连接失败，请检查推理服务。')
 }finally{waiting=false;controls.disabled=false;clearInterval(timer);text('run','运行实验')}
}
selectPreset(model,lengthBits,true)
if(location.protocol!=='file:')fetch('/api/status').then(r=>r.json()).then(d=>{
 if(d.rounds){
  const previous=Number(el('version').value)
  available=d.rounds;versions()
  if(available[lengthBits][model].includes(previous))el('version').value=previous
 }
 example=d.example||example
 if(!waiting&&!el('export').disabled&&recorded)status(d.busy?'推理服务忙':'推理服务就绪','ok')
}).catch(()=>{if(!waiting)status('推理服务未连接','error')})
