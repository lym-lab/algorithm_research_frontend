const $ = id => document.getElementById(id);
let recordedFile = null;
let recorder = null;
let stream = null;
let recordingStarted = 0;
let markedUrl = null;
let originalUrl = null;
let lastVerification = null;
let lastBatch = null;
let batchCancelRequested = false;

function validBits(value, name) {
  if (!/^[01]{16}$/.test(value)) throw new Error(`${name}必须是恰好 16 位的 0/1 字符串`);
  return value;
}
function escapeHtml(value) {
  return String(value).replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
}
function show(id, html, tone='') { $(id).innerHTML = `<div class="panel ${tone}">${html}</div>`; }
async function fileBase64(file) {
  if (!file) throw new Error('请先选择 WAV，或使用录音功能');
  if (file.size > 4_000_000) throw new Error('文件过大，最长支持 120 秒 PCM16 WAV');
  const bytes = new Uint8Array(await file.arrayBuffer());
  let binary = '';
  for (let i = 0; i < bytes.length; i += 8192) binary += String.fromCharCode(...bytes.subarray(i, i + 8192));
  return btoa(binary);
}
async function post(path, file, message, secret) {
  const response = await fetch(path, {
    method:'POST', headers:{'Content-Type':'application/json'},
    body:JSON.stringify({audio_base64:await fileBase64(file),message:validBits(message,'消息'),secret:validBits(secret,'密钥')})
  });
  const value = await response.json();
  if (!response.ok) throw new Error(value.error || `请求失败 (${response.status})`);
  return value;
}
function fromBase64(value) {
  const binary = atob(value); const bytes = new Uint8Array(binary.length);
  for(let i=0;i<binary.length;i++) bytes[i]=binary.charCodeAt(i);
  return new Blob([bytes], {type:'audio/wav'});
}
function pcm16Samples(buffer) {
  const view = new DataView(buffer);
  const four = offset => String.fromCharCode(...new Uint8Array(buffer, offset, 4));
  if (view.byteLength < 44 || four(0)!=='RIFF' || four(8)!=='WAVE') throw new Error('不是标准 WAV');
  let format=null, data=null;
  for(let offset=12;offset+8<=view.byteLength;){
    const kind=four(offset), size=view.getUint32(offset+4,true), start=offset+8;
    if(start+size>view.byteLength) throw new Error('WAV 数据不完整');
    if(kind==='fmt '){
      if(size<16) throw new Error('WAV 格式块不完整');
      format={codec:view.getUint16(start,true),channels:view.getUint16(start+2,true),rate:view.getUint32(start+4,true),bits:view.getUint16(start+14,true)};
    }
    if(kind==='data') data={start,size};
    offset=start+size+(size&1);
  }
  if(!format || !data || format.codec!==1 || format.channels!==1 || format.rate!==16000 || format.bits!==16 || data.size%2) {
    throw new Error('SNR 只支持 16 kHz 单声道 PCM16 WAV');
  }
  return {view,start:data.start,count:data.size/2};
}
async function snrDb(original,marked) {
  const a=pcm16Samples(await original.arrayBuffer()), b=pcm16Samples(await marked.arrayBuffer());
  if(a.count!==b.count) throw new Error('两段 WAV 长度不同');
  let signal=0, noise=0;
  for(let i=0;i<a.count;i++){
    const x=a.view.getInt16(a.start+2*i,true), diff=x-b.view.getInt16(b.start+2*i,true);
    signal+=x*x; noise+=diff*diff;
  }
  if(signal===0) throw new Error('原音为静音，无法计算 SNR');
  return noise===0?'∞':(10*Math.log10(signal/noise)).toFixed(2);
}
async function sha256Hex(file) {
  if (!globalThis.crypto?.subtle) throw new Error('当前浏览器无法计算 SHA-256，请使用本机地址或 HTTPS');
  const hash = new Uint8Array(await crypto.subtle.digest('SHA-256', await file.arrayBuffer()));
  return Array.from(hash, byte => byte.toString(16).padStart(2, '0')).join('');
}
function downloadBlob(blob, filename) {
  const url = URL.createObjectURL(blob);
  const link = document.createElement('a');
  link.href = url; link.download = filename; document.body.append(link); link.click(); link.remove();
  setTimeout(() => URL.revokeObjectURL(url), 60_000);
}
let revision=0;
function drawTimeline(v) {
  const n=v.windows,m=v.present_windows;
  $('loc-summary').textContent='存在性命中 '+m+'/'+n+' 窗（'+(100*m/n).toFixed(1)+'%） · 来源通过 '+v.verified_windows+' 窗';
  $('tracks').replaceChildren();
  const select=i=>{
    const w=v.timeline[i];
    $('loc-info').textContent='第 '+(i+1)+' 窗　'+(w.start_sample/16000).toFixed(3)+' – '+(w.end_sample/16000).toFixed(3)+' 秒　存在性得分 '+w.score.toFixed(4)+'　匹配 '+w.matches+'/16 位　'+(w.verified?'来源通过':'来源未通过');
    $('tracks').querySelectorAll('button').forEach(b=>b.classList.toggle('chosen',Number(b.dataset.i)===i));
  };
  for(const [key,label] of [['present','水印检出'],['verified','来源通过']]){
    const row=document.createElement('div');
    row.className='loc-row '+key;
    const title=document.createElement('strong');title.textContent=label;row.append(title);
    v.timeline.forEach((w,i)=>{
      const b=document.createElement('button');
      b.type='button'; b.dataset.i=i; b.className=w[key]?'hit':'';
      b.textContent=w[key]?'✓':'–';
      b.title=label+' '+w.start_sample/16000+'–'+w.end_sample/16000+' 秒 '+(w[key]?'是':'否');
      b.setAttribute('aria-label',b.title);
      b.onclick=()=>select(i);row.append(b);
    });
    $('tracks').append(row);
  }
  select(Math.max(0,v.timeline.findIndex(w=>w.present)));
  $('rules').replaceChildren();
  for(const [name,min] of [['任一窗',1],['至少两窗',2],['至少 20%',Math.ceil(n/5)],['至少 50%',Math.ceil(n/2)]]){
    const cell=document.createElement('span');
    cell.textContent=name+' · '+(min>n?'窗口不足':m>=min?'检出':'未检出');
    if(m>=min)cell.className='yes';
    $('rules').append(cell);
  }
  $('loc').hidden=false;
}
function clearVerification() {
  revision++;
  $('loc').hidden=true;
  lastVerification = null;
  $('verify-result').innerHTML = '';
  $('export-report-button').hidden = true;
}

$('embed-button').addEventListener('click', async () => {
  const button=$('embed-button'); button.disabled=true; show('embed-result','正在嵌入，请稍候…');
  try {
    const file=recordedFile || $('embed-file').files[0];
    const value=await post('/api/embed',file,$('embed-message').value.trim(),$('embed-secret').value.trim());
    if(markedUrl) URL.revokeObjectURL(markedUrl);
    if(originalUrl) URL.revokeObjectURL(originalUrl);
    originalUrl=URL.createObjectURL(file);
    const markedBlob=fromBase64(value.audio_base64);
    markedUrl=URL.createObjectURL(markedBlob);
    let snrText='SNR 未计算';
    try {snrText=`原音与水印音 SNR：${await snrDb(file,markedBlob)} dB`;} catch(error) {snrText=`SNR 未计算：${error.message}`;}
    const marked=new File([markedBlob],'keybound-marked.wav',{type:'audio/wav'});
    const dt=new DataTransfer(); dt.items.add(marked); $('verify-file').files=dt.files;
    $('verify-message').value=$('embed-message').value.trim(); $('verify-secret').value=$('embed-secret').value.trim();
    clearVerification();
    clearBatch();
    show('embed-result',`<strong>水印已生成</strong><p>时长 ${value.duration_seconds} 秒 · 处理 ${value.processing_seconds} 秒</p><p>${escapeHtml(snrText)}。同长原音与输出逐采样比较，仅供客观参考。</p>
      <div class="audio-compare"><div><span>原始语音</span><audio controls src="${originalUrl}"></audio></div><div><span>带水印语音</span><audio controls src="${markedUrl}"></audio></div></div>
      <a class="download" download="keybound-marked.wav" href="${markedUrl}">下载 WAV</a>`,'good');
  } catch(error) {show('embed-result',escapeHtml(error.message),'error');}
  finally {button.disabled=false;}
});

$('verify-button').addEventListener('click', async () => {
  clearVerification();
  const button=$('verify-button'); button.disabled=true; show('verify-result','正在检测，请稍候…');
  const current=revision;
  try {
    const file=$('verify-file').files[0];
    const message=$('verify-message').value.trim();
    const value=await post('/api/verify',file,message,$('verify-secret').value.trim());
    const hash=await sha256Hex(file);
    if(current!==revision)return;
    if(value.timeline)drawTimeline(value);
    const presence=value.present_windows>0;
    const tone=value.source_verified?'good':(presence?'warn':'');
    show('verify-result',`<strong>${value.source_verified?'来源验证通过':(presence?'检测到水印，但来源未通过':'未检测到水印')}</strong>
      <p>存在性：${value.present_windows}/${value.windows} 个窗口超过阈值 ${value.threshold.toFixed(4)}（最高分 ${value.presence_max.toFixed(4)}）</p>
      <p>来源：${value.verified_windows}/${value.windows} 个窗口同时满足检测和 ≥14/16 位匹配</p>
      <p>检出窗口的加权消息：${value.voted_message ?? '无'}${value.voted_match_bits===null?'':`（与登记消息匹配 ${value.voted_match_bits}/16 位）`}</p>
      <p>处理 ${value.processing_seconds} 秒</p>`,tone);
    lastVerification={schema_version:1,generated_at:new Date().toISOString(),file:{name:file.name,size_bytes:file.size,sha256:hash},registered_message:message,
      result:{duration_seconds:value.duration_seconds,windows:value.windows,threshold:value.threshold,presence_max:value.presence_max,
        present_windows:value.present_windows,verified_windows:value.verified_windows,source_verified:value.source_verified,
        voted_message:value.voted_message,voted_match_bits:value.voted_match_bits,best_window_match_bits:value.best_window_match_bits,
        timeline:value.timeline,processing_seconds:value.processing_seconds}};
    $('export-report-button').hidden=false;
  } catch(error) {show('verify-result',escapeHtml(error.message),'error');}
  finally {button.disabled=false;}
});
$('export-report-button').addEventListener('click',()=>{
  if (!lastVerification) return;
  const stamp=new Date().toISOString().replace(/[:.]/g,'-');
  downloadBlob(new Blob([JSON.stringify(lastVerification,null,2)],{type:'application/json'}),`keybound-verification-${stamp}.json`);
});

function clearBatch() {
  lastBatch=null;
  $('batch-result').innerHTML='';
  $('batch-export-button').hidden=true;
}
function renderBatch(rows, total, activeName='', cancelled=false) {
  const summary=cancelled?`已取消剩余任务，完成 ${rows.length}/${total} 段。`:
    activeName?`正在处理 ${escapeHtml(activeName)}；已完成 ${rows.length}/${total} 段。`:
    `已完成 ${rows.length}/${total} 段。结果仅适用于所选音频和所填密钥。`;
  const match=value=>value.voted_match_bits===null?'无':`${value.voted_match_bits}/16`;
  const body=rows.map(row=>`<tr><td>${escapeHtml(row.name)}</td><td>${escapeHtml(row.hash.slice(0,12))}</td>
    <td>${row.correct ? `${row.correct.verified_windows}/${row.correct.windows}（${match(row.correct)}）` : escapeHtml(row.error)}</td>
    <td>${row.wrong ? `${row.wrong.verified_windows}/${row.wrong.windows}（${match(row.wrong)}）` : escapeHtml(row.error || '—')}</td></tr>`).join('');
  $('batch-result').innerHTML=`<div class="panel"><strong>${summary}</strong>${rows.length?`<div class="table-scroll"><table><thead><tr><th>文件</th><th>SHA-256 前 12 位</th><th>正确密钥：通过窗口（匹配位）</th><th>错误密钥：通过窗口（匹配位）</th></tr></thead><tbody>${body}</tbody></table></div>`:''}</div>`;
}
function csvCell(value) {
  let text=String(value ?? '');
  if(/^[\s\u0000-\u001f]*[=+\-@]/.test(text)) text=`'${text}`;
  return `"${text.replace(/"/g,'""')}"`;
}
$('batch-cancel-button').addEventListener('click',()=>{
  batchCancelRequested=true;
  $('batch-cancel-button').disabled=true;
  $('batch-cancel-button').textContent='当前文件处理完后停止…';
});
$('batch-export-button').addEventListener('click',()=>{
  if(!lastBatch?.rows.length) return;
  const headers=['生成时间 UTC','任务状态','登记消息','文件名','文件大小（字节）','SHA-256','正确密钥检出窗口','正确密钥来源通过窗口','正确密钥聚合匹配位数','错误密钥检出窗口','错误密钥来源通过窗口','错误密钥聚合匹配位数','错误信息'];
  const lines=[headers,...lastBatch.rows.map(row=>[
    lastBatch.generated_at,lastBatch.cancelled?'已取消':'完成',lastBatch.message,row.name,row.size,row.hash,
    row.correct?.present_windows,row.correct?.verified_windows,row.correct?.voted_match_bits,
    row.wrong?.present_windows,row.wrong?.verified_windows,row.wrong?.voted_match_bits,row.error
  ])].map(row=>row.map(csvCell).join(','));
  const stamp=lastBatch.generated_at.replace(/[:.]/g,'-');
  downloadBlob(new Blob(['\uFEFF',lines.join('\r\n')],{type:'text/csv;charset=utf-8'}),`keybound-batch-${stamp}.csv`);
});
$('batch-button').addEventListener('click',async()=>{
  const button=$('batch-button'); button.disabled=true;
  clearBatch();
  batchCancelRequested=false;
  const controls=['batch-files','batch-correct-secret','batch-wrong-secret','verify-message','embed-button','verify-button'];
  try {
    const files=Array.from($('batch-files').files);
    if (!files.length || files.length>8) throw new Error('请选择 1–8 段 WAV');
    const message=validBits($('verify-message').value.trim(),'登记消息');
    const correctKey=validBits($('batch-correct-secret').value.trim(),'正确密钥');
    const wrongKey=validBits($('batch-wrong-secret').value.trim(),'错误密钥');
    if(correctKey===wrongKey) throw new Error('对照错误密钥必须与正确密钥不同');
    controls.forEach(id=>{$(id).disabled=true;});
    const cancel=$('batch-cancel-button'); cancel.hidden=false; cancel.disabled=false; cancel.textContent='取消剩余任务';
    const rows=[];
    renderBatch(rows,files.length,files[0].name);
    for(const file of files){
      if(batchCancelRequested) break;
      renderBatch(rows,files.length,file.name);
      const row={name:file.name,size:file.size,hash:'',correct:null,wrong:null,error:''};
      try {
        row.hash=await sha256Hex(file);
        row.correct=await post('/api/verify',file,message,correctKey);
        row.wrong=await post('/api/verify',file,message,wrongKey);
      } catch(error) { row.error=error.message; }
      rows.push(row);
    }
    const cancelled=batchCancelRequested && rows.length<files.length;
    renderBatch(rows,files.length,'',cancelled);
    lastBatch={generated_at:new Date().toISOString(),message,cancelled,rows};
    $('batch-export-button').hidden=rows.length===0;
  } catch(error) {show('batch-result',escapeHtml(error.message),'error');}
  finally {
    button.disabled=false;
    controls.forEach(id=>{$(id).disabled=false;});
    $('batch-cancel-button').hidden=true;
    batchCancelRequested=false;
  }
});
$('batch-files').addEventListener('change',clearBatch);
$('batch-correct-secret').addEventListener('input',clearBatch);
$('batch-wrong-secret').addEventListener('input',clearBatch);

$('embed-file').addEventListener('change',()=>{recordedFile=null;$('record-status').textContent='已选择本地 WAV';});
$('wrong-key-button').addEventListener('click',()=>{
  $('verify-secret').value='1101001101010001';
  clearVerification();
});
$('verify-secret').addEventListener('input',clearVerification);
$('verify-message').addEventListener('input',()=>{clearVerification();clearBatch();});
$('verify-file').addEventListener('change',clearVerification);

function pcm16Wav(samples, rate=16000) {
  const buffer=new ArrayBuffer(44+samples.length*2), view=new DataView(buffer);
  function four(offset,s){for(let i=0;i<4;i++)view.setUint8(offset+i,s.charCodeAt(i));}
  four(0,'RIFF');view.setUint32(4,36+samples.length*2,true);four(8,'WAVE');four(12,'fmt ');
  view.setUint32(16,16,true);view.setUint16(20,1,true);view.setUint16(22,1,true);
  view.setUint32(24,rate,true);view.setUint32(28,rate*2,true);view.setUint16(32,2,true);view.setUint16(34,16,true);
  four(36,'data');view.setUint32(40,samples.length*2,true);
  samples.forEach((sample,i)=>view.setInt16(44+i*2,Math.max(-32768,Math.min(32767,Math.round(sample*32767))),true));
  return new Blob([buffer],{type:'audio/wav'});
}
async function convertRecording(blob) {
  const context=new AudioContext();
  try {
    const original=await context.decodeAudioData(await blob.arrayBuffer());
    const length=Math.round(original.duration*16000);
    if(length<16000||length>960000) throw new Error('录音时长须为 1–60 秒');
    const offline=new OfflineAudioContext(1,length,16000);
    const source=offline.createBufferSource();source.buffer=original;source.connect(offline.destination);source.start();
    const rendered=await offline.startRendering();
    return new File([pcm16Wav(rendered.getChannelData(0))],'recording.wav',{type:'audio/wav'});
  } finally {await context.close();}
}
function stopTracks(){if(stream){stream.getTracks().forEach(track=>track.stop());stream=null;}}
$('record-button').addEventListener('click', async()=>{
  const button=$('record-button');
  if(recorder?.state==='recording'){recorder.stop();button.disabled=true;return;}
  try {
    if(!navigator.mediaDevices?.getUserMedia || !window.MediaRecorder) throw new Error('当前浏览器不支持录音，请上传 WAV');
    stream=await navigator.mediaDevices.getUserMedia({audio:true});
    recorder=new MediaRecorder(stream);const chunks=[];
    recorder.ondataavailable=event=>{if(event.data.size)chunks.push(event.data);};
    recorder.onstop=async()=>{
      stopTracks();
      try {recordedFile=await convertRecording(new Blob(chunks,{type:recorder.mimeType}));$('embed-file').value='';$('record-status').textContent=`录音已就绪（${((Date.now()-recordingStarted)/1000).toFixed(1)} 秒）`;}
      catch(error){show('embed-result',escapeHtml(error.message),'error');}
      button.textContent='重新录音';button.disabled=false;
    };
    recorder.start();recordingStarted=Date.now();button.textContent='停止录音';$('record-status').textContent='正在录音… 最长 60 秒';
    setTimeout(()=>{if(recorder?.state==='recording')recorder.stop();},60000);
  } catch(error){stopTracks();show('embed-result',escapeHtml(error.message),'error');}
});
