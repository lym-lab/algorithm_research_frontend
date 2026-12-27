import { useEffect, useRef, useState } from 'react';
import { ArrowRight, CheckCircle2, Download, Film, LoaderCircle, UploadCloud, X } from 'lucide-react';
import { cmwModes, cmwPath } from '../lib/cmw.js';
import { runAlgorithm } from '../services/algorithms.js';

async function mediaBlob(url,signal) {
  for(let i=0;i<2;i++){
    try {
      const response=await fetch(url,{signal});
      if(!response.ok)throw Error();
      const blob=await response.blob();
      if(blob.size)return blob;
    }catch(e){if(signal.aborted)throw e;}
  }
  throw Error('未能读取媒体文件，请检查连接后重试。');
}

function Link({file,children}) {
  return <a href={file.src} download={file.name}><Download size={15}/>{children}</a>;
}

function Artifacts({result,transfer,disabled}) {
  const {video,audio,image,report,stats}=result;
  if(video) return <div className="cm-result">
    <h2><CheckCircle2 size={18}/>水印已嵌入</h2>
    <video src={video.src} controls playsInline/>
    <div className="cm-downloads"><Link file={video}>下载 MP4</Link>
      <button disabled={disabled} onClick={()=>transfer(video)}>用这个视频恢复语音 <ArrowRight size={15}/></button></div>
  </div>;
  const hits=stats.scores.filter(v=>v>=stats.threshold).length;
  return <div className="cm-result">
    <h2><CheckCircle2 size={18}/>恢复语音</h2>
    <audio src={audio.src} controls/>
    <p>共检出 <b>{(hits*stats.score_stride_ms/1000).toFixed(2)} 秒</b>可疑音轨，{hits} / {stats.scores.length} 个窗口达到阈值。</p>
    <img src={image.src} alt="音轨差异逐窗分数与可疑区间"/>
    <div className="cm-downloads"><Link file={audio}>恢复语音</Link><Link file={image}>时间轴</Link><Link file={report}>区间 JSON</Link></div>
  </div>;
}

function dispose(row) {
  if(row?.src) URL.revokeObjectURL(row.src);
  for(const file of Object.values(row?.result||{})) if(file?.src) URL.revokeObjectURL(file.src);
}

export default function WatermarkLab({id,visible,methods,loading,error,source,clip,label}) {
  const method=methods.find(m=>m.id===id);
  const embed=id===cmwModes[0];
  const [jobs,setJobs]=useState({});
  const latest=useRef(jobs);
  const [codec,choose]=useState('web');
  const [busy,busyNow]=useState('');
  const [warning,warn]=useState('');
  const [drag,hover]=useState(false);
  const [ready,status]=useState(null);
  const request=useRef(null),root=useRef(null);
  const endpoint=method?.adapter.endpoint;
  const job=jobs[id];
  useEffect(()=>{
    if(job?.result && visible)root.current.querySelector('.cm-result')?.scrollIntoView({block:'nearest'});
  },[job?.result]);
  const pause=()=>root.current?.querySelectorAll('video,audio').forEach(el=>el.pause());
  useEffect(()=>{pause();warn('');hover(false);},[id,visible]);
  useEffect(()=>()=>{request.current?.abort();Object.values(latest.current).forEach(dispose);},[]);
  useEffect(()=>{
    if(!endpoint||!visible)return;
    const ctrl=new AbortController();
    status(null);
    fetch(endpoint.replace(/\/api\/process$/, '/health'),{signal:ctrl.signal})
      .then(r=>r.json()).then(r=>{if(!ctrl.signal.aborted)status(!!r.ready);})
      .catch(()=>{if(!ctrl.signal.aborted)status(false);});
    return ()=>ctrl.abort();
  },[visible,endpoint]);

  function update(key,data) {
    latest.current={...latest.current,[key]:data};
    setJobs(latest.current);
  }
  function loadFile(file,key=id) {
    warn('');
    if(file&&(!/\.mp4$/i.test(file.name)||!file.size||file.size>24*1024*1024)){
      warn('请选择不超过 24 MiB 的 MP4 文件。'); return;
    }
    dispose(latest.current[key]);
    update(key,file?{file,src:URL.createObjectURL(file)}:null);
  }
  async function run(useSample=false) {
    if(request.current)return;
    const ctrl=new AbortController();
    const signal=ctrl.signal;
    request.current=ctrl;
    busyNow(useSample?'正在读取样例':embed?'正在嵌入水印':'正在恢复语音');
    warn('');pause();
    const files={};
    try {
      if(useSample) {
        const file=new File([await mediaBlob(embed?source:clip,signal)],embed?'source.mp4':label+'.mp4',{type:'video/mp4'});
        signal.throwIfAborted();
        loadFile(file);return;
      }
      const result=await runAlgorithm(method,{input_file:job.file},embed?{codec}:{},signal);
      busyNow('正在读取结果');
      for(const art of result.artifacts){
        const blob=await mediaBlob(art.url,signal);
        if(art.kind==='json') files.stats=JSON.parse(await blob.text());
        files[art.kind==='json'?'report':art.kind]={src:URL.createObjectURL(blob),blob,name:art.filename};
      }
      signal.throwIfAborted();
      if(embed?!files.video:!(files.image&&files.audio&&files.stats?.scores?.length))throw Error('结果文件不完整，请重试。');
      dispose({result:job.result});
      update(id,{...job,result:files});
    } catch(e) {
      dispose({result:files});
      if(!signal.aborted)warn(e.message);
    } finally {
      if(request.current===ctrl){request.current=null;busyNow('');}
    }
  }
  function transfer(video) {
    const file=new File([video.blob],video.name,{type:'video/mp4'});
    if(file.size>24*1024*1024){warn('输出超过 24 MiB，请改用 H.264 或缩短视频。');return;}
    loadFile(file,cmwModes[1]);
    location.hash=cmwPath(cmwModes[1],'process');
  }
  function setCodec(next) {
    if(codec===next)return;
    choose(next);
    if(job?.result){dispose({result:job.result});update(id,{...job,result:null});}
  }
  return <section ref={root} hidden={!visible} className="rec cm-lab" onPlayCapture={e=>{
    root.current.querySelectorAll('audio,video').forEach(el=>{if(el!==e.target)el.pause();});
  }}>
    <div className="rec-heading">
      <div><h1>处理视频</h1><p>{embed?'将同步语音写入视频帧，保留原音轨。':'上传已嵌入 CMW 水印的视频，从画面恢复语音。'}</p></div>
      <span className="rec-connection" data-ok={ready}>{ready===null?'检查服务中':ready?'服务已连接':'暂未连接'}</span>
    </div>
    <div className="du-work cm-bench">
      <aside>
        <h2><Film size={18}/>处理方式</h2>
        <div className="cm-tabs">{cmwModes.map((k,i)=><button key={k} aria-pressed={k===id} disabled={!!busy}
          onClick={()=>{location.hash=cmwPath(k,'process');}}>{i?'恢复与定位':'嵌入水印'}</button>)}</div>
        {embed?<fieldset><legend>输出编码</legend>
          <div className="du-rhythm">{['web','rgb'].map((k,i)=>
            <button key={k} aria-pressed={codec===k} disabled={!!busy} onClick={()=>setCodec(k)}>{i?'RGB 无损':'H.264'}</button>)}</div>
          <p>{codec==='web'?'浏览器可直接播放。压缩会影响水印恢复质量。':'文件较大，部分浏览器不支持预览。建议下载后播放。'}</p></fieldset>
        :<p>普通视频没有可读取的水印。转码和裁切也会影响恢复质量，检出区间仅表示音轨差异。</p>}
        <div className="cm-run">
          <button className="du-listen" disabled={!job||!method||!!busy} onClick={()=>run()}>
            {busy?<><LoaderCircle className="cm-spin" size={17}/>{busy}</>:<>{embed?'嵌入水印':'恢复并定位'}<ArrowRight size={16}/></>}
          </button>
          {busy&&<button onClick={()=>request.current?.abort()}>取消等待</button>}
          <p>仅在开始处理时上传。公网使用 HTTP，请使用有授权的非敏感视频。</p>
        </div>
      </aside>
      <div className="cm-files" aria-busy={!!busy}>
        <div className="cm-row"><h2>{embed?'原始视频':'带水印视频'}</h2>
          <button disabled={!!busy} className="cm-sample" onClick={()=>run(true)}>载入{embed?'原始':label}样例</button></div>
        {!job?<label className="cm-drop" data-drag={drag}
          onDragOver={e=>{e.preventDefault();hover(true);}} onDragLeave={()=>hover(false)}
          onDrop={e=>{e.preventDefault();hover(false);if(!busy&&e.dataTransfer.files.length)loadFile(e.dataTransfer.files[0]);}}>
          <input type="file" accept="video/mp4,.mp4" aria-label="选择视频" disabled={!!busy} onChange={e=>{if(e.target.files.length)loadFile(e.target.files[0]);e.target.value='';}}/>
          <UploadCloud size={32}/><strong>拖入视频，或点击选择文件</strong>
          <span>带音轨的 MP4 · 0.4 – 12 秒 · 最大 24 MiB</span><small>最长边不超过 4096 像素</small>
        </label>:<>
          <div className="cm-file"><span>{job.file.name}</span><small>{(job.file.size/1048576).toFixed(2)} MiB</small>
            <button disabled={!!busy} aria-label="移除文件" onClick={()=>loadFile(null)}><X size={17}/></button></div>
          <video controls playsInline key={job.src} src={job.src} onLoadedMetadata={e=>{
            const v=e.target;
            if(v.duration<.4||v.duration>12.05||Math.max(v.videoWidth,v.videoHeight)>4096)warn('请将视频裁至 0.4–12 秒，最长边不超过 4096 像素。');
          }}/>
        </>}
        {(warning||error||(!loading&&!method))&&<p role="alert">{warning||error||'方法配置不可用，请刷新页面。'}</p>}
        {job?.result&&<Artifacts result={job.result} transfer={transfer} disabled={!!busy}/>}
      </div>
    </div>
    <p className="cm-fine">一次处理一个视频。取消等待后服务器可能仍在计算。服务端只保留最近四次结果，最长 30 分钟。离开项目页面前请下载文件。</p>
  </section>;
}
