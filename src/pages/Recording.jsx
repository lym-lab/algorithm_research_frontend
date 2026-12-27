import {Selection} from './Selection.jsx';
import {useState,useEffect,useRef} from 'react';
import {ArrowRight, AudioLines, Download, FileAudio, LoaderCircle, Plus, X, RefreshCw, FileText} from 'lucide-react';
import VoiceCompare from '../components/VoiceCompare.jsx';

const local=['127.0.0.1','localhost'];
const endpoint=new URL(import.meta.env.VITE_DU_API || (local.includes(location.hostname)?'http://127.0.0.1:8178':location.origin),location.origin);
const api=endpoint.origin;

async function decode(blob,source=false){
  const ctx=new OfflineAudioContext(1,1,16000);
  const audio=await ctx.decodeAudioData(await blob.arrayBuffer()).catch(()=>{throw Error('无法解码这段录音，请换用 WAV 或 FLAC 文件。');});
  if(source&&!(audio.duration>=1&&audio.duration<=30))throw Error('请选择 1 至 30 秒的录音。');
  const data=audio.getChannelData(0),bins=new Float32Array(720);
  for(let i=0;i<data.length;i++){
    const j=Math.floor(i*720/data.length);
    bins[j]=Math.max(bins[j],Math.abs(data[i]));
  }
  const max=Math.max(...bins,0.000001);
  return {duration:audio.duration,peaks:Array.from(bins,x=>100*(x/max)**.78)};
}

function DropArt(){
  return <div className="rec-art" aria-hidden="true">
    <i/><i/><b><AudioLines size={42} strokeWidth={1.6}/></b><span><Plus size={17}/></span>
  </div>;
}

export default function Recording({visible,scenario,seed,setSeed,settings,restore,base,candidates,setCount}){
  const [available,setAvailable]=useState(null),[check,retry]=useState(0);
  const [source,setSource]=useState(null),[results,setResults]=useState([]);
  const [phase,setPhase]=useState(''),[error,fail]=useState(''),[drag,setDrag]=useState(false);
  const request=useRef(null),urls=useRef(new Set()),viewer=useRef(null);
  const serviceId=useRef('n019');
  const ready=available?.includes(scenario);
  const current=results.find(r=>r.id===scenario&&r.seed===seed&&r.count===candidates);
  const busy=Boolean(phase);
  const valid=/^\d+$/.test(seed)&&Number(seed)<=2147483647;
  function remember(blob){
    const url=URL.createObjectURL(blob);
    urls.current.add(url);
    return url;
  }
  function clearFiles(){
    urls.current.forEach(url=>URL.revokeObjectURL(url));
    urls.current.clear();
    fail('');setResults([]);setSource(null);
  }
  useEffect(()=>{
    const c=new AbortController();
    setAvailable(null);
    const timeout=setTimeout(()=>c.abort(),7000);
    fetch(api+'/health',{signal:c.signal}).then(r=>r.json()).then(j=>{
      if (c.signal.aborted) return;
      serviceId.current = j.method_id || 'n019';
      const ids=j.model?.scenarios;
      setAvailable(Array.isArray(ids)&&ids.length===8?ids:[]);
    }).catch(()=>setAvailable([])).finally(()=>clearTimeout(timeout));
    return ()=>{clearTimeout(timeout);c.abort();};
  },[check]);
  useEffect(()=>()=>{request.current?.abort();urls.current.forEach(url=>URL.revokeObjectURL(url));},[]);
  useEffect(()=>{if(!visible)viewer.current?.querySelectorAll('audio').forEach(a=>a.pause());},[visible]);
  async function choose(file,sample=false){
    if(busy||(!file&&!sample))return;
    setPhase('读取录音');fail('');
    try{
      if(sample){
        const r=await fetch(import.meta.env.BASE_URL+base+'input.wav');
        if(!r.ok)throw Error('示例暂时无法载入。');
        file=new File([await r.blob()],'sample.wav',{type:'audio/wav'});
      }
      if(!/\.(wav|flac)$/i.test(file.name)||!file.size||file.size>20971520)throw Error('请选择 20 MiB 以内的 WAV 或 FLAC 文件。');
      const data=await decode(file,true);
      clearFiles();
      setSource({...data,file,src:remember(file),filename:file.name});
    }catch(e){fail(e.message);}
    finally{setPhase('');}
  }
  async function run(){
    if(!source||busy||!ready||!valid||current)return;
    viewer.current?.querySelectorAll('audio').forEach(a=>a.pause());
    const form=new FormData();
    form.append('method_id',serviceId.current);
    form.append('parameters',JSON.stringify({scenario,candidates,seed:Number(seed)}));
    form.append('input_file',source.file);
    const c=request.current=new AbortController();
    const start=performance.now();
    let expired=false;
    const timer=setTimeout(()=>{expired=true;c.abort();},120000);
    setPhase('正在匿名化');fail('');
    try{
      const response=await fetch(api+'/process?preview=1',{method:'POST',body:form,signal:c.signal});
      const j=await response.json();
      if(!response.ok)throw Error(j.error||'处理失败，请检查录音或稍后重试。');
      setPhase('读取处理结果');
      const [audio,report]=j.preview ? [
        new Blob([Uint8Array.from(atob(j.preview.wav),x=>x.charCodeAt(0))],{type:'audio/wav'}),
        new Blob([JSON.stringify(j.preview.report,null,2)+'\n'],{type:'application/json'})
      ]:await Promise.all(['audio','json'].map(async k=>{
        const path=j.artifacts.find(a=>a.kind===k)?.url;
        const u=new URL(path,api);
        if(!path||u.origin!==api)throw Error('结果地址不匹配。');
        const r=await fetch(u,{signal:c.signal});
        if(!r.ok)throw Error('无法读取结果，请重新处理。');
        return r.blob();
      }));
      const meta=JSON.parse(await report.text());
      if((meta.candidates??1)!==candidates||meta.scenario!==scenario||meta.seed!==Number(seed))throw Error('结果与当前参数不一致。');
      const data=await decode(audio);
      c.signal.throwIfAborted();
      const output={...data,src:remember(audio),filename:scenario+'-'+seed+'-k'+candidates+'.wav'};
      const result={id:scenario,count:candidates,selection:meta.selection,seed,output,report:remember(report),elapsed:((performance.now()-start)/1000).toFixed(1)};
      setResults(prev=>[result,...prev]);
    }catch(e){
      fail(expired?'处理超过两分钟，请重试。':c.signal.aborted?'已停止等待，服务可能仍在处理。':e instanceof TypeError?'未能读取服务响应，请检查连接后重试。':e.message);
    }finally{clearTimeout(timer);setPhase('');request.current=null;}
  }
  return <section className="rec" hidden={!visible} ref={viewer}>
    <div className="rec-heading"><div><h1>处理录音</h1><p>导入一段人声，试听处理前后的变化。</p></div>
      <div className="rec-connection" data-ok={!!ready} role="status">
        {available===null?'正在连接':ready?(local.includes(endpoint.hostname)?'本机处理':api):'服务未连接'}
        {!ready&&available!==null&&<button onClick={()=>retry(check+1)}><RefreshCw size={14}/>重连</button>}
      </div>
    </div>
    <div className="du-work rec-shell">
      <div className="rec-left">
        <div className="rec-row"><h2><FileAudio size={19}/>{source?'当前录音':'导入录音'}</h2>
          {source?<button disabled={busy} onClick={clearFiles}><X size={16}/>移除录音及结果</button>:
          <button disabled={busy} onClick={()=>choose(null,true)}>使用示例录音<ArrowRight size={15}/></button>}
        </div>
        {!source?<label className="rec-drop" data-drag={drag} onDragOver={e=>{e.preventDefault();setDrag(true);}} onDragLeave={()=>setDrag(false)}
          onDrop={e=>{e.preventDefault();setDrag(false);if(e.dataTransfer.files.length!==1){fail('一次请选择一个文件。');return;}choose(e.dataTransfer.files[0]);}}>
          <DropArt/><strong>拖入录音，或<span>选择文件</span></strong>
          <small>WAV / FLAC · 1–30 秒 · 最大 20 MiB</small>
          <input type="file" aria-label="选择录音文件" disabled={busy} accept=".wav,.flac" onChange={e=>{choose(e.target.files[0]);e.target.value='';}}/>
        </label>:<>
          <div className="rec-filename"><b>{source.filename}</b><span>{source.duration.toFixed(2)} s</span></div>
          {!current?<div className="rec-preview">
            <svg viewBox="0 0 720 110" preserveAspectRatio="none" aria-hidden="true"><path stroke="currentColor" d={source.peaks.map((h,i)=>'M'+i+' '+(55-h/2)+'v'+Math.max(h,1)).join(' ')}/></svg>
            <audio src={source.src} controls aria-label="预听原始录音"/>
          </div>:visible&&<>
            <VoiceCompare key={current.output.src} index={0} method={{examples:[{input:source,output:current.output}],actions:<small>耗时 {current.elapsed} 秒</small>}}/>
            <Selection data={current.selection}/>
            <div className="rec-download"><a href={current.output.src} download={current.output.filename}><Download size={16}/>下载 WAV</a>
              <a href={current.report} download={current.id+'-'+current.seed+'-k'+current.count+'.json'}><FileText size={16}/>处理报告</a></div>
          </>}
        </>}
        <div className="rec-notes">
          <span role="status">{phase|| (current?'已完成 · '+current.id:source?'已载入 · '+scenario:'')}</span>
          {error&&<p role="alert">{error}</p>}
          {results.length>0&&<div className="rec-history"><strong>本次结果</strong>
            {results.map(r=><button key={r.output.src} aria-pressed={r===current} onClick={()=>{restore(r.id);setCount(r.count);setSeed(r.seed);fail('');}}>{r.id} · K{r.count} · {r.seed}</button>)}
          </div>}
          <small>{local.includes(endpoint.hostname)?'录音仅在本机处理。':'点击开始后将录音发送至 '+api+'，请勿使用私人录音。'}{source?'移除或刷新会清空本页结果。':'请使用有权处理的录音。'}</small>
        </div>
      </div>
      <div className="rec-right">
        {settings}
        <div className="rec-controls">
          <label>音色种子<input type="number" value={seed} min="0" max="2147483647" onChange={e=>setSeed(e.target.value)} aria-invalid={!valid}/></label>
          <small>{valid?'同一录音与种子固定候选顺序。':'请输入 0 至 2147483647 的整数。'}</small>
          {busy?<div className="rec-pending"><LoaderCircle size={17}/>{phase}{request.current&&<button onClick={()=>request.current?.abort()}>停止等待</button>}</div>:
          <button className="rec-start" disabled={!ready||!source||!valid||!!current} onClick={run}>{current?'已完成':error&&source?'重新处理':'开始匿名化'}{!current&&<ArrowRight size={17}/>}</button>}
        </div>
      </div>
    </div>
  </section>;
}
