import {useEffect, useRef, useState} from 'react';
import {ArrowUpRight, CircleHelp, Download, FileAudio2, Upload, X} from 'lucide-react';
import {assetUrl,downloadJson} from '../lib/catalog.js';
import {validateFile,validateParameters} from '../lib/contract.js';
import {runAlgorithm} from '../services/algorithms.js';
import {WATERMARK,acceptFile,getFile,initialOptions,sampleReport,verifyOptions,withReport} from './model.js';
import Deck from './Deck.jsx';
import Settings from './Settings.jsx';
import Reports from './Reports.jsx';

function MethodInfo({method}){
  const modal=useRef();
  return <>
    <button type="button" title="方法与论文" aria-label="方法与论文" className="paper-help" onClick={()=>modal.current.showModal()}><CircleHelp size={18}/></button>
    <dialog ref={modal} aria-label="方法与论文" className="paper-dialog" onClick={e=>{if(e.target===modal.current)modal.current.close();}}>
      <div><div className="sheet-top"><h2>{method.english}</h2>
        <button aria-label="关闭" onClick={()=>modal.current.close()}><X size={19}/></button></div>
        <p>{method.description}</p>
        <div className="paper-actions">
          <a target="_blank" rel="noreferrer" href={method.id===WATERMARK?'https://arxiv.org/abs/2609.25830':'https://www.isca-archive.org/interspeech_2024/vali24_interspeech.html'}>查看论文<ArrowUpRight size={15}/></a>
          <button onClick={()=>downloadJson(method,method.id+'.json')}><Download size={15}/>下载方法配置</button>
        </div>
      </div>
    </dialog>
  </>;
}

export default function Studio({method}){
  const [options,setOptions]=useState(()=>initialOptions(method));
  const [input,setInput]=useState(null);
  const [sample,setSample]=useState(null);
  const [report,setReport]=useState(null);
  const [error,setError]=useState('');
  const [busy,setBusy]=useState(false);
  const [waiting,setWaiting]=useState(true);
  const [drag,setDrag]=useState(false);
  const [elapsed,setElapsed]=useState(0);
  const [picked,setPicked]=useState(null);
  const request=useRef(null),player=useRef(null),picker=useRef(null),bench=useRef(null);
  const spec=method.inputs[0],local=['localhost','127.0.0.1'].includes(location.hostname);
  const modeExample=options.mode==='detect'?1:0;
  function requestSignal(){
    request.current?.abort();
    request.current=new AbortController();
    return request.current.signal;
  }
  function clear(){
    setReport(null);setError('');setElapsed(0);setPicked(null);
  }
  async function chooseSample(idx){
    const signal=requestSignal(),ex=method.examples[idx];
    clear();setWaiting(true);setInput(null);setSample(idx);setOptions(initialOptions(method,idx));
    try{
      const [blob,result]=await Promise.all([
        getFile(assetUrl(ex.input.src),signal),
        withReport(sampleReport(method,idx),signal).catch(()=>null)
      ]);
      signal.throwIfAborted();
      const file=new File([blob],ex.input.src.split('/').pop(),{type:blob.type||'audio/wav'});
      setInput(file);
      if(result)setReport({...result,sample:true});
    }catch(e){if(!signal.aborted)setError('样例载入失败，请重试或导入音频。');}
    finally {if(!signal.aborted)setWaiting(false);}
  }
  useEffect(()=>{
    chooseSample(0);
    return ()=>request.current?.abort();
  },[]);
  useEffect(()=>{
    if(!report||report.sample||!window.matchMedia('(max-width: 760px)').matches)return;
    const motion=window.matchMedia('(prefers-reduced-motion: reduce)').matches?'instant':'smooth';
    bench.current?.querySelector('.report-sheet')?.scrollIntoView({behavior:motion,block:'nearest'});
  },[report]);
  function changeInput(file){
    if(busy)return;
    if(file){
      file=acceptFile(file);
      const reason=validateFile(spec,file);
      if(reason){setError(reason);return;}
    }
    request.current?.abort();setWaiting(false);clear();setInput(file);setSample(null);
  }
  function update(k,v){
    if(options[k]===v)return;
    clear();
    if(k==='mode'){
      const idx=v==='detect'?1:0;
      if(sample!=null){chooseSample(idx);return;}
      setOptions(initialOptions(method,idx));
    }else setOptions(s=>({...s,[k]:v}));
  }
  function reset(){
    if(sample!=null||!input){chooseSample(0);return;}
    clear();setOptions(initialOptions(method,modeExample));
  }
  async function run(e){
    e.preventDefault();
    if(busy||waiting)return;
    const why=validateFile(spec,input)||verifyOptions(options)||Object.values(validateParameters(method,options))[0];
    if(why){setError(why);return;}
    const signal=requestSignal(),start=performance.now();
    clear();setBusy(true);
    const timer=setInterval(()=>{if(!signal.aborted)setElapsed((performance.now()-start)/1000);},160);
    try{
      const result=await runAlgorithm(method,{[spec.name]:input},options,signal);
      const details=await withReport(result.artifacts,signal);
      signal.throwIfAborted();
      setReport({...details,seconds:(performance.now()-start)/1000});
    }catch(e){if(!signal.aborted)setError(e.message||'处理失败，请重试。');}
    finally{clearInterval(timer);if(!signal.aborted)setBusy(false);}
  }
  function cancel(){
    request.current?.abort();setBusy(false);setError('已停止等待，服务端可能仍在处理。');
  }
  const selection={index:picked??report?.record.index,select:setPicked};
  const tracks=input?[{file:input,label:sample===1?'重编码':'原声',
    name:sample==null?input.name:method.examples[sample].input.label+'.wav'}]:[];
  for(const a of report?.artifacts||[])if(a.kind==='audio'){
    tracks.push({name:a.filename,label:a.filename==='marked.wav'?'水印':'重编码',url:a.url});
  }
  return <div className="studio" onDragOver={e=>{if(e.dataTransfer.types.includes('Files')){e.preventDefault();if(!busy)setDrag(true);}}}
    onDragLeave={e=>{if(!e.currentTarget.contains(e.relatedTarget))setDrag(false);}}
    onDrop={e=>{e.preventDefault();setDrag(false);if(e.dataTransfer.files[0])changeInput(e.dataTransfer.files[0]);}}>
    <div className="section-top">
      <div className="sheet-title"><h1>{method.title}</h1><MethodInfo method={method}/></div>
      <div className="row-tools">
        <button type="button" disabled={busy||waiting} onClick={()=>chooseSample(modeExample)} title="恢复当前模式的录音和样例参数"><FileAudio2 size={16}/>用样例试一试</button>
        <button type="button" className="import-action" disabled={busy} onClick={()=>picker.current.click()}><Upload size={16}/>导入音频</button>
        <input hidden type="file" ref={picker} id="file_input_file" aria-label="导入音频文件" accept={spec.accept.join(',')}
          onChange={e=>{if(e.target.files[0])changeInput(e.target.files[0]);e.target.value='';}}/>
      </div>
    </div>
    <Deck tracks={tracks} loading={waiting} remove={()=>changeInput(null)} disabled={busy} player={player}/>
    <div className="bench" ref={bench}>
      <Settings {...{method,options,update,reset,busy,waiting,cancel,run,elapsed,hasFile:!!input,error,local,selection,record:report?.record}}/>
      <Reports key={report?.sample?'sample':report?'computed':'empty'} {...{method,data:report,file:input,opts:options,busy,waiting,selection}}/>
    </div>
    {drag&&<div className="drop-mask"><Upload size={32}/>松开载入录音</div>}
  </div>;
}
