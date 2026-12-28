import { useState } from 'react';
import { AudioLines, ChartColumn, ChevronDown, Download, FileJson, LoaderCircle, CircleCheck, CircleX } from 'lucide-react';
import { downloadFile, downloadJson } from '../lib/catalog.js';
import { normalizeParameters } from '../lib/contract.js';
import { getFile,labels } from './model.js';

function BitStrip({title,bits,compare,score}){
  return <div className="bit-strip">
    <span>{title}</span><div className="bit-cells" aria-label={title+' '+(bits||'未检出')}>
      {Array.from({length:16},(_,i)=>{
        const wrong=bits&&compare&&bits[i]!==compare[i];
        const state=bits&&compare?(wrong?'wrong':'right'):'';
        return <b className={state} key={i} title={'第 '+(i+1)+' 位'+(wrong?' 不一致':'')}>{bits?.[i]||'–'}</b>;
      })}
    </div>
    {score!=null&&<small>{score.toFixed(3)}</small>}
  </div>;
}

function WaterData({record:r}){
  return <>
    <div className="measures">
      <div><span>检出分数</span><strong>{r.score.toFixed(4)}</strong></div>
      {r.matched_bits!=null?<div><span>匹配位数</span><strong>{r.matched_bits}<em> / 16</em></strong></div>:
        <div><span>判决阈值</span><strong>{r.threshold.toFixed(4)}</strong></div>}
      <div>{r.snr_db!=null?<><span>嵌入信噪比</span><strong>{r.snr_db.toFixed(2)}<em> dB</em></strong></>:<><span>检测窗口</span><strong>{r.windows.length}<em> 个</em></strong></>}</div>
    </div>
    <div className="bit-chart">
      {r.original_bits&&<BitStrip title="原始" bits={r.original_bits}/>}
      <BitStrip title="读回" bits={r.decoded_bits} compare={r.original_bits}/>
    </div>
    <details className="windows">
      <summary>{r.windows.length} 个窗口的分数与读数<ChevronDown size={15}/></summary>
      <p>判决阈值 {r.threshold.toFixed(4)}，融合后再逐位判定。</p>
      {r.windows.map((v,i)=><BitStrip key={i} title={'窗 '+(i+1)} bits={v.bits} compare={r.original_bits} score={v.score}/>)}
    </details>
  </>;
}

function QuantData({record:r,selection}){
  const {index,select}=selection;
  const [vq,norm]=r.chart.series;
  const max=Math.max(...vq.values,...norm.values,1);
  return <>
    <div className="measures quant-values">
      <div><span>量化码字</span><strong>{r.code}</strong></div>
      <div><span>归一化索引</span><strong>{r.index}</strong></div>
      <div><span>普通 VQ 索引</span><strong>{r.vq_index}</strong></div>
    </div>
    <div className="hist-head"><span>留出集 · {vq.values.reduce((x,y)=>x+y,0).toLocaleString('zh-CN')} 人</span>
      <div><span className="legend-vq">普通 VQ</span><span className="legend-norm">归一化 SFVQ</span></div>
    </div>
    <div className="histogram" role="img" aria-label={r.chart.title}>
      {r.chart.labels.map((key,j)=><span key={key} onPointerEnter={()=>select(j)} onClick={()=>select(j)} className={index===j?'target':''}>
        <i style={{height:vq.values[j]/max*100+'%'}}/><i style={{height:norm.values[j]/max*100+'%'}}/>
      </span>)}
    </div>
    <div className="range-line">
      <label>索引 <b>{index}</b><input type="range" min={0} max={vq.values.length-1} value={index} aria-label="查看码字人数" onChange={e=>select(+e.target.value)}/></label>
      <output>普通 {vq.values[index]} 人 · 归一化 {norm.values[index]} 人</output>
    </div>
  </>;
}

function Files({data,method,file,opts}){
  const [pending,setPending]=useState('');
  const [error,setError]=useState('');
  async function download(a) {
    setPending(a.filename);setError('');
    try { downloadFile(a.blob||await getFile(a.url),a.filename); }
    catch{setError('结果已过期或网络中断，请重试。');}
    finally{setPending('');}
  }
  function params(){
    downloadJson({method_id:method.id,version:method.version,parameters:normalizeParameters(method,opts),
      inputs:{input_file:file.name}},method.id+'_parameters.json');
  }
  return <div className="file-shelf">
    {data.artifacts.map(a=><button type="button" key={a.filename} className="artifact" disabled={!!pending}
      title={'下载 '+(labels[a.filename]||a.label)+' · '+a.filename} aria-label={'下载 '+a.filename} onClick={()=>download(a)}>
      {pending===a.filename?<LoaderCircle size={15} className="spin"/>:<Download size={15}/>}{a.filename}
    </button>)}
    <button onClick={params} title="下载参数记录" aria-label="下载参数记录"><FileJson size={15}/>参数</button>
    {error&&<p role="alert">{error}</p>}
  </div>;
}

export default function Reports({method,data,file,opts,busy,waiting,selection}){
  const r=data?.record;
  const isMark=!!opts.mode;
  const ok=r?.method==='porcupine'||r?.detected;
  const Icon=ok?CircleCheck:CircleX;
  return <section className={'report-sheet'+(r?' result_panel':'')} aria-label="处理结果" aria-live="polite">
    <div className="sheet-top">
      <h2><ChartColumn size={19}/>{data?.sample?'样例结果':isMark?'检测结果':'量化结果'}</h2>
      {r&&<span className={ok?'positive':'negative'}><Icon size={16}/>
        {isMark?(ok?(r.matched_bits===16?'完整恢复':'已检出水印'):'未检出水印'):'已生成码字'}
        {!data.sample&&<small>{data.seconds.toFixed(2)} s</small>}</span>}
    </div>
    {r?<>{isMark?<WaterData record={r}/>:<QuantData record={r} selection={selection}/>}<Files {...{data,method,file,opts}}/></>:
      <div className="report-empty" role="status">{busy||waiting?<LoaderCircle size={29} className="spin"/>:<AudioLines size={33}/>}
        <span>{busy?'正在处理录音…':waiting?'载入样例…':!file?'请先载入音频':isMark?'等待检测':'等待量化'}</span>
      </div>}
  </section>;
}
