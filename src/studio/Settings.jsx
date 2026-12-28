import { useState } from 'react';
import { Shuffle, ChevronDown, RotateCcw, SlidersHorizontal, LoaderCircle, ArrowRight, Copy, Check } from 'lucide-react';
import { DEMO_BITS } from './model.js';

function Message({value,onChange,optional,disabled}){
  const [copied,setCopied]=useState(false);
  function shuffle(){
    const bytes=crypto.getRandomValues(new Uint8Array(16));
    onChange(Array.from(bytes,b=>b%2).join(''));
  }
  return <div className="message-field">
    <div className="field-line"><label htmlFor="parameter_bits">{optional?'原消息（可留空）':'水印消息'}</label>
      <span className="set-actions">{optional?<button type="button" onClick={()=>onChange('')} disabled={!value||disabled}>清空</button>:
        <button type="button" onClick={shuffle} disabled={disabled}><Shuffle size={14}/>随机</button>}
        {navigator.clipboard&&<button type="button" title={copied?'已复制':'复制消息'} aria-label="复制消息" disabled={!value} onClick={async()=>{
          try {await navigator.clipboard.writeText(value);setCopied(true);setTimeout(()=>setCopied(false),1600);}
          catch{document.getElementById('parameter_bits').select();}
        }}>{copied?<Check size={14}/>:<Copy size={14}/>}</button>}
      </span>
    </div>
    <div className="binary-field"><input disabled={disabled} type="text" inputMode="numeric" autoComplete="off" id="parameter_bits"
      aria-label="16 位二进制消息" value={value} placeholder={optional?'留空进行盲检':DEMO_BITS}
      onChange={e=>onChange(e.target.value.replace(/\s/g,'').replace(/[^01]/g,'').slice(0,16))}/>
      <span>{value.length}/16</span></div>
  </div>;
}

export default function Settings({method,options,update,reset,busy,waiting,cancel,run,elapsed,hasFile,error,local,selection,record}){
  const watermark=!options.depth,detect=options.mode==='detect';
  const attack=method.parameters.find(p=>p.name==='attack');
  return <form id="workspace" className="controls-sheet" onSubmit={run} noValidate>
    <div className="sheet-top"><h2><SlidersHorizontal size={18}/>实验参数</h2>
      <button type="button" disabled={busy||waiting} aria-label="重置参数" title="重置参数" onClick={reset}><RotateCcw size={15}/>重置</button>
    </div>
    <fieldset disabled={busy||waiting}>
      {watermark?<div className="options-body">
        <div className="mode-rail" role="group" aria-label="水印操作">
          {method.parameters.find(p=>p.name==='mode').options.map(o=>
            <button type="button" key={o.value} aria-pressed={o.value===options.mode} onClick={()=>update('mode',o.value)}>{o.label}</button>)}
        </div>
        <Message value={options.bits} optional={detect} onChange={bits=>update('bits',bits)} disabled={busy}/>
        <div className="codec-field"><label htmlFor="parameter_attack">重编码</label><div className="codec-select">
          <select id="parameter_attack" value={options.attack} onChange={e=>update('attack',e.target.value)} disabled={detect}>
            {attack.options.map(o=><option value={o.value} key={o.value}>{o.label}</option>)}
          </select><ChevronDown size={16}/></div></div>
      </div>:<div className="options-body quant-settings">
        <span>量化位数</span><div className="mode-rail" role="group" aria-label="量化位数">
          {method.parameters[0].options.map(o=><button key={o.value} type="button" aria-pressed={options.depth===o.value} onClick={()=>update('depth',o.value)}>{o.value} 位</button>)}
        </div>
        <div className="code-caption">码本索引 <b>0–{2**options.depth-1}</b>
          {record&&<output>{selection.index} → {selection.index.toString(2).padStart(Number(options.depth),'0')}</output>}</div>
        <div className="code-grid" role="group" data-size={2**options.depth} aria-label="按索引查看码字分布">
          {Array.from({length:2**options.depth},(_,i)=>{
            const code=i.toString(2).padStart(Number(options.depth),'0');
            const count=record?.chart.series[1].values[i];
            return <button type="button" key={i} aria-pressed={i===selection.index} disabled={!record}
              className={record?.index===i?'chosen':''} onClick={()=>selection.select(i)}
              title={code+(record?' · 归一化 '+count+' 人':'')}
              aria-label={'索引 '+i+'，码字 '+ code}>{i}</button>;
          })}
        </div>
        {options.depth==='4'&&<small>16 个码字，14 个不同中心</small>}
      </div>}
    </fieldset>
    <div className="go-row">
      {error&&<p className="field_error" role="alert">{error}</p>}
      {busy?<button type="button" className="start-action" key="stop" onClick={cancel}><LoaderCircle size={19} className="spin"/>处理中 {elapsed.toFixed(1)} s <span>取消等待</span></button>:
       <button type="submit" key="run" className="start-action" disabled={!hasFile||waiting}>开始处理<ArrowRight size={18}/></button>}
      <small>{local?'本机处理':'点击后音频将上传到云端'} · 1–30 秒 · 最大 12 MB</small>
    </div>
  </form>;
}
