import { useState } from 'react';
import { ArrowUpRight, AudioLines, BookOpen, FileImage, Fingerprint, Plus, Search, Video, X } from 'lucide-react';
import { kindLabels } from '../lib/contract.js';
import { WATERMARK, PRIVACY } from '../studio/model.js';

export default function CatalogPage({methods}){
  const [query,setQuery]=useState('');
  const [kind,setKind]=useState('');
  const [category,setCategory]=useState('');
  const items=methods.filter(m=>(!kind||m.inputs.some(i=>i.kind===kind))&&(!category||m.category===category)&&
    [m.title,m.english,m.category,m.summary,m.id,m.team].join(' ').toLowerCase().includes(query.toLowerCase().trim()));
  const rank=m=>m.id===WATERMARK?0:m.id===PRIVACY?1:2;
  return <section className="directory">
    <div className="section-top"><h1>方法库</h1><div className="row-tools"><a href="#/guide"><BookOpen size={17}/>接入指南</a><a href="#/connect"><Plus size={17}/>接入算法</a></div></div>
    <div className="filter-strip"><label><Search size={17}/><input aria-label="搜索方法" placeholder="搜索方法或团队" value={query} onChange={e=>setQuery(e.target.value)}/>
      {query&&<button onClick={()=>setQuery('')} aria-label="清除搜索"><X size={16}/></button>}</label>
      <select aria-label="素材类型" value={kind} onChange={e=>setKind(e.target.value)}><option value="">全部素材</option>{Object.entries(kindLabels).map(([k,v])=><option key={k} value={k}>{v}</option>)}</select>
      <select aria-label="方法分类" value={category} onChange={e=>setCategory(e.target.value)}><option value="">全部分类</option>{[...new Set(methods.map(m=>m.category))].map(c=><option key={c}>{c}</option>)}</select>
    </div>
    <div className="method-list">{items.sort((a,b)=>rank(a)-rank(b)).map(m=>{
      const Icon=m.id===PRIVACY?Fingerprint:({audio:AudioLines,image:FileImage,video:Video}[m.inputs[0].kind]||AudioLines);
      return <a key={m.id} className="method-row" href={'#/methods/'+m.id}><Icon size={24}/><div><h2>{m.title}</h2><small>{m.english||m.team}</small></div>
        <span>{m.category}</span><span>{m.local?'本机登记':rank(m)<2?'课程项目':'平台示例'}</span><ArrowUpRight size={20}/></a>;
    })}</div>
    {!items.length&&<div className="empty_state"><p>没有匹配的方法</p><button className="button secondary" onClick={()=>{setQuery('');setKind('');setCategory('');}}>重置筛选</button></div>}
  </section>
}
