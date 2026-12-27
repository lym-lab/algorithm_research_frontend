import printUrl from '../components/voice-print.svg';
import { useState } from 'react';
import { ArrowUpRight, Search, Layers3 } from 'lucide-react';
import { kindLabels } from '../lib/contract.js';
import { assetUrl } from '../lib/catalog.js';

function MethodArtwork({ method }) {
  if(method.id==='n019') return <div className="method_art" style={{background:'#f7f5ef'}}><img src={printUrl} style={{width:'100%',height:'100%',objectFit:'contain'}} alt="朗读频谱"/></div>;
  if (method.id.startsWith('t005_')) {
    const recover = method.id === 't005_recover';
    return <div className={'method_art cmw-art'+(recover?' cmw-read':'')} aria-hidden="true">
      <svg viewBox="0 0 160 84" width="100%" height="100%">
        {[0,1,2].map(i=><rect key={i} x={18+i*8} y={12+i*6} width="105" height="51" rx="5" fill="none" stroke="currentColor" opacity={0.25+i*.32}/>)}
        {recover && <rect x="74" y="25" width="26" height="49" fill="#faac50" opacity=".42"/>}
        {Array.from({length:29},(_,i)=>{const v=3+Math.abs(Math.sin(i*.43)*Math.cos(i*.18))*17;return <path key={i} d={`M${43+i*3} ${49-v}v${2*v}`} stroke="currentColor" strokeWidth="1.8"/>})}
      </svg>
    </div>;
  }
  const kind = method.inputs[0].kind;
  return <div className={`method_art ${kind}`}><span className="art_label">{kindLabels[kind]}</span>{kind === 'image' ? <><img src={assetUrl(method.examples[0].input.src)} alt="" /><div className="art_watermark">YOUR SIGNATURE</div></> : <><div className="large_wave">{Array.from({ length: 36 }, (_, index) => <i key={index} style={{ height: `${16 + (index * 29 % 72)}px` }} />)}</div></>}<span className="art_category">{method.category}</span></div>;
}

export default function CatalogPage({ methods }) {
  const [search, setSearch] = useState('');
  const [kind, setKind] = useState('all');
  const [category, setCategory] = useState('all');
  const filtered = methods.filter(method => (kind === 'all' || method.inputs.some(input => input.kind === kind)) && (category === 'all' || method.category === category) && `${method.title} ${method.english || ''} ${method.summary} ${method.team} ${method.description}`.toLowerCase().includes(search.toLowerCase()));
  return <>
    <section id="methods" className="catalog_section"><div className="section_heading"><div><h2>方法目录<span className="count">{methods.length}</span></h2></div><label className="search"><Search size={18} /><input value={search} onChange={event => setSearch(event.target.value)} placeholder="搜索方法、用途或团队" aria-label="搜索方法" />{search && <button onClick={() => setSearch('')} aria-label="清除搜索">×</button>}</label></div><div className="filter_bar"><div className="filter_tabs">{[['all', '全部素材'], ...Object.entries(kindLabels)].map(([value, label]) => <button key={value} className={kind === value ? 'active' : ''} onClick={() => setKind(value)}>{label}</button>)}</div><label className="category_filter">方法分类<select aria-label="方法分类" value={category} onChange={event => setCategory(event.target.value)}><option value="all">全部方法</option><option>内容水印</option><option>主动防御</option></select></label></div>
      <div className="directory-list">{[...filtered].sort((a,b)=>Number(!/^(n019$|t005_)/.test(a.id))-Number(!/^(n019$|t005_)/.test(b.id))).map(method=>{
        const paper = method.id==='n019';
        return <a className="directory-row" key={method.id} href={'#/methods/'+method.id}>
          <MethodArtwork method={method}/>
          <div>
            <div className="directory-meta">{method.category}　/　{paper?'Odyssey 2026':method.team}</div>
            <h3>{method.title}</h3>
            <p>{method.summary}</p>
          </div>
          <span>{method.english || kindLabels[method.inputs[0].kind]}<ArrowUpRight size={18}/></span>
        </a>;
      })}</div>
      {!filtered.length && <div className="empty_state"><Layers3 size={34} /><h3>暂时没有匹配的方法</h3><p>换个筛选条件，或接入一个新的{kindLabels[kind] || ''}方法。</p><button className="button secondary" onClick={() => { setSearch(''); setKind('all'); setCategory('all'); }}>重置筛选</button><a href="#/connect" className="text_button">接入方法 →</a></div>}
    </section>
  </>;
}
