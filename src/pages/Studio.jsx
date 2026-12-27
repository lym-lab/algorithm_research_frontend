import {Selection} from './Selection.jsx';
import details from '../components/selection.json';
import Recording from './Recording.jsx';
import MethodGuide from './MethodGuide.jsx';
import { useState, useEffect, useRef, useCallback, memo } from 'react';
import { ArrowUpRight, ArrowRight, SlidersHorizontal, Play, Pause, ArrowLeftRight } from 'lucide-react';
import VoiceCompare from '../components/VoiceCompare.jsx';
import { voiceRoutes } from '../lib/voiceNavigation.js';

const paper='https://www.isca-archive.org/odyssey_2026/bakari26_odyssey.pdf';
const base='samples/n019/';
const modes=[
  ['orig','原始节奏','沿用原声中每个语音单元的时长'],
  ['pred','自动预测','根据语音内容重新预测每个单元的时长'],
  ['nt','NT 节奏','用目标说话人的 NT 向量预测节奏'],
  ['ecapa','ECAPA 节奏','用目标说话人的 ECAPA 向量预测节奏']
];
const Silk=memo(function Silk({tone}){
  return <svg className={"silk silk-"+tone} viewBox="0 0 830 330" fill="none" aria-hidden="true">
    <defs>
      <linearGradient id="cut" x1="0" y1="0" x2=".78" y2="1">
        <stop stopColor="#abeaff"/><stop offset=".21" stopColor="#5287ff"/>
        <stop offset=".48" stopColor="#2630d5"/><stop offset=".72" stopColor="#261093"/>
        <stop offset=".95" stopColor="#9c84ff"/><stop offset="1" stopColor="#e1dbff"/>
      </linearGradient>
      <linearGradient id="edge" x1="0" y1=".1" x2=".38" y2="1">
        <stop stopColor="#4760fd"/><stop offset=".23" stopColor="#ecffff"/>
        <stop offset=".5" stopColor="#869aff"/><stop offset=".8" stopColor="#f6eeff"/><stop offset="1" stopColor="#735dea"/>
      </linearGradient>
    </defs>
    {Array.from({length:127},(_,i)=>{
      const t=i/126;
      const peak=(center,width)=>Math.exp(-(((t-center)/width)**2));
      const r=8+70*peak(.16,.088)+139*peak(.435,.123)+105*peak(.736,.11)+22*peak(.92,.05);
      const x=22+785*t, y=166+18*Math.sin(4*Math.PI*t+.6);
      const a=14+16*Math.cos(4.7*t*Math.PI+1.4);
      const w=(.37+.13*Math.sin(4*Math.PI*t+1))*r;
      return <ellipse key={i} cx={x} cy={y} rx={w} ry={r}
        transform={'rotate('+a+' '+x+' '+y+')'}
        fill="url(#cut)" fillOpacity={.12+.1*peak(.48,.35)}
        stroke="url(#edge)" strokeWidth={1.3} strokeOpacity={.88}/>;
    })}
  </svg>;
});

export default function Studio({section}){
  const [scenario,setScenario]=useState('DU-orig-nt'),[index,select]=useState(0);
  const [visited,visit]=useState(section===1);
  useEffect(()=>{if(section===1)visit(true);window.scrollTo({top:0,behavior:"instant"});},[section]);
  const [seed,setSeed]=useState('42');
  const deck=useRef(null);
  const [playing,playingNow]=useState(-1);
  const [,mode,voice]=scenario.split('-');
  const primary=useRef(null),lastSwitch=useRef(null);
  const rememberSwitch=useCallback(el=>{
    if(!el&&lastSwitch.current===document.activeElement)primary.current?.focus();
    lastSwitch.current=el;
  },[]);
  const [original,setOriginal]=useState(false);
  useEffect(()=>{if(playing>=0)setOriginal(playing===0);},[playing]);
  const toggle=()=>deck.current?.toggle(playing<0?(original?0:index+1):playing);
  function chooseScenario(next){
    if(next===scenario)return;
    deck.current?.beforeSceneChange();
    setScenario(next);
  }
  const [count,setCount]=useState(1);
  const enabled=['nt','ecapa'].includes(mode);
  const candidates=enabled?count:1;
  const suffix=candidates>1?'-k'+candidates:'';
  const pick=n=>{if(n!==count){deck.current?.beforeSceneChange();setCount(n);}};
  const selector=<fieldset className="length-picker"><legend>目标选择</legend>
    {enabled?<div>{[1,2,4].map(n=><button key={n} aria-pressed={n===count} onClick={()=>pick(n)}>{n===1?'单目标':n+' 候选'}</button>)}</div>:
    <small>选择 NT 节奏或 ECAPA 节奏，可按句长筛选目标。</small>}
  </fieldset>;
  const examples=[42,73].map(seed=>({input:{src:base+'input.wav'},output:{src:base+scenario+'-'+seed+suffix+'.wav'}}));
  const settings=(
      <aside className="du-settings"><h2><SlidersHorizontal size={18}/>场景选择</h2>
        <fieldset><legend>节奏策略</legend>
          <div className="du-rhythm">{modes.map(([key,name,description],i)=>
            <button key={key} title={description} aria-pressed={mode===key} onClick={()=>chooseScenario('DU-'+key+'-'+voice)}>
              <svg width="18" height="18" aria-hidden="true">{[[6,14,8,11,5],[5,8,15,8,5],[10,6,13,4,10],[4,13,6,11,14]][i].map((h,j)=>
                <path key={j} d={'M'+(2+j*3.5)+' '+(9-h/2)+'v'+h} stroke="currentColor" strokeWidth="1.8" strokeLinecap="round"/>)}</svg>{name}
            </button>)}</div>
        </fieldset>
        <fieldset><legend>声码器</legend><div className="du-engine">
          {['nt','ecapa'].map(v=><button key={v} aria-pressed={voice===v} onClick={()=>chooseScenario('DU-'+mode+'-'+v)}>{v.toUpperCase()}</button>)}
        </div></fieldset>
        {selector}
        <div className="du-mode" aria-live="polite">{scenario}</div>
      </aside>
  );
  return <div className="du" data-tone={index}><div className="du-wrap">
    <header><a className="du-brand" href="#/catalog" aria-label="返回方法集合"><img src={import.meta.env.BASE_URL+'waveform.svg'} alt=""/>DU</a>
      <nav>{['试听','处理录音','方法介绍'].map((s,i)=><a key={s} href={'#'+voiceRoutes[i]} aria-current={section===i?'page':undefined}>{s}</a>)}</nav>
      <div className="project-links"><a className="du-paper" href={paper} target="_blank" rel="noreferrer">阅读论文 <ArrowUpRight size={16}/></a>
      <a className="project-jump" href="#/methods/t005_recover"><ArrowLeftRight size={15}/>跨模态水印</a></div>
    </header>
    <main className="du-main">
    {section===0&&<>
    <div className="du-hero"><Silk tone={index}/><div>
      <h1>语音匿名化</h1>
      <p>同一句话，<span>不同的音色与节奏。</span></p>
      <div className="du-ctas">
        <button ref={primary} className="du-listen" onClick={toggle}>
          {playing<0?<Play size={15} fill="currentColor"/>:<Pause size={15} fill="currentColor"/>}
          {playing<0?(original?'试听原声':'试听匿名声'):'暂停播放'}
        </button>
        {playing>=0?<button ref={rememberSwitch} className="du-switch" onClick={()=>deck.current?.toggle(playing?0:index+1)}>
          <ArrowLeftRight size={16}/>{playing?'切到原声':'切到匿名声'}
        </button>:<a href={'#'+voiceRoutes[1]}>处理我的录音<ArrowRight size={16}/></a>}
      </div>
    </div></div>
    <div className="du-work">
      {settings}
      <div style={{minWidth:0}}><VoiceCompare controller={deck} onPlayback={playingNow} method={{examples}} index={index} select={i=>{select(i);setOriginal(false);setSeed(i?"73":"42");}}/>
      <Selection data={details[examples[index].output.src.split("/").pop()]}/></div>
    </div>
    </>}
    {(visited||section===1)&&<Recording visible={section===1} {...{scenario,seed,setSeed,settings,base,candidates,setCount}} restore={id=>setScenario(id)}/>}
    {section===2&&<MethodGuide {...{modes,mode,voice,scenario,paper,chooseScenario,index,suffix,selector}}/>}
    </main>
    {section===0&&<div className="du-credit"><a href="#/catalog">全部方法</a> · <a href="#/methods/t005_recover">跨模态水印</a> · 《Ashiel Mystery》 · Garth Comira 朗读 · <a href="https://www.openslr.org/12/" target="_blank" rel="noreferrer">LibriSpeech</a> · <a href="https://creativecommons.org/licenses/by/4.0/" target="_blank" rel="noreferrer">CC BY 4.0</a> · 已转码及匿名化</div>}
  </div></div>;
}
