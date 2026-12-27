import { memo, useEffect, useRef, useState } from 'react';
import {
  ArrowLeftRight, ArrowRight, ArrowUpRight, AudioLines, Check, ChevronRight,
  CirclePlay, Download, Headphones, ListMusic, Pause, Play, Repeat, RotateCcw, X
} from 'lucide-react';
import { cmwPath, coverage } from '../lib/cmw.js';
import { assetUrl } from '../lib/catalog.js';
import audio from './cmw-audio.json';
import WatermarkLab from './WatermarkLab.jsx';
import WatermarkGuide from './WatermarkGuide.jsx';

const paper = 'https://www.isca-archive.org/interspeech_2025/kim25e_interspeech.pdf';
const samples = [
  { key: 'same', label: '同音色替换', range: [150,300], desc: '同一声音，换了一句话',
    copy: <>“slowly across the lake” 被换成了 “close the window”。</> },
  { key: 'cross', label: '跨音色替换', range: [75,275], desc: '换成另一种声音',
    copy: <>中间两秒换成了<a href="#/methods/n019">语音匿名化</a>样例中的英语朗读。</> },
  { key: 'clean', label: '未替换对照', desc: '保留完整音轨',
    copy: <>水印嵌入后直接恢复，音轨未做替换。</> }
];
const sample = file => assetUrl('samples/'+file);
const source = sample('t005_embed/source.mp4');
const protectedClip = sample('t005_embed/protected.mp4');
const movie = key => sample(key === 'same' ? 't005_recover/changed.mp4' : 'cmw/'+key+'.mp4');
const sec = t => (t / 100).toFixed(2);

const Frames = memo(function Frames() {
  return <svg className="cm-frames" viewBox="0 0 760 340" aria-hidden="true">
    <defs>
      <linearGradient id="cm-face" x1="0" y1="0" x2=".9" y2="1">
        <stop stopColor="#b7fcff"/><stop offset=".18" stopColor="#548cff"/>
        <stop offset=".48" stopColor="#422ee7"/><stop offset=".73" stopColor="#2819b1"/>
        <stop offset="1" stopColor="#c6aaff"/>
      </linearGradient>
      <linearGradient id="cm-glass" x1=".1" y1="0" x2=".65" y2=".95">
        <stop stopColor="#80ccff"/><stop offset=".18" stopColor="#e3faff"/>
        <stop offset=".51" stopColor="#7282fc"/><stop offset=".86" stopColor="#ebe6ff"/>
        <stop offset="1" stopColor="#9582ff"/>
      </linearGradient>
    </defs>
    {Array.from({length:92},(_,i)=>{
      const t=i/91, angle=t*Math.PI*2;
      const r=109+20*Math.sin(angle-1);
      return <rect key={i} x={-r} y={-r} width={2*r} height={2*r} rx={r*.22}
        transform={`translate(${112+515*t} ${163+26*Math.sin(angle+.35)}) rotate(${-18+52*Math.sin(angle-.55)}) scale(${.48+.25*Math.cos(angle+.8)} 1)`}
        fill="url(#cm-face)" fillOpacity=".145" stroke="url(#cm-glass)" strokeWidth="1.45"/>;
    })}
  </svg>;
});

function VideoDialog({clip, close}) {
  const dialog=useRef(null);
  const [src,choose]=useState(clip);
  useEffect(()=>{
    const el=dialog.current;
    el.showModal();
    return ()=>el.close();
  },[]);
  return <dialog className="cm-dialog" ref={dialog} aria-label="视频样例对照" onCancel={close}
    onClick={e=>{if(e.target===dialog.current) close();}}>
    <div><div className="cm-row"><h2>视频对照</h2><button aria-label="关闭视频" onClick={close}><X size={20}/></button></div>
      <div className="cm-tabs">{[[source,'嵌入前'],[clip===movie('clean')?clip:protectedClip,'嵌入后'],...(clip===movie('clean')?[]:[[clip,'替换后']])].map(([url,title])=>
        <button key={url} aria-pressed={src===url} onClick={()=>choose(url)}>{title}</button>)}</div>
      <video key={src} src={src} controls playsInline/>
      <div className="cm-row"><span>合成画面 · 256 × 256</span><a href={src} download><Download size={15}/>下载 MP4</a></div>
    </div>
  </dialog>;
}

const Wave = memo(function Wave({levels}) {
  return <svg viewBox="0 0 500 100" preserveAspectRatio="none" aria-hidden="true">
    <path stroke="currentColor" strokeWidth="2.2" strokeLinecap="round"
      d={Array.from({length:125},(_,i)=>{
        const v=Math.max(2,...levels.slice(i*4,i*4+4))*.47;
        return 'M'+(i*4+2)+' '+(50-v)+'v'+(2*v);
      }).join('')}/>
  </svg>;
});

function Demo({item, pick, id}) {
  const {key,range,copy}=item;
  const data=audio[key];
  const {detected,iou}=coverage(data.hits,range);
  const [active,select]=useState(range?1:0);
  const [playing,setPlaying]=useState(false);
  const [segment,focus]=useState(false);
  const [loop,repeat]=useState(false);
  const [playlist,queue]=useState(false);
  const [stamp,move]=useState(0);
  const [video,show]=useState(false);
  const [problem,fail]=useState('');
  const [ready,setReady]=useState([false,false,false]);
  const players=useRef([]);
  const seq=useRef(0);
  const [take,begin]=useState(0);
  const [start,end]=segment?range:[0,500];
  const tracks=[
    ['原始语音',audio.original,sample('cmw/original.wav')],
    [range?'替换后音轨':'嵌入后音轨',data.voice,sample('cmw/'+key+'.wav')],
    ['恢复语音',data.output,sample(key==='same'?'t005_recover/recovered.wav':'cmw/'+key+'-out.wav')]
  ];
  useEffect(()=>{
    const ctrl=new AbortController();
    const urls=[];
    const list=players.current.slice();
    async function prepare(el,i) {
      if(!el.seekable.length && !el.src.startsWith('blob:')) {
        try {
          const r=await fetch(tracks[i][2],{signal:ctrl.signal});
          const blob=await r.blob();
          if(!r.ok||!blob.size)throw Error();
          if(ctrl.signal.aborted)return;
          const url=URL.createObjectURL(blob);
          urls.push(url);
          el.addEventListener('canplay',()=>prepare(el,i),{once:true,signal:ctrl.signal});
          el.src=url;
          return;
        } catch {
          if(!ctrl.signal.aborted)fail('此服务器不支持片段定位，请下载音频。');
          return;
        }
      }
      setReady(prev=>prev.map((value,j)=>i===j||value));
    }
    list.forEach((el,i)=>{
      const load=()=>prepare(el,i);
      if(el.readyState>=2)load();
      else el.addEventListener('canplay',load,{once:true,signal:ctrl.signal});
    });
    return ()=>{ctrl.abort();urls.forEach(url=>URL.revokeObjectURL(url));};
  },[]);
  function stop() {
    seq.current++;
    players.current.forEach(el=>el?.pause());
    setPlaying(false);
    queue(false);
  }
  function play(i, at=stamp, all=false) {
    if(!ready[i])return;
    stop();
    const ticket=seq.current;
    begin(ticket);
    const el=players.current[i];
    const point=at>=end||at<start?start:at;
    el.currentTime=point/100;
    select(i); move(point); queue(all); fail(''); setPlaying(true);
    el.play().catch(()=>{
      if(ticket===seq.current){stop();fail('此浏览器未能播放音频，可下载 WAV 试听。');}
    });
  }
  const toggle=i=>playing&&active===i?stop():play(i);
  function seek(t) {
    const point=Math.min(end,Math.max(start,t));
    if(ready[active]) players.current[active].currentTime=point/100;
    move(point);
  }
  useEffect(()=>{
    const list=players.current.slice();
    return ()=>{seq.current++;list.forEach(el=>el?.pause());};
  },[]);
  useEffect(()=>{
    if(!playing)return;
    const el=players.current[active];
    let frame;
    const ticket=seq.current;
    function tick() {
      if(ticket!==seq.current)return;
      const v=el.currentTime*100;
      if(v>=end || el.ended) {
        if(playlist&&active<2) play(active+1,start,true);
        else if(loop) play(playlist?0:active,start,playlist);
        else {stop();move(start);}
        return;
      }
      move(Math.round(v));
      frame=requestAnimationFrame(tick);
    }
    const check=()=>{if(!el.paused||el.ended){cancelAnimationFrame(frame);tick();}};
    el.addEventListener('timeupdate',check);
    frame=requestAnimationFrame(tick);
    return ()=>{el.removeEventListener('timeupdate',check);cancelAnimationFrame(frame);};
  },[playing,active,playlist,loop,start,end,take]);
  const action=id==='t005_embed'?'嵌入水印':'恢复与定位';
  return <>
    <section className="du-hero cm-hero">
      <Frames/><div>
        <h1>跨模态水印</h1>
        <p>把声音写进画面，<span>从画面里找回原声。</span></p>
        <div className="du-ctas">
          <button className="du-listen" disabled={!ready[active]} onClick={()=>toggle(active)}>
            {playing?<Pause size={15} fill="currentColor"/>:<Play size={15} fill="currentColor"/>}
            {!ready[active]?(problem?'加载失败':'载入音轨'):playing?'暂停播放':stamp>start?'继续播放':'试听'+['原声',range?(segment?'替换段':'替换音轨'):'音轨','恢复声'][active]}
          </button>
          <a href={cmwPath(id,'process')}>{id==='t005_embed'?'为视频嵌入水印':'处理我的视频'}<ArrowRight size={16}/></a>
        </div>
      </div>
    </section>
    <section className="du-work cm-room" aria-label="水印试听">
      <aside>
        <h2><ListMusic size={19}/>演示样例</h2>
        <div className="cm-cases">{samples.map((s,i)=>
          <button key={s.key} onClick={()=>pick(i)} aria-pressed={key===s.key}>
            <i className={'cm-disc '+s.key}><AudioLines size={19}/></i>
            <span>{s.label}<small>{s.desc}</small></span>
            {key===s.key?<Check size={16}/>:<ChevronRight size={16}/>}
          </button>)}</div>
        <button className="cm-mini" onClick={()=>{stop();show(true);}}>
          <span><video muted playsInline preload="metadata" src={movie(key)+'#t=0.2'}/><CirclePlay size={20}/></span>
          查看嵌入前后视频 <ArrowUpRight size={14}/>
        </button>
      </aside>
      <div className="cm-mixer">
        <div className="cm-row cm-top"><h2><Headphones size={19}/>音轨对比</h2>
          {range?<div className="cm-tabs">{['完整 5 秒','只听替换段'].map((label,i)=>
            <button key={label} aria-pressed={segment===!!i} onClick={()=>{stop();focus(!!i);move(i?range[0]:0);}}>{label}</button>)}</div>
            :<small>完整 5 秒</small>}
        </div>
        <div className="cm-tracks" style={{'--point':stamp/5+'%','--from':(range?.[0]||0)/5+'%','--span':(range?range[1]-range[0]:0)/5+'%'}}>
          {tracks.map(([label,levels,url],i)=>
            <div key={label} className="cm-track" data-live={active===i} data-ix={i}>
              <button className="cm-trigger" disabled={!ready[i]} aria-label={(playing&&active===i?'暂停':'播放')+label} onClick={()=>toggle(i)}>
                {playing&&active===i?<Pause size={15} fill="currentColor"/>:<Play size={15} fill="currentColor"/>}
              </button>
              <strong>{label}</strong>
              <div className="cm-wave">
                <Wave levels={levels}/><i/>
                <input type="range" min="0" max="500" value={stamp} aria-label={label+'播放进度'} aria-valuetext={sec(stamp)+' 秒'}
                  onChange={e=>{const v=Number(e.target.value);if(active!==i){if(playing)play(i,v);else {select(i);move(Math.max(start,Math.min(v,end)));}}else seek(v);}}/>
              </div>
              <a aria-label={'下载'+label} href={url} download><Download size={16}/></a>
              <audio ref={el=>{players.current[i]=el;}} src={url} preload="auto" onError={()=>fail('音轨加载失败，请刷新页面或下载 WAV。')}/>
            </div>)}
          <div className="cm-line"><span>实际替换</span><div><b/></div></div>
          <div className="cm-line"><span>模型检出</span><div><svg viewBox="0 0 500 10" preserveAspectRatio="none" aria-label={'模型检出'+sec(detected)+'秒'}>
            <path stroke="currentColor" strokeWidth="1.05" d={data.hits.map((bit,i)=>bit?'M'+(i+.5)+' 0v10':'').join('')}/>
          </svg></div></div>
          <div className="cm-scale">{[0,1,2,3,4,5].map(i=><span key={i}>{i}s</span>)}</div>
        </div>
        <div className="cm-row cm-controls">
          <output>{sec(stamp)} <span>/ {sec(end)} s</span></output>
          <div>
            <button title="回到起点" aria-label="回到起点" onClick={()=>seek(start)}><RotateCcw size={16}/></button>
            <button title="循环播放" aria-label="循环播放" aria-pressed={loop} onClick={()=>repeat(!loop)}><Repeat size={17}/></button>
            <button className="cm-sequence" disabled={!ready.every(Boolean)} onClick={()=>playlist?stop():play(0,start,true)}><ListMusic size={16}/>{playlist?'停止连播':'依次播放'}</button>
          </div>
        </div>
        {problem&&<p role="alert">{problem}</p>}
      </div>
    </section>
    <div className="cm-note">
      <div><strong>{range?sec(range[0])+' – '+sec(range[1])+' 秒':'未替换音轨'}</strong><p>{copy}</p></div>
      <div><small>模型检出</small><b>{sec(detected)} s</b></div>
      <div><small>{range?'定位 IoU':'误报窗口'}</small><b>{range?(100*iou).toFixed(2)+'%':detected+' / 500'}</b></div>
      <a href={cmwPath(id,'process')}>{action}<ArrowRight size={15}/></a>
    </div>
    {video&&<VideoDialog clip={movie(key)} close={()=>show(false)}/>}
  </>;
}

export default function Watermark({id,section,methods,error,loading}) {
  const [index,pick]=useState(0);
  const item=samples[index];
  const [opened,open]=useState(section==='process');
  useEffect(()=>{if(section==='process')open(true);},[section]);
  return <div className="du cm"><div className="du-wrap">
    <header>
      <a className="du-brand" href="#/catalog" aria-label="返回方法集合"><img src={assetUrl('waveform.svg')} alt=""/>CMW</a>
      <nav>{[['','对比试听'],['process','处理视频'],['paper','方法介绍']].map(([key,label])=>
        <a key={key} href={cmwPath(id,key)} aria-current={section===key?'page':undefined}>{label}</a>)}</nav>
      <div className="project-links">
        <a className="du-paper" href={paper} target="_blank" rel="noreferrer">阅读论文 <ArrowUpRight size={16}/></a>
        <a className="project-jump" href="#/methods/n019"><ArrowLeftRight size={15}/>语音匿名化</a>
      </div>
    </header>
    <main className="du-main">
      {!section&&<Demo key={item.key} {...{item,pick,id}}/>}
      {(opened||section==='process')&&<WatermarkLab {...{id,methods,error,loading}} visible={section==='process'} clip={movie(item.key)} label={item.label} source={source}/>}
      {section==='paper'&&<WatermarkGuide paper={paper} id={id}/>}
    </main>
    <div className="du-credit"><a href="#/catalog">全部方法</a> · <a href="#/methods/n019">语音匿名化</a> ·
      <a href={paper} target="_blank" rel="noreferrer">Kim 等 · Interspeech 2025</a> ·
      <a href={cmwPath(id,'paper')}>样例来源与实验结果</a></div>
  </div></div>;
}
