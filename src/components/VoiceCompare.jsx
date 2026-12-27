import { switchPosition } from '../lib/voiceNavigation.js';
import { useRef, useState, useEffect, useImperativeHandle, memo } from 'react';
import { Download, Play, Pause, RotateCcw, Repeat, Headphones } from 'lucide-react';
import { assetUrl } from '../lib/catalog.js';
import peaks from './n019-peaks.json';
import './voice-compare.css';

const clock = value => '00:' + value.toFixed(2).padStart(5, '0');
const Wave = memo(function Wave({ file, samples }) {
  const raw = samples || peaks[file] || [];
  const data = Array.from({length:180},(_,i)=>Math.max(...raw.slice(i*4,i*4+4)));
  return <svg viewBox="0 0 1440 104" preserveAspectRatio="none" aria-hidden="true">
    <path stroke="currentColor" strokeWidth="5.1" strokeLinecap="round"
      d={data.map((h,j)=>'M'+(j*8+4)+' '+(52-h/2)+'v'+Math.max(1,h)).join(' ')}/>
  </svg>;
});

export default function VoiceCompare({ method, index, select, controller, onPlayback }) {
  const refs = useRef([]);
  const sources = [method.examples[0].input, ...method.examples.map(e=>e.output)];
  const [active, setActive] = useState(-1);
  const [time, setTime] = useState(0);
  const [repeat,setRepeat] = useState(false);
  const [speed,setSpeed] = useState(1);
  const [lengths, setLengths] = useState({});
  const [error, setError] = useState('');
  const example = method.examples[index];
  const tracks = [example.input, example.output];
  const total = Math.max(0, ...tracks.map(t => lengths[t.src] || 0));
  useEffect(()=>{
    if(active<0)return;
    const a=refs.current[active];
    let frame;
    const tick=()=>{if(!a.paused){setTime(a.currentTime);frame=requestAnimationFrame(tick);}};
    tick();
    return ()=>cancelAnimationFrame(frame);
  },[active,active>0?sources[active].src:null]);

  const resume = useRef(null);
  function beforeSceneChange(){
    setError('');
    if(active>0){
      resume.current={channel:active,position:stop()};
    }
  }
  function loaded(i,src,audio){
    const n=audio.duration;
    audio.playbackRate=speed;
    setLengths(v=>({...v,[src]:n}));
    if(resume.current?.channel!==i)return;
    const {position}=resume.current;
    resume.current=null;
    if(position>=n-.015){seek(0);return;}
    audio.currentTime=position;
    audio.play().catch(e=>{
      if(e.name!=='AbortError')setError('请点击播放继续试听。');
    });
  }
  function stop() {
    const position = refs.current[active]?.currentTime ?? time;
    refs.current.forEach(a => a?.pause());
    setActive(-1);
    setTime(position);
    return position;
  }
  function seek(value) {
    resume.current=null;
    setTime(value);
    for (const a of refs.current) {
      if (a?.readyState) a.currentTime = Math.min(value, a.duration);
    }
  }
  async function toggle(i) {
    resume.current=null;
    const audio = refs.current[i];
    if (!audio.readyState) {setError("音轨载入中，请稍后点击播放。");return false;}
    const position = stop();
    if (active === i) return;

    setError('');
    audio.playbackRate = speed;
    audio.currentTime = switchPosition(position>=audio.duration-.015 ? 0 : position, audio.duration);
    try { await audio.play(); }
    catch (e) { if (e.name !== 'AbortError') setError('播放失败，请下载音频试听。'); }
  }
  useImperativeHandle(controller,()=>({toggle,beforeSceneChange}));
  useEffect(()=>{onPlayback?.(active);},[active,onPlayback]);
  useEffect(()=>()=>onPlayback?.(-1),[onPlayback]);
  return <section className="v-deck"  aria-label="双轨试听">
    {sources.map((track,i)=><audio key={i} ref={a=>{refs.current[i]=a;}}
      src={assetUrl(track.src)} preload="auto" loop={repeat}
      onLoadedMetadata={e=>loaded(i,track.src,e.currentTarget)}
      onPlay={()=>setActive(i)} onPause={()=>setActive(v=>v===i?-1:v)}
      onEnded={()=>{setActive(-1);seek(0);}}
      onError={()=>setError('音频加载失败，请刷新或检查样例路径。')}/>)}
    <div className="v-top">
      <h2><Headphones size={18}/>对比试听</h2>
      {method.examples.length>1?<div className="v-tabs" role="group" aria-label="目标声音">
        {method.examples.map((e,i)=><button key={i} aria-pressed={index===i}
          onClick={()=>{
            if(i===index)return;
            if(resume.current)resume.current.channel=i+1;
            setError('');
            if(active>0&&!refs.current[i+1]?.readyState){setError("音轨载入中，请稍后切换。");return;}
            if(active>0)toggle(i+1);
            select(i);
          }}><span className={"du-tone tone-"+i} aria-hidden="true"/>音色 {i?'B':'A'}</button>)}
      </div>:method.actions}
    </div>
    <div className="v-grid" style={{'--tick':"20%"}}>
      <div className="v-ruler" aria-hidden="true">{[0,1,2,3,4].map(n=><span key={n} style={{left:n*20+'%'}}>{(n*total/5).toFixed(1)}</span>)}<span>{total?total.toFixed(1)+'s':'—'}</span></div>
      {tracks.map((track,i)=>{
        const file = track.src.split('/').pop();
        const label = i ? '匿名录音' : '原始录音';
        const channel = i ? index+1 : 0;
        const playing = active===channel;
        return <div className="v-track" data-playing={playing} key={track.src}>
          <button className="v-play" disabled={!lengths[track.src]} onClick={()=>toggle(channel)}
            aria-label={(playing?'暂停':'播放')+label}>{playing?<Pause size={17} fill="currentColor"/>:<Play size={17} fill="currentColor"/>}</button>
          <div className="v-label"><strong>{label}</strong><small>{lengths[track.src]?.toFixed(2) ?? '…'} s</small></div>
          <div className="v-wave" style={{'--progress':(100*time/(total||1))+'%'}}>
            <div style={{width:100*(lengths[track.src]||0)/(total||1)+"%",'--fill':100*time/(lengths[track.src]||1)+'%',height:"100%",display:"flex",alignItems:"center"}}><Wave file={file} samples={track.peaks}/></div>
            <input type="range" aria-label={label+'定位'} min={0} max={total} step={0.01}
              aria-valuetext={time.toFixed(2)+' 秒'} onKeyDown={e=>{
                if (['ArrowLeft','ArrowRight'].includes(e.key)) {
                  e.preventDefault();
                  seek(Math.min(total,Math.max(0,time+(e.key==='ArrowLeft'?-1:1))));
                }
              }} value={Math.min(time,total)} onChange={e=>seek(Number(e.target.value))}/>
            <i style={{left:'var(--progress)'}}/>
          </div>
          <a href={assetUrl(track.src)} download={track.filename||file} aria-label={'下载'+label} title={'下载'+label}><Download size={18}/></a>
        </div>;
      })}
    </div>
    <div className="v-bottom">
      <output aria-live="off">{clock(time)} <span>/ {clock(total)}</span></output>

      <div>
        <button onClick={()=>seek(0)} title="回到开头" aria-label="回到开头"><RotateCcw size={16}/></button>
        <button onClick={()=>setRepeat(!repeat)} title="循环播放" aria-label="循环播放" aria-pressed={repeat}><Repeat size={17}/></button>
        <select aria-label="播放速度" value={speed} onChange={e=>{
          const v=Number(e.target.value);setSpeed(v);refs.current.forEach(a=>{if(a)a.playbackRate=v;});
        }}>{[0.75,1,1.25,1.5].map(n=><option key={n} value={n}>{n}×</option>)}</select>
      </div>
    </div>
    {error && <p role="alert">{error}</p>}
  </section>;
}
