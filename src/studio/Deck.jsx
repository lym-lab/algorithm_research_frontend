import { useEffect, useMemo, useRef, useState } from 'react';
import { AudioLines, ChartNoAxesColumn, FileAudio2, Pause, Play, SkipBack, SkipForward, Volume2, VolumeX, Repeat, LoaderCircle, X } from 'lucide-react';
import { useFileUrl } from '../components/MediaPreview.jsx';
import { decodeTrack, makeSpectrum, paint } from './plots.js';
import { getFile, timeLabel } from './model.js';

function Trace({signal,view,time,onSeek}){
  const ref=useRef(null);
  const spec=useMemo(()=>signal&&view==='spectrum'?makeSpectrum(signal):null,[signal,view]);
  useEffect(()=>{
    if(!signal)return;
    const canvas=ref.current;
    const draw=()=>paint(canvas,signal,spec);
    draw();
    const measure=new ResizeObserver(draw);
    measure.observe(canvas);
    return ()=>measure.disconnect();
  },[signal,spec]);
  if(!signal)return null;
  const fraction=Math.min(1,(time/signal.duration)||0);
  return <div className="trace-core">
    <canvas ref={ref} role="img" aria-label={spec?'录音频谱':'录音波形'}/>
    <span className="cursor-mark" style={{left:(fraction*100)+'%'}}/>
    <input className="seek" type="range" min="0" max={signal.duration} step="0.01" value={Math.min(time,signal.duration)}
      aria-label="播放位置" aria-valuetext={timeLabel(time)} onChange={e=>onSeek(Number(e.target.value))}/>
  </div>;
}

export default function Deck({tracks,loading,remove,disabled,player}){
  const [chosen,setChosen]=useState(0);
  const activeIndex=tracks[chosen]?chosen:0;
  const active=tracks[activeIndex];
  const [decoded,setDecoded]=useState(null);
  const [volume,setVolume]=useState(.85);
  const [speed,setSpeed]=useState(1);
  const [loop,setLoop]=useState(false);
  const [time,setTime]=useState(0);
  const [view,setView]=useState('wave');
  const [playing,setPlaying]=useState(false);
  const [error,setError]=useState('');
  const saved=useRef({time:0,resume:false});
  const source=active?.file || active?.url;
  const loaded=source && decoded?.source===source ? decoded:null;
  const fileUrl=useFileUrl(loaded?.blob);
  const audio=player;
  const file=tracks[0]?.file;
  useEffect(()=>{
    saved.current={time:0,resume:false};
    setChosen(0);setTime(0);setPlaying(false);
  },[file]);
  useEffect(()=>{
    if(!tracks[chosen])setChosen(0);
  },[chosen,tracks.length]);
  useEffect(()=>{
    const abort=new AbortController(),{signal}=abort;
    const el=audio.current;
    el?.pause();setPlaying(false);setError('');setDecoded(null);
    if(!source)return;
    (async()=>{
      const blob=typeof source==='string'?await getFile(source,signal):source;
      signal.throwIfAborted();
      const data=await decodeTrack(blob);
      signal.throwIfAborted();
      if(data.duration>30.001||data.duration<.999)throw new Error('音频长度须在 1 至 30 秒之间。');
      setDecoded({source,blob,...data});
    })().catch(problem=>{
      if(!signal.aborted)setError(problem.message.includes('音频长度')?problem.message:'暂时无法试听，请尝试其他 WAV 或 MP3 文件。');
    });
    return ()=>{abort.abort();el?.pause();};
  },[source,audio]);
  useEffect(()=>{if(audio.current){audio.current.volume=volume;audio.current.playbackRate=speed;}},[volume,speed,fileUrl,audio]);
  useEffect(()=>{
    if(!playing)return;
    let frame;
    function tick(){if(audio.current)setTime(audio.current.currentTime);frame=requestAnimationFrame(tick);}
    tick();return ()=>cancelAnimationFrame(frame);
  },[playing,audio]);
  function seek(t){
    if(!audio.current)return;
    const value=Math.max(0,Math.min(t,loaded?.duration||0));
    audio.current.currentTime=value;setTime(value);
  }
  function toggle(){
    const el=audio.current;
    if(!fileUrl||!el)return;
    if(!el.paused){el.pause();return;}
    if(el.ended)seek(0);
    el.play().catch(e=>{if(e.name!=='AbortError')setError('无法播放，请重试。');});
  }
  function changeTrack(i){
    if(i===activeIndex)return;
    saved.current={time,resume:playing};
    setChosen(i);
  }
  function restore(e){
    const el=e.currentTarget;
    el.volume=volume; el.playbackRate=speed;
    const s=saved.current;saved.current={time:0,resume:false};
    if(s.time>0&&s.time<el.duration){el.currentTime=s.time;setTime(s.time);}else setTime(0);
    if(s.resume)el.play().catch(()=>{});
  }
  return <section className="desk" aria-label="音频播放器">
    <audio ref={audio} src={fileUrl||undefined} preload="auto" loop={loop} onLoadedMetadata={restore}
      onPause={()=>setPlaying(false)} onPlay={()=>setPlaying(true)} onEnded={()=>setTime(loaded?.duration||0)}/>
    <div className="track-top">
      <div className="track-name"><FileAudio2 size={18}/><strong title={active?.name}>{active?.name||(loading?'读取样例…':'未载入录音')}</strong>
        {loaded&&<span className="meta">{loaded.hz>0&&<>{loaded.hz/1000} kHz <b>·</b> </>}{loaded.channels===1?'单声道':'双声道'}</span>}
        {file&&!activeIndex&&!disabled&&<button title="移除此素材" aria-label="移除此素材" onClick={remove}><X size={14}/></button>}
      </div>
      <div className="plot-switch" role="group" aria-label="显示模式">
        <button onClick={()=>setView('wave')} aria-pressed={view==='wave'}><AudioLines size={15}/>波形</button>
        <button onClick={()=>setView('spectrum')} aria-pressed={view==='spectrum'}><ChartNoAxesColumn size={15}/>频谱</button>
      </div>
    </div>
    <div className="trace">
      {loaded?<Trace signal={loaded} time={time} view={view} onSeek={seek}/>:<div className="desk-empty" role="status">
        {error||(loading||source?<><LoaderCircle className="spin" size={19}/>读取音频…</>:'拖入一段录音，或从上方选取样例')}</div>}
    </div>
    <div className="transport">
      <div className="transport-left">
        <button disabled={!loaded} onClick={()=>seek(0)} title="回到开头" aria-label="回到开头"><SkipBack size={17} fill="currentColor"/></button>
        <button disabled={!loaded} className="play-disc" aria-label={playing?'暂停':'播放'} onClick={toggle}>{playing?<Pause size={17} fill="currentColor"/>:<Play size={17} fill="currentColor"/>}</button>
        <button disabled={!loaded} onClick={()=>seek(time+3)} title="前进 3 秒" aria-label="前进 3 秒"><SkipForward size={17} fill="currentColor"/></button>
        <span className="timer">{timeLabel(time)}<span> / {timeLabel(loaded?.duration)}</span></span>
      </div>
      {tracks.length>1&&<div className="ab-select" aria-label="对比试听" role="group">{tracks.map((t,i)=>
        <button key={t.name} aria-pressed={activeIndex===i} onClick={()=>changeTrack(i)}>{t.label}</button>)}</div>}
      <div className="transport-right">
        <button title="循环" aria-label="循环播放" aria-pressed={loop} onClick={()=>setLoop(!loop)}><Repeat size={17}/></button>
        <button aria-label="播放速度" title="切换速度" onClick={()=>setSpeed(({1:1.25,1.25:1.5,1.5:2,2:.75,.75:1})[speed])}>{speed}×</button>
        <button className="loud" title="静音" aria-label={volume?'静音':'开启声音'} onClick={()=>setVolume(volume?0:.85)}>{volume?<Volume2 size={17}/>:<VolumeX size={17}/>}</button>
        <input className="gain" type="range" value={volume} aria-label="音量" min={0} max={1} step={.01} onChange={e=>setVolume(Number(e.target.value))}/>
      </div>
    </div>
    {loaded&&error&&<div role="alert">{error}</div>}
  </section>;
}
