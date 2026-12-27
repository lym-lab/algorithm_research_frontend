import { voiceRoutes } from '../lib/voiceNavigation.js';
import { useEffect, useRef } from 'react';
import { ArrowUpRight, Download } from 'lucide-react';
import VoiceCompare from '../components/VoiceCompare.jsx';
import Workbench from '../components/Workbench.jsx';
import { downloadJson } from '../lib/catalog.js';
import printUrl from '../components/voice-print.svg';


const sections=['对比试听','处理录音','方法与来源'];
export default function ListeningRoom({method, exampleIndex, setExampleIndex, remove, section}) {

  const root=useRef(null);
  const current=method.examples[exampleIndex];
  useEffect(() => {
    root.current.querySelectorAll('[hidden] audio').forEach(audio=>audio.pause());
  }, [section]);
  function switchTo(i) {
    location.hash=voiceRoutes[i];
    const nav=root.current.querySelector('.paper-nav');
    if (nav.getBoundingClientRect().top < 0) nav.scrollIntoView({block:'start'});
  }
  return <article className="n19 record" ref={root} onPlayCapture={e=>{
    if(e.target.tagName==='AUDIO')root.current.querySelectorAll('audio').forEach(a=>{
      if(a!==e.target&&!a.paused)a.pause();
    });
  }}>
    <header className="paper-head">
      <div>
        <div className="paper-byline">Odyssey 2026 <span/> Bakari et al.</div>
        <h1>语音匿名化<span>DU-orig-nt</span></h1>
        <p className="paper-lead">改变说话人的音色，保留原始语速与停顿。</p>
        <p lang="en">Joint Timbral and Non-Timbral Speaker Anonymisation</p>
        <a href="https://www.isca-archive.org/odyssey_2026/bakari26_odyssey.pdf" target="_blank" rel="noreferrer">阅读论文 <ArrowUpRight size={15}/></a>
      </div>
      <figure><img alt="原始朗读的分频段能量曲线" src={printUrl}/><figcaption>原声频谱 · 14.84 s</figcaption></figure>
    </header>
    <nav aria-label="实验内容" className="paper-nav">{sections.map((label,i)=>
      <button key={label} aria-pressed={section===i} onClick={()=>switchTo(i)}>{label}</button>)}</nav>
    <div hidden={section!==0}>
      <VoiceCompare method={method} index={exampleIndex} select={setExampleIndex}/>
      <div className="paper-caption"><p>选自《Ashiel Mystery》第二章 · Garth Comira 朗读</p>
      <button onClick={()=>switchTo(1)}>处理自己的录音 <ArrowUpRight size={16}/></button></div>
    </div>
    <div hidden={section!==1}><Workbench method={method} example={current}/></div>
    <div hidden={section!==2} className="paper-notes">
      <section><h2>论文与复现范围</h2><div><h3>{method.title}</h3>
        <p>Rayane Bakari、Olivier Le Blouch、Nicolas Gengembre、Nicholas Evans，Odyssey 2026，106–113 页。</p>
        <p>论文尝试同时改变音色与节奏。这里展示 DU-orig-nt 对照方法，保留语音单元的原始时长，便于单独观察声音变化。原有节奏与口音仍可能被用于识别说话人。</p></div></section>
      <section><h2>信号处理</h2><div><p>从 HuBERT 第六层提取表示，量化为 200 类离散单元，合并相邻重复项并保存持续时间。根据文件摘要与种子挑选 250 维 NT 向量，交给 Unit HiFi-GAN 合成 16 kHz 单声道音频。</p>
        <p>以英语单人朗读为例，模型将 741 帧合并为 414 个单元。两条合成样例均长 14.82 秒。波形按各自峰值归一化，不能据此比较绝对响度。</p></div></section>
      <section><h2>录音与授权</h2><div><p>{current.description}</p><a href="https://librosa.org/data/audio/5703-47212-0000.txt">素材署名 ↗</a>　<a href="https://creativecommons.org/licenses/by/4.0/">CC BY 4.0 ↗</a></div></section>
      <section><h2>接口与版本</h2><div><p>DU-orig-nt · v{method.version} · CPU 串行处理。使用已获授权的单人语音，避免敏感录音。服务在处理完成后删除原始文件，结果满 24 小时后按小时清理。</p>
        <button onClick={()=>{const {local,...data}=method;downloadJson(data,'du-orig-nt.json');}}><Download size={16}/>下载方法配置</button>
        {method.local&&<button onClick={remove}>移除本机登记</button>}</div></section>
    </div>
  </article>;
}
