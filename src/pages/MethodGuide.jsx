import {ArrowRight,ArrowUpRight,Headphones} from 'lucide-react';
import {voiceRoutes} from '../lib/voiceNavigation.js';
import peaks from '../components/n019-peaks.json';

function Signal({file}){
  const samples=peaks[file];
  const bars=Array.from({length:90},(_,i)=>Math.max(...samples.slice(i*8,i*8+8)));
  return <svg viewBox="0 0 300 106" preserveAspectRatio="none" aria-hidden="true">
    <path stroke="currentColor" strokeWidth="2" strokeLinecap="round" d={bars.map((h,i)=>'M'+(i*3.3+2)+' '+(53-h/2)+'v'+Math.max(h,1)).join(' ')}/>
  </svg>;
}

function Units({mode}){
  // 图中时长仅作示意，与录音波形无关。
  const groups={orig:[5,3,8,4,7,3,6],pred:[4,6,5,4,5,6,6],nt:[8,2,4,7,4,6,5],ecapa:[3,8,3,6,4,4,8]}[mode];
  return <div className="guide-units" aria-hidden="true">{groups.map((w,i)=>
    <div key={i} style={{flex:w}}>{Array.from({length:w},(_,n)=><i key={n}/>)}</div>)}</div>;
}

export default function MethodGuide({modes,mode,voice,scenario,paper,chooseScenario,index,suffix,selector}){
  return <section className="guide-du">
    <div className="guide-title">
      <div><h1>声音是怎样改变的？</h1>
        <p>保留语音内容，分别调整节奏和音色。</p>
      </div>
      <a href={'#'+voiceRoutes[0]}><Headphones size={17}/>试听当前场景</a>
    </div>
    <div className="guide-flow">
      <section><h2><span>01</span>提取内容</h2>
        <Signal file="input.wav"/>
        <p>HuBERT 提取语音特征，K-means 把它们分成 200 类。相邻的相同单元合并为一个，并记下原始时长。</p>
      </section>
      <ArrowRight aria-hidden="true"/>
      <section><h2><span>02</span>设置节奏</h2>
        <Units mode={mode}/>
        <p>{modes.find(m=>m[0]===mode)[2]}。色块示意不同单元，宽度表示持续时间。</p>
      </section>
      <ArrowRight aria-hidden="true"/>
      <section><h2><span>03</span>合成声音</h2>
        <Signal file={scenario+'-'+(index?73:42)+suffix+'.wav'}/>
        <p>Unit HiFi-GAN 结合排好节奏的单元与目标说话人的 {voice==='nt'?'250 维 NT':'192 维 ECAPA'} 向量，合成 16 kHz 单声道录音。</p>
      </section>
    </div>
    <div className="guide-pick">
      <div><h2>八种场景如何组合</h2>
        <p>四种时长策略与两种合成条件自由搭配。两步都需要说话人向量时，使用同一位目标说话人的数据。</p>
        <div className="guide-code" aria-live="polite">DU-<b>{mode}</b>-<em>{voice}</em></div>
      </div>
      <div>
        <fieldset><legend>时长策略</legend>
          {modes.map(([id,name])=><button key={id} aria-pressed={id===mode} onClick={()=>chooseScenario('DU-'+id+'-'+voice)}>{name}</button>)}
        </fieldset>
        <fieldset><legend>合成条件</legend>
          {['nt','ecapa'].map(id=><button key={id} aria-pressed={id===voice} onClick={()=>chooseScenario('DU-'+mode+'-'+id)}>{id.toUpperCase()}</button>)}
        </fieldset>
      </div>
    </div>
    <div className="guide-pick improved">
      <div><h2>改进方法 · 句长筛选</h2>
      <p>先根据内容预测参考总时长，再从两个或四个候选中选出句长最接近的一位。只合成选中的声音，保留其局部节奏。筛选旨在稳定句长，不保证匿名性提高。</p></div>
      {selector}
    </div>
    <div className="guide-source"><div><small>Bakari et al. · Odyssey 2026</small>
      <a href={paper} target="_blank" rel="noreferrer">Joint Timbral and Non-Timbral Speaker Anonymisation <ArrowUpRight size={16}/></a></div>
      <p>试听可以比较音色与节奏的变化。口音和停顿仍可能透露身份，听感不能代替说话人识别测试。</p>
    </div>
  </section>;
}
