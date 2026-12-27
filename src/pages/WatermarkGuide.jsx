import { useState } from 'react';
import { ArrowRight, ArrowUpRight, MoveRight } from 'lucide-react';
import { cmwPath } from '../lib/cmw.js';
import tables from './cmw-tables.json';
import audio from './cmw-audio.json';

const steps=[
  ['嵌入水印','一帧画面对应 40 毫秒语音。六个可逆模块把同步语音编码进像素，视频仍保留原音轨。'],
  ['恢复语音','接收端只读取带水印的画面，重建一份独立的语音。即使当前音轨被替换，画面里的信息仍可用于恢复。'],
  ['定位差异','每 10 毫秒比较两条音轨的特征，将分数达到 0.508 的连续窗口标为可疑区间。转码也可能带来差异。']
];

function Diagram({index}) {
  const wave=(values,y,color)=><path d={Array.from({length:70},(_,i)=>{
    const r=values[i*6]*.18+1;
    return 'M'+(11+i*3.4)+' '+(y-r)+'v'+r*2;
  }).join('')} stroke={color} strokeWidth="2" strokeLinecap="round"/>;
  return <svg viewBox="0 0 258 90" aria-hidden="true">
    {index===0&&[0,1,2,3,4,5].map(i=><rect key={i} x={4+i*42} y="9" width="38" height="70" rx="6" stroke="#c7cfff" fill="#979dff" opacity={.28+i*.08}/>)}
    {index===1&&[0,1,2,3].map(i=><rect key={i} x={12+i*5} y={9+i*6} width="70" height="51" rx="8" stroke="#c7cfff" fill="#4138b8"/>)}
    {index===1?<g transform="translate(102 0) scale(.58 1)">{wave(audio.same.output,45,'#b0eaff')}</g>:index===0?wave(audio.original,45,'#e6f9ff'):<>
      <rect x="93" y="2" width="86" height="86" fill="#feb173" opacity=".22" rx="5"/>
      {wave(audio.same.voice,24,'#ffc7ad')}{wave(audio.same.output,66,'#9fe1ff')}
    </>}
  </svg>;
}

export default function WatermarkGuide({paper,id}) {
  const [index,choose]=useState(0);
  const row=tables[index];
  return <section className="guide-du cm-guide">
    <div className="guide-title"><div><h1>跨模态水印</h1><p>从一段视频中，得到两份可以相互核对的声音。</p></div>
      <a href={paper} target="_blank" rel="noreferrer">阅读论文 <ArrowUpRight size={16}/></a></div>
    <div className="guide-flow">{steps.flatMap(([name,text],i)=>[
      i>0?<MoveRight key={'arrow'+i}/>:null,
      <section key={name}><h2><span>0{i+1}</span>{name}</h2><Diagram index={i}/><p>{text}</p></section>
    ])}</div>
    <section className="cm-study">
      <div className="cm-row"><h2>实验结果</h2><a href={cmwPath(id)}>回到样例 <ArrowRight size={15}/></a></div>
      <div className="cm-tabs">{['方法对比','训练掩码','唇形同步','跨数据集'].map((name,i)=>
        <button key={name} aria-pressed={index===i} onClick={()=>choose(i)}>{name}</button>)}</div>
      <h3>{row.title}</h3><p>{row.note}</p>
      <div className="cm-tables">{row.data.map(([header,...body],i)=>
        <div key={i}><table>
          <caption>{i?'复现实验':'论文表 '+(index+1)}</caption>
          <thead><tr>{header.map((label,j)=><th key={j} scope="col">{label}</th>)}</tr></thead>
          <tbody>{body.map(([label,...values],j)=>
            <tr key={j}><th scope="row">{label}</th>{values.map((v,k)=><td key={k}>{v}</td>)}</tr>)}</tbody>
        </table></div>)}</div>
      <p>每个复现条件使用同一批 312 条 HDTF 测试视频。SNR 和 PSNR 单位为 dB，IoU、AP 和 AUC 为百分比。首页的合成样例单独计分。</p>
    </section>
    <section className="cm-sources"><h2>样例与来源</h2>
      <p>三个样例均使用五秒合成语音和抽象画面。同音色样例替换了原句中的一个短语。跨音色样例截取了语音匿名化项目中 Garth Comira 朗读的《Ashiel Mystery》匿名化片段（<a href="https://www.openslr.org/12/">LibriSpeech</a> · <a href="https://creativecommons.org/licenses/by/4.0/">CC BY 4.0</a>）。未替换对照从嵌入结果直接恢复。</p>
      <p>定位 IoU 为模型检出区间与实际替换区间的交集时长除以并集时长。未替换对照统计误报窗口数。</p>
      <a href={paper} target="_blank" rel="noreferrer">Kim et al. Cross-Modal Watermarking for Authentic Audio Recovery and Tamper Localization in Synthesized Audiovisual Forgeries. Interspeech 2025.</a>
    </section>
  </section>;
}
