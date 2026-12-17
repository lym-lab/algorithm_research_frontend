import { useEffect, useRef, useState } from 'react';
import { Play, Pause, Download } from 'lucide-react';
import { assetUrl, downloadFile } from '../lib/catalog.js';
import { useFileUrl } from './MediaPreview.jsx';
import './speechguard.css';

const layers = [
  ['input.wav','原始录音','原音 · 完整内容','录音者核对原话、定位要保护的时间段时使用。包含原声与全部内容，请勿公开敏感原音。'],
  ['voice.wav','仅变声','改变音色 · 保留原话','访谈内容可以公开、但希望降低说话人被识别的可能时使用。姓名、号码等仍能听清。'],
  ['masked.wav','加密屏蔽','变声 · 密文低音量试听','需要保留授权恢复能力时，用加密文件配合独立保管的密钥与参数。这里把加密后的 PCM 样本降至 4.5% 振幅，便于听出屏蔽位置。'],
  ['public.mp3','静音分发','公开听众 · 隐去片段','公开发布采访或课堂演示时使用。保留变声效果，敏感片段静音。静音文件本身不能还原被删内容。'],
  ['collab.wav','合作者','恢复音色 · 片段静音','团队成员需要核对说话人的语气和音色、但不应听到敏感词时使用。只恢复音色，受保护区间仍静音。'],
  ['admin.wav','管理员','恢复音色与内容','原作者或获授权审核人员需要核对原话时使用。从保留的加密数据解密并逆变换，恢复音色可能存在误差。']
];
const sample = name => assetUrl('samples/speechguard/' + (['voice.wav','public.mp3'].includes(name) ? 'lab-' : '') + name);

export default function SpeechGuard({ artifacts, file }) {
  const input = useFileUrl(file);
  const [report, setReport] = useState(null);
  const [selected, select] = useState(3);
  const [time, setTime] = useState(0);
  const [playing, setPlaying] = useState(false);
  const [error, setError] = useState('');
  const player = useRef(null);
  const position = useRef(0);
  const resume = useRef(false);
  const url = name => artifacts ? (name === 'input.wav' ? input : artifacts.find(a => a.filename === name)?.url) : sample(name);
  const reportUrl = url('report.json');
  useEffect(() => {
    const controller = new AbortController();
    fetch(reportUrl, {signal:controller.signal}).then(r => {
      if (!r.ok) throw Error();
      return r.json();
    }).then(setReport).catch(() => {if (!controller.signal.aborted) setError('报告已过期或服务不可用，请重新处理。');});
    return () => controller.abort();
  }, [reportUrl]);

  if (!report) return <p role="status">{error || '加载对比数据…'}</p>;
  const {duration, masks, hits, coverage, words} = report;
  const percent = t => Math.min(100,100*t/duration)+'%';
  const play = () => player.current.play().catch(e => {if(e.name !== 'AbortError') setError('无法播放，请重新加载音频。');});
  function change(i) {
    if (selected === i) return;
    const audio = player.current;
    position.current = audio.ended ? 0 : audio.currentTime;
    resume.current = !audio.paused;
    audio.pause();
    select(i);
    setError('');
  }
  function seek(t) {
    player.current.currentTime = t;
    setTime(t);
  }
  async function save(name) {
    try {
      const r = await fetch(url(name));
      if (!r.ok) throw Error();
      downloadFile(await r.blob(),name);
    } catch { setError('下载失败，请重新处理后再试。'); }
  }
  return <section className="sg-lab">
    <div className="sg-head"><div><span className="eyebrow">{artifacts ? '本次处理' : '预生成样例 · 无需启动模型'}</span>
      <h2>同一句话，六种听法</h2></div>
      <div className="sg-stats"><span><b>{duration.toFixed(3)} s</b>录音长度</span><span><b>{words}</b>转写词数</span><span><b>{masks.length} 段</b>合并后区间</span><span><b>{coverage}%</b>保护时长占比</span></div></div>
    <div className="sg-tracklist">{layers.map(([name,title,tag],i) =>
      <button key={name} aria-pressed={i===selected} onClick={()=>change(i)}><strong>{title}</strong><small>{tag}</small></button>)}</div>
    <div className="sg-use" aria-live="polite">
      <strong>{layers[selected][1]} · 何时使用</strong><p>{layers[selected][3]}</p>
      {selected===2 && (report.encrypted_mp3 ?
        <><p>试听 WAV 与原始加密 MP3 分开提供。密文 MP3 直接播放可能刺耳或解码失败，下载文件不含密钥。</p>
        <button className="button secondary" onClick={()=>save('encrypted.mp3')}><Download size={16}/>下载原始加密 MP3</button></>
        : <p>本次没有保护区间，没有生成密文文件。请手动指定区间后再处理。</p>)}
    </div>
    <div className="sg-console">
      <audio ref={player} preload="auto" src={url(layers[selected][0])} onLoadedMetadata={e=>{
        e.currentTarget.currentTime = position.current;
        if (resume.current) play();
        resume.current = false;
      }} onPlay={()=>setPlaying(true)} onPause={()=>setPlaying(false)}
      onTimeUpdate={e=>setTime(e.currentTarget.currentTime)} onError={()=>setError('音频不可用，请检查服务或重新处理。')} />
      <div className="sg-controls"><button aria-label={playing?'暂停':'播放'} onClick={()=>playing?player.current.pause():play()}>{playing?<Pause/>:<Play/>}</button>
        <div><strong>{layers[selected][1]}　{time.toFixed(2)} / {duration.toFixed(3)} s</strong><p>{layers[selected][2]}</p></div></div>
      {[0,selected].filter((v,i)=>!i||v!==0).map(i=><div className="sg-spec" key={i}>
        <img alt={layers[i][1]+'频谱'} src={url('spectra.png')} style={{top:(-100*i)+'%'}}/>
        <span>{layers[i][1]}</span>
        {masks.map(([a,b])=><i key={a} style={{left:percent(a),width:percent(b-a)}}/>)}
        <b style={{left:percent(time)}}/>
      </div>)}
      <input aria-label="播放位置" type="range" min="0" max={duration} step="0.001" value={Math.min(time,duration)} onChange={e=>seek(Number(e.target.value))}/>
      <p>横轴为时间，纵轴从下到上为 0–8 kHz。亮色表示能量较强，橙色框标出保护范围。切换音轨可保持进度。</p>
    </div>
    <div className="sg-details"><div><h3>敏感片段定位</h3>
      <p>{hits.length ? '点击区间，从前 0.25 秒开始试听。' : '未检测到敏感词。请在输入素材区手动指定屏蔽区间。'}</p>
      {hits.map((h,i)=><button key={i} onClick={()=>{seek(Math.max(0,h.start-.25));play();}}>{({'manual':'手动补充','vocab:politics':'词表 · 政治','vocab:religion':'词表 · 宗教'})[h.category] || h.category}　{h.start.toFixed(2)}–{h.end.toFixed(2)} s</button>)}</div>
      <div><h3>实际保护范围</h3><p>按 36 ms 分帧，前后各扩展 8 帧并合并相邻区间。MP3 边界可能略有偏移。</p>
      {masks.map(([a,b])=><button key={a} onClick={()=>{seek(Math.max(0,a-.25));play();}}>{a.toFixed(3)}–{b.toFixed(3)} s</button>)}</div></div>
    <div className="sg-downloads">{[layers[selected][0],'spectra.png','report.json'].map((name,i)=><button className="button secondary" onClick={()=>save(name)} key={name}><Download size={15}/>{[selected===2?'低音量试听 WAV':'当前音轨','六轨频谱','区间报告'][i]}</button>)}</div>
    {error && <p role="alert">{error}</p>}
  </section>;
}

export function Research() {
  const [metric,setMetric]=useState('eer');
  const data = metric==='eer' ? [[1.61,40.01,2.95],[1.22,39.27,2.58],[.39,35.10,2.16]] : [[2.08,5.44,2.23],[3.53,10.09,4.74],[18.23,33.56,21.06]];
  return <section className="sg-study"><span className="eyebrow">离线实验 · 项目主结果表</span><h2>保护前后，声纹和词句各有多少变化？</h2>
    <div className="sg-downloads">{['说话人验证 EER','语音识别 WER'].map((label,i)=><button key={label} className={'button '+((metric==='eer')===(i===0)?'primary':'secondary')} onClick={()=>setMetric(i?'wer':'eer')}>{label}</button>)}</div>
    <p>{metric==='eer'?'等错误率升高，表示验证系统更难区分说话人。恢复后应接近原始水平。':'词错误率越低，转写越准确。对比保护前后数值可观察语音可懂度的损失。'} 以下为已有实验记录，与上方单条样例独立。</p>
    <div className="sg-table">{data.map((row,i)=><article key={i}><h3>{['LibriSpeech · test-clean','VCTK · 108 人','志愿者 · 11 人'][i]}</h3>
    {row.map((n,j)=><div key={j}><span>{['原始','保护','恢复'][j]}</span><i><b style={{width:(n*2)+'%'}}/></i><strong>{n.toFixed(2)}%</strong></div>)}</article>)}</div>
    <small>各组共用 0–50% 刻度。志愿者数据仅展示总体指标。</small>
    <div className="sg-details">
      <div><span className="eyebrow">论文复现 · 播放权限</span><h3>没有内容权限时，播放静音帧</h3>
        <p>收听者未获内容授权时，跳过敏感内容，避免直接播放密文噪声。上方的“静音分发”展示这一情形。</p>
        <a href="https://www.usenix.org/system/files/usenixsecurity25-zhang-jingmiao.pdf#page=9" target="_blank" rel="noopener noreferrer">查看论文第 4.3 节 ↗</a></div>
      <div><span className="eyebrow">扩展实验 11 · 信道鲁棒性</span><h3>有权限但数据损坏时，校验失败则静音</h3>
        <p>对解密后的每段音频比较 SHA-256 摘要前 4 字节。若不匹配，就将该段置零。下表为离线实验，未对本次录音注入噪声。</p>
        <table><caption>整句转写中仍能识别的目标词数（每组 120 个）</caption>
        <thead><tr><th>信道</th><th>直接解密</th><th>校验后播放</th></tr></thead>
        <tbody>{[['无加噪',109,109],['信噪比 20 dB',14,2],['信噪比 10 dB',3,0]].map(row=><tr key={row[0]}>{row.map((v,j)=><td key={j}>{v}</td>)}</tr>)}</tbody></table>
        <p>噪声下可识别词数减少，也意味着获授权者可能听不到损坏片段。该计数不能单独说明泄露率。</p></div>
    </div></section>;
}

export function StudioEntry({endpoint}) {
  const [status,setStatus] = useState(null);
  const [attempt,refresh] = useState(0);
  useEffect(()=>{
    if (endpoint !== 'http://127.0.0.1:8769/process') return;
    const ctrl = new AbortController();
    setStatus(null);
    const timer = setTimeout(()=>ctrl.abort(),6000);
    let active = true;
    fetch(new URL('/health',endpoint),{signal:ctrl.signal,cache:'no-store',credentials:'omit'})
      .then(r=>{if(!r.ok) throw Error(); return r.json();})
      .then(data=>{ if(active) setStatus(data); })
      .catch(()=>{ if(active) setStatus({offline:true}); })
      .finally(()=>clearTimeout(timer));
    return ()=>{active=false;clearTimeout(timer);ctrl.abort();};
  },[endpoint,attempt]);
  if(endpoint !== 'http://127.0.0.1:8769/process') return null;
  const available = status?.studio && status?.full;
  return <section className="sg-studio">
    <div><span className="eyebrow">高级交互演示</span>
      <h3>选择要屏蔽的词，再按权限恢复</h3>
      <p>在独立页面重新录音或上传，可查看英文转写、增删敏感词、发布并切换听众角色。两页共用模型，录音不会自动传递。</p>
      <p role="status">{!status ? '正在检查本机服务…' : status.offline ? '本机服务尚未连接。静态样例仍可试听。' :
        status.detail || (available ? '转写和实体识别模型已加载 · '+status.device+' · MP3 编码可用' : '已连接统一平台接口。高级演示需用 --studio 启动。')}</p>
      {!available && <small>在算法目录运行 <code>python server.py --studio</code>，启动完成后重新检查。</small>}
    </div>
    <div className="sg-links">{available && <a className="button primary" href="http://127.0.0.1:7862/" target="_blank" rel="noopener noreferrer">进入高级演示 ↗</a>}
    <button type="button" className="text_button" onClick={()=>refresh(i=>i+1)}>重新检查服务</button></div>
  </section>;
}
