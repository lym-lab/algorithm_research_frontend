import {useEffect, useRef, useState} from 'react';
import {Mic, Square} from 'lucide-react';
import {encodeWav} from '../services/algorithms.js';
import processor from '../services/microphone.worklet.js?url&no-inline';

function release(session) {
  if (!session) return;
  clearTimeout(session.timeout);
  session.stream?.getTracks().forEach(t => t.stop());
  session.source?.disconnect();
  session.node?.disconnect();
  session.ctx?.close().catch(() => {});
}

export default function Microphone({disabled, file, setBusy, onReady}) {
  const current = useRef(null);
  const [state, setState] = useState('idle');
  const [message, setMessage] = useState('');
  const [meter, setMeter] = useState({seconds:0,peak:0});
  useEffect(() => {
    function cleanup() {
      const s = current.current;
      current.current = null;
      release(s);
    }
    function leave() { if (current.current) cancel(); }
    window.addEventListener('pagehide',leave);
    return () => { window.removeEventListener('pagehide',leave); cleanup(); };
  }, []);
  function cancel(reason='') {
    const s = current.current;
    current.current = null;
    release(s);
    setState('idle');
    setBusy(false);
    setMessage(reason);
  }
  async function start() {
    if (disabled || current.current) return;
    if (!navigator.mediaDevices?.getUserMedia || !window.AudioContext || !window.AudioWorkletNode) {
      setMessage('当前浏览器无法录音。请在 Chrome 或 Edge 中通过本机地址或 HTTPS 打开。');
      return;
    }
    const s = {};
    current.current = s;
    setBusy(true);
    setState('pending');
    setMessage('');
    setMeter({seconds:0,peak:0});
    try {
      s.ctx = new AudioContext();
      const ready = Promise.all([s.ctx.resume(), s.ctx.audioWorklet.addModule(processor),
        navigator.mediaDevices.getUserMedia({audio:{channelCount:1},video:false}).then(stream => {
          if (s !== current.current) stream.getTracks().forEach(t=>t.stop());
          else s.stream = stream;
        })]);
      await ready;
      if (s !== current.current) return;
      const rate = s.ctx.sampleRate;
      s.source = s.ctx.createMediaStreamSource(s.stream);
      s.node = new AudioWorkletNode(s.ctx,'speech-capture',{channelCount:1,channelCountMode:'explicit'});
      const fail = () => { if (s === current.current) cancel('录音中断，请检查麦克风后重试。'); };
      s.stream.getAudioTracks()[0].onended = fail;
      s.node.onprocessorerror = fail;
      s.node.port.onmessage = ({data}) => {
        if (s !== current.current) return;
        if (!data.pcm) { setMeter(data); return; }
        const pcm = data.pcm;
        if (pcm.length < rate * .25) return cancel('录音不足 0.25 秒，请重新录制。');
        if (!pcm.some(v=>Math.abs(v) > .0001)) return cancel('未录到声音，请检查输入设备。');
        const wav = new File([encodeWav([pcm],rate)],'recording.wav',{type:'audio/wav'});
        cancel();
        onReady(wav);
      };
      s.source.connect(s.node).connect(s.ctx.destination);
      s.timeout = setTimeout(() => { if (s === current.current) stop(); },15000);
      setState('recording');
    } catch (e) {
      if (s !== current.current) return;
      cancel(({NotAllowedError:'请在浏览器和系统设置中允许麦克风访问后重试。',
        NotFoundError:'没有检测到麦克风，请连接设备。',NotReadableError:'麦克风被占用或无法读取。'})[e.name]
        || '录音初始化失败，请换用 Chrome 或 Edge，或上传 WAV。');
    }
  }
  function stop() {
    const s = current.current;
    if (!s?.node) return;
    clearTimeout(s.timeout);
    s.node.port.postMessage('stop');
    s.timeout = setTimeout(()=>{if(s===current.current) cancel('录音未完成，请重试。');},2000);
  }
  return <div className="sg-mic">
    <div className="sg-mic-actions">
      {state==='idle' ? <button type="button" className="button primary" disabled={disabled} onClick={start}><Mic size={17}/>{file?'重新录音':'现场录音'}</button> :
        <>{state==='recording' ? <button type="button" className="button primary" onClick={stop}><Square size={14} fill="currentColor"/>停止录音</button> : <span>等待麦克风权限…</span>}
          <button type="button" className="text_button" onClick={()=>cancel()}>取消</button></>}
      {state==='recording' && <><meter aria-label="麦克风音量" min="0" max="1" value={Math.sqrt(meter.peak)}/><strong>{meter.seconds.toFixed(1)} / 15 s</strong></>}
    </div>
    <small>最长 15 秒，可先试听。点击“开始处理”才会发送至本机服务。英文可自动检测，中文请手动填写保护区间。</small>
    {message && <p className="field_error" role="alert">{message}</p>}
  </div>;
}
