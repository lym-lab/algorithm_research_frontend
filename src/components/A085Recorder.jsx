import { useRef, useState, useEffect } from 'react';
import { encodeWav } from '../services/algorithms.js';

export default function A085Recorder({ busy, setBusy, disabled, onFile }) {
  const current = useRef(null);
  const [note, setNote] = useState('');
  const [recording, setRecording] = useState(false);
  useEffect(() => () => {
    const job = current.current;
    current.current = null;
    job?.release();
  }, []);
  async function begin() {
    if (current.current) return;
    const job = { release() {
      clearTimeout(job.timer);
      job.stream?.getTracks().forEach(track => track.stop());
    }};
    current.current = job;
    setBusy(true);
    setNote('等待麦克风权限…');
    function finish(message) {
      job.release();
      if (current.current !== job) return;
      current.current = null;
      setNote(message);
      setRecording(false);
      setBusy(false);
    }
    try {
      job.stream = await navigator.mediaDevices.getUserMedia({audio: true});
      if (current.current !== job) { job.release(); return; }
      const recorder = job.recorder = new MediaRecorder(job.stream);
      const chunks = [];
      recorder.ondataavailable = e => { if (e.data.size) chunks.push(e.data); };
      recorder.onerror = () => finish('录音失败，请重试或选取 WAV。');
      recorder.onstop = async () => {
        job.release();
        if (current.current !== job) return;
        setRecording(false);
        setNote('正在准备 WAV…');
        try {
          const ctx = new OfflineAudioContext(1, 1, 16000);
          const clip = await ctx.decodeAudioData(await new Blob(chunks).arrayBuffer());
          if (current.current !== job) return;
          if (clip.duration < 0.95) return finish('本次录音过短，请至少说 1 秒。');
          const mono = new Float32Array(Math.min(clip.length, 16000 * 8));
          for (let i = 0; i < clip.numberOfChannels; i++) {
            const channel = clip.getChannelData(i);
            for (let j = 0; j < mono.length; j++) mono[j] += channel[j] / clip.numberOfChannels;
          }
          onFile(new File([encodeWav([mono], 16000)], 'mic-16k.wav', {type:'audio/wav'}));
          finish('录音已载入，可先试听。');
        } catch { finish('录音解码失败，请改用 WAV 文件。'); }
      };
      recorder.start();
      setRecording(true);
      setNote('正在录音，8 秒自动停止。');
      job.timer = setTimeout(() => { if (recorder.state === 'recording') recorder.stop(); }, 8000);
    } catch { finish('麦克风不可用，请选取 WAV 文件或使用样例。'); }
  }
  function stop() {
    const rec = current.current?.recorder;
    if (rec?.state === 'recording') rec.stop();
  }
  return <div style={{margin:'12px 0'}}>
    <button type="button" className="button secondary" disabled={disabled || (busy && !recording)} onClick={recording ? stop : begin}>
      {recording ? '停止录音' : '录一段声音'}
    </button>
    <span role="status" style={{marginLeft:10}}>{note}</span>
    <p className="muted">请用英语说 2–6 秒。{location.port === '8877' ? '点击开始处理后在本机换声。' : '点击开始处理后音频将发送至推理服务器，请仅使用获授权的声音。'}</p>
  </div>;
}
