import { useEffect, useRef, useState } from 'react';
import { Loader2, Mic, Square, X } from 'lucide-react';
import { encodeWav } from '../services/algorithms.js';
import './AudioRecorder.css';

const sampleRate = 16000;
const maxDuration = 5;

function clearTimers(session) {
  clearInterval(session.ticker);
  clearTimeout(session.limit);
}

function releaseCapture(session) {
  clearTimers(session);
  if (session.recorder && session.recorder.state !== 'inactive') session.recorder.stop();
  session.stream?.getTracks().forEach(track => track.stop());
}

async function createRecordingFile(chunks) {
  const blob = new Blob(chunks, { type: chunks[0]?.type });
  if (!blob.size) throw new Error('没有录到音频，请重新录制。');

  // Decode and resample the browser's recording to AudioShield's supported WAV format.
  const context = new OfflineAudioContext(1, 1, sampleRate);
  const audio = await context.decodeAudioData(await blob.arrayBuffer());
  if (audio.length < sampleRate) throw new Error('录音不足 1 秒，请重新录制。');

  const samples = new Float32Array(Math.min(audio.length, maxDuration * sampleRate));
  for (let channel = 0; channel < audio.numberOfChannels; channel++) {
    const data = audio.getChannelData(channel);
    for (let frame = 0; frame < samples.length; frame++) {
      samples[frame] += data[frame] / audio.numberOfChannels;
    }
  }
  return new File([encodeWav([samples], sampleRate)], '麦克风录音.wav', { type: 'audio/wav' });
}

function captureError(error) {
  if (error?.name === 'NotAllowedError' || error?.name === 'SecurityError') return '请在浏览器中允许麦克风权限，再开始录音。';
  if (error?.name === 'NotFoundError') return '没有找到可用的麦克风，请连接设备后重试。';
  if (error?.name === 'NotReadableError') return '无法使用麦克风，请检查设备是否被占用。';
  return '录音失败，请检查麦克风连接后重试。';
}

export default function AudioRecorder({ disabled, onRecorded, onBusyChange }) {
  const [phase, setPhase] = useState('idle');
  const [elapsed, setElapsed] = useState(0);
  const [error, setError] = useState('');
  const active = useRef(null);

  useEffect(() => () => {
    const session = active.current;
    active.current = null;
    if (session) releaseCapture(session);
  }, []);

  function settle(session, message = '') {
    if (!session || active.current !== session) return;
    active.current = null;
    releaseCapture(session);
    setPhase('idle');
    setElapsed(0);
    setError(message);
    onBusyChange(false);
  }

  async function finish(session) {
    if (active.current !== session) return;
    releaseCapture(session);
    setPhase('encoding');
    try {
      const file = await createRecordingFile(session.chunks);
      if (active.current !== session) return;
      onRecorded(file);
      settle(session);
    } catch (problem) {
      settle(session, problem.name === 'EncodingError' ? '无法转换这段录音，请重新录制。' : problem.message);
    }
  }

  function stop(session) {
    if (!session || active.current !== session || session.recorder?.state !== 'recording') return;
    clearTimers(session);
    setPhase('encoding');
    session.recorder.stop();
  }

  async function start() {
    if (disabled || active.current) return;
    setError('');
    if (!navigator.mediaDevices?.getUserMedia || !window.MediaRecorder || !window.OfflineAudioContext) {
      setError('当前浏览器无法使用麦克风录音，请用支持录音的浏览器打开此页面。');
      return;
    }

    const session = { chunks: [] };
    active.current = session;
    setPhase('requesting');
    setElapsed(0);
    onBusyChange(true);
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: { channelCount: 1 } });
      if (active.current !== session) {
        stream.getTracks().forEach(track => track.stop());
        return;
      }

      session.stream = stream;
      const recorder = new MediaRecorder(stream);
      session.recorder = recorder;
      recorder.ondataavailable = event => {
        if (active.current === session && event.data.size) session.chunks.push(event.data);
      };
      recorder.onstop = () => finish(session);
      recorder.onerror = event => settle(session, captureError(event.error));
      recorder.start();

      const began = performance.now();
      setPhase('recording');
      session.ticker = setInterval(() => setElapsed(Math.min(maxDuration, (performance.now() - began) / 1000)), 100);
      session.limit = setTimeout(() => stop(session), maxDuration * 1000);
    } catch (problem) {
      settle(session, captureError(problem));
    }
  }

  const recording = phase === 'recording';
  const busy = phase !== 'idle';
  const label = phase === 'requesting' ? '等待麦克风授权' : phase === 'encoding' ? '正在生成 WAV' : '开始录音';

  return <div className="audio_recorder">
    <div className="recorder_actions">
      {recording ? <button type="button" className="button secondary recorder_stop" onClick={() => stop(active.current)}>
        <Square size={16} fill="currentColor" />结束录音
      </button> : <button type="button" className="button secondary" onClick={start} disabled={disabled || busy}>
        {busy ? <Loader2 size={16} className="spin" /> : <Mic size={18} />}{label}
      </button>}
      {busy && <button type="button" className="text_button" onClick={() => settle(active.current)}>
        <X size={15} />取消录音
      </button>}
      {recording && <span className="recorder_time" role="timer">{elapsed.toFixed(1)} / {maxDuration} 秒</span>}
    </div>
    {recording && <progress className="recorder_progress" value={elapsed} max={maxDuration} aria-label="录音进度" />}
    <p className="recorder_hint">录制 1–5 秒英文短句，满 5 秒自动结束。</p>
    {error && <p className="field_error" role="alert">{error}</p>}
  </div>;
}
