// Accumulate PCM off the UI thread. Never monitor the microphone through speakers.
class SpeechCapture extends AudioWorkletProcessor {
  constructor() {
    super();
    this.samples = new Float32Array(sampleRate * 15);
    this.size = 0;
    this.peak = 0;
    this.next = 0;
    this.port.onmessage = () => this.finish();
  }
  finish() {
    if (this.finished) return;
    this.finished = true;
    const pcm = this.samples.slice(0, this.size);
    this.port.postMessage({pcm}, [pcm.buffer]);
  }
  process(inputs) {
    if (this.finished) return false;
    const channel = inputs[0]?.[0];
    if (!channel) return true;
    const n = Math.min(channel.length, this.samples.length - this.size);
    for (let i = 0; i < n; i++) {
      this.samples[this.size++] = channel[i];
      this.peak = Math.max(this.peak, Math.abs(channel[i]));
    }
    if (this.size >= this.next) {
      this.port.postMessage({seconds:this.size / sampleRate, peak:this.peak});
      this.next = this.size + sampleRate / 20;
      this.peak = 0;
    }
    if (this.size === this.samples.length) this.finish();
    return !this.finished;
  }
}
registerProcessor('speech-capture', SpeechCapture);
