// AudioWorklet: downmix to mono, resample to 16 kHz (box-filter decimation), emit PCM16 chunks.
class Pcm16kProcessor extends AudioWorkletProcessor {
  constructor(options) {
    super();
    const { targetRate = 16000, chunkMs = 250 } = options.processorOptions || {};
    this.ratio = sampleRate / targetRate;
    this.chunkSize = Math.round((targetRate * chunkMs) / 1000);
    this.out = new Int16Array(this.chunkSize);
    this.outLen = 0;
    this.phase = 0;
    this.acc = 0;
    this.accN = 0;
    this.active = true;
    this.port.onmessage = (e) => {
      if (e.data === 'stop') this.active = false;
    };
  }

  push(v) {
    const s = Math.max(-1, Math.min(1, v));
    this.out[this.outLen++] = s < 0 ? s * 0x8000 : s * 0x7fff;
    if (this.outLen === this.chunkSize) {
      this.port.postMessage(this.out.buffer, [this.out.buffer]);
      this.out = new Int16Array(this.chunkSize);
      this.outLen = 0;
    }
  }

  process(inputs) {
    const input = inputs[0];
    if (input && input.length) {
      const channels = input.length;
      const frames = input[0].length;
      for (let i = 0; i < frames; i++) {
        let sum = 0;
        for (let c = 0; c < channels; c++) sum += input[c][i];
        this.acc += sum / channels;
        this.accN += 1;
        this.phase += 1;
        if (this.phase >= this.ratio) {
          this.phase -= this.ratio;
          this.push(this.acc / this.accN);
          this.acc = 0;
          this.accN = 0;
        }
      }
    }
    return this.active;
  }
}

registerProcessor('pcm16k-processor', Pcm16kProcessor);
