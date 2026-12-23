/* Resample microphone input to 16 kHz mono pcm_s16le and transfer each block
 * to the main thread. Kept dependency-free because worklets cannot import app code. */
class Pcm16Worklet extends AudioWorkletProcessor {
  constructor() {
    super()
    this.outputRate = 16000
    this.ratio = sampleRate / this.outputRate
    this.nextPos = 0
    this.base = 0
    this.carry = 0
    this.hasCarry = false
  }

  process(inputs) {
    const channels = (inputs[0] || []).filter((ch) => ch && ch.length)
    if (!channels.length) return true
    const len = channels[0].length
    const mono = new Float32Array(len)
    for (const ch of channels) {
      for (let i = 0; i < len; i++) mono[i] += ch[i] / channels.length
    }

    const estimated = Math.ceil(len / this.ratio) + 2
    const out = new Int16Array(estimated)
    let written = 0
    for (;;) {
      const rel = this.nextPos - this.base
      const idx = Math.floor(rel)
      // Need both interpolation endpoints. The left one may be the carried
      // last sample of the previous block (idx === -1); the right one must
      // already be inside this block.
      if (idx < -1 || idx + 1 >= len) break
      let s0
      if (idx < 0) {
        if (!this.hasCarry) break
        s0 = this.carry
      } else {
        s0 = mono[idx]
      }
      const s1 = mono[idx + 1]
      const frac = rel - idx
      const sample = s0 + (s1 - s0) * frac
      out[written++] = Math.max(-32768, Math.min(32767, Math.round(sample * 32767)))
      this.nextPos += this.ratio
    }

    this.base += len
    this.carry = mono[len - 1]
    this.hasCarry = true
    if (written) {
      const exact = out.slice(0, written)
      this.port.postMessage(exact.buffer, [exact.buffer])
    }
    return true
  }
}

registerProcessor('pcm16-worklet', Pcm16Worklet)
