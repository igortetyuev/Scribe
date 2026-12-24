export const AUDIO_PCM_SAMPLE_RATE = 16000
export const AUDIO_PCM_FRAME_BYTES = 3200
export const MAX_AUDIO_FILE_DURATION_S = 2 * 60 * 60
export const MAX_AUDIO_FILE_BYTES = 512 * 1024 * 1024

export type AudioFileDecodeStage = 'reading' | 'decoding' | 'converting'

export interface DecodedAudioFile {
  pcm: ArrayBuffer
  durationSeconds: number
}

export type AudioFileErrorCode =
  | 'unsupported_browser'
  | 'file_too_large'
  | 'audio_too_long'
  | 'empty_audio'
  | 'decode_failed'

export class AudioFileDecodeError extends Error {
  readonly code: AudioFileErrorCode

  constructor(code: AudioFileErrorCode) {
    super(code)
    this.name = 'AudioFileDecodeError'
    this.code = code
  }
}

function audioContextConstructor(): typeof AudioContext | null {
  if (typeof window === 'undefined') {
    return null
  }
  return (
    (window as unknown as { AudioContext?: typeof AudioContext }).AudioContext ??
    (window as unknown as { webkitAudioContext?: typeof AudioContext })
      .webkitAudioContext ??
    null
  )
}

function offlineAudioContextConstructor(): typeof OfflineAudioContext | null {
  if (typeof window === 'undefined') {
    return null
  }
  return (
    (window as unknown as { OfflineAudioContext?: typeof OfflineAudioContext })
      .OfflineAudioContext ??
    (window as unknown as { webkitOfflineAudioContext?: typeof OfflineAudioContext })
      .webkitOfflineAudioContext ??
    null
  )
}

export function mixdownToMono(buffer: AudioBuffer): Float32Array {
  const mono = buffer.getChannelData(0).slice()
  for (let channel = 1; channel < buffer.numberOfChannels; channel += 1) {
    const data = buffer.getChannelData(channel)
    for (let index = 0; index < mono.length; index += 1) {
      mono[index] = (mono[index] ?? 0) + (data[index] ?? 0)
    }
  }
  if (buffer.numberOfChannels > 1) {
    for (let index = 0; index < mono.length; index += 1) {
      mono[index] = (mono[index] ?? 0) / buffer.numberOfChannels
    }
  }
  return mono
}

export function encodePcm16Mono(samples: Float32Array): ArrayBuffer {
  const output = new ArrayBuffer(samples.length * 2)
  const view = new DataView(output)
  for (let index = 0; index < samples.length; index += 1) {
    const sample = Math.max(-1, Math.min(1, samples[index] ?? 0))
    const value = Math.round(sample < 0 ? sample * 32768 : sample * 32767)
    view.setInt16(index * 2, value, true)
  }
  return output
}

export function padPcmToFrames(
  pcm: ArrayBuffer,
  frameBytes = AUDIO_PCM_FRAME_BYTES,
): ArrayBuffer {
  const remainder = pcm.byteLength % frameBytes
  if (remainder === 0) {
    return pcm
  }
  const padded = new ArrayBuffer(pcm.byteLength + frameBytes - remainder)
  new Uint8Array(padded).set(new Uint8Array(pcm))
  return padded
}

async function renderResampledMono(buffer: AudioBuffer): Promise<Float32Array> {
  if (buffer.sampleRate === AUDIO_PCM_SAMPLE_RATE) {
    return mixdownToMono(buffer)
  }
  const OfflineContext = offlineAudioContextConstructor()
  if (!OfflineContext) {
    throw new AudioFileDecodeError('unsupported_browser')
  }
  const frameCount = Math.max(
    1,
    Math.ceil(buffer.duration * AUDIO_PCM_SAMPLE_RATE),
  )
  const offline = new OfflineContext(1, frameCount, AUDIO_PCM_SAMPLE_RATE)
  const source = offline.createBufferSource()
  source.buffer = buffer
  source.connect(offline.destination)
  source.start(0)
  const rendered = await offline.startRendering()
  return rendered.getChannelData(0)
}

export async function decodeAudioFile(
  file: Blob,
  onStage?: (stage: AudioFileDecodeStage) => void,
): Promise<DecodedAudioFile> {
  if (file.size > MAX_AUDIO_FILE_BYTES) {
    throw new AudioFileDecodeError('file_too_large')
  }
  const AudioContextCtor = audioContextConstructor()
  if (!AudioContextCtor) {
    throw new AudioFileDecodeError('unsupported_browser')
  }

  onStage?.('reading')
  const encoded = await file.arrayBuffer()
  onStage?.('decoding')
  const audioContext = new AudioContextCtor()
  let audioBuffer: AudioBuffer
  try {
    try {
      audioBuffer = await audioContext.decodeAudioData(encoded)
    } catch {
      throw new AudioFileDecodeError('decode_failed')
    }
  } finally {
    if (audioContext.state !== 'closed') {
      void audioContext.close().catch(() => undefined)
    }
  }

  if (!Number.isFinite(audioBuffer.duration) || audioBuffer.duration <= 0) {
    throw new AudioFileDecodeError('empty_audio')
  }
  if (audioBuffer.duration > MAX_AUDIO_FILE_DURATION_S) {
    throw new AudioFileDecodeError('audio_too_long')
  }

  onStage?.('converting')
  const mono = await renderResampledMono(audioBuffer)
  if (mono.length === 0) {
    throw new AudioFileDecodeError('empty_audio')
  }
  return {
    pcm: padPcmToFrames(encodePcm16Mono(mono)),
    durationSeconds: audioBuffer.duration,
  }
}

export function describeAudioFileError(err: unknown): string {
  if (err instanceof AudioFileDecodeError) {
    switch (err.code) {
      case 'unsupported_browser':
        return 'Браузер не поддерживает декодирование аудиофайлов.'
      case 'file_too_large':
        return 'Файл слишком большой (максимум 512 МБ).'
      case 'audio_too_long':
        return 'Аудиофайл слишком длинный (максимум 2 часа).'
      case 'empty_audio':
        return 'В файле нет аудиодорожки.'
      case 'decode_failed':
        return 'Не удалось декодировать аудиофайл. Формат не поддерживается или файл повреждён.'
    }
  }
  return 'Не удалось подготовить аудиофайл к обработке.'
}
