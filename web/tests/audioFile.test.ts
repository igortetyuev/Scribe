import { describe, expect, it } from 'vitest'

import {
  AUDIO_PCM_FRAME_BYTES,
  AudioFileDecodeError,
  describeAudioFileError,
  encodePcm16Mono,
  padPcmToFrames,
} from '../src/audio/audioFile'

describe('audioFile conversion helpers', () => {
  it('encodes float samples as little-endian pcm16 with clipping', () => {
    const encoded = encodePcm16Mono(new Float32Array([-2, -1, 0, 0.5, 1, 2]))
    const view = new DataView(encoded)
    expect(encoded.byteLength).toBe(12)
    expect(view.getInt16(0, true)).toBe(-32768)
    expect(view.getInt16(2, true)).toBe(-32768)
    expect(view.getInt16(4, true)).toBe(0)
    expect(view.getInt16(6, true)).toBe(16384)
    expect(view.getInt16(8, true)).toBe(32767)
    expect(view.getInt16(10, true)).toBe(32767)
  })

  it('pads pcm to whole websocket/VAD frames without altering aligned input', () => {
    const aligned = new ArrayBuffer(AUDIO_PCM_FRAME_BYTES)
    expect(padPcmToFrames(aligned)).toBe(aligned)

    const source = new Uint8Array(AUDIO_PCM_FRAME_BYTES + 3)
    source[AUDIO_PCM_FRAME_BYTES + 2] = 77
    const padded = padPcmToFrames(source.buffer)
    expect(padded.byteLength).toBe(AUDIO_PCM_FRAME_BYTES * 2)
    expect(new Uint8Array(padded)[AUDIO_PCM_FRAME_BYTES + 2]).toBe(77)
    expect(new Uint8Array(padded).slice(-(AUDIO_PCM_FRAME_BYTES - 3))).toEqual(
      new Uint8Array(AUDIO_PCM_FRAME_BYTES - 3),
    )
  })

  it('maps decode failures to user-facing Russian messages', () => {
    expect(describeAudioFileError(new AudioFileDecodeError('audio_too_long'))).toContain(
      '2 часа',
    )
    expect(describeAudioFileError(new AudioFileDecodeError('decode_failed'))).toContain(
      'Не удалось декодировать',
    )
    expect(describeAudioFileError(new Error('x'))).toBe(
      'Не удалось подготовить аудиофайл к обработке.',
    )
  })
})
