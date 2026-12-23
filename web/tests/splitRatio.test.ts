import { describe, expect, it } from 'vitest'

import {
  DEFAULT_SPLIT_RATIO,
  MAX_SPLIT_RATIO,
  MIN_SPLIT_RATIO,
  SPLIT_RATIO_STORAGE_KEY,
  clampSplitRatio,
  loadSplitRatio,
  paneFractions,
  parseSplitRatio,
  ratioFromPointer,
  saveSplitRatio,
  splitGridTemplate,
  type RatioStorage,
} from '../src/lib/splitRatio'

type MemoryStorage = RatioStorage & { data: Record<string, string> }

function createStorage(initial: Record<string, string> = {}): MemoryStorage {
  const data = { ...initial }
  return {
    data,
    getItem(key) {
      return Object.prototype.hasOwnProperty.call(data, key) ? (data[key] ?? null) : null
    },
    setItem(key, value) {
      data[key] = value
    },
  }
}

describe('split ratio', () => {
  it('clamps ratios below min and above max', () => {
    expect(clampSplitRatio(0)).toBe(MIN_SPLIT_RATIO)
    expect(clampSplitRatio(-3)).toBe(MIN_SPLIT_RATIO)
    expect(clampSplitRatio(1)).toBe(MAX_SPLIT_RATIO)
    expect(clampSplitRatio(5)).toBe(MAX_SPLIT_RATIO)
    expect(clampSplitRatio(0.4)).toBe(0.4)
    expect(clampSplitRatio(MIN_SPLIT_RATIO)).toBe(MIN_SPLIT_RATIO)
    expect(clampSplitRatio(MAX_SPLIT_RATIO)).toBe(MAX_SPLIT_RATIO)
  })

  it('falls back to default for non-finite values', () => {
    expect(clampSplitRatio(Number.NaN)).toBe(DEFAULT_SPLIT_RATIO)
    expect(clampSplitRatio(Number.POSITIVE_INFINITY)).toBe(DEFAULT_SPLIT_RATIO)
    expect(clampSplitRatio(Number.NEGATIVE_INFINITY)).toBe(DEFAULT_SPLIT_RATIO)
  })

  it('parses valid values and clamps numeric outliers', () => {
    expect(parseSplitRatio('0.4')).toBe(0.4)
    expect(parseSplitRatio(' 0.4 ')).toBe(0.4)
    expect(parseSplitRatio('.25')).toBe(0.25)
    expect(parseSplitRatio('0.01')).toBe(MIN_SPLIT_RATIO)
    expect(parseSplitRatio('0.99')).toBe(MAX_SPLIT_RATIO)
  })

  it('handles corrupt or missing localStorage values', () => {
    const corruptValues = [
      null,
      undefined,
      '',
      '   ',
      'abc',
      'NaN',
      'Infinity',
      '0x1',
      '1,5',
      '0.5abc',
      '{}',
      'null',
    ]
    for (const value of corruptValues) {
      expect(parseSplitRatio(value)).toBe(DEFAULT_SPLIT_RATIO)
    }
    const storage = createStorage({ [SPLIT_RATIO_STORAGE_KEY]: 'garbage' })
    expect(loadSplitRatio(storage)).toBe(DEFAULT_SPLIT_RATIO)
    expect(loadSplitRatio(createStorage())).toBe(DEFAULT_SPLIT_RATIO)
  })

  it('persists the clamped ratio under scribe.splitRatio', () => {
    const storage = createStorage()
    expect(saveSplitRatio(0.2, storage)).toBe(0.2)
    expect(storage.data[SPLIT_RATIO_STORAGE_KEY]).toBe('0.2')
    expect(loadSplitRatio(storage)).toBe(0.2)

    expect(saveSplitRatio(0.99, storage)).toBe(MAX_SPLIT_RATIO)
    expect(storage.data[SPLIT_RATIO_STORAGE_KEY]).toBe(String(MAX_SPLIT_RATIO))
    expect(loadSplitRatio(storage)).toBe(MAX_SPLIT_RATIO)

    expect(saveSplitRatio(0.01, storage)).toBe(MIN_SPLIT_RATIO)
    expect(loadSplitRatio(storage)).toBe(MIN_SPLIT_RATIO)
  })

  it('clamps valid numeric stored values outside the allowed range', () => {
    const storage = createStorage({ [SPLIT_RATIO_STORAGE_KEY]: '0.9' })
    expect(loadSplitRatio(storage)).toBe(MAX_SPLIT_RATIO)
    expect(loadSplitRatio(createStorage({ [SPLIT_RATIO_STORAGE_KEY]: '0.05' }))).toBe(
      MIN_SPLIT_RATIO,
    )
  })

  it('survives unavailable or throwing storage', () => {
    const throwing: RatioStorage = {
      getItem() {
        throw new Error('blocked')
      },
      setItem() {
        throw new Error('blocked')
      },
    }
    expect(loadSplitRatio(throwing)).toBe(DEFAULT_SPLIT_RATIO)
    expect(saveSplitRatio(0.3, throwing)).toBe(0.3)
    expect(loadSplitRatio(null)).toBe(DEFAULT_SPLIT_RATIO)
    expect(saveSplitRatio(0.3, null)).toBe(0.3)
  })

  it('computes the ratio from pointer position and preserves proportion on resize', () => {
    expect(ratioFromPointer(400, 0, 1000)).toBeCloseTo(0.4)
    expect(ratioFromPointer(800, 0, 2000)).toBeCloseTo(0.4)
    expect(ratioFromPointer(300, 100, 500)).toBeCloseTo(0.4)
    expect(ratioFromPointer(0, 0, 1000)).toBe(MIN_SPLIT_RATIO)
    expect(ratioFromPointer(1000, 0, 1000)).toBe(MAX_SPLIT_RATIO)
    expect(ratioFromPointer(10, 0, 0)).toBe(DEFAULT_SPLIT_RATIO)
  })

  it('keeps complementary fr fractions and grid template ratios', () => {
    const fractions = paneFractions(0.3)
    expect(fractions.left).toBe(0.3)
    expect(fractions.left + fractions.right).toBeCloseTo(1)
    expect(fractions.right).toBeCloseTo(0.7)

    const clamped = paneFractions(0.05)
    expect(clamped.left).toBe(MIN_SPLIT_RATIO)
    expect(clamped.left + clamped.right).toBeCloseTo(1)

    const template = splitGridTemplate(0.25)
    expect(template).toContain('minmax(0, 0.25fr)')
    expect(template).toContain('minmax(0, 0.75fr)')
    expect(template).toContain('6px')
    expect(splitGridTemplate(0.25, 10)).toContain('10px')
  })
})
