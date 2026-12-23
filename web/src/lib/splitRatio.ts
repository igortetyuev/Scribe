export const SPLIT_RATIO_STORAGE_KEY = 'scribe.splitRatio'
export const MIN_SPLIT_RATIO = 0.15
export const MAX_SPLIT_RATIO = 0.85
export const DEFAULT_SPLIT_RATIO = 0.5

export interface RatioStorage {
  getItem(key: string): string | null
  setItem(key: string, value: string): void
}

export function clampSplitRatio(value: number): number {
  if (!Number.isFinite(value)) {
    return DEFAULT_SPLIT_RATIO
  }
  if (value < MIN_SPLIT_RATIO) {
    return MIN_SPLIT_RATIO
  }
  if (value > MAX_SPLIT_RATIO) {
    return MAX_SPLIT_RATIO
  }
  return value
}

export function parseSplitRatio(raw: string | null | undefined): number {
  if (raw === null || raw === undefined) {
    return DEFAULT_SPLIT_RATIO
  }
  const trimmed = raw.trim()
  if (!trimmed || !/^[+-]?(?:\d+(?:\.\d*)?|\.\d+)$/.test(trimmed)) {
    return DEFAULT_SPLIT_RATIO
  }
  const numeric = Number(trimmed)
  if (!Number.isFinite(numeric)) {
    return DEFAULT_SPLIT_RATIO
  }
  return clampSplitRatio(numeric)
}

function defaultStorage(): RatioStorage | null {
  try {
    if (typeof localStorage === 'undefined') {
      return null
    }
    return localStorage
  } catch {
    return null
  }
}

export function loadSplitRatio(storage: RatioStorage | null = defaultStorage()): number {
  if (!storage) {
    return DEFAULT_SPLIT_RATIO
  }
  try {
    return parseSplitRatio(storage.getItem(SPLIT_RATIO_STORAGE_KEY))
  } catch {
    return DEFAULT_SPLIT_RATIO
  }
}

export function saveSplitRatio(
  ratio: number,
  storage: RatioStorage | null = defaultStorage(),
): number {
  const clamped = clampSplitRatio(ratio)
  if (!storage) {
    return clamped
  }
  try {
    storage.setItem(SPLIT_RATIO_STORAGE_KEY, String(clamped))
  } catch {
    // Storage can be unavailable or full; the in-memory ratio still applies.
  }
  return clamped
}

export function ratioFromPointer(
  clientX: number,
  containerLeft: number,
  containerWidth: number,
): number {
  if (!Number.isFinite(containerWidth) || containerWidth <= 0) {
    return DEFAULT_SPLIT_RATIO
  }
  if (!Number.isFinite(clientX) || !Number.isFinite(containerLeft)) {
    return DEFAULT_SPLIT_RATIO
  }
  return clampSplitRatio((clientX - containerLeft) / containerWidth)
}

export function paneFractions(ratio: number): { left: number; right: number } {
  const left = clampSplitRatio(ratio)
  return { left, right: 1 - left }
}

export function splitGridTemplate(ratio: number, dividerPx = 6): string {
  const { left, right } = paneFractions(ratio)
  return `minmax(0, ${left}fr) ${dividerPx}px minmax(0, ${right}fr)`
}
