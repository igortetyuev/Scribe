export const MAX_FILENAME_LENGTH = 80
export const FILENAME_EXTENSION = '.md'

const FORBIDDEN_CHARS = /[\\/:*?"<>|]/g
const EDGE_DOTS = /\.+$/g
const MAX_BASE_LENGTH = MAX_FILENAME_LENGTH - FILENAME_EXTENSION.length

export interface SuggestFilenameOptions {
  title?: string | null
  markdown?: string | null
  content?: string | null
  date?: Date
}

function formatDate(date: Date): string {
  const value = Number.isNaN(date.getTime()) ? new Date() : date
  const year = String(value.getFullYear()).padStart(4, '0')
  const month = String(value.getMonth() + 1).padStart(2, '0')
  const day = String(value.getDate()).padStart(2, '0')
  return `${year}-${month}-${day}`
}

function isControlCode(code: number): boolean {
  return code < 0x20 || code === 0x7f || (code >= 0x80 && code <= 0x9f)
}

function replaceControlChars(value: string): string {
  let result = ''
  for (const char of value) {
    const code = char.codePointAt(0) ?? 0
    result += isControlCode(code) ? ' ' : char
  }
  return result
}

function sanitizeBase(raw: string): string {
  return replaceControlChars(raw)
    .replace(FORBIDDEN_CHARS, ' ')
    .replace(/\s+/g, ' ')
    .trim()
    .replace(EDGE_DOTS, '')
    .trim()
}

function stripMdSuffix(value: string): string {
  let result = value.trim()
  while (/\.md$/i.test(result)) {
    result = result.slice(0, -3).replace(EDGE_DOTS, '').trim()
  }
  return result.replace(EDGE_DOTS, '').trim()
}

function firstHeading(markdown: string): string | null {
  const lines = markdown.split(/\r?\n/)
  for (let index = 0; index < lines.length; index += 1) {
    const line = lines[index] ?? ''
    const atx = /^\s{0,3}#{1,6}[ \t]+(.*?)\s*$/.exec(line)
    if (atx) {
      const text = (atx[1] ?? '').replace(/[ \t]+#+[ \t]*$/, '').trim()
      if (text) {
        return text
      }
    }
    const next = lines[index + 1]
    if (
      line.trim() &&
      next !== undefined &&
      /^\s{0,3}(?:=+|-+)\s*$/.test(next) &&
      !/^\s{0,3}#/.test(line)
    ) {
      return line.trim()
    }
  }
  return null
}

function firstWords(markdown: string, count = 6): string | null {
  const words = markdown.trim().split(/\s+/).filter(Boolean)
  if (words.length === 0) {
    return null
  }
  return words.slice(0, count).join(' ')
}

function finalizeFilename(candidate: string, fallbackDate: Date): string {
  let base = sanitizeBase(candidate)
  base = stripMdSuffix(base)
  if (!base) {
    base = sanitizeBase(formatDate(fallbackDate))
  }
  if (base.length > MAX_BASE_LENGTH) {
    base = base.slice(0, MAX_BASE_LENGTH).replace(/[ .]+$/g, '').trim()
  }
  if (!base) {
    base = formatDate(fallbackDate).slice(0, MAX_BASE_LENGTH)
  }
  return `${base}${FILENAME_EXTENSION}`
}

export function suggestFilename(
  title: string | null | undefined,
  markdown?: string | null,
  date?: Date,
): string
export function suggestFilename(options: SuggestFilenameOptions): string
export function suggestFilename(
  titleOrOptions: string | null | undefined | SuggestFilenameOptions,
  markdown?: string | null,
  date?: Date,
): string {
  let title: string | null | undefined
  let source: string
  let fallbackDate: Date
  if (
    titleOrOptions !== null &&
    typeof titleOrOptions === 'object' &&
    !(titleOrOptions instanceof Date)
  ) {
    title = titleOrOptions.title
    source = titleOrOptions.markdown ?? titleOrOptions.content ?? ''
    fallbackDate = titleOrOptions.date ?? new Date()
  } else {
    title = titleOrOptions as string | null | undefined
    source = markdown ?? ''
    fallbackDate = date ?? new Date()
  }

  const sanitizedTitle = typeof title === 'string' ? sanitizeBase(title) : ''
  if (sanitizedTitle) {
    return finalizeFilename(sanitizedTitle, fallbackDate)
  }

  const heading = firstHeading(source)
  const sanitizedHeading = heading ? sanitizeBase(heading) : ''
  if (sanitizedHeading) {
    return finalizeFilename(sanitizedHeading, fallbackDate)
  }

  const words = firstWords(source)
  const sanitizedWords = words ? sanitizeBase(words) : ''
  if (sanitizedWords) {
    return finalizeFilename(sanitizedWords, fallbackDate)
  }

  return finalizeFilename(formatDate(fallbackDate), fallbackDate)
}
