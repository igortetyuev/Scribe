export interface TextSelection {
  from: number
  to: number
}

export interface TransformResult {
  text: string
  selection: TextSelection
}

export type ToolbarTransform = (
  text: string,
  selection: TextSelection,
) => TransformResult

export const TABLE_HEADER_FIRST = 'Колонка 1'
export const TABLE_HEADER_SECOND = 'Колонка 2'
export const TABLE_TEMPLATE = [
  `| ${TABLE_HEADER_FIRST} | ${TABLE_HEADER_SECOND} |`,
  '| --- | --- |',
  '| Текст | Текст |',
].join('\n')

export function clampSelection(
  text: string,
  selection: TextSelection,
): TextSelection {
  const length = text.length
  const clamp = (value: number): number => {
    if (!Number.isFinite(value)) {
      return 0
    }
    return Math.max(0, Math.min(length, Math.trunc(value)))
  }
  const from = clamp(selection.from)
  const to = clamp(selection.to)
  return from <= to ? { from, to } : { from: to, to: from }
}

function wrapInline(
  text: string,
  selection: TextSelection,
  marker: string,
): TransformResult {
  const normalized = clampSelection(text, selection)
  const selected = text.slice(normalized.from, normalized.to)
  const before = text.slice(0, normalized.from)
  const after = text.slice(normalized.to)
  const next = `${before}${marker}${selected}${marker}${after}`
  const innerStart = normalized.from + marker.length
  return {
    text: next,
    selection: { from: innerStart, to: innerStart + selected.length },
  }
}

export function bold(
  text: string,
  selection: TextSelection,
): TransformResult {
  return wrapInline(text, selection, '**')
}

export function italic(
  text: string,
  selection: TextSelection,
): TransformResult {
  return wrapInline(text, selection, '*')
}

export function strikethrough(
  text: string,
  selection: TextSelection,
): TransformResult {
  return wrapInline(text, selection, '~~')
}

function maxBacktickRun(value: string): number {
  let maxRun = 0
  let currentRun = 0
  for (const char of value) {
    if (char === '`') {
      currentRun += 1
      if (currentRun > maxRun) {
        maxRun = currentRun
      }
    } else {
      currentRun = 0
    }
  }
  return maxRun
}

export function inlineCode(
  text: string,
  selection: TextSelection,
): TransformResult {
  const normalized = clampSelection(text, selection)
  const selected = text.slice(normalized.from, normalized.to)
  const before = text.slice(0, normalized.from)
  const after = text.slice(normalized.to)
  const fence = '`'.repeat(maxBacktickRun(selected) + 1)
  const needsPadding =
    selected.length > 0 && (selected.startsWith('`') || selected.endsWith('`'))
  const open = needsPadding ? `${fence} ` : fence
  const close = needsPadding ? ` ${fence}` : fence
  const innerStart = normalized.from + open.length
  return {
    text: `${before}${open}${selected}${close}${after}`,
    selection: { from: innerStart, to: innerStart + selected.length },
  }
}

interface LineInfo {
  index: number
  start: number
  end: number
  line: string
}

interface LineEdit {
  line: string
  oldPrefixLen: number
  newPrefixLen: number
}

type LineTransform = (line: string) => LineEdit

function buildLines(text: string): LineInfo[] {
  const lines: LineInfo[] = []
  let start = 0
  for (let index = 0; index <= text.length; index += 1) {
    if (index === text.length || text[index] === '\n') {
      lines.push({
        index: lines.length,
        start,
        end: index,
        line: text.slice(start, index),
      })
      start = index + 1
    }
  }
  return lines
}

function findLineIndex(lines: LineInfo[], position: number): number {
  let result = 0
  for (let index = 0; index < lines.length; index += 1) {
    const line = lines[index]
    if (line && line.start <= position) {
      result = index
    } else {
      break
    }
  }
  return result
}

function leadingWhitespace(line: string): string {
  const match = /^[ \t]*/.exec(line)
  return match ? match[0] : ''
}

function mapPosition(
  originalPosition: number,
  edits: Map<number, { info: LineInfo; edit: LineEdit }>,
): number {
  let shift = 0
  const sorted = [...edits.values()].sort((a, b) => a.info.start - b.info.start)
  for (const { info, edit } of sorted) {
    const oldPrefixEnd = info.start + edit.oldPrefixLen
    if (originalPosition < info.start) {
      break
    }
    if (originalPosition === info.start || originalPosition < oldPrefixEnd) {
      return info.start + shift + edit.newPrefixLen
    }
    shift += edit.newPrefixLen - edit.oldPrefixLen
  }
  return originalPosition + shift
}

function applyLineTransform(
  text: string,
  selection: TextSelection,
  transformLine: LineTransform,
  targetFilter?: (line: string) => boolean,
): TransformResult {
  const normalized = clampSelection(text, selection)
  const lines = buildLines(text)
  const lastPosition =
    normalized.to > normalized.from ? normalized.to - 1 : normalized.from
  const firstIndex = findLineIndex(lines, normalized.from)
  const lastIndex = findLineIndex(lines, lastPosition)
  const affected = lines.slice(firstIndex, lastIndex + 1)
  const candidates = targetFilter
    ? affected.filter((info) => targetFilter(info.line))
    : affected.filter((info) => info.line.trim() !== '')
  const targets =
    candidates.length > 0 ? candidates : affected.slice(0, 1)

  const edits = new Map<number, { info: LineInfo; edit: LineEdit }>()
  for (const info of targets) {
    const edit = transformLine(info.line)
    if (edit.line !== info.line) {
      edits.set(info.index, { info, edit })
    }
  }
  if (edits.size === 0) {
    return { text, selection: normalized }
  }

  const nextLines = lines.map((info) => edits.get(info.index)?.edit.line ?? info.line)
  const nextText = nextLines.join('\n')
  const nextFrom = Math.max(
    0,
    Math.min(nextText.length, mapPosition(normalized.from, edits)),
  )
  const nextTo = Math.max(
    nextFrom,
    Math.min(nextText.length, mapPosition(normalized.to, edits)),
  )
  return { text: nextText, selection: { from: nextFrom, to: nextTo } }
}

interface ParsedHeading {
  indent: string
  level: number
  separator: string
  content: string
}

function parseHeading(line: string): ParsedHeading | null {
  const match = /^([ \t]{0,3})(#{1,6})(?:([ \t]+)(.*))?$/.exec(line)
  if (!match) {
    return null
  }
  return {
    indent: match[1] ?? '',
    level: (match[2] ?? '#').length,
    separator: match[3] ?? '',
    content: match[4] ?? '',
  }
}

export function toggleHeading(
  text: string,
  selection: TextSelection,
  level: 1 | 2 | 3,
): TransformResult {
  const normalized = clampSelection(text, selection)
  const lines = buildLines(text)
  const lastPosition =
    normalized.to > normalized.from ? normalized.to - 1 : normalized.from
  const firstIndex = findLineIndex(lines, normalized.from)
  const lastIndex = findLineIndex(lines, lastPosition)
  const affected = lines.slice(firstIndex, lastIndex + 1)
  const nonBlank = affected.filter((info) => info.line.trim() !== '')
  const targets = nonBlank.length > 0 ? nonBlank : affected.slice(0, 1)
  const allAtLevel = targets.every((info) => parseHeading(info.line)?.level === level)

  return applyLineTransform(text, normalized, (line) => {
    const parsed = parseHeading(line)
    const indent = parsed?.indent ?? leadingWhitespace(line)
    if (parsed) {
      const oldPrefixLen =
        parsed.indent.length + parsed.level + parsed.separator.length
      if (allAtLevel) {
        return {
          line: `${parsed.indent}${parsed.content}`,
          oldPrefixLen,
          newPrefixLen: parsed.indent.length,
        }
      }
      const newPrefix = `${parsed.indent}${'#'.repeat(level)} `
      return {
        line: `${newPrefix}${parsed.content}`,
        oldPrefixLen,
        newPrefixLen: newPrefix.length,
      }
    }
    const newPrefix = `${indent}${'#'.repeat(level)} `
    return {
      line: `${newPrefix}${line.slice(indent.length)}`,
      oldPrefixLen: indent.length,
      newPrefixLen: newPrefix.length,
    }
  })
}

export function heading1(
  text: string,
  selection: TextSelection,
): TransformResult {
  return toggleHeading(text, selection, 1)
}

export function heading2(
  text: string,
  selection: TextSelection,
): TransformResult {
  return toggleHeading(text, selection, 2)
}

export function heading3(
  text: string,
  selection: TextSelection,
): TransformResult {
  return toggleHeading(text, selection, 3)
}

interface ParsedBullet {
  indent: string
  marker: string
  spacing: string
  content: string
}

interface ParsedOrdered {
  indent: string
  digits: string
  delimiter: string
  spacing: string
  content: string
}

function parseBullet(line: string): ParsedBullet | null {
  const match = /^([ \t]*)([-*+])([ \t]+)(.*)$/.exec(line)
  if (!match) {
    return null
  }
  return {
    indent: match[1] ?? '',
    marker: match[2] ?? '-',
    spacing: match[3] ?? ' ',
    content: match[4] ?? '',
  }
}

function parseOrdered(line: string): ParsedOrdered | null {
  const match = /^([ \t]*)(\d+)([.)])([ \t]+)(.*)$/.exec(line)
  if (!match) {
    return null
  }
  return {
    indent: match[1] ?? '',
    digits: match[2] ?? '1',
    delimiter: match[3] ?? '.',
    spacing: match[4] ?? ' ',
    content: match[5] ?? '',
  }
}

function parseListLine(
  line: string,
): { indent: string; content: string; oldPrefixLen: number } {
  const bullet = parseBullet(line)
  if (bullet) {
    const oldPrefixLen =
      bullet.indent.length + bullet.marker.length + bullet.spacing.length
    return {
      indent: bullet.indent,
      content: bullet.content,
      oldPrefixLen,
    }
  }
  const ordered = parseOrdered(line)
  if (ordered) {
    const oldPrefixLen =
      ordered.indent.length +
      ordered.digits.length +
      ordered.delimiter.length +
      ordered.spacing.length
    return {
      indent: ordered.indent,
      content: ordered.content,
      oldPrefixLen,
    }
  }
  const indent = leadingWhitespace(line)
  return {
    indent,
    content: line.slice(indent.length),
    oldPrefixLen: indent.length,
  }
}

export function bulletList(
  text: string,
  selection: TextSelection,
): TransformResult {
  const normalized = clampSelection(text, selection)
  const lines = buildLines(text)
  const lastPosition =
    normalized.to > normalized.from ? normalized.to - 1 : normalized.from
  const firstIndex = findLineIndex(lines, normalized.from)
  const lastIndex = findLineIndex(lines, lastPosition)
  const affected = lines.slice(firstIndex, lastIndex + 1)
  const nonBlank = affected.filter((info) => info.line.trim() !== '')
  const targets = nonBlank.length > 0 ? nonBlank : affected.slice(0, 1)
  const allBullet = targets.every((info) => parseBullet(info.line) !== null)

  return applyLineTransform(text, normalized, (line) => {
    const parsed = parseListLine(line)
    if (allBullet) {
      return {
        line: `${parsed.indent}${parsed.content}`,
        oldPrefixLen: parsed.oldPrefixLen,
        newPrefixLen: parsed.indent.length,
      }
    }
    const newPrefix = `${parsed.indent}- `
    return {
      line: `${newPrefix}${parsed.content}`,
      oldPrefixLen: parsed.oldPrefixLen,
      newPrefixLen: newPrefix.length,
    }
  })
}

export function numberedList(
  text: string,
  selection: TextSelection,
): TransformResult {
  const normalized = clampSelection(text, selection)
  const lines = buildLines(text)
  const lastPosition =
    normalized.to > normalized.from ? normalized.to - 1 : normalized.from
  const firstIndex = findLineIndex(lines, normalized.from)
  const lastIndex = findLineIndex(lines, lastPosition)
  const affected = lines.slice(firstIndex, lastIndex + 1)
  const nonBlank = affected.filter((info) => info.line.trim() !== '')
  const targets = nonBlank.length > 0 ? nonBlank : affected.slice(0, 1)
  const parsedOrdered = targets.map((info) => parseOrdered(info.line))
  const allOrdered = parsedOrdered.every((item) => item !== null)
  const startNumber = allOrdered
    ? Number(parsedOrdered[0]?.digits ?? '1')
    : 1
  const sequential =
    allOrdered &&
    parsedOrdered.every(
      (item, index) => Number(item?.digits ?? '0') === startNumber + index,
    )

  let counter = 0
  return applyLineTransform(
    text,
    normalized,
    (line) => {
      const parsed = parseListLine(line)
      if (sequential) {
        return {
          line: `${parsed.indent}${parsed.content}`,
          oldPrefixLen: parsed.oldPrefixLen,
          newPrefixLen: parsed.indent.length,
        }
      }
      counter += 1
      const newPrefix = `${parsed.indent}${counter}. `
      return {
        line: `${newPrefix}${parsed.content}`,
        oldPrefixLen: parsed.oldPrefixLen,
        newPrefixLen: newPrefix.length,
      }
    },
    (line) => line.trim() !== '',
  )
}

function separatorBefore(value: string): string {
  if (value.length === 0) {
    return ''
  }
  if (/(?:\r?\n){2}$/.test(value)) {
    return ''
  }
  if (/\r?\n$/.test(value)) {
    return '\n'
  }
  return '\n\n'
}

function separatorAfter(value: string): string {
  if (value.length === 0) {
    return '\n'
  }
  if (/^(?:\r?\n){2}/.test(value)) {
    return ''
  }
  if (/^\r?\n/.test(value)) {
    return '\n'
  }
  return '\n\n'
}

export function insertTable(
  text: string,
  selection: TextSelection,
): TransformResult {
  const normalized = clampSelection(text, selection)
  const before = text.slice(0, normalized.from)
  const after = text.slice(normalized.to)
  const prefix = separatorBefore(before)
  const suffix = separatorAfter(after)
  const next = `${before}${prefix}${TABLE_TEMPLATE}${suffix}${after}`
  const placeholderOffset =
    before.length + prefix.length + TABLE_TEMPLATE.indexOf(TABLE_HEADER_FIRST)
  return {
    text: next,
    selection: {
      from: placeholderOffset,
      to: placeholderOffset + TABLE_HEADER_FIRST.length,
    },
  }
}

export function insertImage(
  text: string,
  selection: TextSelection,
  url: string,
  alt = '',
): TransformResult {
  const normalized = clampSelection(text, selection)
  const trimmedUrl = (url ?? '').trim()
  if (!trimmedUrl) {
    return { text, selection: normalized }
  }
  const safeAlt = (alt ?? '')
    .replace(/\s+/g, ' ')
    .replace(/([\\[\]])/g, '\\$1')
    .trim()
  const destination = /[\s()<>]/.test(trimmedUrl)
    ? `<${trimmedUrl
        .replace(/</g, '%3C')
        .replace(/>/g, '%3E')
        .replace(/\s+/g, '%20')}>`
    : trimmedUrl
  const markdown = `![${safeAlt}](${destination})`
  const before = text.slice(0, normalized.from)
  const after = text.slice(normalized.to)
  const next = `${before}${markdown}${after}`
  const cursor = normalized.from + markdown.length
  return { text: next, selection: { from: cursor, to: cursor } }
}
