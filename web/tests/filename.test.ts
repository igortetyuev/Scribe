import { describe, expect, it } from 'vitest'

import {
  FILENAME_EXTENSION,
  MAX_FILENAME_LENGTH,
  suggestFilename,
} from '../src/lib/filename'

const fixedDate = new Date(2026, 0, 15, 12, 0, 0)

describe('suggestFilename', () => {
  it('prefers the document title over heading and content', () => {
    expect(suggestFilename('Мой отчёт', '# Заголовок\n\nтекст', fixedDate)).toBe(
      'Мой отчёт.md',
    )
    expect(suggestFilename('  Отчёт  ', 'текст', fixedDate)).toBe('Отчёт.md')
  })

  it('falls back to the first markdown heading when title is empty', () => {
    expect(suggestFilename('', '# Заголовок', fixedDate)).toBe('Заголовок.md')
    expect(suggestFilename(null, '# Заголовок', fixedDate)).toBe('Заголовок.md')
    expect(
      suggestFilename(
        '   ',
        'Вступление\n\n## Раздел второй ##\n\nТекст',
        fixedDate,
      ),
    ).toBe('Раздел второй.md')
    expect(suggestFilename(null, 'Первый абзац\n\nЗаголовок\n====\n', fixedDate)).toBe(
      'Заголовок.md',
    )
  })

  it('uses the first six words when there is no title or heading', () => {
    expect(
      suggestFilename(
        null,
        'один два три четыре пять шесть семь восемь',
        fixedDate,
      ),
    ).toBe('один два три четыре пять шесть.md')
  })

  it('falls back to the date for empty content', () => {
    expect(suggestFilename(null, '', fixedDate)).toBe('2026-01-15.md')
    expect(suggestFilename(null, '   \n\t  ', fixedDate)).toBe('2026-01-15.md')
    expect(suggestFilename({ markdown: '', date: fixedDate })).toBe('2026-01-15.md')
  })

  it('sanitizes forbidden filename characters', () => {
    expect(suggestFilename('a/b:c*d?e"f<g>h|i\\j', '', fixedDate)).toBe(
      'a b c d e f g h i j.md',
    )
    expect(
      suggestFilename(null, '# a/b:c*d?e"f<g>h|i\\j', fixedDate),
    ).toBe('a b c d e f g h i j.md')
  })

  it('sanitizes control characters', () => {
    expect(
      suggestFilename('a\u0000b\u0007c\u007fd\u0085e', '', fixedDate),
    ).toBe('a b c d e.md')
  })

  it('caps the filename at 80 characters including the suffix', () => {
    const result = suggestFilename('x'.repeat(200), '', fixedDate)
    expect(result).toHaveLength(MAX_FILENAME_LENGTH)
    expect(result.endsWith(FILENAME_EXTENSION)).toBe(true)
    expect(result.slice(0, -FILENAME_EXTENSION.length)).toBe('x'.repeat(77))
  })

  it('ensures a single lowercase .md suffix', () => {
    expect(suggestFilename('Заметки', '', fixedDate)).toBe('Заметки.md')
    expect(suggestFilename('Заметки.md', '', fixedDate)).toBe('Заметки.md')
    expect(suggestFilename('Заметки.MD', '', fixedDate)).toBe('Заметки.md')
    expect(suggestFilename('  .md  ', '', fixedDate)).toBe('2026-01-15.md')
  })

  it('supports the options object and content alias', () => {
    expect(
      suggestFilename({ title: 'Отчёт', content: '# Другой', date: fixedDate }),
    ).toBe('Отчёт.md')
    expect(suggestFilename({ content: '# Заголовок', date: fixedDate })).toBe(
      'Заголовок.md',
    )
  })
})
