import { describe, expect, it } from 'vitest'

import {
  TABLE_HEADER_FIRST,
  TABLE_TEMPLATE,
  bold,
  bulletList,
  clampSelection,
  heading1,
  heading2,
  heading3,
  inlineCode,
  insertImage,
  insertTable,
  italic,
  numberedList,
  strikethrough,
  type TextSelection,
  type ToolbarTransform,
} from '../src/lib/mdToolbar'

interface TransformCase {
  name: string
  transform: ToolbarTransform
  input: string
  selection: TextSelection
  expectedText: string
  expectedSelection: TextSelection
}

function selectionSlice(text: string, selection: TextSelection): string {
  return text.slice(selection.from, selection.to)
}

describe('mdToolbar inline transforms', () => {
  const markerCases: Array<{
    marker: string
    transform: ToolbarTransform
    label: string
  }> = [
    { marker: '**', transform: bold, label: 'bold' },
    { marker: '*', transform: italic, label: 'italic' },
    { marker: '~~', transform: strikethrough, label: 'strikethrough' },
  ]

  const cases: Array<TransformCase & { marker: string }> = []
  for (const { marker, transform, label } of markerCases) {
    const size = marker.length
    cases.push(
      {
        name: `${label}: empty selection in empty text`,
        transform,
        marker,
        input: '',
        selection: { from: 0, to: 0 },
        expectedText: `${marker}${marker}`,
        expectedSelection: { from: size, to: size },
      },
      {
        name: `${label}: empty selection in the middle of text`,
        transform,
        marker,
        input: 'ab',
        selection: { from: 1, to: 1 },
        expectedText: `a${marker}${marker}b`,
        expectedSelection: { from: 1 + size, to: 1 + size },
      },
      {
        name: `${label}: nonempty selection`,
        transform,
        marker,
        input: 'hello',
        selection: { from: 0, to: 5 },
        expectedText: `${marker}hello${marker}`,
        expectedSelection: { from: size, to: size + 5 },
      },
      {
        name: `${label}: nonempty selection inside surrounding text`,
        transform,
        marker,
        input: 'a hello b',
        selection: { from: 2, to: 7 },
        expectedText: `a ${marker}hello${marker} b`,
        expectedSelection: { from: 2 + size, to: 2 + size + 5 },
      },
    )
  }

  it.each(cases)('$name', (testCase) => {
    const result = testCase.transform(
      testCase.input,
      testCase.selection,
    )
    expect(result.text).toBe(testCase.expectedText)
    expect(result.selection).toEqual(testCase.expectedSelection)
    expect(selectionSlice(result.text, result.selection)).toBe(
      selectionSlice(testCase.input, testCase.selection),
    )
  })
})

describe('inlineCode', () => {
  const cases: TransformCase[] = [
    {
      name: 'empty selection in empty text',
      transform: inlineCode,
      input: '',
      selection: { from: 0, to: 0 },
      expectedText: '``',
      expectedSelection: { from: 1, to: 1 },
    },
    {
      name: 'empty selection in the middle of text',
      transform: inlineCode,
      input: 'ab',
      selection: { from: 1, to: 1 },
      expectedText: 'a``b',
      expectedSelection: { from: 2, to: 2 },
    },
    {
      name: 'plain nonempty selection',
      transform: inlineCode,
      input: 'abc',
      selection: { from: 1, to: 2 },
      expectedText: 'a`b`c',
      expectedSelection: { from: 2, to: 3 },
    },
    {
      name: 'selection containing a backtick uses a longer fence',
      transform: inlineCode,
      input: 'a`b',
      selection: { from: 0, to: 3 },
      expectedText: '``a`b``',
      expectedSelection: { from: 2, to: 5 },
    },
    {
      name: 'selection starting and ending with backticks is space padded',
      transform: inlineCode,
      input: '`x`',
      selection: { from: 0, to: 3 },
      expectedText: '`` `x` ``',
      expectedSelection: { from: 3, to: 6 },
    },
    {
      name: 'selection containing a double backtick run uses three backticks',
      transform: inlineCode,
      input: 'a ``b`` c',
      selection: { from: 0, to: 9 },
      expectedText: '```a ``b`` c```',
      expectedSelection: { from: 3, to: 12 },
    },
    {
      name: 'selection consisting of backticks only is safely padded',
      transform: inlineCode,
      input: 'prefix `` suffix',
      selection: { from: 7, to: 9 },
      expectedText: 'prefix ``` `` ``` suffix',
      expectedSelection: { from: 11, to: 13 },
    },
  ]

  it.each(cases)('$name', (testCase) => {
    const result = testCase.transform(testCase.input, testCase.selection)
    expect(result.text).toBe(testCase.expectedText)
    expect(result.selection).toEqual(testCase.expectedSelection)
    expect(selectionSlice(result.text, result.selection)).toBe(
      selectionSlice(testCase.input, testCase.selection),
    )
  })
})

describe('headings', () => {
  const cases: TransformCase[] = [
    {
      name: 'H1 empty selection on empty text',
      transform: heading1,
      input: '',
      selection: { from: 0, to: 0 },
      expectedText: '# ',
      expectedSelection: { from: 2, to: 2 },
    },
    {
      name: 'H2 empty selection in the middle of a line preserves offset',
      transform: heading2,
      input: 'Привет',
      selection: { from: 2, to: 2 },
      expectedText: '## Привет',
      expectedSelection: { from: 5, to: 5 },
    },
    {
      name: 'H3 empty selection at line start moves after marker',
      transform: heading3,
      input: 'line',
      selection: { from: 0, to: 0 },
      expectedText: '### line',
      expectedSelection: { from: 4, to: 4 },
    },
    {
      name: 'H2 changes an existing H1',
      transform: heading2,
      input: '# Title',
      selection: { from: 2, to: 7 },
      expectedText: '## Title',
      expectedSelection: { from: 3, to: 8 },
    },
    {
      name: 'H1 partial line selection applies to the whole line and preserves selected text',
      transform: heading1,
      input: 'hello world',
      selection: { from: 0, to: 5 },
      expectedText: '# hello world',
      expectedSelection: { from: 2, to: 7 },
    },
    {
      name: 'H2 toggles off an existing H2',
      transform: heading2,
      input: '## Title',
      selection: { from: 3, to: 8 },
      expectedText: 'Title',
      expectedSelection: { from: 0, to: 5 },
    },
    {
      name: 'H2 toggles off an existing H2 with a caret at line start',
      transform: heading2,
      input: '## Title',
      selection: { from: 0, to: 0 },
      expectedText: 'Title',
      expectedSelection: { from: 0, to: 0 },
    },
    {
      name: 'H3 preserves leading indentation',
      transform: heading3,
      input: '  ## item',
      selection: { from: 5, to: 9 },
      expectedText: '  ### item',
      expectedSelection: { from: 6, to: 10 },
    },
    {
      name: 'H2 selection spanning partial lines and a blank line updates both content lines',
      transform: heading2,
      input: 'one\n\ntwo',
      selection: { from: 0, to: 8 },
      expectedText: '## one\n\n## two',
      expectedSelection: { from: 3, to: 14 },
    },
    {
      name: 'H1 selection ending after a newline does not touch the next line',
      transform: heading1,
      input: 'a\nb',
      selection: { from: 0, to: 2 },
      expectedText: '# a\nb',
      expectedSelection: { from: 2, to: 4 },
    },
  ]

  it.each(cases)('$name', (testCase) => {
    const result = testCase.transform(testCase.input, testCase.selection)
    expect(result.text).toBe(testCase.expectedText)
    expect(result.selection).toEqual(testCase.expectedSelection)
  })
})

describe('bulletList', () => {
  const cases: TransformCase[] = [
    {
      name: 'empty selection on empty text adds a bullet marker',
      transform: bulletList,
      input: '',
      selection: { from: 0, to: 0 },
      expectedText: '- ',
      expectedSelection: { from: 2, to: 2 },
    },
    {
      name: 'empty selection in the middle of a line preserves offset',
      transform: bulletList,
      input: 'hello',
      selection: { from: 2, to: 2 },
      expectedText: '- hello',
      expectedSelection: { from: 4, to: 4 },
    },
    {
      name: 'nonempty partial selection applies to the line',
      transform: bulletList,
      input: 'hello',
      selection: { from: 0, to: 5 },
      expectedText: '- hello',
      expectedSelection: { from: 2, to: 7 },
    },
    {
      name: 'toggles off an existing bullet list',
      transform: bulletList,
      input: '- item',
      selection: { from: 2, to: 6 },
      expectedText: 'item',
      expectedSelection: { from: 0, to: 4 },
    },
    {
      name: 'toggles off multiple existing bullet lines',
      transform: bulletList,
      input: '- a\n- b',
      selection: { from: 0, to: 7 },
      expectedText: 'a\nb',
      expectedSelection: { from: 0, to: 3 },
    },
    {
      name: 'converts mixed ordered, plain and bullet lines to a bullet list',
      transform: bulletList,
      input: '1. a\nb\n- c',
      selection: { from: 0, to: 10 },
      expectedText: '- a\n- b\n- c',
      expectedSelection: { from: 2, to: 11 },
    },
    {
      name: 'selection spanning partial lines updates whole touched lines',
      transform: bulletList,
      input: 'alpha\nbeta',
      selection: { from: 2, to: 7 },
      expectedText: '- alpha\n- beta',
      expectedSelection: { from: 4, to: 11 },
    },
    {
      name: 'selection including a trailing newline stops at that line',
      transform: bulletList,
      input: 'a\nb',
      selection: { from: 0, to: 2 },
      expectedText: '- a\nb',
      expectedSelection: { from: 2, to: 4 },
    },
  ]

  it.each(cases)('$name', (testCase) => {
    const result = testCase.transform(testCase.input, testCase.selection)
    expect(result.text).toBe(testCase.expectedText)
    expect(result.selection).toEqual(testCase.expectedSelection)
  })
})

describe('numberedList', () => {
  const cases: TransformCase[] = [
    {
      name: 'empty selection on empty text adds the first number',
      transform: numberedList,
      input: '',
      selection: { from: 0, to: 0 },
      expectedText: '1. ',
      expectedSelection: { from: 3, to: 3 },
    },
    {
      name: 'empty selection in the middle of a line preserves offset',
      transform: numberedList,
      input: 'hello',
      selection: { from: 2, to: 2 },
      expectedText: '1. hello',
      expectedSelection: { from: 5, to: 5 },
    },
    {
      name: 'nonempty partial selection applies to the line',
      transform: numberedList,
      input: 'hello',
      selection: { from: 0, to: 5 },
      expectedText: '1. hello',
      expectedSelection: { from: 3, to: 8 },
    },
    {
      name: 'numbers multiple lines sequentially',
      transform: numberedList,
      input: 'a\nb\nc',
      selection: { from: 0, to: 5 },
      expectedText: '1. a\n2. b\n3. c',
      expectedSelection: { from: 3, to: 14 },
    },
    {
      name: 'toggles off an already sequential numbered list',
      transform: numberedList,
      input: '1. a\n2. b',
      selection: { from: 0, to: 9 },
      expectedText: 'a\nb',
      expectedSelection: { from: 0, to: 3 },
    },
    {
      name: 'toggles off a sequential numbered list starting from a custom number',
      transform: numberedList,
      input: '3. a\n4. b',
      selection: { from: 0, to: 9 },
      expectedText: 'a\nb',
      expectedSelection: { from: 0, to: 3 },
    },
    {
      name: 'renumbers a misnumbered numbered list sequentially',
      transform: numberedList,
      input: '1. a\n5. b\n9. c',
      selection: { from: 0, to: 14 },
      expectedText: '1. a\n2. b\n3. c',
      expectedSelection: { from: 0, to: 14 },
    },
    {
      name: 'renumbers with variable marker widths',
      transform: numberedList,
      input: '10. a\n20. b',
      selection: { from: 0, to: 11 },
      expectedText: '1. a\n2. b',
      expectedSelection: { from: 3, to: 9 },
    },
    {
      name: 'converts mixed ordered, plain and bullet lines and renumbers sequentially',
      transform: numberedList,
      input: '3. a\nb\n- c',
      selection: { from: 0, to: 10 },
      expectedText: '1. a\n2. b\n3. c',
      expectedSelection: { from: 3, to: 14 },
    },
    {
      name: 'skips blank lines while numbering and keeps them blank',
      transform: numberedList,
      input: 'a\n\nb',
      selection: { from: 0, to: 4 },
      expectedText: '1. a\n\n2. b',
      expectedSelection: { from: 3, to: 10 },
    },
    {
      name: 'selection spanning partial lines updates whole touched lines',
      transform: numberedList,
      input: 'one\ntwo',
      selection: { from: 1, to: 5 },
      expectedText: '1. one\n2. two',
      expectedSelection: { from: 4, to: 11 },
    },
  ]

  it.each(cases)('$name', (testCase) => {
    const result = testCase.transform(testCase.input, testCase.selection)
    expect(result.text).toBe(testCase.expectedText)
    expect(result.selection).toEqual(testCase.expectedSelection)
  })
})

describe('insertTable', () => {
  it('inserts a table into empty text and selects the first header placeholder', () => {
    const result = insertTable('', { from: 0, to: 0 })
    expect(result.text).toBe(`${TABLE_TEMPLATE}\n`)
    expect(selectionSlice(result.text, result.selection)).toBe(
      TABLE_HEADER_FIRST,
    )
    expect(result.selection).toEqual({ from: 2, to: 11 })
  })

  it('inserts a table at the end of nonempty text with blank-line separation', () => {
    const result = insertTable('hello', { from: 5, to: 5 })
    expect(result.text).toBe(`hello\n\n${TABLE_TEMPLATE}\n`)
    expect(selectionSlice(result.text, result.selection)).toBe(
      TABLE_HEADER_FIRST,
    )
    expect(result.selection).toEqual({ from: 9, to: 18 })
  })

  it('inserts a table at the start of nonempty text with blank-line separation', () => {
    const result = insertTable('hello', { from: 0, to: 0 })
    expect(result.text).toBe(`${TABLE_TEMPLATE}\n\nhello`)
    expect(selectionSlice(result.text, result.selection)).toBe(
      TABLE_HEADER_FIRST,
    )
    expect(result.selection).toEqual({ from: 2, to: 11 })
  })

  it('does not duplicate blank lines when the caret already follows a blank line', () => {
    const result = insertTable('before\n\n', { from: 8, to: 8 })
    expect(result.text).toBe(`before\n\n${TABLE_TEMPLATE}\n`)
    expect(selectionSlice(result.text, result.selection)).toBe(
      TABLE_HEADER_FIRST,
    )
    expect(result.selection).toEqual({ from: 10, to: 19 })
  })

  it('replaces a nonempty selection with the table and keeps block boundaries', () => {
    const result = insertTable('aOLDb', { from: 1, to: 4 })
    expect(result.text).toBe(`a\n\n${TABLE_TEMPLATE}\n\nb`)
    expect(selectionSlice(result.text, result.selection)).toBe(
      TABLE_HEADER_FIRST,
    )
    expect(result.selection).toEqual({ from: 5, to: 14 })
  })

  it('inserts between lines with proper blank-line separation', () => {
    const result = insertTable('a\nb', { from: 2, to: 2 })
    expect(result.text).toBe(`a\n\n${TABLE_TEMPLATE}\n\nb`)
    expect(selectionSlice(result.text, result.selection)).toBe(
      TABLE_HEADER_FIRST,
    )
  })
})

describe('insertImage', () => {
  it('inserts an image at an empty selection and places the cursor after it', () => {
    const markdown = '![pic](https://example.com/a.png)'
    const result = insertImage('', { from: 0, to: 0 }, 'https://example.com/a.png', 'pic')
    expect(result.text).toBe(markdown)
    expect(result.selection).toEqual({
      from: markdown.length,
      to: markdown.length,
    })
  })

  it('inserts an image in the middle of text', () => {
    const markdown = '![alt](https://example.com/a.png)'
    const result = insertImage(
      'ab',
      { from: 1, to: 1 },
      'https://example.com/a.png',
      'alt',
    )
    expect(result.text).toBe(`a${markdown}b`)
    expect(result.selection).toEqual({
      from: 1 + markdown.length,
      to: 1 + markdown.length,
    })
  })

  it('replaces a nonempty selection with the image', () => {
    const markdown = '![](https://example.com/a.png)'
    const result = insertImage(
      'hello',
      { from: 1, to: 4 },
      'https://example.com/a.png',
    )
    expect(result.text).toBe(`h${markdown}o`)
    expect(result.selection).toEqual({
      from: 1 + markdown.length,
      to: 1 + markdown.length,
    })
  })

  it('escapes markdown characters in alt text', () => {
    const result = insertImage(
      '',
      { from: 0, to: 0 },
      'https://example.com/a.png',
      'a]b[c\\d',
    )
    expect(result.text).toBe('![a\\]b\\[c\\\\d](https://example.com/a.png)')
  })

  it('wraps URLs with spaces or parentheses in angle brackets', () => {
    const result = insertImage(
      '',
      { from: 0, to: 0 },
      'https://example.com/a b(1).png',
      'alt',
    )
    expect(result.text).toBe(
      '![alt](<https://example.com/a%20b(1).png>)',
    )
  })

  it.each([
    ['empty URL', ''],
    ['whitespace URL', '   '],
  ])('is a no-op for %s', (_label, url) => {
    const input = 'hello world'
    const selection = { from: 2, to: 5 }
    const result = insertImage(input, selection, url, 'alt')
    expect(result.text).toBe(input)
    expect(result.selection).toEqual(selection)
  })
})

describe('clampSelection', () => {
  it('clamps out-of-range and reversed UTF-16 offsets', () => {
    expect(clampSelection('abc', { from: -3, to: 99 })).toEqual({
      from: 0,
      to: 3,
    })
    expect(clampSelection('abc', { from: 3, to: 1 })).toEqual({
      from: 1,
      to: 3,
    })
    expect(clampSelection('abc', { from: Number.NaN, to: 2 })).toEqual({
      from: 0,
      to: 2,
    })
  })
})
