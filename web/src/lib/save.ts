import { suggestFilename } from './filename'

interface WritableFileStreamLike {
  write(data: Blob | string): Promise<void>
  close(): Promise<void>
}

interface FileSystemFileHandleLike {
  createWritable(): Promise<WritableFileStreamLike>
}

interface SaveFilePickerOptionsLike {
  suggestedName?: string
  types?: Array<{
    description?: string
    accept: Record<string, string[]>
  }>
}

type ShowSaveFilePickerLike = (
  options?: SaveFilePickerOptionsLike,
) => Promise<FileSystemFileHandleLike>

export type SaveMarkdownResult =
  | { status: 'saved'; filename: string }
  | { status: 'cancelled'; filename: string }
  | { status: 'error'; filename: string; message: string }

function isAbortError(err: unknown): boolean {
  if (
    typeof DOMException !== 'undefined' &&
    err instanceof DOMException &&
    err.name === 'AbortError'
  ) {
    return true
  }
  return (
    typeof err === 'object' &&
    err !== null &&
    'name' in err &&
    (err as { name?: unknown }).name === 'AbortError'
  )
}

function saveErrorMessage(): string {
  return 'Не удалось сохранить файл. Проверьте доступ к файловой системе и повторите попытку.'
}

export async function saveMarkdownFile(
  title: string | null | undefined,
  markdown: string,
): Promise<SaveMarkdownResult> {
  const filename = suggestFilename(title, markdown)
  try {
    if (typeof window !== 'undefined') {
      const picker = (
        window as unknown as { showSaveFilePicker?: ShowSaveFilePickerLike }
      ).showSaveFilePicker
      if (typeof picker === 'function') {
        const handle = await picker.call(window, {
          suggestedName: filename,
          types: [
            {
              description: 'Markdown',
              accept: { 'text/markdown': ['.md'] },
            },
          ],
        })
        const writable = await handle.createWritable()
        const blob = new Blob([markdown], {
          type: 'text/markdown;charset=utf-8',
        })
        await writable.write(blob)
        await writable.close()
        return { status: 'saved', filename }
      }
    }

    if (typeof document === 'undefined' || typeof URL === 'undefined') {
      return { status: 'error', filename, message: saveErrorMessage() }
    }
    const blob = new Blob([markdown], {
      type: 'text/markdown;charset=utf-8',
    })
    const url = URL.createObjectURL(blob)
    const anchor = document.createElement('a')
    anchor.href = url
    anchor.download = filename
    anchor.rel = 'noopener'
    anchor.style.display = 'none'
    if (document.body) {
      document.body.appendChild(anchor)
    }
    anchor.click()
    anchor.remove()
    globalThis.setTimeout(() => {
      URL.revokeObjectURL(url)
    }, 0)
    return { status: 'saved', filename }
  } catch (err) {
    if (isAbortError(err)) {
      return { status: 'cancelled', filename }
    }
    return { status: 'error', filename, message: saveErrorMessage() }
  }
}
