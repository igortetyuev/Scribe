import {
  forwardRef,
  useEffect,
  useImperativeHandle,
  useRef,
} from 'react'
import { defaultKeymap, history, historyKeymap } from '@codemirror/commands'
import { markdown } from '@codemirror/lang-markdown'
import {
  defaultHighlightStyle,
  syntaxHighlighting,
} from '@codemirror/language'
import { Compartment, EditorState, Prec } from '@codemirror/state'
import {
  EditorView,
  keymap,
  placeholder as placeholderExtension,
} from '@codemirror/view'

import {
  clampSelection,
  type TextSelection,
  type ToolbarTransform,
} from '../lib/mdToolbar'

export interface MdEditorHandle {
  focus(): void
  getValue(): string
  getSelection(): TextSelection
  setSelection(selection: TextSelection): void
  applyTransform(transform: ToolbarTransform): void
}

export interface MdEditorProps {
  value: string
  onChange: (value: string) => void
  onSelectionChange?: (selection: TextSelection) => void
  readOnly?: boolean
  autoFocus?: boolean
  placeholder?: string
  ariaLabel?: string
  onSave?: () => void
  onCancel?: () => void
  className?: string
}

export const MdEditor = forwardRef<MdEditorHandle, MdEditorProps>(
  function MdEditor(
    {
      value,
      onChange,
      onSelectionChange,
      readOnly = false,
      autoFocus = false,
      placeholder = '',
      ariaLabel = 'Редактор markdown',
      onSave,
      onCancel,
      className,
    },
    ref,
  ) {
    const hostRef = useRef<HTMLDivElement | null>(null)
    const viewRef = useRef<EditorView | null>(null)
    const lastValueRef = useRef(value)
    const onChangeRef = useRef(onChange)
    const onSelectionChangeRef = useRef(onSelectionChange)
    const onSaveRef = useRef(onSave)
    const onCancelRef = useRef(onCancel)
    const readOnlyRef = useRef(readOnly)
    const placeholderRef = useRef(placeholder)
    const autoFocusRef = useRef(autoFocus)
    const readOnlyCompartmentRef = useRef<Compartment | null>(null)
    const placeholderCompartmentRef = useRef<Compartment | null>(null)

    onChangeRef.current = onChange
    onSelectionChangeRef.current = onSelectionChange
    onSaveRef.current = onSave
    onCancelRef.current = onCancel
    readOnlyRef.current = readOnly
    placeholderRef.current = placeholder
    autoFocusRef.current = autoFocus

    useEffect(() => {
      const host = hostRef.current
      if (!host) {
        return
      }
      const readOnlyCompartment = new Compartment()
      const placeholderCompartment = new Compartment()
      readOnlyCompartmentRef.current = readOnlyCompartment
      placeholderCompartmentRef.current = placeholderCompartment
      lastValueRef.current = value

      const updateListener = EditorView.updateListener.of((update) => {
        if (update.docChanged) {
          const nextValue = update.state.doc.toString()
          if (nextValue !== lastValueRef.current) {
            lastValueRef.current = nextValue
            onChangeRef.current(nextValue)
          }
        }
        if (update.docChanged || update.selectionSet) {
          const main = update.state.selection.main
          onSelectionChangeRef.current?.({ from: main.from, to: main.to })
        }
      })

      const view = new EditorView({
        parent: host,
        state: EditorState.create({
          doc: value,
          extensions: [
            history(),
            markdown(),
            syntaxHighlighting(defaultHighlightStyle, { fallback: true }),
            EditorView.lineWrapping,
            EditorView.contentAttributes.of({ 'aria-label': ariaLabel }),
            keymap.of([...defaultKeymap, ...historyKeymap]),
            Prec.high(
              keymap.of([
                {
                  key: 'Mod-Enter',
                  run: () => {
                    const handler = onSaveRef.current
                    if (!handler) {
                      return false
                    }
                    handler()
                    return true
                  },
                },
                {
                  key: 'Escape',
                  run: () => {
                    const handler = onCancelRef.current
                    if (!handler) {
                      return false
                    }
                    handler()
                    return true
                  },
                },
              ]),
            ),
            readOnlyCompartment.of([
              EditorState.readOnly.of(readOnlyRef.current),
              EditorView.editable.of(!readOnlyRef.current),
            ]),
            placeholderCompartment.of(
              placeholderRef.current
                ? placeholderExtension(placeholderRef.current)
                : [],
            ),
            updateListener,
          ],
        }),
      })
      viewRef.current = view
      if (autoFocusRef.current) {
        view.focus()
      }
      onSelectionChangeRef.current?.({
        from: view.state.selection.main.from,
        to: view.state.selection.main.to,
      })

      return () => {
        viewRef.current = null
        readOnlyCompartmentRef.current = null
        placeholderCompartmentRef.current = null
        view.destroy()
      }
      // The editor is created once per mounted instance; props are read via refs.
      // eslint-disable-next-line react-hooks/exhaustive-deps
    }, [])

    useEffect(() => {
      const view = viewRef.current
      if (!view) {
        return
      }
      const currentValue = view.state.doc.toString()
      if (currentValue === value) {
        return
      }
      lastValueRef.current = value
      view.dispatch({
        changes: { from: 0, to: currentValue.length, insert: value },
      })
    }, [value])

    useEffect(() => {
      const view = viewRef.current
      const compartment = readOnlyCompartmentRef.current
      if (!view || !compartment) {
        return
      }
      view.dispatch({
        effects: compartment.reconfigure([
          EditorState.readOnly.of(readOnly),
          EditorView.editable.of(!readOnly),
        ]),
      })
    }, [readOnly])

    useEffect(() => {
      const view = viewRef.current
      const compartment = placeholderCompartmentRef.current
      if (!view || !compartment) {
        return
      }
      view.dispatch({
        effects: compartment.reconfigure(
          placeholder ? placeholderExtension(placeholder) : [],
        ),
      })
    }, [placeholder])

    useImperativeHandle(
      ref,
      () => ({
        focus(): void {
          viewRef.current?.focus()
        },
        getValue(): string {
          return viewRef.current?.state.doc.toString() ?? lastValueRef.current
        },
        getSelection(): TextSelection {
          const view = viewRef.current
          if (!view) {
            return { from: 0, to: 0 }
          }
          const main = view.state.selection.main
          return { from: main.from, to: main.to }
        },
        setSelection(selection: TextSelection): void {
          const view = viewRef.current
          if (!view) {
            return
          }
          const normalized = clampSelection(
            view.state.doc.toString(),
            selection,
          )
          view.dispatch({
            selection: { anchor: normalized.from, head: normalized.to },
          })
        },
        applyTransform(transform: ToolbarTransform): void {
          const view = viewRef.current
          if (!view) {
            return
          }
          const currentText = view.state.doc.toString()
          const main = view.state.selection.main
          const result = transform(currentText, {
            from: main.from,
            to: main.to,
          })
          const selection = clampSelection(result.text, result.selection)
          if (result.text === currentText) {
            if (
              selection.from !== main.from ||
              selection.to !== main.to
            ) {
              view.dispatch({
                selection: { anchor: selection.from, head: selection.to },
              })
            }
          } else {
            view.dispatch({
              changes: {
                from: 0,
                to: currentText.length,
                insert: result.text,
              },
              selection: { anchor: selection.from, head: selection.to },
            })
          }
          view.focus()
        },
      }),
      [],
    )

    return (
      <div
        ref={hostRef}
        className={`md-editor${className ? ` ${className}` : ''}`}
      />
    )
  },
)
