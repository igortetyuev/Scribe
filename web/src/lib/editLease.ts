import {
  createEditLease as createEditLeaseApi,
  deleteEditLease as deleteEditLeaseApi,
  describeApiError,
} from '../api'

export const EDIT_LEASE_HEARTBEAT_MS = 10_000

export interface EditLeaseOptions {
  heartbeatMs?: number
  onError?: (message: string) => void
  onActiveChange?: (active: boolean) => void
}

export interface EditLeaseController {
  readonly documentId: number
  isActive(): boolean
  release(): Promise<void>
}

const leaseQueues = new Map<number, Promise<void>>()

function enqueue(documentId: number, task: () => Promise<void>): Promise<void> {
  const previous = leaseQueues.get(documentId) ?? Promise.resolve()
  const next = previous.catch(() => undefined).then(task)
  const settled = next.catch(() => undefined)
  leaseQueues.set(documentId, settled)
  void settled.then(() => {
    if (leaseQueues.get(documentId) === settled) {
      leaseQueues.delete(documentId)
    }
  })
  return next
}

export function openEditLease(
  documentId: number,
  options: EditLeaseOptions = {},
): EditLeaseController {
  const heartbeatMs =
    options.heartbeatMs !== undefined && options.heartbeatMs > 0
      ? options.heartbeatMs
      : EDIT_LEASE_HEARTBEAT_MS
  let released = false
  let active = false
  let timer: ReturnType<typeof setInterval> | null = null
  let heartbeatPending = false
  let heartbeatErrorShown = false

  function notifyError(message: string): void {
    try {
      options.onError?.(message)
    } catch {
      // UI callbacks must not break lease cleanup.
    }
  }

  function setActive(value: boolean): void {
    if (active === value) {
      return
    }
    active = value
    try {
      options.onActiveChange?.(value)
    } catch {
      // Ignore callback failures.
    }
  }

  function clearTimer(): void {
    if (timer !== null) {
      clearInterval(timer)
      timer = null
    }
  }

  function startHeartbeat(): void {
    clearTimer()
    if (released) {
      return
    }
    timer = setInterval(() => {
      if (released || heartbeatPending) {
        return
      }
      heartbeatPending = true
      void enqueue(documentId, async () => {
        if (released) {
          return
        }
        await createEditLeaseApi(documentId)
      }).then(
        () => {
          heartbeatPending = false
          if (released) {
            return
          }
          setActive(true)
          heartbeatErrorShown = false
        },
        (err: unknown) => {
          heartbeatPending = false
          if (released) {
            return
          }
          setActive(false)
          if (!heartbeatErrorShown) {
            heartbeatErrorShown = true
            notifyError(
              `Не удалось продлить блокировку редактирования: ${describeApiError(err)}`,
            )
          }
        },
      )
    }, heartbeatMs)
  }

  void enqueue(documentId, async () => {
    await createEditLeaseApi(documentId)
  }).then(
    () => {
      if (released) {
        return
      }
      setActive(true)
      startHeartbeat()
    },
    (err: unknown) => {
      if (released) {
        return
      }
      setActive(false)
      notifyError(
        `Не удалось получить блокировку редактирования: ${describeApiError(err)}`,
      )
    },
  )

  return {
    documentId,
    isActive(): boolean {
      return active && !released
    },
    release(): Promise<void> {
      if (released) {
        return Promise.resolve()
      }
      released = true
      clearTimer()
      setActive(false)
      return enqueue(documentId, async () => {
        await deleteEditLeaseApi(documentId)
      }).catch(() => undefined)
    },
  }
}
