import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import {
  ApiError,
  createEditLease as createEditLeaseApi,
  deleteEditLease as deleteEditLeaseApi,
} from '../src/api'
import { openEditLease } from '../src/lib/editLease'
import type { LeaseOut } from '../src/types'

vi.mock('../src/api', async (importOriginal) => {
  const actual = await importOriginal<typeof import('../src/api')>()
  return {
    ...actual,
    createEditLease: vi.fn(),
    deleteEditLease: vi.fn(),
  }
})

const createLeaseMock = vi.mocked(createEditLeaseApi)
const deleteLeaseMock = vi.mocked(deleteEditLeaseApi)

function makeLease(documentId: number, leaseToken: string): LeaseOut {
  return {
    document_id: documentId,
    active: true,
    ttl_seconds: 30,
    lease_token: leaseToken,
  }
}

function notActiveError(): ApiError {
  return new ApiError(409, 'edit_lease_not_active', 'edit_lease_not_active')
}

interface Deferred<T> {
  promise: Promise<T>
  resolve: (value: T) => void
  reject: (reason?: unknown) => void
}

function deferred<T>(): Deferred<T> {
  let resolve!: (value: T) => void
  let reject!: (reason?: unknown) => void
  const promise = new Promise<T>((res, rej) => {
    resolve = res
    reject = rej
  })
  return { promise, resolve, reject }
}

async function flush(): Promise<void> {
  for (let index = 0; index < 20; index += 1) {
    await Promise.resolve()
  }
}

async function advance(ms: number): Promise<void> {
  await vi.advanceTimersByTimeAsync(ms)
  await flush()
}

let nextToken = 0

function issueToken(documentId: number): string {
  nextToken += 1
  return `lease-token-${documentId}-${nextToken}`
}

beforeEach(() => {
  vi.useFakeTimers()
  nextToken = 0
  createLeaseMock.mockReset()
  deleteLeaseMock.mockReset()
  createLeaseMock.mockImplementation(
    async (documentId: number, leaseToken?: string) => {
      if (leaseToken === undefined) {
        return makeLease(documentId, issueToken(documentId))
      }
      return makeLease(documentId, leaseToken)
    },
  )
  deleteLeaseMock.mockResolvedValue(undefined)
})

afterEach(() => {
  vi.useRealTimers()
  vi.clearAllMocks()
})

describe('openEditLease token lifecycle', () => {
  it('acquires tokenless, heartbeats with the stored token, and releases once', async () => {
    const activity: boolean[] = []
    const controller = openEditLease(1, {
      heartbeatMs: 1000,
      onActiveChange: (active) => activity.push(active),
    })

    await advance(0)
    expect(createLeaseMock).toHaveBeenCalledTimes(1)
    expect(createLeaseMock).toHaveBeenNthCalledWith(1, 1)
    expect(controller.isActive()).toBe(true)
    expect(activity).toEqual([true])

    await advance(1000)
    expect(createLeaseMock).toHaveBeenCalledTimes(2)
    expect(createLeaseMock).toHaveBeenNthCalledWith(2, 1, 'lease-token-1-1')
    expect(deleteLeaseMock).not.toHaveBeenCalled()

    await controller.release()
    expect(deleteLeaseMock).toHaveBeenCalledTimes(1)
    expect(deleteLeaseMock).toHaveBeenCalledWith(1, 'lease-token-1-1')
    expect(controller.isActive()).toBe(false)
    expect(activity).toEqual([true, false])

    await controller.release()
    expect(deleteLeaseMock).toHaveBeenCalledTimes(1)

    await advance(5000)
    expect(createLeaseMock).toHaveBeenCalledTimes(2)
  })

  it('keeps two controllers on distinct tokens and releases only one hold', async () => {
    const first = openEditLease(2, { heartbeatMs: 1000 })
    const second = openEditLease(2, { heartbeatMs: 1000 })

    await advance(0)
    expect(first.isActive()).toBe(true)
    expect(second.isActive()).toBe(true)
    expect(createLeaseMock).toHaveBeenCalledTimes(2)

    await advance(1000)
    expect(createLeaseMock).toHaveBeenCalledWith(2, 'lease-token-2-1')
    expect(createLeaseMock).toHaveBeenCalledWith(2, 'lease-token-2-2')

    await first.release()
    expect(deleteLeaseMock).toHaveBeenCalledTimes(1)
    expect(deleteLeaseMock).toHaveBeenCalledWith(2, 'lease-token-2-1')
    expect(first.isActive()).toBe(false)
    expect(second.isActive()).toBe(true)

    await advance(1000)
    expect(deleteLeaseMock).toHaveBeenCalledTimes(1)
    expect(createLeaseMock).toHaveBeenCalledWith(2, 'lease-token-2-2')

    await second.release()
    expect(deleteLeaseMock).toHaveBeenCalledWith(2, 'lease-token-2-2')
    expect(deleteLeaseMock).toHaveBeenCalledTimes(2)
    expect(second.isActive()).toBe(false)
  })

  it('reacquires once after a heartbeat edit_lease_not_active response', async () => {
    let calls = 0
    const errors: string[] = []
    createLeaseMock.mockImplementation(
      async (documentId: number, leaseToken?: string) => {
        calls += 1
        if (calls === 1) {
          return makeLease(documentId, 'token-a')
        }
        if (calls === 2) {
          throw notActiveError()
        }
        if (calls === 3) {
          return makeLease(documentId, 'token-b')
        }
        return makeLease(documentId, leaseToken ?? 'unexpected')
      },
    )
    const controller = openEditLease(3, {
      heartbeatMs: 1000,
      onError: (message) => errors.push(message),
    })

    await advance(0)
    expect(controller.isActive()).toBe(true)

    await advance(1000)
    expect(calls).toBe(3)
    expect(createLeaseMock).toHaveBeenNthCalledWith(3, 3)
    expect(controller.isActive()).toBe(true)
    expect(errors).toEqual([])

    await advance(1000)
    expect(calls).toBe(4)
    expect(createLeaseMock).toHaveBeenNthCalledWith(4, 3, 'token-b')

    await controller.release()
    expect(deleteLeaseMock).toHaveBeenCalledWith(3, 'token-b')
  })

  it('does not reacquire after release while a heartbeat 409 is in flight', async () => {
    const heartbeat = deferred<LeaseOut>()
    createLeaseMock.mockImplementation(
      async (documentId: number, leaseToken?: string) => {
        if (leaseToken === undefined) {
          return makeLease(documentId, 'token-a')
        }
        return heartbeat.promise
      },
    )
    const controller = openEditLease(4, { heartbeatMs: 1000 })

    await advance(0)
    await advance(1000)
    expect(createLeaseMock).toHaveBeenCalledTimes(2)

    const releasePromise = controller.release()
    heartbeat.reject(notActiveError())
    await flush()
    await releasePromise

    expect(createLeaseMock).toHaveBeenCalledTimes(2)
    expect(deleteLeaseMock).toHaveBeenCalledTimes(1)
    expect(deleteLeaseMock).toHaveBeenCalledWith(4, 'token-a')
    expect(controller.isActive()).toBe(false)
  })

  it('releases the latest token when release races a heartbeat response', async () => {
    const heartbeat = deferred<LeaseOut>()
    createLeaseMock.mockImplementation(
      async (documentId: number, leaseToken?: string) => {
        if (leaseToken === undefined) {
          return makeLease(documentId, 'token-a')
        }
        return heartbeat.promise
      },
    )
    const controller = openEditLease(5, { heartbeatMs: 1000 })

    await advance(0)
    await advance(1000)
    expect(createLeaseMock).toHaveBeenCalledWith(5, 'token-a')

    const releasePromise = controller.release()
    heartbeat.resolve(makeLease(5, 'token-rotated'))
    await flush()
    await releasePromise

    expect(createLeaseMock).toHaveBeenCalledTimes(2)
    expect(deleteLeaseMock).toHaveBeenCalledTimes(1)
    expect(deleteLeaseMock).toHaveBeenCalledWith(5, 'token-rotated')
    expect(controller.isActive()).toBe(false)
  })

  it('releases a token reacquired while release is queued behind the heartbeat', async () => {
    const reacquire = deferred<LeaseOut>()
    let calls = 0
    createLeaseMock.mockImplementation(
      async (documentId: number, leaseToken?: string) => {
        calls += 1
        if (calls === 1) {
          return makeLease(documentId, 'token-a')
        }
        if (calls === 2) {
          throw notActiveError()
        }
        if (calls === 3) {
          return reacquire.promise
        }
        return makeLease(documentId, leaseToken ?? 'unexpected')
      },
    )
    const controller = openEditLease(6, { heartbeatMs: 1000 })

    await advance(0)
    await advance(1000)
    expect(calls).toBe(3)

    const releasePromise = controller.release()
    reacquire.resolve(makeLease(6, 'token-b'))
    await flush()
    await releasePromise

    expect(calls).toBe(3)
    expect(deleteLeaseMock).toHaveBeenCalledTimes(1)
    expect(deleteLeaseMock).toHaveBeenCalledWith(6, 'token-b')
    expect(controller.isActive()).toBe(false)
  })

  it('stops after a single failed reacquire and reports a safe error', async () => {
    const errors: string[] = []
    let calls = 0
    createLeaseMock.mockImplementation(async (documentId: number) => {
      calls += 1
      if (calls === 1) {
        return makeLease(documentId, 'token-secret-a')
      }
      if (calls === 2) {
        throw notActiveError()
      }
      throw new ApiError(409, 'too_many_edit_leases', 'too_many_edit_leases')
    })
    const controller = openEditLease(7, {
      heartbeatMs: 1000,
      onError: (message) => errors.push(message),
    })

    await advance(0)
    await advance(1000)

    expect(calls).toBe(3)
    expect(controller.isActive()).toBe(false)
    expect(errors).toHaveLength(1)
    expect(errors[0]).toMatch(/[а-яА-Я]/)
    expect(errors[0]).not.toContain('too_many_edit_leases')
    expect(errors[0]).not.toContain('token-secret-a')
  })

  it('deletes a lease acquired after an early release before closing', async () => {
    const acquire = deferred<LeaseOut>()
    createLeaseMock.mockImplementation(() => acquire.promise)
    const controller = openEditLease(8, { heartbeatMs: 1000 })

    await flush()
    expect(createLeaseMock).toHaveBeenCalledTimes(1)
    const releasePromise = controller.release()
    acquire.resolve(makeLease(8, 'token-early-release'))
    await flush()
    await releasePromise

    expect(deleteLeaseMock).toHaveBeenCalledTimes(1)
    expect(deleteLeaseMock).toHaveBeenCalledWith(8, 'token-early-release')
    expect(controller.isActive()).toBe(false)
    await advance(5000)
    expect(createLeaseMock).toHaveBeenCalledTimes(1)
  })

  it('does not call release when initial acquire failed', async () => {
    const errors: string[] = []
    createLeaseMock.mockRejectedValue(
      new ApiError(409, 'too_many_edit_leases', 'too_many_edit_leases'),
    )
    const controller = openEditLease(9, {
      heartbeatMs: 1000,
      onError: (message) => errors.push(message),
    })

    await advance(0)
    expect(controller.isActive()).toBe(false)
    expect(errors).toHaveLength(1)
    expect(errors[0]).toMatch(/[а-яА-Я]/)
    await controller.release()
    expect(deleteLeaseMock).not.toHaveBeenCalled()
    await advance(5000)
    expect(createLeaseMock).toHaveBeenCalledTimes(1)
  })
})
