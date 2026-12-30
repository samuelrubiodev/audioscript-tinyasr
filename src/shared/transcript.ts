import { type TranscriptSegment, type TranslationProgressEvent, TranslationState } from './types'

const INDEX_THRESHOLD = 8

export interface SegmentStreamCursor {
  sessionId: string
  generationId: number
  seq: number
}

export interface TranslationProgressGuard {
  activeSessionId: string | null
  retiredSessions: Set<string>
  cursors: Map<string, SegmentStreamCursor>
}

export function createProgressGuard(): TranslationProgressGuard {
  return {
    activeSessionId: null,
    retiredSessions: new Set(),
    cursors: new Map(),
  }
}

export function resetProgressGuard(guard: TranslationProgressGuard, nextSessionId: string | null = null): void {
  if (guard.activeSessionId && guard.activeSessionId !== nextSessionId) {
    guard.retiredSessions.add(guard.activeSessionId)
  }
  guard.activeSessionId = nextSessionId
  guard.cursors.clear()
}

export function setActiveProgressSession(guard: TranslationProgressGuard, sessionId: string | null): void {
  if (guard.activeSessionId && sessionId && guard.activeSessionId !== sessionId) {
    guard.retiredSessions.add(guard.activeSessionId)
    guard.cursors.clear()
  }
  if (sessionId) {
    guard.retiredSessions.delete(sessionId)
  }
  guard.activeSessionId = sessionId
}

/**
 * Applies a progressive translation update to the matching existing segment in place.
 * Never creates new segments, rejects stale/out-of-order/previous-session events,
 * and never overwrites authoritative Done/Failed state from TranscriptStore.
 */
export function applyTranslationProgress(
  prev: TranscriptSegment[],
  event: TranslationProgressEvent,
  guard: TranslationProgressGuard,
): TranscriptSegment[] {
  if (guard.retiredSessions.has(event.sessionId)) {
    return prev
  }
  if (guard.activeSessionId !== null && event.sessionId !== guard.activeSessionId) {
    return prev
  }
  if (guard.activeSessionId === null) {
    guard.activeSessionId = event.sessionId
  }

  const cursor = guard.cursors.get(event.segmentId)
  if (cursor) {
    if (event.generationId < cursor.generationId) {
      return prev
    }
    if (event.generationId === cursor.generationId && event.seq <= cursor.seq) {
      return prev
    }
  }

  let at = -1
  for (let i = prev.length - 1; i >= 0; i--) {
    if (prev[i].id === event.segmentId) {
      at = i
      break
    }
  }
  if (at === -1) {
    return prev
  }

  const current = prev[at]
  if (current.translationState === TranslationState.Done || current.translationState === TranslationState.Failed) {
    return prev
  }

  guard.cursors.set(event.segmentId, {
    sessionId: event.sessionId,
    generationId: event.generationId,
    seq: event.seq,
  })

  const nextState = event.isFinal ? TranslationState.Done : current.translationState
  if (current.translation === event.text && current.translationState === nextState) {
    return prev
  }

  const next = [...prev]
  next[at] = {
    ...current,
    translation: event.text,
    translationState: nextState,
  }
  return next
}

export function mergeDelta(prev: TranscriptSegment[], delta: TranscriptSegment[]): TranscriptSegment[] {
  const next = [...prev]
  const idx = delta.length > INDEX_THRESHOLD ? new Map(next.map((s, i) => [s.id, i])) : null

  for (const seg of delta) {
    let at: number | undefined
    if (idx) {
      at = idx.get(seg.id)
    } else {
      for (let i = next.length - 1; i >= 0; i--) {
        if (next[i].id === seg.id) {
          at = i
          break
        }
      }
    }

    if (at === undefined) {
      idx?.set(seg.id, next.length)
      next.push(seg)
    } else if (seg.revision > next[at].revision) {
      const existing = next[at]
      if (
        seg.translationState === TranslationState.Pending &&
        existing.translationState === TranslationState.Pending &&
        !seg.translation &&
        existing.translation
      ) {
        next[at] = { ...seg, translation: existing.translation }
      } else {
        next[at] = seg
      }
    }
  }
  return next
}
