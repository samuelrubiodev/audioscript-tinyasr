import { useEffect, useRef, useState } from 'react'
import { EVENT, on, sessionSnapshot, sessionStatus } from './ipc'
import {
  applyTranslationProgress,
  createProgressGuard,
  mergeDelta,
  resetProgressGuard,
  setActiveProgressSession,
} from './transcript'
import { TaskStatus, type TranscriptSegment, type TranslationProgressEvent } from './types'
import { useBroadcastSnapshot } from './useBroadcastSnapshot'

export function useTranscriptStream(): {
  segments: TranscriptSegment[]
  clear: () => void
} {
  const [segments, setSegments] = useState<TranscriptSegment[]>([])
  const guardRef = useRef(createProgressGuard())

  useBroadcastSnapshot<TranscriptSegment[]>(EVENT.segments, sessionSnapshot, (delta) => {
    if (delta.length === 0) {
      resetProgressGuard(guardRef.current, null)
      setSegments([])
      return
    }
    setSegments((prev) => mergeDelta(prev, delta))
  })

  useEffect(() => {
    let disposed = false
    let unlistenProgress: (() => void) | null = null
    let unlistenState: (() => void) | null = null

    const syncSessionId = () => {
      sessionStatus()
        .then((info) => {
          if (!disposed) {
            setActiveProgressSession(guardRef.current, info.sessionId ?? null)
          }
        })
        .catch(() => {})
    }

    syncSessionId()

    on<TranslationProgressEvent>(EVENT.translationProgress, (progress) => {
      if (disposed) return
      setSegments((prev) => applyTranslationProgress(prev, progress, guardRef.current))
    })
      .then((fn) => {
        if (disposed) fn()
        else unlistenProgress = fn
      })
      .catch(() => {})

    on<TaskStatus>(EVENT.taskState, (status) => {
      if (disposed) return
      if (status === TaskStatus.Capturing) {
        syncSessionId()
      }
    })
      .then((fn) => {
        if (disposed) fn()
        else unlistenState = fn
      })
      .catch(() => {})

    return () => {
      disposed = true
      unlistenProgress?.()
      unlistenState?.()
    }
  }, [])

  return {
    segments,
    clear: () => {
      resetProgressGuard(guardRef.current, null)
      setSegments([])
    },
  }
}
