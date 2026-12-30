import { useCallback, useEffect, useLayoutEffect, useMemo, useRef, useState } from 'react'
import { DisplayMode, SegmentState, type TranscriptSegment, TranslationState } from '@/shared/types'
import { cn } from './cn'

/** Silence gap (ms) that starts a new paragraph in continuous prose. */
const PARAGRAPH_PAUSE_MS = 3_000
/** Distance from bottom (px) within which auto-scroll stays locked to live output. */
const STICK_BOTTOM_PX = 28

interface Paragraph {
  key: string
  speaker?: string
  items: TranscriptSegment[]
}

function groupIntoParagraphs(segments: TranscriptSegment[]): Paragraph[] {
  const paragraphs: Paragraph[] = []
  let current: Paragraph | null = null
  let prevEndMs: number | null = null
  let prevSpeaker: string | undefined

  for (const seg of segments) {
    const speaker = seg.speaker?.trim() || undefined
    const pauseBreak = prevEndMs !== null && seg.startMs - prevEndMs >= PARAGRAPH_PAUSE_MS
    const speakerBreak = prevSpeaker !== undefined && speaker !== undefined && speaker !== prevSpeaker

    if (!current || pauseBreak || speakerBreak) {
      current = { key: seg.id, speaker, items: [] }
      paragraphs.push(current)
    }

    current.items.push(seg)
    prevEndMs = Math.max(prevEndMs ?? seg.endMs, seg.endMs)
    if (speaker) prevSpeaker = speaker
  }

  return paragraphs
}

function joinProse(parts: string[]): string {
  let out = ''
  for (const raw of parts) {
    const text = raw.trim()
    if (!text) continue
    if (out.length > 0 && !/^[.,!?;:…)\]]/.test(text)) {
      out += ' '
    }
    out += text
  }
  return out
}

interface TranslationRun {
  key: string
  text: string
  provisional: boolean
}

function buildTranslationRuns(segments: TranscriptSegment[]): TranslationRun[] {
  const runs: TranslationRun[] = []
  let hasPriorText = false

  for (const seg of segments) {
    const isDone = seg.translationState === TranslationState.Done
    const isStreaming = seg.translationState === TranslationState.Pending && Boolean(seg.translation?.trim())
    if (!isDone && !isStreaming) continue

    const raw = seg.translation?.trim()
    if (!raw) continue

    const piece = hasPriorText && !/^[.,!?;:…)\]]/.test(raw) ? ` ${raw}` : raw
    hasPriorText = true

    const last = runs.at(-1)
    const provisional = isStreaming
    if (last && last.provisional === provisional) {
      last.text += piece
    } else {
      runs.push({ key: seg.id, text: piece, provisional })
    }
  }

  return runs
}

interface Props {
  segments: TranscriptSegment[]
  mode: DisplayMode
  streaming?: boolean
  showSpeaker?: boolean
  emptyText?: string
  className?: string
  overlayStyle?: {
    fontSize: number
    fontColor: string
    lineHeight?: number
  }
}

/**
 * Renders live transcription & translation as continuous flowing prose instead
 * of isolated per-segment cards. Supports instant switching across:
 * - `translationOnly`: only finalized translations flow continuously.
 * - `bilingual`: translation in foreground, original text subtly paired beneath.
 * - `originalOnly`: only the recognized source stream flows continuously.
 */
export function ContinuousTranscript({
  segments,
  mode,
  streaming = false,
  showSpeaker = false,
  emptyText = 'Esperando audio…',
  className,
  overlayStyle,
}: Props) {
  const scrollRef = useRef<HTMLDivElement>(null)
  const contentRef = useRef<HTMLDivElement>(null)
  const stickRef = useRef(true)
  const [userScrolledUp, setUserScrolledUp] = useState(false)

  const paragraphs = useMemo(() => groupIntoParagraphs(segments), [segments])

  const scrollToBottom = useCallback(() => {
    const el = scrollRef.current
    if (!el) return
    el.scrollTop = el.scrollHeight
    stickRef.current = true
    setUserScrolledUp(false)
  }, [])

  const onScroll = useCallback(() => {
    const el = scrollRef.current
    if (!el) return
    const atBottom = el.scrollHeight - el.scrollTop - el.clientHeight <= STICK_BOTTOM_PX
    stickRef.current = atBottom
    setUserScrolledUp(!atBottom)
  }, [])

  useLayoutEffect(() => {
    const el = scrollRef.current
    const content = contentRef.current
    if (!el || !content) return
    const observer = new ResizeObserver(() => {
      if (stickRef.current) {
        el.scrollTop = el.scrollHeight
      }
    })
    observer.observe(content)
    return () => observer.disconnect()
  }, [])

  const tail = segments.at(-1)
  const followKey = tail ? `${tail.id}:${tail.revision}:${tail.translation?.length ?? 0}:${mode}` : mode

  // biome-ignore lint/correctness/useExhaustiveDependencies: scroll only when new content arrives and user is pinned to bottom
  useEffect(() => {
    if (stickRef.current && scrollRef.current) {
      scrollRef.current.scrollTop = scrollRef.current.scrollHeight
    }
  }, [followKey])

  const isOverlay = Boolean(overlayStyle)
  const textStyle = overlayStyle
    ? {
        fontSize: `${overlayStyle.fontSize}px`,
        color: overlayStyle.fontColor,
        lineHeight: overlayStyle.lineHeight ?? 1.45,
      }
    : undefined

  return (
    <div className={cn('relative flex min-h-0 flex-1 flex-col', className)}>
      <div
        ref={scrollRef}
        onScroll={onScroll}
        className={cn(
          'min-h-0 flex-1 overflow-y-auto',
          isOverlay ? 'px-4 py-2.5' : 'px-5 py-4',
        )}
        style={{
          ...textStyle,
          scrollbarWidth: isOverlay ? 'none' : 'thin',
        }}
      >
        <div ref={contentRef} className={cn('space-y-4', isOverlay && 'space-y-2.5')}>
          {segments.length === 0 ? (
            <p
              className={cn('m-0 text-sm', isOverlay ? 'opacity-50' : 'py-10 text-center text-[var(--color-ink-2)]')}
              style={isOverlay ? { color: overlayStyle?.fontColor } : undefined}
            >
              {emptyText}
            </p>
          ) : (
            paragraphs.map((para, pIdx) => (
              <ParagraphView
                key={para.key}
                paragraph={para}
                mode={mode}
                isLast={pIdx === paragraphs.length - 1}
                streaming={streaming}
                showSpeaker={showSpeaker}
                isOverlay={isOverlay}
              />
            ))
          )}
        </div>
      </div>

      {userScrolledUp && !isOverlay && (
        <button
          type="button"
          onClick={scrollToBottom}
          className="absolute right-4 bottom-3 rounded-full border border-[var(--color-border-subtle)] bg-[var(--color-surface-1)] px-3 py-1 font-medium text-[var(--color-ink-1)] text-xs shadow-sm transition-opacity hover:bg-[var(--color-surface-2)]"
        >
          ↓ Ir al final
        </button>
      )}
    </div>
  )
}

function ParagraphView({
  paragraph,
  mode,
  isLast,
  streaming,
  showSpeaker,
  isOverlay,
}: {
  paragraph: Paragraph
  mode: DisplayMode
  isLast: boolean
  streaming: boolean
  showSpeaker: boolean
  isOverlay: boolean
}) {
  const confirmed = paragraph.items.filter((s) => s.state !== SegmentState.Partial)
  const partial = paragraph.items.find((s) => s.state === SegmentState.Partial)
  const hasPendingMt = confirmed.some((s) => s.translationState === TranslationState.Pending)
  const failedCount = confirmed.filter((s) => s.translationState === TranslationState.Failed).length

  const originalProse = joinProse(confirmed.map((s) => s.text))
  const translationRuns = buildTranslationRuns(confirmed)
  const hasTranslationText = translationRuns.length > 0
  const renderedTranslation = translationRuns.map((run) => (
    <span key={run.key} className={run.provisional ? 'opacity-80' : undefined}>
      {run.text}
    </span>
  ))

  const speakerLabel =
    showSpeaker && paragraph.speaker ? (
      <span className={cn('me-1.5 font-semibold', isOverlay ? 'opacity-80' : 'text-[var(--color-accent)]')}>
        {paragraph.speaker}:
      </span>
    ) : null

  if (mode === DisplayMode.OriginalOnly) {
    return (
      <p
        className={cn(
          'm-0 leading-relaxed',
          isOverlay ? 'text-[1em]' : 'text-[1.02rem] text-[var(--color-segment-final)]',
        )}
        dir="auto"
      >
        {speakerLabel}
        <span>{originalProse}</span>
        {partial && (
          <span
            className={cn(
              originalProse ? 'ms-1.5' : '',
              isOverlay ? 'opacity-60' : 'text-[var(--color-segment-partial)] opacity-75',
            )}
          >
            {partial.text}
            {isLast && streaming && <InlineCaret />}
          </span>
        )}
      </p>
    )
  }

  if (mode === DisplayMode.TranslationOnly) {
    const waitingForFirst = !hasTranslationText && (hasPendingMt || Boolean(partial))
    return (
      <p
        className={cn(
          'm-0 leading-relaxed',
          isOverlay ? 'text-[1em]' : 'text-[1.06rem] text-[var(--color-segment-final)]',
        )}
        dir="auto"
      >
        {speakerLabel}
        {hasTranslationText ? (
          renderedTranslation
        ) : waitingForFirst ? (
          <span className="italic opacity-50">Traduciendo…</span>
        ) : failedCount > 0 ? (
          <span className="text-[var(--color-warn)] italic opacity-80">
            Error de traducción en este fragmento.
          </span>
        ) : null}
        {hasTranslationText && (hasPendingMt || partial) && isLast && (
          <span className="ms-1.5 inline-flex items-center gap-0.5 align-baseline opacity-45" aria-label="traduciendo">
            <span className="inline-block h-1.5 w-1.5 animate-pulse rounded-full bg-current" />
            <span className="inline-block h-1.5 w-1.5 animate-pulse rounded-full bg-current [animation-delay:150ms]" />
          </span>
        )}
        {hasTranslationText && failedCount > 0 && (
          <span className="ms-1.5 text-[0.78em] text-[var(--color-warn)] italic opacity-75">
            (fragmento sin traducir)
          </span>
        )}
      </p>
    )
  }

  // Bilingual mode: translation primary in foreground, original subtly paired beneath.
  return (
    <div className="space-y-1">
      <p
        className={cn(
          'm-0 leading-relaxed',
          isOverlay ? 'text-[1em]' : 'text-[1.05rem] text-[var(--color-segment-final)]',
        )}
        dir="auto"
      >
        {speakerLabel}
        {hasTranslationText ? (
          renderedTranslation
        ) : hasPendingMt ? (
          <span className="italic opacity-50">Traduciendo…</span>
        ) : failedCount > 0 ? (
          <span className="text-[var(--color-warn)] italic opacity-80">Error de traducción</span>
        ) : (
          <span className="italic opacity-40">…</span>
        )}
        {hasTranslationText && hasPendingMt && isLast && (
          <span className="ms-1.5 inline-block h-1.5 w-1.5 animate-pulse rounded-full bg-current align-baseline opacity-45" />
        )}
      </p>
      {(originalProse || partial) && (
        <p
          className={cn(
            'm-0 leading-snug',
            isOverlay ? 'text-[0.74em] opacity-65' : 'text-[0.82rem] text-[var(--color-segment-partial)] opacity-75',
          )}
          dir="auto"
        >
          <span>{originalProse}</span>
          {partial && (
            <span className={cn(originalProse ? 'ms-1.5' : '', 'opacity-75')}>
              {partial.text}
              {isLast && streaming && <InlineCaret />}
            </span>
          )}
        </p>
      )}
    </div>
  )
}

function InlineCaret() {
  return (
    <span className="ms-0.5 inline-block h-[0.95em] w-[2px] translate-y-[0.14em] animate-pulse bg-current align-baseline opacity-70" />
  )
}
