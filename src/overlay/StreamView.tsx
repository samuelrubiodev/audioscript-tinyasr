import { useEffect, useState } from 'react'
import { EVENT, on, prefsGet } from '@/shared/ipc'
import { DisplayMode, type TranscriptSegment } from '@/shared/types'
import { ContinuousTranscript } from '@/ui/ContinuousTranscript'
import { FlowingBorder } from './FlowingBorder'

interface Props {
  segments: TranscriptSegment[]
  fontSize: number
  fontColor: string
  opacity: number
  bgColor: string
  showSpeaker: boolean
  glow: boolean
  glowSpeed: number
  glowWidth: number
  streaming: boolean
}

export function StreamView({
  segments,
  fontSize,
  fontColor,
  opacity,
  bgColor,
  showSpeaker,
  glow,
  glowSpeed,
  glowWidth,
  streaming,
}: Props) {
  const [displayMode, setDisplayMode] = useState<DisplayMode>(DisplayMode.TranslationOnly)

  useEffect(() => {
    prefsGet()
      .then((p) => {
        if (p.displayMode) setDisplayMode(p.displayMode)
      })
      .catch(() => {})

    let unlisten: (() => void) | undefined
    on<DisplayMode>(EVENT.displayMode, (mode) => setDisplayMode(mode)).then((fn) => {
      unlisten = fn
    })
    return () => {
      unlisten?.()
    }
  }, [])

  const bg = hexToRgba(bgColor, opacity / 100)

  return (
    <div className="relative flex h-full w-full flex-col">
      <div
        className="relative flex min-h-0 w-full flex-1 flex-col overflow-hidden rounded-[var(--radius-panel)]"
        style={{ background: bg }}
      >
        <ContinuousTranscript
          segments={segments}
          mode={displayMode}
          streaming={streaming}
          showSpeaker={showSpeaker}
          emptyText="Esperando audio…"
          overlayStyle={{ fontSize, fontColor, lineHeight: 1.4 }}
        />
      </div>

      {glow && <FlowingBorder streaming={streaming} speed={glowSpeed} width={glowWidth} />}
    </div>
  )
}

function hexToRgba(hex: string, alpha: number): string {
  const m = /^#?([0-9a-f]{6})$/i.exec(hex.trim())
  if (!m) return `rgba(16, 16, 24, ${alpha})`
  const n = Number.parseInt(m[1], 16)
  return `rgba(${(n >> 16) & 255}, ${(n >> 8) & 255}, ${n & 255}, ${alpha})`
}
