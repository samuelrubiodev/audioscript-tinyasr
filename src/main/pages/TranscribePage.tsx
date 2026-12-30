import { save } from '@tauri-apps/plugin-dialog'
import { useEffect, useState } from 'react'
import { useStore } from '@/main/store'
import { useI18n } from '@/shared/i18n'
import { DisplayMode, formatCmdError, revealPath, transcriptExport } from '@/shared/ipc'
import { TaskStatus, TranslationState } from '@/shared/types'
import { useTranscriptStream } from '@/shared/useTranscriptStream'
import { Alert } from '@/ui/Alert'
import { Button } from '@/ui/Button'
import { ContinuousTranscript } from '@/ui/ContinuousTranscript'
import { Page } from '@/ui/Page'
import { Segmented, type SegmentedOption } from '@/ui/Segmented'
import { HistoryView } from './HistoryPage'

function exportStamp(d = new Date()): string {
  const p = (n: number) => String(n).padStart(2, '0')
  return `${d.getFullYear()}-${p(d.getMonth() + 1)}-${p(d.getDate())} ${p(d.getHours())}:${p(d.getMinutes())}`
}

type TranscriptView = 'live' | 'history'

const DISPLAY_MODE_OPTIONS: SegmentedOption<DisplayMode>[] = [
  { value: DisplayMode.TranslationOnly, label: 'Traducción', icon: 'translate' },
  { value: DisplayMode.Bilingual, label: 'Bilingüe', icon: 'overlay' },
  { value: DisplayMode.OriginalOnly, label: 'Original', icon: 'waveform' },
]

export function TranscribePage() {
  const { segments, clear } = useTranscriptStream()
  const {
    status,
    clearAll,
    savedPath,
    setSavedPath,
    setError,
    displayMode,
    setDisplayMode,
    asrEngine,
    mtModelTier,
    sourceLang,
    targetLang,
    overlayCfg,
  } = useStore()
  const { t } = useI18n()
  const [view, setView] = useState<TranscriptView>('live')
  const capturing = status === TaskStatus.Capturing
  const canExport = segments.some((s) => s.state !== 'partial')
  const translatingCount = segments.filter((s) => s.translationState === TranslationState.Pending).length

  useEffect(() => {
    if (capturing) setView('live')
  }, [capturing])

  const viewOptions: SegmentedOption<TranscriptView>[] = [
    { value: 'live', label: t('transcribe.tabLive'), icon: 'waveform' },
    { value: 'history', label: t('transcribe.tabHistory'), icon: 'folder' },
  ]

  async function handleClear() {
    await clearAll()
    clear()
  }

  async function handleExport() {
    try {
      const stamp = exportStamp()
      const path = await save({
        defaultPath: t('transcribe.exportFileName', { stamp: stamp.replace(/:/g, '-') }),
        filters: [{ name: 'Markdown', extensions: ['md'] }],
      })
      if (!path) return
      const { path: saved } = await transcriptExport(stamp, path)
      await revealPath(saved)
    } catch (e) {
      setError(formatCmdError(e))
    }
  }

  return (
    <Page
      title={t('transcribe.title')}
      fluid
      actions={
        <div className="flex flex-wrap items-center gap-2">
          {view === 'live' && (
            <Segmented
              label="Modo de visualización"
              value={displayMode}
              options={DISPLAY_MODE_OPTIONS}
              onChange={setDisplayMode}
            />
          )}
          <Segmented label={t('transcribe.viewSwitch')} value={view} options={viewOptions} onChange={setView} />
        </div>
      }
    >
      {view === 'history' ? (
        <HistoryView />
      ) : (
        <div className="flex h-[calc(100vh-14rem)] min-h-[340px] flex-col gap-2.5">
          <div className="flex flex-wrap items-center gap-2">
            <Button onClick={handleClear} disabled={capturing || segments.length === 0} size="sm">
              {t('common.clear')}
            </Button>
            <Button icon="download" size="sm" disabled={!canExport} onClick={() => void handleExport()}>
              {t('common.export')}
            </Button>

            <div className="ms-auto flex items-center gap-3 font-mono text-[var(--color-ink-2)] text-[0.7rem]">
              <span className="inline-flex items-center gap-1.5">
                <span
                  className={`h-1.5 w-1.5 rounded-full ${
                    capturing ? 'animate-pulse bg-[var(--color-ok,#22c55e)]' : 'bg-[var(--color-ink-2)] opacity-40'
                  }`}
                />
                ASR: {asrEngine}
              </span>
              <span className="inline-flex items-center gap-1.5">
                <span
                  className={`h-1.5 w-1.5 rounded-full ${
                    translatingCount > 0
                      ? 'animate-pulse bg-[var(--color-accent)]'
                      : 'bg-[var(--color-ink-2)] opacity-40'
                  }`}
                />
                MT: {mtModelTier} ({sourceLang}→{targetLang})
              </span>
            </div>
          </div>

          {savedPath && (
            <Alert
              tone="info"
              title={t('transcribe.savedTo')}
              onDismiss={() => setSavedPath(null)}
              actions={
                <Button
                  icon="external"
                  size="sm"
                  onClick={() => void revealPath(savedPath).catch((e) => setError(formatCmdError(e)))}
                >
                  {t('transcribe.openLocation')}
                </Button>
              }
            >
              <p className="break-all font-mono">{savedPath}</p>
            </Alert>
          )}

          <div className="flex min-h-0 flex-1 flex-col overflow-hidden rounded-[var(--radius-panel)] border border-[var(--color-border-subtle)] bg-[var(--color-surface-0)]">
            <ContinuousTranscript
              segments={segments}
              mode={displayMode}
              streaming={capturing}
              showSpeaker={Boolean(overlayCfg?.showSpeaker)}
              emptyText={capturing ? t('transcribe.emptyCapturing') : t('transcribe.emptyIdle')}
            />
          </div>

          {!capturing && segments.length > 0 && (
            <p className="m-0 text-[var(--color-ink-2)] text-[0.7rem]">{t('transcribe.keepHint')}</p>
          )}
        </div>
      )}
    </Page>
  )
}
