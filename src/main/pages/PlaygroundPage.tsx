import { open } from '@tauri-apps/plugin-dialog'
import { useState } from 'react'
import { useStore } from '@/main/store'
import {
  type AsrCompareResponse,
  ComputeDevice,
  ComputePrecision,
  EngineType,
  formatCmdError,
  MtModelTier,
  playgroundCompareAsr,
  playgroundTranslate,
  type PlaygroundTranslateResponse,
} from '@/shared/ipc'
import { Button } from '@/ui/Button'
import { Page } from '@/ui/Page'
import { SettingsGroup, SettingsRow } from '@/ui/Settings'
import { Switch } from '@/ui/Switch'

interface HistoryRun {
  id: number
  source: string
  result: PlaygroundTranslateResponse
}

const LANGS = [
  { code: 'en', label: 'English (en)' },
  { code: 'es', label: 'Español (es)' },
  { code: 'fr', label: 'Français (fr)' },
  { code: 'de', label: 'Deutsch (de)' },
  { code: 'it', label: 'Italiano (it)' },
  { code: 'pt', label: 'Português (pt)' },
  { code: 'zh', label: '中文 (zh)' },
  { code: 'ja', label: '日本語 (ja)' },
  { code: 'ru', label: 'Русский (ru)' },
]

export function PlaygroundPage() {
  const {
    info,
    asrEngine,
    setAsrEngine,
    computeDevice,
    setComputeDevice,
    computePrecision,
    setComputePrecision,
    mtThreads,
    setMtThreads,
    asrThreads,
    setAsrThreads,
    contextWindow,
    setContextWindow,
    mergePauseMs,
    setMergePauseMs,
    mtModelTier,
    setMtModelTier,
  } = useStore()
  const cudaLabel = info?.cudaAvailable
    ? `CUDA (${info.cudaDeviceName ?? 'GPU'})`
    : info?.cudaCompiled
      ? 'CUDA (no disponible)'
      : 'CUDA (compilación CPU)'

  // Translation Playground state
  const [text, setText] = useState('Hello everyone. Today we are testing local real-time translation with LMT-60 Fast.')
  const [contextText, setContextText] = useState('')
  const [srcLang, setSrcLang] = useState('en')
  const [tgtLang, setTgtLang] = useState('es')
  const [useGlossary, setUseGlossary] = useState(true)
  const [translating, setTranslating] = useState(false)
  const [trError, setTrError] = useState<string | null>(null)
  const [runs, setRuns] = useState<HistoryRun[]>([])

  // ASR Comparison state
  const [audioPath, setAudioPath] = useState('')
  const [asrLang, setAsrLang] = useState('en')
  const [compareTiny, setCompareTiny] = useState(true)
  const [compareZip, setCompareZip] = useState(true)
  const [comparing, setComparing] = useState(false)
  const [asrError, setAsrError] = useState<string | null>(null)
  const [compareResult, setCompareResult] = useState<AsrCompareResponse | null>(null)

  async function handleTranslate() {
    setTranslating(true)
    setTrError(null)
    try {
      const context = contextText
        .split('\n')
        .map((l) => l.trim())
        .filter(Boolean)
      const res = await playgroundTranslate({
        text,
        sourceLang: srcLang,
        targetLang: tgtLang,
        mtModelTier,
        precision: computePrecision,
        device: computeDevice,
        maxThreads: mtThreads ?? undefined,
        context,
        useGlossary,
      })
      setRuns((prev) => [{ id: Date.now(), source: text, result: res }, ...prev].slice(0, 12))
    } catch (e) {
      setTrError(formatCmdError(e))
    } finally {
      setTranslating(false)
    }
  }

  async function handlePickAudio() {
    const picked = await open({
      multiple: false,
      filters: [{ name: 'Audio', extensions: ['wav', 'mp3', 'flac', 'ogg', 'm4a'] }],
    })
    if (typeof picked === 'string') setAudioPath(picked)
  }

  async function handleCompareAsr() {
    if (!audioPath.trim()) {
      setAsrError('Selecciona un archivo de audio primero.')
      return
    }
    const engines: string[] = []
    if (compareTiny) engines.push('tinyasr')
    if (compareZip) engines.push('zipformer')
    if (engines.length === 0) {
      setAsrError('Selecciona al menos un motor ASR.')
      return
    }
    setComparing(true)
    setAsrError(null)
    try {
      const res = await playgroundCompareAsr({
        audioPath,
        sourceLang: asrLang,
        engines,
        asrThreads: asrThreads ?? undefined,
      })
      setCompareResult(res)
    } catch (e) {
      setAsrError(formatCmdError(e))
    } finally {
      setComparing(false)
    }
  }

  return (
    <Page title="Diagnóstico y pruebas">
      <SettingsGroup
        title="Motores, recursos y contexto"
        footer="CPU es el dispositivo predeterminado. CUDA (cuando se compila con --features cuda) se aplica exclusivamente al traductor LMT; ASR y VAD permanecen en CPU."
      >
        <SettingsRow
          title="Motor ASR principal"
          description="TinyASR (Apache-2.0) es el motor predeterminado; Zipformer se conserva como alternativa secundaria."
          control={
            <select
              className="rounded-[var(--radius-ctl)] border border-[var(--color-border-subtle)] bg-[var(--color-surface-1)] px-2.5 py-1 text-sm"
              value={asrEngine}
              onChange={(e) => setAsrEngine(e.target.value as EngineType)}
            >
              <option value={EngineType.TinyAsr}>TinyASR (Principal)</option>
              <option value={EngineType.LocalStreaming}>Zipformer / sherpa-onnx (Secundario)</option>
            </select>
          }
        />
        <SettingsRow
          title="Modelo de traducción"
          control={
            <select
              className="rounded-[var(--radius-ctl)] border border-[var(--color-border-subtle)] bg-[var(--color-surface-1)] px-2.5 py-1 text-sm"
              value={mtModelTier}
              onChange={(e) => setMtModelTier(e.target.value as MtModelTier)}
            >
              <option value={MtModelTier.LmtFast}>LMT-60 Fast 0.6B (Principal)</option>
              <option value={MtModelTier.LmtHigh}>LMT-60 High 1.7B</option>
              <option value={MtModelTier.Base}>OPUS-MT (en ↔ zh)</option>
              <option value={MtModelTier.Multilingual}>NLLB-200 600M (CC-BY-NC)</option>
            </select>
          }
        />
        <SettingsRow
          title="Dispositivo y precisión"
          control={
            <div className="flex items-center gap-2">
              <select
                className="rounded-[var(--radius-ctl)] border border-[var(--color-border-subtle)] bg-[var(--color-surface-1)] px-2 py-1 text-sm"
                value={computeDevice}
                onChange={(e) => setComputeDevice(e.target.value as ComputeDevice)}
              >
                <option value={ComputeDevice.Cpu}>CPU</option>
                <option value={ComputeDevice.Cuda}>{cudaLabel}</option>
              </select>
              <select
                className="rounded-[var(--radius-ctl)] border border-[var(--color-border-subtle)] bg-[var(--color-surface-1)] px-2 py-1 text-sm"
                value={computePrecision}
                onChange={(e) => setComputePrecision(e.target.value as ComputePrecision)}
              >
                <option value={ComputePrecision.Int8Float32}>INT8 + FP32</option>
                <option value={ComputePrecision.Int8Float16}>INT8 + FP16 (CUDA)</option>
                <option value={ComputePrecision.Int8}>INT8</option>
                <option value={ComputePrecision.Float16}>FP16 (CUDA)</option>
                <option value={ComputePrecision.Float32}>FP32</option>
                <option value={ComputePrecision.Auto}>Auto</option>
              </select>
            </div>
          }
        />
        <SettingsRow
          title="Hilos CPU (ASR / MT)"
          control={
            <div className="flex items-center gap-2 text-xs">
              <label className="flex items-center gap-1">
                ASR
                <input
                  type="number"
                  min={1}
                  max={16}
                  placeholder="auto"
                  value={asrThreads ?? ''}
                  onChange={(e) => setAsrThreads(e.target.value ? Number(e.target.value) : null)}
                  className="w-16 rounded-[var(--radius-ctl)] border border-[var(--color-border-subtle)] bg-[var(--color-surface-1)] px-2 py-1"
                />
              </label>
              <label className="flex items-center gap-1">
                MT
                <input
                  type="number"
                  min={1}
                  max={16}
                  placeholder="auto"
                  value={mtThreads ?? ''}
                  onChange={(e) => setMtThreads(e.target.value ? Number(e.target.value) : null)}
                  className="w-16 rounded-[var(--radius-ctl)] border border-[var(--color-border-subtle)] bg-[var(--color-surface-1)] px-2 py-1"
                />
              </label>
            </div>
          }
        />
        <SettingsRow
          title="Ventana de contexto / pausa de agrupación"
          description="Cuántas frases previas se pasan como contexto y pausa máxima (ms) para unir fragmentos cortos."
          control={
            <div className="flex items-center gap-2 text-xs">
              <label className="flex items-center gap-1">
                Ctx
                <input
                  type="number"
                  min={0}
                  max={4}
                  value={contextWindow}
                  onChange={(e) => setContextWindow(Number(e.target.value))}
                  className="w-14 rounded-[var(--radius-ctl)] border border-[var(--color-border-subtle)] bg-[var(--color-surface-1)] px-2 py-1"
                />
              </label>
              <label className="flex items-center gap-1">
                ms
                <input
                  type="number"
                  min={200}
                  max={4000}
                  step={100}
                  value={mergePauseMs}
                  onChange={(e) => setMergePauseMs(Number(e.target.value))}
                  className="w-20 rounded-[var(--radius-ctl)] border border-[var(--color-border-subtle)] bg-[var(--color-surface-1)] px-2 py-1"
                />
              </label>
            </div>
          }
        />
      </SettingsGroup>

      <SettingsGroup title="Translation Playground (LMT-60 Fast)">
        <div className="space-y-3 p-4">
          <div className="flex flex-wrap items-center gap-2">
            <select
              className="rounded-[var(--radius-ctl)] border border-[var(--color-border-subtle)] bg-[var(--color-surface-1)] px-2.5 py-1 text-sm"
              value={srcLang}
              onChange={(e) => setSrcLang(e.target.value)}
            >
              {LANGS.map((l) => (
                <option key={l.code} value={l.code}>
                  {l.label}
                </option>
              ))}
            </select>
            <span className="text-[var(--color-ink-2)] text-sm">→</span>
            <select
              className="rounded-[var(--radius-ctl)] border border-[var(--color-border-subtle)] bg-[var(--color-surface-1)] px-2.5 py-1 text-sm"
              value={tgtLang}
              onChange={(e) => setTgtLang(e.target.value)}
            >
              {LANGS.map((l) => (
                <option key={l.code} value={l.code}>
                  {l.label}
                </option>
              ))}
            </select>
            <div className="ms-auto flex items-center gap-2 text-xs">
              <span>Usar glosario</span>
              <Switch label="Usar glosario" checked={useGlossary} onChange={setUseGlossary} />
            </div>
          </div>

          <textarea
            value={text}
            onChange={(e) => setText(e.target.value)}
            rows={3}
            placeholder="Introduce texto a traducir…"
            className="w-full rounded-[var(--radius-ctl)] border border-[var(--color-border-subtle)] bg-[var(--color-surface-0)] p-2.5 text-sm"
          />

          <textarea
            value={contextText}
            onChange={(e) => setContextText(e.target.value)}
            rows={2}
            placeholder="Contexto previo opcional (una frase por línea)…"
            className="w-full rounded-[var(--radius-ctl)] border border-[var(--color-border-subtle)] bg-[var(--color-surface-0)] p-2.5 text-xs"
          />

          <div className="flex items-center gap-2">
            <Button onClick={() => void handleTranslate()} disabled={translating || !text.trim()}>
              {translating ? 'Traduciendo…' : 'Traducir'}
            </Button>
            {runs.length > 0 && (
              <Button size="sm" onClick={() => setRuns([])}>
                Limpiar historial
              </Button>
            )}
          </div>

          {trError && <p className="m-0 font-mono text-[var(--color-warn)] text-xs">{trError}</p>}

          {runs.length > 0 && (
            <div className="space-y-2 border-[var(--color-border-subtle)] border-t pt-3">
              {runs.map((run) => (
                <div
                  key={run.id}
                  className="rounded-[var(--radius-ctl)] border border-[var(--color-border-subtle)] bg-[var(--color-surface-0)] p-3 text-sm"
                >
                  <p className="m-0 text-[var(--color-segment-final)]">{run.result.translation}</p>
                  <p className="mt-1 mb-0 text-[var(--color-ink-2)] text-xs">{run.source}</p>
                  <p className="mt-1.5 mb-0 font-mono text-[var(--color-ink-2)] text-[0.7rem]">
                    {run.result.latencyMs} ms · {run.result.modelTier} · {run.result.precision} · {run.result.device} ·{' '}
                    {run.result.threads} hilos · ctx={run.result.contextUsed}
                  </p>
                </div>
              ))}
            </div>
          )}
        </div>
      </SettingsGroup>

      <SettingsGroup title="Comparación de motores ASR">
        <div className="space-y-3 p-4">
          <div className="flex flex-wrap items-center gap-2">
            <Button size="sm" onClick={() => void handlePickAudio()}>
              Elegir audio
            </Button>
            <input
              type="text"
              value={audioPath}
              onChange={(e) => setAudioPath(e.target.value)}
              placeholder="/ruta/al/archivo.wav"
              className="min-w-[220px] flex-1 rounded-[var(--radius-ctl)] border border-[var(--color-border-subtle)] bg-[var(--color-surface-0)] px-2.5 py-1 font-mono text-xs"
            />
            <select
              className="rounded-[var(--radius-ctl)] border border-[var(--color-border-subtle)] bg-[var(--color-surface-1)] px-2 py-1 text-xs"
              value={asrLang}
              onChange={(e) => setAsrLang(e.target.value)}
            >
              {LANGS.map((l) => (
                <option key={l.code} value={l.code}>
                  {l.code}
                </option>
              ))}
            </select>
          </div>

          <div className="flex flex-wrap items-center gap-4 text-xs">
            <label className="flex items-center gap-1.5">
              <input type="checkbox" checked={compareTiny} onChange={(e) => setCompareTiny(e.target.checked)} />
              TinyASR
            </label>
            <label className="flex items-center gap-1.5">
              <input type="checkbox" checked={compareZip} onChange={(e) => setCompareZip(e.target.checked)} />
              Zipformer (secundario)
            </label>
            <Button size="sm" onClick={() => void handleCompareAsr()} disabled={comparing}>
              {comparing ? 'Evaluando…' : 'Comparar'}
            </Button>
          </div>

          {asrError && <p className="m-0 font-mono text-[var(--color-warn)] text-xs">{asrError}</p>}

          {compareResult && (
            <div className="space-y-2 border-[var(--color-border-subtle)] border-t pt-3">
              <p className="m-0 font-mono text-[var(--color-ink-2)] text-[0.72rem]">
                Duración: {(compareResult.audioDurationMs / 1000).toFixed(2)} s
              </p>
              {compareResult.results.map((r) => (
                <div
                  key={r.engine}
                  className="rounded-[var(--radius-ctl)] border border-[var(--color-border-subtle)] bg-[var(--color-surface-0)] p-3 text-sm"
                >
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <strong className="font-mono text-xs">{r.engine}</strong>
                    <span className="font-mono text-[var(--color-ink-2)] text-[0.7rem]">
                      {r.elapsedMs} ms
                      {r.rtf !== undefined ? ` · RTF ${r.rtf.toFixed(3)}` : ''} · {r.segments} seg
                      {r.peakRssMb !== undefined ? ` · RSS ${r.peakRssMb.toFixed(1)} MB` : ''}
                    </span>
                  </div>
                  {r.error ? (
                    <p className="mt-1 mb-0 font-mono text-[var(--color-warn)] text-xs">{r.error}</p>
                  ) : (
                    <p className="mt-1 mb-0 text-[var(--color-segment-final)]">{r.text || '(sin texto)'}</p>
                  )}
                </div>
              ))}
            </div>
          )}
        </div>
      </SettingsGroup>
    </Page>
  )
}
