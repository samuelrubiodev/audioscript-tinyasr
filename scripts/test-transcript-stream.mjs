import assert from 'node:assert/strict'
import { createRequire } from 'node:module'
import path from 'node:path'
import { describe, it } from 'node:test'
import { fileURLToPath } from 'node:url'
import { createJiti } from 'jiti'
import React from 'react'
import { renderToStaticMarkup } from 'react-dom/server'

const __dirname = path.dirname(fileURLToPath(import.meta.url))
const root = path.resolve(__dirname, '..')
const require = createRequire(import.meta.url)

globalThis.React = React

const jiti = createJiti(import.meta.url, {
  alias: { '@': path.join(root, 'src') },
  jsx: true,
})

const transcript = await jiti.import(path.join(root, 'src/shared/transcript.ts'))
const types = await jiti.import(path.join(root, 'src/shared/types.ts'))
const { ContinuousTranscript } = await jiti.import(path.join(root, 'src/ui/ContinuousTranscript.tsx'))

const {
  applyTranslationProgress,
  createProgressGuard,
  mergeDelta,
  resetProgressGuard,
  setActiveProgressSession,
} = transcript
const { DisplayMode, SegmentState, TranslationState } = types

function makeSegment(id, text, overrides = {}) {
  return {
    id,
    startMs: 0,
    endMs: 1000,
    text,
    translationState: TranslationState.Pending,
    state: SegmentState.Final,
    revision: 2,
    ...overrides,
  }
}

describe('streaming translation progress reducer', () => {
  it('updates the existing segment in place without creating duplicates', () => {
    const guard = createProgressGuard()
    const initial = [makeSegment('seg-1', 'Hello, how are you? I am glad to see you.')]

    const s1 = applyTranslationProgress(
      initial,
      { sessionId: 'sess-1', segmentId: 'seg-1', generationId: 1, seq: 1, text: 'Hola,', isFinal: false },
      guard,
    )
    const s2 = applyTranslationProgress(
      s1,
      { sessionId: 'sess-1', segmentId: 'seg-1', generationId: 1, seq: 2, text: 'Hola, ¿qué tal?', isFinal: false },
      guard,
    )
    const s3 = applyTranslationProgress(
      s2,
      {
        sessionId: 'sess-1',
        segmentId: 'seg-1',
        generationId: 1,
        seq: 3,
        text: 'Hola, ¿qué tal? Me alegro de verte.',
        isFinal: true,
      },
      guard,
    )

    assert.equal(s3.length, 1)
    assert.equal(s3[0].id, 'seg-1')
    assert.equal(s3[0].translation, 'Hola, ¿qué tal? Me alegro de verte.')
    assert.equal(s3[0].translationState, TranslationState.Done)

    const finalized = mergeDelta(s3, [
      makeSegment('seg-1', 'Hello, how are you? I am glad to see you.', {
        translation: 'Hola, ¿qué tal? Me alegro de verte.',
        translationState: TranslationState.Done,
        revision: 3,
      }),
    ])
    assert.equal(finalized.length, 1)
    assert.equal(finalized[0].translation, 'Hola, ¿qué tal? Me alegro de verte.')
    assert.equal(finalized[0].revision, 3)
  })

  it('rejects duplicate, out-of-order seq, and stale generationId updates', () => {
    const guard = createProgressGuard()
    const initial = [makeSegment('seg-1', 'Test sentence.')]

    const s1 = applyTranslationProgress(
      initial,
      { sessionId: 'sess-1', segmentId: 'seg-1', generationId: 5, seq: 3, text: 'Frase de prueba', isFinal: false },
      guard,
    )
    assert.equal(
      applyTranslationProgress(
        s1,
        { sessionId: 'sess-1', segmentId: 'seg-1', generationId: 5, seq: 3, text: 'DUP', isFinal: false },
        guard,
      ),
      s1,
    )
    assert.equal(
      applyTranslationProgress(
        s1,
        { sessionId: 'sess-1', segmentId: 'seg-1', generationId: 5, seq: 2, text: 'OLD', isFinal: false },
        guard,
      ),
      s1,
    )
    assert.equal(
      applyTranslationProgress(
        s1,
        { sessionId: 'sess-1', segmentId: 'seg-1', generationId: 4, seq: 99, text: 'OLD_GEN', isFinal: false },
        guard,
      ),
      s1,
    )
    assert.equal(s1[0].translation, 'Frase de prueba')
  })

  it('handles batched concurrent updates for multiple segments independently', () => {
    const guard = createProgressGuard()
    const initial = [makeSegment('a', 'First.'), makeSegment('b', 'Second.')]

    const s1 = applyTranslationProgress(
      initial,
      { sessionId: 'sess-1', segmentId: 'a', generationId: 1, seq: 1, text: 'Pri', isFinal: false },
      guard,
    )
    const s2 = applyTranslationProgress(
      s1,
      { sessionId: 'sess-1', segmentId: 'b', generationId: 2, seq: 1, text: 'Seg', isFinal: false },
      guard,
    )
    const s3 = applyTranslationProgress(
      s2,
      { sessionId: 'sess-1', segmentId: 'a', generationId: 1, seq: 2, text: 'Primero.', isFinal: true },
      guard,
    )

    assert.equal(s3.length, 2)
    assert.equal(s3[0].translation, 'Primero.')
    assert.equal(s3[0].translationState, TranslationState.Done)
    assert.equal(s3[1].translation, 'Seg')
    assert.equal(s3[1].translationState, TranslationState.Pending)
    assert.equal(s3[1], s2[1])
    assert.equal(s2[0], s1[0])
  })

  it('ignores events from a cancelled/previous session after reset and new session', () => {
    const guard = createProgressGuard()
    setActiveProgressSession(guard, 'sess-old')
    const updatedOld = applyTranslationProgress(
      [makeSegment('seg-1', 'Old speech.')],
      { sessionId: 'sess-old', segmentId: 'seg-1', generationId: 1, seq: 1, text: 'Viejo', isFinal: false },
      guard,
    )
    assert.equal(updatedOld[0].translation, 'Viejo')

    resetProgressGuard(guard, null)
    const newSegs = [makeSegment('seg-1', 'New speech.')]

    const lateOld = applyTranslationProgress(
      newSegs,
      { sessionId: 'sess-old', segmentId: 'seg-1', generationId: 1, seq: 2, text: 'Viejo tarde', isFinal: true },
      guard,
    )
    assert.equal(lateOld, newSegs)
    assert.equal(lateOld[0].translation, undefined)

    setActiveProgressSession(guard, 'sess-new')
    const updatedNew = applyTranslationProgress(
      newSegs,
      { sessionId: 'sess-new', segmentId: 'seg-1', generationId: 10, seq: 1, text: 'Nuevo', isFinal: false },
      guard,
    )
    assert.equal(updatedNew[0].translation, 'Nuevo')
  })

  it('ignores unknown segment ids and never overwrites Done or Failed segments', () => {
    const guard = createProgressGuard()
    const initial = [
      makeSegment('done-1', 'Done.', { translation: 'Final', translationState: TranslationState.Done }),
      makeSegment('fail-1', 'Fail.', { translationState: TranslationState.Failed }),
    ]

    assert.equal(
      applyTranslationProgress(
        initial,
        { sessionId: 'sess-1', segmentId: 'missing', generationId: 1, seq: 1, text: 'Ghost', isFinal: false },
        guard,
      ),
      initial,
    )
    assert.equal(
      applyTranslationProgress(
        initial,
        { sessionId: 'sess-1', segmentId: 'done-1', generationId: 1, seq: 1, text: 'Stale', isFinal: false },
        guard,
      ),
      initial,
    )
    assert.equal(
      applyTranslationProgress(
        initial,
        { sessionId: 'sess-1', segmentId: 'fail-1', generationId: 1, seq: 1, text: 'Stale', isFinal: false },
        guard,
      ),
      initial,
    )
  })

  it('preserves active streaming text if a newer Pending snapshot lacks translation', () => {
    const prev = [makeSegment('seg-1', 'Hello', { translation: 'Hola', revision: 2 })]
    const merged = mergeDelta(prev, [
      makeSegment('seg-1', 'Hello', { translationState: TranslationState.Pending, revision: 3 }),
    ])
    assert.equal(merged[0].translation, 'Hola')
    assert.equal(merged[0].revision, 3)

    const failed = mergeDelta(merged, [
      makeSegment('seg-1', 'Hello', { translation: undefined, translationState: TranslationState.Failed, revision: 4 }),
    ])
    assert.equal(failed[0].translation, undefined)
    assert.equal(failed[0].translationState, TranslationState.Failed)
  })
})

function stripHtml(html) {
  return html.replace(/<[^>]+>/g, '').replace(/&quot;/g, '"').replace(/&#x27;/g, "'").replace(/&amp;/g, '&')
}

describe('ContinuousTranscript progressive visual rendering', () => {
  it('renders progressive updates inside a single continuous paragraph with zero duplication', () => {
    const render = (segments, mode = DisplayMode.TranslationOnly) =>
      renderToStaticMarkup(React.createElement(ContinuousTranscript, { segments, mode, streaming: true }))

    const pendingEmpty = render([makeSegment('s1', 'Hello, how are you? I am glad to see you.')])
    assert.match(pendingEmpty, /Traduciendo…/)
    assert.equal((pendingEmpty.match(/<p\b/g) || []).length, 1)

    const step1 = render([
      makeSegment('s1', 'Hello, how are you? I am glad to see you.', {
        translation: 'Hola, ¿qué',
        translationState: TranslationState.Pending,
      }),
    ])
    assert.equal((step1.match(/<p\b/g) || []).length, 1)
    assert.equal(stripHtml(step1), 'Hola, ¿qué')
    assert.doesNotMatch(step1, /Traduciendo…/)

    const step2 = render([
      makeSegment('s1', 'Hello, how are you? I am glad to see you.', {
        translation: 'Hola, ¿qué tal? Me alegro',
        translationState: TranslationState.Pending,
      }),
    ])
    assert.equal((step2.match(/<p\b/g) || []).length, 1)
    assert.equal(stripHtml(step2), 'Hola, ¿qué tal? Me alegro')
    assert.equal((stripHtml(step2).match(/Hola/g) || []).length, 1)

    const done = render([
      makeSegment('s1', 'Hello, how are you? I am glad to see you.', {
        translation: 'Hola, ¿qué tal? Me alegro de verte.',
        translationState: TranslationState.Done,
        revision: 3,
      }),
    ])
    assert.equal((done.match(/<p\b/g) || []).length, 1)
    assert.equal(stripHtml(done), 'Hola, ¿qué tal? Me alegro de verte.')
    assert.equal((stripHtml(done).match(/Hola/g) || []).length, 1)
    assert.doesNotMatch(done, /opacity-80/)
  })

  it('keeps done and streaming segments flowing inline in one paragraph with proper spacing', () => {
    const html = renderToStaticMarkup(
      React.createElement(ContinuousTranscript, {
        segments: [
          makeSegment('s1', 'Good morning.', {
            startMs: 0,
            endMs: 900,
            translation: 'Buenos días.',
            translationState: TranslationState.Done,
          }),
          makeSegment('s2', 'How are you?', {
            startMs: 1100,
            endMs: 2000,
            translation: '¿Cómo',
            translationState: TranslationState.Pending,
          }),
        ],
        mode: DisplayMode.TranslationOnly,
        streaming: true,
      }),
    )
    assert.equal((html.match(/<p\b/g) || []).length, 1)
    assert.equal(stripHtml(html), 'Buenos días. ¿Cómo')
    assert.match(html, /opacity-80/)
  })

  it('renders progressive translation above original text in bilingual mode', () => {
    const html = renderToStaticMarkup(
      React.createElement(ContinuousTranscript, {
        segments: [
          makeSegment('s1', 'Hello world.', {
            translation: 'Hola mun',
            translationState: TranslationState.Pending,
          }),
        ],
        mode: DisplayMode.Bilingual,
        streaming: true,
      }),
    )
    assert.equal((html.match(/<p\b/g) || []).length, 2) // 1 translation + 1 original
    assert.match(html, /Hola mun/)
    assert.match(html, /Hello world\./)
    assert.doesNotMatch(html, /Traduciendo…/)
  })
})
