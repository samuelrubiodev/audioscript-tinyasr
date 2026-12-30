use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use tinyasr::{Event, Models, Options, Session, Transcription, Word};

use super::{AsrEngine, AsrError, EngineCaps, TARGET_SAMPLE_RATE};
use crate::config::{base_lang, AsrConfig};
use crate::transcript::{SegmentState, TranscriptSegment, TranslationState};

pub const DEFAULT_MODEL_FILE: &str = "en-es-it-pt.tzf";
pub const DEFAULT_VAD_FILE: &str = "silero_vad.onnx";
pub const DEFAULT_BEAM: usize = tinyasr::DEFAULT_BEAM;
const DEFAULT_DECODE_RTF: f32 = 0.1;

/// Files resolved for a TinyASR model pack directory.
#[derive(Debug, Clone)]
pub struct TinyAsrFiles {
    pub model: PathBuf,
    pub vad: PathBuf,
    pub para: Option<PathBuf>,
}

/// Discovers `.tzf` model file, `silero_vad.onnx`, and optional `.tpar` in `dir`.
pub fn discover_files(dir: &Path) -> Result<TinyAsrFiles, AsrError> {
    if !dir.is_dir() {
        return Err(AsrError::ModelLoad(format!(
            "TinyASR model directory not found: {}",
            dir.display()
        )));
    }

    let entries = std::fs::read_dir(dir).map_err(|e| {
        AsrError::ModelLoad(format!(
            "failed to read TinyASR directory {}: {e}",
            dir.display()
        ))
    })?;

    let mut tzf_files = Vec::new();
    let mut para_file = None;
    let mut vad_file = None;

    for entry in entries.filter_map(|e| e.ok()) {
        let path = entry.path();
        if !path.is_file() {
            continue;
        }
        let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
            continue;
        };
        if name.ends_with(".tzf") {
            tzf_files.push(path);
        } else if name == DEFAULT_VAD_FILE {
            vad_file = Some(path);
        } else if name.ends_with(".tpar") {
            para_file = Some(path);
        }
    }

    tzf_files.sort();
    let model = tzf_files
        .iter()
        .find(|p| p.file_name().and_then(|n| n.to_str()) == Some(DEFAULT_MODEL_FILE))
        .cloned()
        .or_else(|| tzf_files.into_iter().next())
        .ok_or_else(|| {
            AsrError::MissingModelFile(format!(
                "no uncompressed .tzf TinyASR model found in {} (run `node scripts/fetch-tinyasr.mjs`)",
                dir.display()
            ))
        })?;

    let vad = vad_file.ok_or_else(|| {
        AsrError::MissingModelFile(format!(
            "missing {} in {} (run `node scripts/fetch-tinyasr.mjs`)",
            DEFAULT_VAD_FILE,
            dir.display()
        ))
    })?;

    Ok(TinyAsrFiles {
        model,
        vad,
        para: para_file,
    })
}

/// Joins TinyASR word tokens into readable text while respecting `word.join`
/// (tokens such as punctuation or CJK/Khmer characters attach with no leading space).
pub fn join_words(words: &[Word]) -> String {
    let mut out = String::new();
    for word in words {
        let piece = word.text.trim();
        if piece.is_empty() {
            continue;
        }
        if !out.is_empty() && !word.join {
            out.push(' ');
        }
        out.push_str(piece);
    }
    out
}

/// Converts TinyASR word timestamps (seconds) to integer milliseconds.
fn word_span_ms(words: &[Word]) -> (u64, u64) {
    let start_ms = words
        .first()
        .map(|w| (w.start.max(0.0) * 1000.0).round() as u64)
        .unwrap_or(0);
    let end_ms = words
        .last()
        .map(|w| (w.end.max(0.0) * 1000.0).round() as u64)
        .unwrap_or(start_ms)
        .max(start_ms);
    (start_ms, end_ms)
}

fn default_threads() -> usize {
    std::thread::available_parallelism()
        .map(|n| (n.get() / 2).clamp(2, 4))
        .unwrap_or(2)
}

/// Tracks active provisional/committed utterance IDs so TinyASR events map
/// cleanly onto `TranscriptSegment` without duplicating committed words.
#[derive(Debug, Default)]
struct UtteranceMapper {
    open_id: Option<String>,
    open_rev: u32,
    last_committed_text: Option<String>,
    last_committed_end_ms: u64,
}

impl UtteranceMapper {
    fn new() -> Self {
        Self::default()
    }

    fn reset(&mut self) {
        self.open_id = None;
        self.open_rev = 0;
        self.last_committed_text = None;
        self.last_committed_end_ms = 0;
    }

    fn on_commit(&mut self, words: &[Word]) -> Option<TranscriptSegment> {
        let text = join_words(words);
        if text.is_empty() {
            return None;
        }
        let (start_ms, end_ms) = word_span_ms(words);

        // Guard against duplicate consecutive commit emission with identical text and window.
        if self.last_committed_text.as_deref() == Some(text.as_str())
            && end_ms <= self.last_committed_end_ms.saturating_add(100)
        {
            return None;
        }

        let id = self
            .open_id
            .take()
            .unwrap_or_else(|| uuid::Uuid::new_v4().to_string());
        let revision = self.open_rev.saturating_add(1);
        self.open_rev = 0;
        self.last_committed_text = Some(text.clone());
        self.last_committed_end_ms = end_ms;

        Some(TranscriptSegment {
            id,
            start_ms,
            end_ms,
            text,
            translation: None,
            translation_state: TranslationState::Idle,
            state: SegmentState::Final,
            revision,
            speaker: None,
        })
    }

    fn on_partial(&mut self, open: &[Word], tail: &[Word]) -> Option<TranscriptSegment> {
        let mut combined = Vec::with_capacity(open.len() + tail.len());
        combined.extend_from_slice(open);
        combined.extend_from_slice(tail);

        let text = join_words(&combined);
        if text.is_empty() {
            return None;
        }
        let (start_ms, end_ms) = word_span_ms(&combined);
        let id = self
            .open_id
            .get_or_insert_with(|| uuid::Uuid::new_v4().to_string())
            .clone();
        self.open_rev = self.open_rev.saturating_add(1);

        Some(TranscriptSegment {
            id,
            start_ms,
            end_ms,
            text,
            translation: None,
            translation_state: TranslationState::Idle,
            state: SegmentState::Partial,
            revision: self.open_rev,
            speaker: None,
        })
    }
}

/// Primary ASR adapter powered by Telegram's native Rust `tinyasr` engine.
///
/// The loaded `Models` object is heap-boxed and kept alive behind a raw-free
/// self-contained session wrapper: we construct `Session` on demand inside
/// `feed_pcm` / `flush`? No — `Session<'m>` borrows `&'m Models`, so we store
/// `models` in an `Arc<Models>` and leak-free manage lifetime? Wait: Rust
/// prevents self-referential structs without unsafe. Instead, `TinyAsrEngine`
/// owns a dedicated tiny worker thread OR uses `ouroboros`? Even cleaner and
/// zero-unsafe: keep `Models` on a lightweight owned struct via `SessionWorker`
/// thread that owns `Models` on its stack and holds `Session<'_>` across chunks!
/// Wait — that also guarantees zero UI/capture lock contention!
enum WorkerCmd {
    Push {
        pcm: Vec<f32>,
        reply: std::sync::mpsc::SyncSender<Result<Vec<TranscriptSegment>, AsrError>>,
    },
    Finish {
        reply: std::sync::mpsc::SyncSender<Result<Vec<TranscriptSegment>, AsrError>>,
    },
    SetHotwords {
        phrases: Vec<String>,
        score: f32,
    },
    Shutdown,
}

pub struct TinyAsrAdapter {
    tx: Option<std::sync::mpsc::Sender<WorkerCmd>>,
    handle: Option<std::thread::JoinHandle<()>>,
    flushed: bool,
    threads: Option<usize>,
    low_cpu: bool,
    beam: usize,
}

impl Default for TinyAsrAdapter {
    fn default() -> Self {
        Self::new()
    }
}

impl TinyAsrAdapter {
    pub fn new() -> Self {
        Self {
            tx: None,
            handle: None,
            flushed: false,
            threads: None,
            low_cpu: false,
            beam: DEFAULT_BEAM,
        }
    }

    pub fn with_options(mut self, threads: Option<usize>, beam: usize, low_cpu: bool) -> Self {
        self.threads = threads;
        self.beam = beam.max(1);
        self.low_cpu = low_cpu;
        self
    }

    pub fn set_hotwords(&self, phrases: Vec<String>, score: f32) {
        if let Some(tx) = &self.tx {
            let _ = tx.send(WorkerCmd::SetHotwords { phrases, score });
        }
    }
}

#[derive(Debug, PartialEq, Eq)]
struct TinyAsrCacheKey {
    model: PathBuf,
    vad: PathBuf,
    para: Option<PathBuf>,
    threads: usize,
}

struct CachedTinyAsrModels {
    key: TinyAsrCacheKey,
    models: Arc<Models>,
}

static TINYASR_MODEL_CACHE: Mutex<Option<CachedTinyAsrModels>> = Mutex::new(None);

fn load_models(
    dir: &Path,
    threads: Option<usize>,
) -> Result<(Arc<Models>, TinyAsrFiles), AsrError> {
    let files = discover_files(dir)?;
    let n = threads.unwrap_or_else(default_threads).clamp(1, 16);
    let key = TinyAsrCacheKey {
        model: files.model.clone(),
        vad: files.vad.clone(),
        para: files.para.clone(),
        threads: n,
    };

    if let Ok(guard) = TINYASR_MODEL_CACHE.lock() {
        if let Some(cached) = guard.as_ref().filter(|c| c.key == key) {
            tracing::info!(
                model = %files.model.display(),
                threads = n,
                "TinyASR models cache hit"
            );
            return Ok((Arc::clone(&cached.models), files));
        }
    }

    let mut models = Models::load_file(&files.model, &files.vad).map_err(|e| {
        AsrError::ModelLoad(format!(
            "failed to load TinyASR model ({} / {}): {e}",
            files.model.display(),
            files.vad.display()
        ))
    })?;

    if let Some(para) = files.para.as_deref() {
        if let Err(e) = models.set_para_file(Some(para)) {
            tracing::warn!(path = %para.display(), error = %e, "optional tinypar model failed to load; continuing without paragraphing");
        }
    }

    models.set_threads(n);
    tracing::info!(
        model = %files.model.display(),
        vad = %files.vad.display(),
        threads = n,
        langs = ?models.langs(),
        chunk_ms = models.chunk_ms(),
        "TinyASR models loaded"
    );

    let models = Arc::new(models);
    if let Ok(mut guard) = TINYASR_MODEL_CACHE.lock() {
        *guard = Some(CachedTinyAsrModels {
            key,
            models: Arc::clone(&models),
        });
    }

    Ok((models, files))
}

fn resolve_lang(models: &Models, requested: &str) -> Result<String, AsrError> {
    let base = base_lang(requested);
    let langs = models.langs();
    if let Some(exact) = langs.iter().find(|l| l.eq_ignore_ascii_case(requested)) {
        return Ok((*exact).to_owned());
    }
    if let Some(matched) = langs.iter().find(|l| l.eq_ignore_ascii_case(base)) {
        return Ok((*matched).to_owned());
    }
    if let Some(prefix) = langs
        .iter()
        .find(|l| l.split(['-', '_']).next().is_some_and(|p| p.eq_ignore_ascii_case(base)))
    {
        return Ok((*prefix).to_owned());
    }
    Err(AsrError::InvalidConfig(format!(
        "TinyASR model does not include language '{requested}' (available: {})",
        langs.join(", ")
    )))
}

fn handle_events(mapper: &mut UtteranceMapper, events: Vec<Event>) -> Vec<TranscriptSegment> {
    let mut out = Vec::new();
    for event in events {
        match event {
            Event::Commit(words) => {
                if let Some(seg) = mapper.on_commit(&words) {
                    out.push(seg);
                }
            }
            Event::Partial { open, tail } => {
                if let Some(seg) = mapper.on_partial(&open, &tail) {
                    out.push(seg);
                }
            }
            Event::Replace(words) => {
                // Emitted only at finish() when tinypar re-formats the full transcript.
                // Historical frozen segments are never mutated retroactively.
                tracing::debug!(words = words.len(), "TinyASR emitted Replace event at finish");
            }
            Event::Eou { at, p } => {
                tracing::debug!(at_s = at, prob = p, "TinyASR end-of-turn probability");
            }
        }
    }
    out
}

impl AsrEngine for TinyAsrAdapter {
    fn init(&mut self, cfg: &AsrConfig) -> Result<(), AsrError> {
        self.shutdown();

        let dir_str = cfg
            .model_dir
            .as_deref()
            .ok_or_else(|| AsrError::InvalidConfig("TinyASR model_dir is not set".into()))?;
        let dir = PathBuf::from(dir_str);
        let source_lang = cfg.source_lang.clone();
        let threads = self.threads;
        let beam = self.beam;
        let low_cpu = self.low_cpu;

        let (cmd_tx, cmd_rx) = std::sync::mpsc::channel::<WorkerCmd>();
        let (init_tx, init_rx) = std::sync::mpsc::sync_channel::<Result<(), AsrError>>(1);

        let handle = std::thread::Builder::new()
            .name("tinyasr-worker".into())
            .spawn(move || {
                let (models, _files) = match load_models(&dir, threads) {
                    Ok(loaded) => loaded,
                    Err(e) => {
                        let _ = init_tx.send(Err(e));
                        return;
                    }
                };
                let lang = match resolve_lang(&models, &source_lang) {
                    Ok(lang) => lang,
                    Err(e) => {
                        let _ = init_tx.send(Err(e));
                        return;
                    }
                };

                let started = Instant::now();
                let options = Options {
                    clock: Some(Box::new(move || started.elapsed().as_secs_f64())),
                    decode_rtf: DEFAULT_DECODE_RTF,
                    beam,
                    low_cpu,
                };

                let mut session = match Session::new(&models, &lang, options) {
                    Ok(s) => s,
                    Err(e) => {
                        let _ = init_tx.send(Err(AsrError::ModelLoad(e)));
                        return;
                    }
                };

                let mut mapper = UtteranceMapper::new();
                let _ = init_tx.send(Ok(()));

                while let Ok(cmd) = cmd_rx.recv() {
                    match cmd {
                        WorkerCmd::Push { pcm, reply } => {
                            let push_t0 = Instant::now();
                            let events = session.push(&pcm);
                            let push_ms = push_t0.elapsed().as_millis();
                            if push_ms >= 250 {
                                tracing::warn!(
                                    ms = push_ms,
                                    samples = pcm.len(),
                                    "TinyASR push took longer than 250ms"
                                );
                            }
                            let segs = handle_events(&mut mapper, events);
                            let _ = reply.send(Ok(segs));
                        }
                        WorkerCmd::Finish { reply } => {
                            let events = session.finish();
                            let segs = handle_events(&mut mapper, events);
                            mapper.reset();
                            let _ = reply.send(Ok(segs));
                        }
                        WorkerCmd::SetHotwords { phrases, score } => {
                            let refs: Vec<&str> = phrases.iter().map(String::as_str).collect();
                            session.set_context_phrases(&refs, score);
                        }
                        WorkerCmd::Shutdown => break,
                    }
                }
                tracing::debug!("tinyasr-worker thread exited");
            })
            .map_err(|e| AsrError::ModelLoad(format!("failed to spawn tinyasr-worker: {e}")))?;

        match init_rx.recv() {
            Ok(Ok(())) => {
                self.tx = Some(cmd_tx);
                self.handle = Some(handle);
                self.flushed = false;
                Ok(())
            }
            Ok(Err(e)) => {
                let _ = handle.join();
                Err(e)
            }
            Err(_) => {
                let _ = handle.join();
                Err(AsrError::ModelLoad(
                    "tinyasr-worker exited unexpectedly during initialization".into(),
                ))
            }
        }
    }

    fn capabilities(&self) -> EngineCaps {
        EngineCaps::TINYASR_STREAMING
    }

    fn feed_pcm(&mut self, pcm: &[f32]) -> Result<Vec<TranscriptSegment>, AsrError> {
        let tx = self.tx.as_ref().ok_or(AsrError::NotInitialized)?;
        let (reply_tx, reply_rx) = std::sync::mpsc::sync_channel(1);
        tx.send(WorkerCmd::Push {
            pcm: pcm.to_vec(),
            reply: reply_tx,
        })
        .map_err(|_| AsrError::NotInitialized)?;
        reply_rx.recv().map_err(|_| AsrError::NotInitialized)?
    }

    fn flush(&mut self) -> Result<Vec<TranscriptSegment>, AsrError> {
        let tx = self.tx.as_ref().ok_or(AsrError::NotInitialized)?;
        if self.flushed {
            return Ok(Vec::new());
        }
        self.flushed = true;
        let (reply_tx, reply_rx) = std::sync::mpsc::sync_channel(1);
        tx.send(WorkerCmd::Finish { reply: reply_tx })
            .map_err(|_| AsrError::NotInitialized)?;
        reply_rx.recv().map_err(|_| AsrError::NotInitialized)?
    }

    fn shutdown(&mut self) {
        if let Some(tx) = self.tx.take() {
            let _ = tx.send(WorkerCmd::Shutdown);
        }
        if let Some(handle) = self.handle.take() {
            let _ = handle.join();
        }
        self.flushed = false;
    }
}

impl Drop for TinyAsrAdapter {
    fn drop(&mut self) {
        self.shutdown();
    }
}

/// Offline full-context transcriber using `tinyasr::Transcription` for
/// meeting import, voice slices, and ASR engine comparison.
pub struct TinyAsrSliceDecoder {
    models: Arc<Models>,
    lang: String,
    beam: usize,
}

impl TinyAsrSliceDecoder {
    pub fn new(cfg: &AsrConfig) -> Result<Self, AsrError> {
        let dir = cfg
            .model_dir
            .as_deref()
            .ok_or_else(|| AsrError::InvalidConfig("TinyASR model_dir is not set".into()))?;
        let (models, _) = load_models(Path::new(dir), cfg.max_threads.map(|n| n as usize))?;
        let lang = resolve_lang(&models, &cfg.source_lang)?;
        Ok(Self {
            models,
            lang,
            beam: DEFAULT_BEAM,
        })
    }

    pub fn transcribe(&self, samples: &[f32]) -> Result<String, AsrError> {
        if samples.is_empty() {
            return Ok(String::new());
        }
        let mut iter = Transcription::new(&self.models, &self.lang, self.beam)
            .map_err(AsrError::ModelLoad)?;
        iter.push(samples);
        iter.finish();
        let mut all_words = Vec::new();
        for piece in iter {
            all_words.extend(piece);
        }
        Ok(join_words(&all_words))
    }

    pub fn sample_rate() -> u32 {
        TARGET_SAMPLE_RATE
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn w(text: &str, start: f32, end: f32, join: bool) -> Word {
        Word {
            text: text.to_owned(),
            start,
            end,
            join,
        }
    }

    #[test]
    fn join_words_respects_join_flag() {
        let words = vec![
            w("Hello,", 0.0, 0.3, false),
            w("world", 0.3, 0.6, false),
            w("!", 0.6, 0.7, true),
        ];
        assert_eq!(join_words(&words), "Hello, world!");

        let cjk = vec![w("你", 0.0, 0.2, false), w("好", 0.2, 0.4, true)];
        assert_eq!(join_words(&cjk), "你好");
    }

    #[test]
    fn partial_promotes_to_commit_with_same_id_and_higher_revision() {
        let mut mapper = UtteranceMapper::new();
        let p = mapper
            .on_partial(&[w("Hello", 0.0, 0.3, false)], &[w("wor", 0.3, 0.5, false)])
            .expect("partial must emit");
        assert_eq!(p.state, SegmentState::Partial);
        assert_eq!(p.text, "Hello wor");
        assert_eq!(p.revision, 1);

        let c = mapper
            .on_commit(&[w("Hello", 0.0, 0.3, false), w("world.", 0.3, 0.7, false)])
            .expect("commit must emit");
        assert_eq!(c.id, p.id, "commit must reuse open partial id");
        assert_eq!(c.state, SegmentState::Final);
        assert_eq!(c.text, "Hello world.");
        assert_eq!(c.start_ms, 0);
        assert_eq!(c.end_ms, 700);
        assert!(c.revision > p.revision);
    }

    #[test]
    fn duplicate_commit_in_same_window_is_suppressed() {
        let mut mapper = UtteranceMapper::new();
        let words = [w("Good", 1.0, 1.3, false), w("morning.", 1.3, 1.7, false)];
        assert!(mapper.on_commit(&words).is_some());
        assert!(
            mapper.on_commit(&words).is_none(),
            "identical consecutive commit should be deduplicated"
        );
    }

    #[test]
    fn discover_reports_missing_dir() {
        let err = discover_files(Path::new("/nonexistent/tinyasr-dir")).unwrap_err();
        assert!(matches!(err, AsrError::ModelLoad(_)));
    }

    #[test]
    fn discover_finds_tzf_and_vad() {
        let dir = std::env::temp_dir().join(format!("tinyasr-disc-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join(DEFAULT_MODEL_FILE), b"tzf").unwrap();
        std::fs::write(dir.join(DEFAULT_VAD_FILE), b"vad").unwrap();

        let files = discover_files(&dir).unwrap();
        assert!(files.model.ends_with(DEFAULT_MODEL_FILE));
        assert!(files.vad.ends_with(DEFAULT_VAD_FILE));
        assert!(files.para.is_none());

        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn feed_before_init_returns_not_initialized() {
        let mut engine = TinyAsrAdapter::new();
        assert!(matches!(
            engine.feed_pcm(&[0.0; 1600]),
            Err(AsrError::NotInitialized)
        ));
    }

    #[test]
    fn capabilities_match_tinyasr_streaming_with_second_pass() {
        let engine = TinyAsrAdapter::new();
        let caps = engine.capabilities();
        assert!(caps.streaming);
        assert!(caps.produces_partial);
        assert!(caps.supports_endpoint);
        assert!(!caps.requires_full_utterance);
    }

    #[test]
    #[ignore = "requires local TinyASR model in assets/models/asr-tinyasr"]
    fn transcribes_en_short_fixture_with_real_model() {
        let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("assets/models/asr-tinyasr");
        let wav = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/audio/en_short.wav");
        let samples = crate::audio::import::decode_to_16k_mono(&wav).expect("decode wav");
        let audio_secs = samples.len() as f64 / TARGET_SAMPLE_RATE as f64;

        let t0 = Instant::now();
        let mut engine = TinyAsrAdapter::new();
        engine
            .init(&AsrConfig {
                model_dir: Some(dir.to_string_lossy().into_owned()),
                source_lang: "en".into(),
                ..Default::default()
            })
            .expect("init tinyasr");
        let init_ms = t0.elapsed().as_millis();

        let t1 = Instant::now();
        let mut finals = Vec::new();
        for chunk in samples.chunks(1600) {
            for seg in engine.feed_pcm(chunk).expect("feed_pcm") {
                if seg.state.is_frozen() {
                    finals.push(seg.text);
                }
            }
        }
        for seg in engine.flush().expect("flush") {
            if seg.state.is_frozen() {
                finals.push(seg.text);
            }
        }
        let decode_ms = t1.elapsed().as_millis();
        engine.shutdown();

        let transcript = finals.join(" ");
        let rtf = (decode_ms as f64 / 1000.0) / audio_secs;
        println!(
            "TINYASR_BENCH audio_s={audio_secs:.2} init_ms={init_ms} decode_ms={decode_ms} rtf={rtf:.4} transcript={transcript:?}"
        );
        assert!(!transcript.trim().is_empty(), "transcript must not be empty");
    }
}
