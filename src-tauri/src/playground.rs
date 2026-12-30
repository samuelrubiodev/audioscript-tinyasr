//! Diagnostic & evaluation tools independent of live audio capture.
//!
//! Provides:
//! - **Translation Playground**: run LMT-60 Fast (or any local MT tier) on manual text,
//!   optionally with context, reusing the shared cached translator (no duplicate model loads).
//! - **ASR Engine Comparison**: compare TinyASR vs Zipformer on the same local audio file
//!   using real latency, RTF, segment count, and RSS measurements.

use std::path::PathBuf;
use std::time::Instant;

use serde::{Deserialize, Serialize};
use typeshare::typeshare;

use crate::asr::streaming::StreamingAdapter;
use crate::asr::tinyasr_engine::TinyAsrAdapter;
use crate::asr::{AsrEngine, TARGET_SAMPLE_RATE};
use crate::audio::import;
use crate::config::{
    AsrConfig, AsrModelTier, ComputeDevice, ComputePrecision, EngineType, MtModelTier,
    TranslateConfig, TranslateEngine, ZhScript,
};
use crate::models::catalog;
use crate::paths::{self, ModelSearchRoots};
use crate::session;
use crate::translate::glossary::translate_with_glossary_and_context;
use crate::glossary::GlossaryStore;

#[typeshare]
#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PlaygroundTranslateRequest {
    pub text: String,
    pub source_lang: String,
    pub target_lang: String,
    #[serde(default)]
    pub mt_model_tier: MtModelTier,
    #[serde(default)]
    pub precision: ComputePrecision,
    #[serde(default)]
    pub device: ComputeDevice,
    pub max_threads: Option<u8>,
    #[serde(default)]
    pub context: Vec<String>,
    #[serde(default)]
    pub use_glossary: bool,
    #[serde(default)]
    pub zh_script: ZhScript,
}

#[typeshare]
#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct PlaygroundTranslateResponse {
    pub translation: String,
    #[typeshare(serialized_as = "number")]
    pub latency_ms: u64,
    pub prompt_chars: u32,
    pub output_chars: u32,
    pub model_tier: String,
    pub precision: String,
    pub device: String,
    pub threads: u32,
    pub context_used: u32,
}

pub fn run_translate(
    roots: &ModelSearchRoots,
    glossary_dir: &std::path::Path,
    req: PlaygroundTranslateRequest,
) -> Result<PlaygroundTranslateResponse, String> {
    let text = req.text.trim();
    if text.is_empty() {
        return Err("Input text is empty".into());
    }

    let cfg = TranslateConfig {
        engine: TranslateEngine::LocalNmt,
        source_lang: req.source_lang.clone(),
        target_lang: req.target_lang.clone(),
        zh_script: req.zh_script,
        model_dir: None,
        mt_model_tier: req.mt_model_tier,
        device: req.device,
        precision: req.precision,
        max_threads: req.max_threads,
        context_window: req.context.len().min(4) as u8,
    };

    let translator = session::shared_translator(roots, &cfg)?;
    let context: Vec<String> = req
        .context
        .into_iter()
        .map(|s| s.trim().to_owned())
        .filter(|s| !s.is_empty())
        .collect();

    let t0 = Instant::now();
    let translation = {
        let mut guard = translator.lock().expect("translator mutex poisoned");
        if req.use_glossary {
            let store = GlossaryStore::new(glossary_dir);
            translate_with_glossary_and_context(
                &mut **guard,
                &store,
                &req.source_lang,
                &req.target_lang,
                text,
                &context,
            )
            .map_err(|e| e.to_string())?
        } else {
            guard
                .translate_with_context(text, &context)
                .map_err(|e| e.to_string())?
        }
    };
    let latency_ms = t0.elapsed().as_millis() as u64;
    let threads = crate::translate::resolve_threads(req.max_threads) as u32;

    Ok(PlaygroundTranslateResponse {
        prompt_chars: text.chars().count() as u32,
        output_chars: translation.chars().count() as u32,
        translation,
        latency_ms,
        model_tier: req.mt_model_tier.as_str().to_owned(),
        precision: req.precision.as_str().to_owned(),
        device: req.device.as_str().to_owned(),
        threads,
        context_used: context.len() as u32,
    })
}

#[typeshare]
#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct AsrCompareRequest {
    pub audio_path: String,
    pub source_lang: String,
    /// List of engines to evaluate: `"tinyasr"`, `"zipformer"`.
    #[serde(default)]
    pub engines: Vec<String>,
    pub asr_threads: Option<u8>,
}

#[typeshare]
#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct AsrEngineResult {
    pub engine: String,
    pub available: bool,
    pub error: Option<String>,
    pub text: String,
    #[typeshare(serialized_as = "number")]
    pub elapsed_ms: u64,
    pub rtf: Option<f64>,
    pub segments: u32,
    pub peak_rss_mb: Option<f64>,
}

#[typeshare]
#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct AsrCompareResponse {
    pub audio_path: String,
    #[typeshare(serialized_as = "number")]
    pub audio_duration_ms: u64,
    pub results: Vec<AsrEngineResult>,
}

#[cfg(target_os = "linux")]
fn current_rss_mb() -> Option<f64> {
    let status = std::fs::read_to_string("/proc/self/status").ok()?;
    for line in status.lines() {
        if let Some(rest) = line.strip_prefix("VmHWM:") {
            let kb: f64 = rest.split_whitespace().next()?.parse().ok()?;
            return Some((kb / 1024.0 * 10.0).round() / 10.0);
        }
    }
    None
}

#[cfg(not(target_os = "linux"))]
fn current_rss_mb() -> Option<f64> {
    None
}

fn eval_engine(
    label: &str,
    mut engine: Box<dyn AsrEngine>,
    cfg: &AsrConfig,
    samples: &[f32],
    audio_secs: f64,
) -> AsrEngineResult {
    let t0 = Instant::now();
    if let Err(e) = engine.init(cfg) {
        return AsrEngineResult {
            engine: label.to_owned(),
            available: false,
            error: Some(e.to_string()),
            text: String::new(),
            elapsed_ms: t0.elapsed().as_millis() as u64,
            rtf: None,
            segments: 0,
            peak_rss_mb: current_rss_mb(),
        };
    }

    let chunk_samples = (TARGET_SAMPLE_RATE as usize / 10).max(1); // 100 ms chunks
    let mut finals = Vec::new();
    let mut decode_err = None;

    for chunk in samples.chunks(chunk_samples) {
        match engine.feed_pcm(chunk) {
            Ok(segs) => {
                for seg in segs {
                    if seg.state.is_frozen() {
                        finals.push(seg.text);
                    }
                }
            }
            Err(e) => {
                decode_err = Some(e.to_string());
                break;
            }
        }
    }

    if decode_err.is_none() {
        match engine.flush() {
            Ok(segs) => {
                for seg in segs {
                    if seg.state.is_frozen() {
                        finals.push(seg.text);
                    }
                }
            }
            Err(e) => decode_err = Some(e.to_string()),
        }
    }

    engine.shutdown();
    let elapsed_ms = t0.elapsed().as_millis() as u64;
    let rtf = (audio_secs > 0.0).then_some((elapsed_ms as f64 / 1000.0) / audio_secs);

    AsrEngineResult {
        engine: label.to_owned(),
        available: true,
        error: decode_err,
        segments: finals.len() as u32,
        text: finals.join(" "),
        elapsed_ms,
        rtf,
        peak_rss_mb: current_rss_mb(),
    }
}

pub fn run_compare_asr(
    roots: &ModelSearchRoots,
    req: AsrCompareRequest,
) -> Result<AsrCompareResponse, String> {
    let path = PathBuf::from(req.audio_path.trim());
    if !path.is_file() {
        return Err(format!("Audio file not found: {}", path.display()));
    }

    let samples = import::decode_to_16k_mono(&path)?;
    let audio_secs = samples.len() as f64 / TARGET_SAMPLE_RATE as f64;
    let audio_duration_ms = (audio_secs * 1000.0).round() as u64;

    let targets: Vec<String> = if req.engines.is_empty() {
        vec!["tinyasr".to_owned(), "zipformer".to_owned()]
    } else {
        req.engines
    };

    let mut results = Vec::new();
    for target in targets {
        match target.as_str() {
            "tinyasr" => {
                let model_dir = paths::locate_asr(roots, AsrModelTier::TinyAsr)
                    .map(|r| r.path.to_string_lossy().into_owned());
                match model_dir {
                    Ok(dir) => {
                        let cfg = AsrConfig {
                            engine_type: EngineType::TinyAsr,
                            source_lang: req.source_lang.clone(),
                            model_dir: Some(dir),
                            max_threads: req.asr_threads,
                            ..Default::default()
                        };
                        let engine = TinyAsrAdapter::new().with_options(
                            req.asr_threads.map(|n| n as usize),
                            tinyasr::DEFAULT_BEAM,
                            false,
                        );
                        results.push(eval_engine(
                            "tinyasr",
                            Box::new(engine),
                            &cfg,
                            &samples,
                            audio_secs,
                        ));
                    }
                    Err(e) => results.push(AsrEngineResult {
                        engine: "tinyasr".to_owned(),
                        available: false,
                        error: Some(e),
                        text: String::new(),
                        elapsed_ms: 0,
                        rtf: None,
                        segments: 0,
                        peak_rss_mb: current_rss_mb(),
                    }),
                }
            }
            "zipformer" => {
                let entry = catalog::asr_entry(AsrModelTier::Builtin);
                let model_dir = paths::locate_asr(roots, AsrModelTier::Builtin)
                    .map(|r| r.path.to_string_lossy().into_owned());
                match model_dir {
                    Ok(dir) => {
                        let cfg = AsrConfig {
                            engine_type: EngineType::LocalStreaming,
                            source_lang: req.source_lang.clone(),
                            model_dir: Some(dir),
                            ..Default::default()
                        };
                        let engine = StreamingAdapter::new(entry);
                        results.push(eval_engine(
                            "zipformer",
                            Box::new(engine),
                            &cfg,
                            &samples,
                            audio_secs,
                        ));
                    }
                    Err(e) => results.push(AsrEngineResult {
                        engine: "zipformer".to_owned(),
                        available: false,
                        error: Some(e),
                        text: String::new(),
                        elapsed_ms: 0,
                        rtf: None,
                        segments: 0,
                        peak_rss_mb: current_rss_mb(),
                    }),
                }
            }
            other => results.push(AsrEngineResult {
                engine: other.to_owned(),
                available: false,
                error: Some(format!("Unknown ASR engine: {other}")),
                text: String::new(),
                elapsed_ms: 0,
                rtf: None,
                segments: 0,
                peak_rss_mb: current_rss_mb(),
            }),
        }
    }

    Ok(AsrCompareResponse {
        audio_path: path.display().to_string(),
        audio_duration_ms,
        results,
    })
}
