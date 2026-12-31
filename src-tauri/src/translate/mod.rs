pub mod glossary;
pub mod lmt;
pub mod local_nmt;
#[cfg(target_os = "macos")]
pub mod mac_translation;
pub mod mock;
pub mod nllb;
pub mod queue;
pub mod script;

use std::path::Path;

use ct2rs::tokenizers::hf::Tokenizer as HfTokenizer;

use crate::config::{base_lang, ComputeDevice, ComputePrecision, TranslateConfig, ZhScript};
use crate::i18n::{tf, tr, Key};

#[derive(Debug, thiserror::Error)]
pub enum TranslateError {
    #[error("{}", tr(Key::TranslateNotInitialized))]
    NotInitialized,

    #[error("{}", tf(Key::TranslateModelLoadFailed, &[.0.as_str()]))]
    ModelLoad(String),

    #[error("{}", tf(Key::TranslateModelDirMissing, &[.0.as_str()]))]
    MissingModelFile(String),

    #[error("{}", tf(Key::TranslateUnsupportedPair, &[.from.as_str(), .to.as_str()]))]
    UnsupportedPair { from: String, to: String },

    #[error("{}", tf(Key::TranslatePlatformUnavailable, &[.0.as_str()]))]
    PlatformUnavailable(String),

    #[error("{}", tf(Key::TranslateInvalidOutput, &[.reason.as_str()]))]
    Degenerate { reason: String },

    #[error("{}", tf(Key::TranslateInternal, &[.0.as_str()]))]
    Internal(String),

    #[error("translation cancelled")]
    Cancelled,
}

const UNK_MARKERS: [&str; 2] = ["<unk>", "⁇"];

const REPEAT_MIN_LEN: usize = 8;

const REPEAT_RATIO: f32 = 0.6;

const REPEAT_FLOOR: usize = 4;

const TRAILING_RUN: usize = 4;

pub(crate) const TOKENIZER: &str = "tokenizer.json";

pub(crate) fn load_hf_tokenizer(dir: &Path) -> Result<HfTokenizer, TranslateError> {
    let mut tokenizer = HfTokenizer::from_file(dir.join(TOKENIZER))
        .map_err(|e| TranslateError::ModelLoad(format!("{}/{}: {e}", dir.display(), TOKENIZER)))?;
    tokenizer.disable_spacial_token();
    Ok(tokenizer)
}

pub(crate) fn warm_text(source_lang: &str) -> &'static str {
    match base_lang(source_lang) {
        "zh" => "你好",
        "ja" => "こんにちは",
        "ko" => "안녕하세요",
        _ => "hello",
    }
}

pub(crate) fn apply_zh_script(text: &str, zh_script: Option<ZhScript>) -> String {
    match zh_script {
        Some(ZhScript::Simplified) => script::to_simplified(text),
        Some(ZhScript::Traditional) => script::to_traditional(text),
        None => text.to_string(),
    }
}

pub fn check_model_dir(dir: &Path, files: &[&str]) -> Result<(), TranslateError> {
    let remedy = tr(Key::TranslateRemedyFetchMt);

    if !dir.is_dir() {
        return Err(TranslateError::MissingModelFile(tf(
            Key::TranslatePathMissing,
            &[&dir.display().to_string(), remedy],
        )));
    }

    for f in files {
        if !dir.join(f).is_file() {
            return Err(TranslateError::MissingModelFile(tf(
                Key::TranslateFileMissing,
                &[&dir.display().to_string(), f, remedy],
            )));
        }
    }
    Ok(())
}

pub fn degenerate_translation(text: &str) -> Option<String> {
    let t = text.trim();
    if t.is_empty() {
        return Some("empty translation".into());
    }
    if let Some(m) = UNK_MARKERS.iter().find(|m| t.contains(**m)) {
        return Some(format!("contains {m}"));
    }

    let chars: Vec<char> = t.chars().filter(|c| !c.is_whitespace()).collect();
    if chars.len() < REPEAT_FLOOR {
        return None;
    }

    let mut counts: std::collections::HashMap<char, usize> = std::collections::HashMap::new();
    for c in &chars {
        *counts.entry(*c).or_default() += 1;
    }
    let (top, n) = counts
        .iter()
        .map(|(c, n)| (*c, *n))
        .max_by_key(|(_, n)| *n)?;
    let ratio = n as f32 / chars.len() as f32;

    if n == chars.len() {
        return Some(format!("entire translation repeats character '{top}' x{n}"));
    }

    if chars.len() >= REPEAT_MIN_LEN && ratio >= REPEAT_RATIO {
        return Some(format!(
            "repetitive output: '{top}' accounts for {:.0}%",
            ratio * 100.0
        ));
    }

    if let Some(last) = chars.last() {
        let trailing = chars.iter().rev().take_while(|c| *c == last).count();
        if trailing >= TRAILING_RUN {
            return Some(format!("trailing repetition of '{last}' x{trailing}"));
        }
    }

    None
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TranslateCaps {
    pub incremental: bool,
    pub offline: bool,
    pub typical_latency_ms: u32,
}

impl TranslateCaps {
    pub const LOCAL_NMT: Self = Self {
        incremental: false,
        offline: true,
        typical_latency_ms: 300,
    };

    pub const MAC_TRANSLATION: Self = Self {
        incremental: false,
        offline: true,
        typical_latency_ms: 200,
    };

    pub const LOCAL_MULTILINGUAL: Self = Self {
        incremental: false,
        offline: true,
        typical_latency_ms: 500,
    };

    pub const LOCAL_LMT_FAST: Self = Self {
        incremental: true,
        offline: true,
        typical_latency_ms: 500,
    };

    pub const LOCAL_LMT_HIGH: Self = Self {
        incremental: true,
        offline: true,
        typical_latency_ms: 1500,
    };
}

pub(crate) fn mt_threads() -> usize {
    std::thread::available_parallelism()
        .map(|n| (n.get() / 2).clamp(2, 4))
        .unwrap_or(2)
}

pub(crate) fn resolve_threads(configured: Option<u8>) -> usize {
    configured
        .map(|n| (n as usize).clamp(1, 16))
        .unwrap_or_else(mt_threads)
}

pub(crate) fn resolve_compute_type(precision: ComputePrecision) -> ct2rs::ComputeType {
    match precision {
        ComputePrecision::Auto => ct2rs::ComputeType::DEFAULT,
        ComputePrecision::Int8 => ct2rs::ComputeType::INT8,
        ComputePrecision::Int8Float32 => ct2rs::ComputeType::INT8_FLOAT32,
        ComputePrecision::Float32 => ct2rs::ComputeType::FLOAT32,
    }
}

pub(crate) fn validate_compute_device(device: ComputeDevice) -> Result<(), TranslateError> {
    match device {
        ComputeDevice::Cpu => Ok(()),
        #[cfg(feature = "cuda")]
        ComputeDevice::Cuda => Err(TranslateError::PlatformUnavailable(
            "CUDA device selection is currently implemented only for LMT-60 Fast".into(),
        )),
        #[cfg(not(feature = "cuda"))]
        ComputeDevice::Cuda => Err(TranslateError::PlatformUnavailable(
            "CUDA acceleration is not enabled in this CPU build (compile with --features cuda for GTX 1660 Super / sm_75 support)".into(),
        )),
    }
}

pub(crate) fn validate_cuda_compute_device(device: ComputeDevice) -> Result<(), TranslateError> {
    match device {
        ComputeDevice::Cpu => Ok(()),
        #[cfg(feature = "cuda")]
        ComputeDevice::Cuda => {
            if ct2rs::sys::get_device_count(ct2rs::Device::CUDA) > 0 {
                Ok(())
            } else {
                Err(TranslateError::PlatformUnavailable(
                    "CUDA build enabled, but no compatible CUDA device was detected".into(),
                ))
            }
        }
        #[cfg(not(feature = "cuda"))]
        ComputeDevice::Cuda => Err(TranslateError::PlatformUnavailable(
            "CUDA acceleration is not enabled in this CPU build (compile with --features cuda for GTX 1660 Super / sm_75 support)".into(),
        )),
    }
}

pub(crate) fn resolve_ct2_device(device: ComputeDevice) -> ct2rs::Device {
    match device {
        ComputeDevice::Cpu => ct2rs::Device::CPU,
        #[cfg(feature = "cuda")]
        ComputeDevice::Cuda => ct2rs::Device::CUDA,
        #[cfg(not(feature = "cuda"))]
        ComputeDevice::Cuda => {
            unreachable!("validate_cuda_compute_device rejects CUDA in CPU-only builds")
        }
    }
}

/// Progressive accumulated text emitted during streaming translation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StreamProgress {
    /// Original index inside the `items` slice passed to `translate_batch_streaming`.
    pub item_index: usize,
    /// Decoding step index reported by the engine.
    pub step: usize,
    /// Accumulated readable text so far (never raw deltas to concatenate blindly).
    pub text: String,
    /// Whether this step corresponds to the end of generation for this item.
    pub is_last: bool,
}

/// Optional per-call timing statistics collected during streaming generation.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct StreamMetrics {
    pub first_token_ms: Option<u64>,
    pub first_visible_update_ms: Option<u64>,
    pub total_ms: u64,
    pub tokens_generated: usize,
    pub updates_emitted: usize,
    pub callback_overhead_us: u64,
}

pub trait Translator: Send {
    fn init(&mut self, cfg: &TranslateConfig) -> Result<(), TranslateError>;

    fn capabilities(&self) -> TranslateCaps;

    fn translate(&mut self, text: &str) -> Result<String, TranslateError>;

    /// Translates `text` using recent preceding confirmed source utterances as context.
    /// Engines without native context prompting safely fall back to `translate(text)`.
    fn translate_with_context(
        &mut self,
        text: &str,
        _context: &[String],
    ) -> Result<String, TranslateError> {
        self.translate(text)
    }

    /// Translates multiple `(text, context)` items in one call.
    /// CTranslate2 engines override this to run batched inference with length sorting;
    /// other engines fall back to sequential calls.
    fn translate_batch_with_context(
        &mut self,
        items: &[(&str, &[String])],
    ) -> Vec<Result<String, TranslateError>> {
        items
            .iter()
            .map(|(text, ctx)| self.translate_with_context(text, ctx))
            .collect()
    }

    /// Translates multiple `(text, context)` items while emitting progressive
    /// accumulated updates via `on_progress` as tokens are generated.
    /// Engines without native streaming safely fall back to `translate_batch_with_context`.
    fn translate_batch_streaming(
        &mut self,
        items: &[(&str, &[String])],
        cancel: Option<&std::sync::atomic::AtomicBool>,
        on_progress: &mut dyn FnMut(StreamProgress),
    ) -> Vec<Result<String, TranslateError>> {
        if cancel.is_some_and(|flag| flag.load(std::sync::atomic::Ordering::Relaxed)) {
            return (0..items.len())
                .map(|_| Err(TranslateError::Cancelled))
                .collect();
        }
        let results = self.translate_batch_with_context(items);
        if !cancel.is_some_and(|flag| flag.load(std::sync::atomic::Ordering::Relaxed)) {
            for (item_index, res) in results.iter().enumerate() {
                if let Ok(text) = res {
                    on_progress(StreamProgress {
                        item_index,
                        step: 0,
                        text: text.clone(),
                        is_last: true,
                    });
                }
            }
        }
        results
    }

    fn shutdown(&mut self);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mt_threads_stays_within_bounds() {
        let n = mt_threads();
        assert!((2..=4).contains(&n), "MT 线程数越界：{n}");
    }

    #[test]
    fn catches_unk_from_wrong_direction() {
        assert!(degenerate_translation("<unk>").is_some());
        assert!(degenerate_translation("他说 <unk> 和 <unk> 了").is_some());
    }

    #[test]
    fn catches_repetition_loops() {
        for s in [
            "来来来来来来",
            "的 的 的 的 的 的 的 的",
            "所以这里的关键洞见 关键是 我们需要谨慎地处理 长期间预算预算 。。。。。。。",
        ] {
            assert!(degenerate_translation(s).is_some(), "应判为退化：{s}");
        }
    }

    #[test]
    fn empty_output_is_degenerate() {
        assert!(degenerate_translation("").is_some());
        assert!(degenerate_translation("   ").is_some());
    }

    #[test]
    fn normal_translations_are_not_flagged() {
        for s in [
            "所以这里的关键洞察是我们需要处理延迟预算",
            "So the key insight here is that we need to handle the latency budget.",
            "让我来给你们讲讲架构如何将采集和推论分开。",
            "This is actually a really common mistake people make.",
            "The biggest problem with this programme is the delay.",
        ] {
            assert!(
                degenerate_translation(s).is_none(),
                "不该判为退化：{s}（{:?}）",
                degenerate_translation(s)
            );
        }
    }

    #[test]
    fn short_repeats_are_tolerated() {
        assert!(degenerate_translation("的的").is_none());
        assert!(degenerate_translation("嗯嗯").is_none());
    }

    #[test]
    fn natural_repetition_in_real_speech_survives() {
        assert!(degenerate_translation("这个真的很重要很重要").is_none());
    }

    #[test]
    fn cpu_device_is_always_allowed_and_maps_to_ct2_cpu() {
        assert!(validate_compute_device(ComputeDevice::Cpu).is_ok());
        assert!(validate_cuda_compute_device(ComputeDevice::Cpu).is_ok());
        assert_eq!(resolve_ct2_device(ComputeDevice::Cpu), ct2rs::Device::CPU);
    }

    #[cfg(not(feature = "cuda"))]
    #[test]
    fn cuda_device_is_rejected_in_cpu_only_build() {
        assert!(matches!(
            validate_compute_device(ComputeDevice::Cuda),
            Err(TranslateError::PlatformUnavailable(_))
        ));
        assert!(matches!(
            validate_cuda_compute_device(ComputeDevice::Cuda),
            Err(TranslateError::PlatformUnavailable(_))
        ));
    }
}
