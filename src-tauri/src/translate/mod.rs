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

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CudaStatus {
    pub compiled: bool,
    pub available: bool,
    pub device_count: usize,
    pub device_name: Option<String>,
    pub compute_capability: Option<String>,
    pub vram_total_mb: Option<u64>,
    pub cublas_loadable: bool,
    pub detail: Option<String>,
}

#[cfg(feature = "cuda")]
const CUBLAS_SONAME: &str = "libcublas.so.12";

#[cfg(all(feature = "cuda", unix))]
fn probe_cublas() -> Result<(), String> {
    use std::ffi::{CStr, CString};

    let lib_name = CString::new(CUBLAS_SONAME).expect("static CUBLAS_SONAME has no NUL");
    // Match CTranslate2's cublas_stub.cc (`dlopen("libcublas.so.12", RTLD_LAZY)`).
    let handle = unsafe { libc::dlopen(lib_name.as_ptr(), libc::RTLD_LAZY) };
    if handle.is_null() {
        let err_ptr = unsafe { libc::dlerror() };
        let detail = if err_ptr.is_null() {
            "unknown dlopen error".to_owned()
        } else {
            unsafe { CStr::from_ptr(err_ptr) }
                .to_string_lossy()
                .into_owned()
        };
        return Err(format!(
            "{CUBLAS_SONAME} could not be loaded ({detail}). Ensure CUDA 12.8 libraries are registered with ldconfig or pass LD_LIBRARY_PATH=/opt/cuda-12.8/lib64."
        ));
    }
    unsafe {
        libc::dlclose(handle);
    }
    Ok(())
}

#[cfg(all(feature = "cuda", not(unix)))]
fn probe_cublas() -> Result<(), String> {
    Ok(())
}

#[cfg(feature = "cuda")]
fn query_cuda_hardware_info() -> (Option<String>, Option<String>, Option<u64>) {
    static INFO: std::sync::OnceLock<(Option<String>, Option<String>, Option<u64>)> =
        std::sync::OnceLock::new();
    INFO.get_or_init(|| {
        let output = std::process::Command::new("nvidia-smi")
            .args([
                "--query-gpu=name,compute_cap,memory.total",
                "--format=csv,noheader,nounits",
            ])
            .output()
            .ok();
        let Some(output) = output.filter(|o| o.status.success()) else {
            return (None, None, None);
        };
        let stdout = String::from_utf8_lossy(&output.stdout);
        let Some(line) = stdout.lines().next() else {
            return (None, None, None);
        };
        let mut parts = line.split(',').map(str::trim);
        let name = parts.next().filter(|s| !s.is_empty()).map(str::to_owned);
        let cap = parts.next().filter(|s| !s.is_empty()).map(str::to_owned);
        let vram = parts.next().and_then(|s| s.parse::<u64>().ok());
        (name, cap, vram)
    })
    .clone()
}

pub fn probe_cuda() -> CudaStatus {
    #[cfg(not(feature = "cuda"))]
    {
        CudaStatus {
            compiled: false,
            available: false,
            device_count: 0,
            device_name: None,
            compute_capability: None,
            vram_total_mb: None,
            cublas_loadable: false,
            detail: Some(
                "CUDA acceleration is not enabled in this CPU build (compile with --features cuda)"
                    .into(),
            ),
        }
    }

    #[cfg(feature = "cuda")]
    {
        let raw_count = ct2rs::sys::get_device_count(ct2rs::Device::CUDA);
        let device_count = raw_count.max(0) as usize;
        if device_count == 0 {
            return CudaStatus {
                compiled: true,
                available: false,
                device_count: 0,
                device_name: None,
                compute_capability: None,
                vram_total_mb: None,
                cublas_loadable: false,
                detail: Some(
                    "CUDA build enabled, but no compatible CUDA device was detected".into(),
                ),
            };
        }

        let (device_name, compute_capability, vram_total_mb) = query_cuda_hardware_info();
        match probe_cublas() {
            Ok(()) => CudaStatus {
                compiled: true,
                available: true,
                device_count,
                device_name,
                compute_capability,
                vram_total_mb,
                cublas_loadable: true,
                detail: None,
            },
            Err(err) => CudaStatus {
                compiled: true,
                available: false,
                device_count,
                device_name,
                compute_capability,
                vram_total_mb,
                cublas_loadable: false,
                detail: Some(err),
            },
        }
    }
}

pub(crate) fn classify_cuda_error(raw: &str) -> String {
    let lower = raw.to_ascii_lowercase();
    if lower.contains("out of memory")
        || lower.contains("cublas_status_alloc_failed")
        || lower.contains("cuda_error_out_of_memory")
    {
        format!(
            "CUDA out of memory on GPU: {raw}. Try a lower-memory precision (e.g. int8 or int8-float16), close other GPU applications, or explicitly switch translation back to CPU."
        )
    } else if lower.contains("libcublas")
        || (lower.contains("cublas") && (lower.contains("not found") || lower.contains("cannot be loaded")))
    {
        format!(
            "Failed to load cuBLAS runtime library dynamically: {raw}. Ensure CUDA 12.8 libraries are registered with ldconfig or pass LD_LIBRARY_PATH=/opt/cuda-12.8/lib64."
        )
    } else if lower.contains("cuda failed with error") || lower.contains("cublas failed with status") {
        format!("CUDA execution error: {raw}")
    } else {
        raw.to_owned()
    }
}

pub(crate) fn resolve_compute_type(precision: ComputePrecision) -> ct2rs::ComputeType {
    match precision {
        ComputePrecision::Auto => ct2rs::ComputeType::AUTO,
        ComputePrecision::Int8 => ct2rs::ComputeType::INT8,
        ComputePrecision::Int8Float32 => ct2rs::ComputeType::INT8_FLOAT32,
        ComputePrecision::Int8Float16 => ct2rs::ComputeType::INT8_FLOAT16,
        ComputePrecision::Float16 => ct2rs::ComputeType::FLOAT16,
        ComputePrecision::Float32 => ct2rs::ComputeType::FLOAT32,
    }
}

pub(crate) fn validate_compute_precision(
    device: ComputeDevice,
    precision: ComputePrecision,
) -> Result<(), TranslateError> {
    if device == ComputeDevice::Cpu
        && matches!(
            precision,
            ComputePrecision::Float16 | ComputePrecision::Int8Float16
        )
    {
        return Err(TranslateError::PlatformUnavailable(format!(
            "Compute precision '{}' is not supported on CPU; choose int8-float32, int8, float32, or auto, or explicitly select CUDA.",
            precision.as_str()
        )));
    }
    Ok(())
}

pub(crate) fn validate_compute_device(device: ComputeDevice) -> Result<(), TranslateError> {
    match device {
        ComputeDevice::Cpu => Ok(()),
        #[cfg(feature = "cuda")]
        ComputeDevice::Cuda => Err(TranslateError::PlatformUnavailable(
            "CUDA device selection is currently implemented only for LMT-60".into(),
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
            let status = probe_cuda();
            if status.available {
                Ok(())
            } else {
                Err(TranslateError::PlatformUnavailable(
                    status.detail.unwrap_or_else(|| {
                        "CUDA build enabled, but CUDA runtime initialization failed".into()
                    }),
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

    #[test]
    fn compute_precision_maps_to_expected_ct2_types() {
        assert_eq!(
            resolve_compute_type(ComputePrecision::Auto),
            ct2rs::ComputeType::AUTO
        );
        assert_eq!(
            resolve_compute_type(ComputePrecision::Int8),
            ct2rs::ComputeType::INT8
        );
        assert_eq!(
            resolve_compute_type(ComputePrecision::Int8Float32),
            ct2rs::ComputeType::INT8_FLOAT32
        );
        assert_eq!(
            resolve_compute_type(ComputePrecision::Int8Float16),
            ct2rs::ComputeType::INT8_FLOAT16
        );
        assert_eq!(
            resolve_compute_type(ComputePrecision::Float16),
            ct2rs::ComputeType::FLOAT16
        );
        assert_eq!(
            resolve_compute_type(ComputePrecision::Float32),
            ct2rs::ComputeType::FLOAT32
        );
    }

    #[test]
    fn fp16_precisions_are_rejected_on_cpu_but_allowed_on_cuda() {
        assert!(matches!(
            validate_compute_precision(ComputeDevice::Cpu, ComputePrecision::Float16),
            Err(TranslateError::PlatformUnavailable(_))
        ));
        assert!(matches!(
            validate_compute_precision(ComputeDevice::Cpu, ComputePrecision::Int8Float16),
            Err(TranslateError::PlatformUnavailable(_))
        ));
        assert!(validate_compute_precision(ComputeDevice::Cpu, ComputePrecision::Int8Float32).is_ok());
        assert!(validate_compute_precision(ComputeDevice::Cpu, ComputePrecision::Float32).is_ok());
        assert!(validate_compute_precision(ComputeDevice::Cpu, ComputePrecision::Auto).is_ok());
        assert!(validate_compute_precision(ComputeDevice::Cuda, ComputePrecision::Float16).is_ok());
        assert!(
            validate_compute_precision(ComputeDevice::Cuda, ComputePrecision::Int8Float16).is_ok()
        );
    }

    #[test]
    fn cuda_error_classifier_formats_oom_and_cublas_errors() {
        let oom = classify_cuda_error("CUDA failed with error out of memory");
        assert!(oom.contains("CUDA out of memory"), "{oom}");
        let cublas = classify_cuda_error("Library libcublas.so.12 is not found or cannot be loaded");
        assert!(cublas.contains("cuBLAS"), "{cublas}");
        assert!(cublas.contains("LD_LIBRARY_PATH"), "{cublas}");
        let generic = classify_cuda_error("CUDA failed with error invalid device ordinal");
        assert!(generic.contains("CUDA execution error"), "{generic}");
        assert_eq!(classify_cuda_error("plain error"), "plain error");
    }

    #[cfg(not(feature = "cuda"))]
    #[test]
    fn cuda_device_is_rejected_in_cpu_only_build() {
        let status = probe_cuda();
        assert!(!status.compiled);
        assert!(!status.available);
        assert!(matches!(
            validate_compute_device(ComputeDevice::Cuda),
            Err(TranslateError::PlatformUnavailable(_))
        ));
        assert!(matches!(
            validate_cuda_compute_device(ComputeDevice::Cuda),
            Err(TranslateError::PlatformUnavailable(_))
        ));
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn cuda_device_maps_to_ct2_cuda_in_cuda_build() {
        let status = probe_cuda();
        assert!(status.compiled);
        assert_eq!(resolve_ct2_device(ComputeDevice::Cuda), ct2rs::Device::CUDA);
        assert!(matches!(
            validate_compute_device(ComputeDevice::Cuda),
            Err(TranslateError::PlatformUnavailable(_))
        ));
    }
}
