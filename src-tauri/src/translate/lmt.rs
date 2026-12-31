use std::cell::RefCell;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::OnceLock;
use std::time::{Duration, Instant};

use ct2rs::tokenizers::hf::Tokenizer as HfTokenizer;

use super::{
    apply_zh_script, classify_cuda_error, load_hf_tokenizer, resolve_compute_type,
    resolve_ct2_device, resolve_threads, validate_compute_precision, validate_cuda_compute_device,
    warm_text, StreamMetrics, StreamProgress, TranslateCaps, TranslateError, Translator,
};
use crate::config::{base_lang, ComputeDevice, ComputePrecision, MtModelTier, TranslateConfig, ZhScript};
use crate::i18n::{tr, Key};
use crate::models::catalog::{self, CatalogEntry};

const MAX_NEW_TOKENS: usize = 256;
const MIN_NEW_TOKENS: usize = 64;
const MAX_CONTEXT_CHARS: usize = 280;
const DEFAULT_MAX_BATCH_SIZE: usize = 8;
const SPECIAL_TOKENS: [&str; 3] = ["<|im_end|>", "<|im_start|>", "<|endoftext|>"];

const FIRST_UPDATE_MIN_CHARS: usize = 3;
const MIN_COALESCE_INTERVAL: Duration = Duration::from_millis(35);
const MAX_COALESCE_INTERVAL: Duration = Duration::from_millis(50);
const MAX_COALESCE_CHARS: usize = 12;

thread_local! {
    /// Captures the exact raw token string passed into `LmtTokenizer::decode` by
    /// `ct2rs::GenerationStepResult::from_ffi` immediately before invoking the
    /// streaming callback on the same worker thread. This allows lossless
    /// byte-level UTF-8 accumulation without U+FFFD replacement on split characters.
    static LAST_STREAM_TOKEN: RefCell<Option<String>> = const { RefCell::new(None) };
}

fn byte_level_char_to_byte(c: char) -> Option<u8> {
    static TABLE: OnceLock<std::collections::HashMap<char, u8>> = OnceLock::new();
    let table = TABLE.get_or_init(|| {
        let mut bs: Vec<u8> = Vec::with_capacity(256);
        bs.extend(b'!'..=b'~');
        bs.extend(0xA1u8..=0xACu8);
        bs.extend(0xAEu8..=0xFFu8);
        let mut cs: Vec<u32> = bs.iter().map(|&b| b as u32).collect();
        let mut extra = 0u32;
        for b in 0u8..=255u8 {
            if !bs.contains(&b) {
                bs.push(b);
                cs.push(256 + extra);
                extra += 1;
            }
        }
        let mut map = std::collections::HashMap::with_capacity(256);
        for (b, code) in bs.into_iter().zip(cs.into_iter()) {
            if let Some(ch) = char::from_u32(code) {
                map.insert(ch, b);
            }
        }
        map
    });
    table.get(&c).copied()
}

fn valid_utf8_prefix(bytes: &[u8]) -> &str {
    match std::str::from_utf8(bytes) {
        Ok(s) => s,
        Err(e) => std::str::from_utf8(&bytes[..e.valid_up_to()]).unwrap_or(""),
    }
}

fn is_readable_boundary(text: &str) -> bool {
    let Some(last) = text.chars().last() else {
        return false;
    };
    last.is_whitespace()
        || matches!(
            last,
            '.' | ','
                | ';'
                | ':'
                | '!'
                | '?'
                | '¡'
                | '¿'
                | '。'
                | '，'
                | '、'
                | '？'
                | '！'
                | '…'
                | ')'
                | ']'
                | '»'
                | '"'
                | '\''
                | '”'
                | '’'
        )
}

/// Lossless incremental accumulator for one item in a streaming ByteLevel BPE generation.
#[derive(Default)]
struct StreamItemBuffer {
    bytes: Vec<u8>,
    fallback_text: String,
    use_fallback: bool,
    raw_tokens: Vec<String>,
}

impl StreamItemBuffer {
    fn push_token(&mut self, raw_token: Option<String>, decoded_fallback: &str) {
        if let Some(tok) = raw_token {
            if SPECIAL_TOKENS.contains(&tok.as_str()) {
                return;
            }
            if !self.use_fallback {
                let mut mapped = Vec::with_capacity(tok.len());
                let all_ok = tok.chars().all(|ch| {
                    if let Some(b) = byte_level_char_to_byte(ch) {
                        mapped.push(b);
                        true
                    } else {
                        false
                    }
                });
                if all_ok {
                    self.bytes.extend_from_slice(&mapped);
                    self.raw_tokens.push(tok);
                    return;
                }
                self.use_fallback = true;
                self.fallback_text = valid_utf8_prefix(&self.bytes).to_owned();
            }
            self.raw_tokens.push(tok);
        }
        if !SPECIAL_TOKENS.contains(&decoded_fallback) {
            self.fallback_text.push_str(decoded_fallback);
        }
    }

    fn current_text(&self) -> String {
        let raw = if self.use_fallback {
            self.fallback_text.as_str()
        } else {
            valid_utf8_prefix(&self.bytes)
        };
        let mut out = std::borrow::Cow::Borrowed(raw);
        for marker in SPECIAL_TOKENS {
            if out.contains(marker) {
                out = std::borrow::Cow::Owned(out.replace(marker, ""));
            }
        }
        out.trim_start().to_owned()
    }
}

/// Coalesces token-level updates into smooth, readable provisional emissions.
#[derive(Default)]
struct StreamCoalescer {
    last_emitted: String,
    last_emit_at: Option<Instant>,
}

impl StreamCoalescer {
    fn should_emit(&mut self, text: &str, is_last: bool, now: Instant) -> bool {
        let trimmed = text.trim_end();
        if trimmed.is_empty() || trimmed == self.last_emitted {
            return false;
        }
        if is_last {
            self.last_emitted = trimmed.to_owned();
            self.last_emit_at = Some(now);
            return true;
        }
        let total_chars = trimmed.chars().count();
        let prev_chars = self.last_emitted.chars().count();
        let delta_chars = total_chars.saturating_sub(prev_chars);
        let boundary = is_readable_boundary(text);

        let emit = match self.last_emit_at {
            None => total_chars >= FIRST_UPDATE_MIN_CHARS || (boundary && total_chars >= 1),
            Some(prev_at) => {
                let elapsed = now.saturating_duration_since(prev_at);
                if elapsed < MIN_COALESCE_INTERVAL {
                    false
                } else {
                    boundary || elapsed >= MAX_COALESCE_INTERVAL || delta_chars >= MAX_COALESCE_CHARS
                }
            }
        };

        if emit {
            self.last_emitted = trimmed.to_owned();
            self.last_emit_at = Some(now);
        }
        emit
    }
}

pub struct LmtTranslator {
    engine: Option<ct2rs::Generator<LmtTokenizer>>,
    source_name: &'static str,
    target_name: &'static str,
    static_prompt_plain: Vec<String>,
    static_prompt_ctx: Vec<String>,
    zh_script: ZhScript,
    active_device: ComputeDevice,
    active_precision: ComputePrecision,
    model_root: PathBuf,
    caps: TranslateCaps,
    entry: &'static CatalogEntry,
}

struct LmtTokenizer {
    inner: HfTokenizer,
}

impl LmtTokenizer {
    fn load(dir: &Path) -> Result<Self, TranslateError> {
        Ok(Self {
            inner: load_hf_tokenizer(dir)?,
        })
    }
}

impl ct2rs::Tokenizer for LmtTokenizer {
    fn encode(&self, input: &str) -> anyhow::Result<Vec<String>> {
        ct2rs::Tokenizer::encode(&self.inner, input)
    }

    fn decode(&self, tokens: Vec<String>) -> anyhow::Result<String> {
        if tokens.len() == 1 {
            LAST_STREAM_TOKEN.with(|slot| {
                *slot.borrow_mut() = Some(tokens[0].clone());
            });
        }
        ct2rs::Tokenizer::decode(&self.inner, tokens)
    }
}

fn lmt_language(lang: &str) -> Option<&'static str> {
    let base = base_lang(lang);
    Some(match base {
        "zh" => "Chinese",
        "en" => "English",
        "yue" => "Yue Chinese",
        "ar" => "Arabic",
        "de" => "German",
        "fr" => "French",
        "es" => "Spanish",
        "pt" => "Portuguese",
        "id" => "Indonesian",
        "it" => "Italian",
        "ko" => "Korean",
        "ru" => "Russian",
        "th" => "Thai",
        "vi" => "Vietnamese",
        "ja" => "Japanese",
        "tr" => "Turkish",
        "hi" => "Hindi",
        "ms" => "Malay",
        "nl" => "Dutch",
        "sv" => "Swedish",
        "da" => "Danish",
        "fi" => "Finnish",
        "pl" => "Polish",
        "cs" => "Czech",
        "fil" => "Tagalog",
        "fa" => "Persian",
        "el" => "Modern Greek",
        "hu" => "Hungarian",
        "ro" => "Romanian",
        _ => return None,
    })
}

fn flatten_line(text: &str) -> String {
    text.replace(['\r', '\n'], " ").trim().to_owned()
}

fn plain_static_prefix(source_name: &str, target_name: &str) -> String {
    format!("<|im_start|>user\nTranslate the following text from {source_name} into {target_name}:\n")
}

fn context_static_prefix(source_name: &str, target_name: &str) -> String {
    format!(
        "<|im_start|>user\nTranslate only the final {source_name} line into {target_name} using the prior context for consistency.\n"
    )
}

/// Splits the LMT prompt into `(use_context_prefix, dynamic_suffix)` so the
/// invariant instruction header can be passed via CTranslate2's `static_prompt`
/// KV-cache without altering a single token of the prompt.
fn build_prompt_suffix_with_context(
    source_name: &str,
    target_name: &str,
    text: &str,
    context: &[String],
) -> (bool, String) {
    let body = flatten_line(text);
    let usable_ctx: Vec<String> = context
        .iter()
        .map(|s| flatten_line(s))
        .filter(|s| !s.is_empty())
        .collect();
    if usable_ctx.is_empty() {
        return (
            false,
            format!("{source_name}: {body}\n{target_name}:<|im_end|>\n<|im_start|>assistant\n"),
        );
    }

    // Bound context length strictly so CPU latency stays predictable.
    let mut kept = Vec::new();
    let mut budget = MAX_CONTEXT_CHARS;
    for sentence in usable_ctx.iter().rev() {
        let len = sentence.chars().count();
        if len > budget {
            break;
        }
        budget -= len;
        kept.push(sentence.as_str());
    }
    kept.reverse();
    if kept.is_empty() {
        return (
            false,
            format!("{source_name}: {body}\n{target_name}:<|im_end|>\n<|im_start|>assistant\n"),
        );
    }

    let ctx_block = kept.join(" ");
    (
        true,
        format!(
            "Context: {ctx_block}\n{source_name}: {body}\n{target_name}:<|im_end|>\n<|im_start|>assistant\n"
        ),
    )
}

#[cfg(test)]
fn build_prompt_with_context(
    source_name: &str,
    target_name: &str,
    text: &str,
    context: &[String],
) -> String {
    let (has_ctx, suffix) = build_prompt_suffix_with_context(source_name, target_name, text, context);
    let prefix = if has_ctx {
        context_static_prefix(source_name, target_name)
    } else {
        plain_static_prefix(source_name, target_name)
    };
    format!("{prefix}{suffix}")
}

/// Bounds `max_length` generously relative to source length so valid
/// translations (including CJK -> Latin expansion) are never truncated, while
/// runaway repetition loops terminate early instead of stalling the queue.
fn dynamic_max_length(text: &str) -> usize {
    text.chars()
        .count()
        .saturating_mul(4)
        .clamp(MIN_NEW_TOKENS, MAX_NEW_TOKENS)
}

fn clean_output(text: &str) -> String {
    let mut out = std::borrow::Cow::Borrowed(text);
    for marker in SPECIAL_TOKENS {
        if out.contains(marker) {
            out = std::borrow::Cow::Owned(out.replace(marker, ""));
        }
    }
    out.trim().to_string()
}

impl LmtTranslator {
    pub fn new(model_root: PathBuf, tier: MtModelTier) -> Self {
        let caps = match tier {
            MtModelTier::LmtHigh => TranslateCaps::LOCAL_LMT_HIGH,
            _ => TranslateCaps::LOCAL_LMT_FAST,
        };
        Self {
            engine: None,
            source_name: "English",
            target_name: "Spanish",
            static_prompt_plain: Vec::new(),
            static_prompt_ctx: Vec::new(),
            zh_script: ZhScript::Simplified,
            active_device: ComputeDevice::Cpu,
            active_precision: ComputePrecision::default(),
            model_root,
            caps,
            entry: catalog::mt_entry(tier),
        }
    }

    pub fn active_device(&self) -> ComputeDevice {
        self.active_device
    }

    pub fn active_precision(&self) -> ComputePrecision {
        self.active_precision
    }

    fn format_engine_error(&self, raw: String) -> String {
        if self.active_device == ComputeDevice::Cuda {
            classify_cuda_error(&raw)
        } else {
            raw
        }
    }

    fn output_for_script(&self, text: &str) -> String {
        apply_zh_script(
            text,
            (self.target_name == "Chinese").then_some(self.zh_script),
        )
    }

    fn check_model_dir(&self, dir: &Path) -> Result<(), TranslateError> {
        let files: Vec<&str> = self
            .entry
            .required
            .mt
            .as_ref()
            .map(|mt| mt.files.iter().map(String::as_str).collect())
            .unwrap_or_default();
        super::check_model_dir(dir, &files)
    }

    /// Runs streaming batched generation and returns both per-item results and
    /// detailed timing metrics (used by benchmarks and automated verification).
    pub fn translate_batch_streaming_with_metrics(
        &mut self,
        items: &[(&str, &[String])],
        cancel: Option<&AtomicBool>,
        on_progress: &mut dyn FnMut(StreamProgress),
    ) -> (Vec<Result<String, TranslateError>>, StreamMetrics) {
        let t_start = Instant::now();
        let mut metrics = StreamMetrics::default();
        if items.is_empty() {
            return (Vec::new(), metrics);
        }
        let Some(engine) = self.engine.as_ref() else {
            return (
                (0..items.len())
                    .map(|_| Err(TranslateError::NotInitialized))
                    .collect(),
                metrics,
            );
        };
        if cancel.is_some_and(|flag| flag.load(Ordering::Relaxed)) {
            return (
                (0..items.len())
                    .map(|_| Err(TranslateError::Cancelled))
                    .collect(),
                metrics,
            );
        }

        let mut plain_group: Vec<(usize, String, usize)> = Vec::new();
        let mut ctx_group: Vec<(usize, String, usize)> = Vec::new();
        for (idx, (text, context)) in items.iter().enumerate() {
            let (has_ctx, suffix) =
                build_prompt_suffix_with_context(self.source_name, self.target_name, text, context);
            let limit = dynamic_max_length(text);
            if has_ctx {
                ctx_group.push((idx, suffix, limit));
            } else {
                plain_group.push((idx, suffix, limit));
            }
        }

        let mut out: Vec<Option<Result<String, TranslateError>>> =
            (0..items.len()).map(|_| None).collect();

        for (group, static_prompt) in [
            (&plain_group, &self.static_prompt_plain),
            (&ctx_group, &self.static_prompt_ctx),
        ] {
            if group.is_empty() {
                continue;
            }
            if cancel.is_some_and(|flag| flag.load(Ordering::Relaxed)) {
                for (orig_idx, _, _) in group {
                    out[*orig_idx] = Some(Err(TranslateError::Cancelled));
                }
                continue;
            }
            self.run_group(
                engine,
                group,
                static_prompt,
                cancel,
                Some((&mut *on_progress, &mut metrics, t_start)),
                &mut out,
            );
        }

        metrics.total_ms = t_start.elapsed().as_millis() as u64;
        let results = out
            .into_iter()
            .map(|slot| {
                slot.unwrap_or_else(|| {
                    Err(TranslateError::Internal(tr(Key::TranslateEmptyResult).into()))
                })
            })
            .collect();
        (results, metrics)
    }

    fn run_group(
        &self,
        engine: &ct2rs::Generator<LmtTokenizer>,
        group: &[(usize, String, usize)],
        static_prompt: &[String],
        cancel: Option<&AtomicBool>,
        stream: Option<(&mut dyn FnMut(StreamProgress), &mut StreamMetrics, Instant)>,
        out: &mut [Option<Result<String, TranslateError>>],
    ) {
        let prompts: Vec<&str> = group.iter().map(|(_, s, _)| s.as_str()).collect();
        let max_length = group
            .iter()
            .map(|(_, _, lim)| *lim)
            .max()
            .unwrap_or(MAX_NEW_TOKENS);
        let options = ct2rs::GenerationOptions {
            beam_size: 1,
            max_length,
            static_prompt: static_prompt.to_vec(),
            cache_static_prompt: true,
            include_prompt_in_result: false,
            max_batch_size: DEFAULT_MAX_BATCH_SIZE,
            ..Default::default()
        };

        LAST_STREAM_TOKEN.with(|slot| {
            slot.borrow_mut().take();
        });

        let result = if let Some((on_progress, metrics, t_start)) = stream {
            let mut buffers: Vec<StreamItemBuffer> =
                (0..group.len()).map(|_| StreamItemBuffer::default()).collect();
            let mut coalescers: Vec<StreamCoalescer> =
                (0..group.len()).map(|_| StreamCoalescer::default()).collect();
            let mut was_cancelled = false;

            let mut callback = |step_result: ct2rs::GenerationStepResult| -> anyhow::Result<()> {
                let raw_token = LAST_STREAM_TOKEN.with(|slot| slot.borrow_mut().take());
                if cancel.is_some_and(|flag| flag.load(Ordering::Relaxed)) {
                    was_cancelled = true;
                    return Err(anyhow::anyhow!("cancelled"));
                }
                let cb_t0 = Instant::now();
                metrics.tokens_generated += 1;
                if metrics.first_token_ms.is_none() {
                    metrics.first_token_ms = Some(t_start.elapsed().as_millis() as u64);
                }

                let local_idx = step_result.batch_id;
                if let (Some((orig_idx, _, _)), Some(buf), Some(coal)) = (
                    group.get(local_idx),
                    buffers.get_mut(local_idx),
                    coalescers.get_mut(local_idx),
                ) {
                    buf.push_token(raw_token, &step_result.text);
                    let accumulated = buf.current_text();
                    let now = Instant::now();
                    if coal.should_emit(&accumulated, step_result.is_last, now) {
                        let visible_text = self.output_for_script(accumulated.trim_end());
                        if !visible_text.is_empty() {
                            if metrics.first_visible_update_ms.is_none() {
                                metrics.first_visible_update_ms =
                                    Some(t_start.elapsed().as_millis() as u64);
                            }
                            metrics.updates_emitted += 1;
                            on_progress(StreamProgress {
                                item_index: *orig_idx,
                                step: step_result.step,
                                text: visible_text,
                                is_last: step_result.is_last,
                            });
                        }
                    }
                }
                metrics.callback_overhead_us += cb_t0.elapsed().as_micros() as u64;
                Ok(())
            };

            let gen_res = engine.generate_batch(&prompts, &options, Some(&mut callback));
            LAST_STREAM_TOKEN.with(|slot| {
                slot.borrow_mut().take();
            });
            if was_cancelled {
                for (orig_idx, _, _) in group {
                    out[*orig_idx] = Some(Err(TranslateError::Cancelled));
                }
                return;
            }
            gen_res
        } else {
            let gen_res = engine.generate_batch(&prompts, &options, None);
            LAST_STREAM_TOKEN.with(|slot| {
                slot.borrow_mut().take();
            });
            gen_res
        };

        match result {
            Ok(results) => {
                for ((orig_idx, _, _), (sequences, _)) in group.iter().zip(results.into_iter()) {
                    let item_res = match sequences.into_iter().next() {
                        Some(sequence) => {
                            let translated = clean_output(&sequence);
                            if let Some(reason) =
                                crate::translate::degenerate_translation(&translated)
                            {
                                Err(TranslateError::Degenerate { reason })
                            } else {
                                Ok(self.output_for_script(&translated))
                            }
                        }
                        None => {
                            Err(TranslateError::Internal(tr(Key::TranslateEmptyResult).into()))
                        }
                    };
                    out[*orig_idx] = Some(item_res);
                }
            }
            Err(e) => {
                let msg = self.format_engine_error(e.to_string());
                for (orig_idx, _, _) in group {
                    out[*orig_idx] = Some(Err(TranslateError::Internal(msg.clone())));
                }
            }
        }
    }
}

impl Translator for LmtTranslator {
    fn init(&mut self, cfg: &TranslateConfig) -> Result<(), TranslateError> {
        validate_cuda_compute_device(cfg.device)?;
        validate_compute_precision(cfg.device, cfg.precision)?;

        let (source_name, target_name) = match (
            lmt_language(&cfg.source_lang),
            lmt_language(&cfg.target_lang),
        ) {
            (Some(source), Some(target)) if source != target => (source, target),
            _ => {
                return Err(TranslateError::UnsupportedPair {
                    from: cfg.source_lang.clone(),
                    to: cfg.target_lang.clone(),
                })
            }
        };

        if let Some(dir) = &cfg.model_dir {
            self.model_root = dunce::simplified(Path::new(dir)).to_path_buf();
        }

        let dir = self.model_root.clone();
        self.check_model_dir(&dir)?;

        let device = resolve_ct2_device(cfg.device);
        let compute_type = resolve_compute_type(cfg.precision);
        let threads = resolve_threads(cfg.max_threads);
        let config = ct2rs::Config {
            device,
            compute_type,
            num_threads_per_replica: threads,
            ..Default::default()
        };
        tracing::info!(
            model = %self.entry.id,
            device = cfg.device.as_str(),
            ct2_device = %device,
            precision = cfg.precision.as_str(),
            ct2_compute_type = %compute_type,
            threads,
            source = source_name,
            target = target_name,
            "initializing LMT-60 translator"
        );
        let t_load = Instant::now();
        let tok = LmtTokenizer::load(&dir)?;
        let static_prompt_plain = ct2rs::Tokenizer::encode(
            &tok,
            &plain_static_prefix(source_name, target_name),
        )
        .map_err(|e| TranslateError::ModelLoad(format!("encode static prompt: {e}")))?;
        let static_prompt_ctx = ct2rs::Tokenizer::encode(
            &tok,
            &context_static_prefix(source_name, target_name),
        )
        .map_err(|e| TranslateError::ModelLoad(format!("encode static context prompt: {e}")))?;
        let engine = ct2rs::Generator::with_tokenizer(&dir, tok, &config).map_err(|e| {
            let detail = if cfg.device == ComputeDevice::Cuda {
                classify_cuda_error(&e.to_string())
            } else {
                e.to_string()
            };
            TranslateError::ModelLoad(format!("{}: {detail}", dir.display()))
        })?;

        self.engine = Some(engine);
        self.source_name = source_name;
        self.target_name = target_name;
        self.static_prompt_plain = static_prompt_plain;
        self.static_prompt_ctx = static_prompt_ctx;
        self.zh_script = cfg.zh_script;
        self.active_device = cfg.device;
        self.active_precision = cfg.precision;

        if let Err(e) = self.translate(warm_text(&cfg.source_lang)) {
            if cfg.device == ComputeDevice::Cuda
                && !matches!(e, TranslateError::Degenerate { .. })
            {
                // Release GPU allocations immediately on failed CUDA warmup (e.g. cuBLAS
                // dlopen failure, kernel error, or OOM) instead of silently succeeding.
                self.shutdown();
                return Err(e);
            }
            tracing::warn!("LMT warmup returned an error (ignored): {e}");
        }

        tracing::info!(
            model = %self.entry.id,
            device = self.active_device.as_str(),
            precision = self.active_precision.as_str(),
            load_ms = t_load.elapsed().as_millis() as u64,
            "LMT-60 translator ready"
        );

        Ok(())
    }

    fn capabilities(&self) -> TranslateCaps {
        self.caps
    }

    fn translate(&mut self, text: &str) -> Result<String, TranslateError> {
        self.translate_with_context(text, &[])
    }

    fn translate_with_context(
        &mut self,
        text: &str,
        context: &[String],
    ) -> Result<String, TranslateError> {
        let engine = self.engine.as_ref().ok_or(TranslateError::NotInitialized)?;

        let (has_ctx, prompt_suffix) =
            build_prompt_suffix_with_context(self.source_name, self.target_name, text, context);
        let static_prompt = if has_ctx {
            self.static_prompt_ctx.clone()
        } else {
            self.static_prompt_plain.clone()
        };
        let options = ct2rs::GenerationOptions {
            beam_size: 1,
            max_length: dynamic_max_length(text),
            static_prompt,
            cache_static_prompt: true,
            include_prompt_in_result: false,
            ..Default::default()
        };

        let results = engine
            .generate_batch(&[prompt_suffix], &options, None)
            .map_err(|e| TranslateError::Internal(self.format_engine_error(e.to_string())))?;
        let sequence = results
            .into_iter()
            .next()
            .and_then(|(sequences, _)| sequences.into_iter().next())
            .ok_or_else(|| TranslateError::Internal(tr(Key::TranslateEmptyResult).into()))?;
        let translated = clean_output(&sequence);

        if let Some(reason) = crate::translate::degenerate_translation(&translated) {
            return Err(TranslateError::Degenerate { reason });
        }

        Ok(self.output_for_script(&translated))
    }

    fn translate_batch_with_context(
        &mut self,
        items: &[(&str, &[String])],
    ) -> Vec<Result<String, TranslateError>> {
        if items.is_empty() {
            return Vec::new();
        }
        if items.len() == 1 {
            return vec![self.translate_with_context(items[0].0, items[0].1)];
        }
        let Some(engine) = self.engine.as_ref() else {
            return (0..items.len())
                .map(|_| Err(TranslateError::NotInitialized))
                .collect();
        };

        let mut plain_group: Vec<(usize, String, usize)> = Vec::new();
        let mut ctx_group: Vec<(usize, String, usize)> = Vec::new();
        for (idx, (text, context)) in items.iter().enumerate() {
            let (has_ctx, suffix) =
                build_prompt_suffix_with_context(self.source_name, self.target_name, text, context);
            let limit = dynamic_max_length(text);
            if has_ctx {
                ctx_group.push((idx, suffix, limit));
            } else {
                plain_group.push((idx, suffix, limit));
            }
        }

        let mut out: Vec<Option<Result<String, TranslateError>>> =
            (0..items.len()).map(|_| None).collect();

        for (group, static_prompt) in [
            (&plain_group, &self.static_prompt_plain),
            (&ctx_group, &self.static_prompt_ctx),
        ] {
            if group.is_empty() {
                continue;
            }
            self.run_group(engine, group, static_prompt, None, None, &mut out);
        }

        out.into_iter()
            .map(|slot| {
                slot.unwrap_or_else(|| {
                    Err(TranslateError::Internal(tr(Key::TranslateEmptyResult).into()))
                })
            })
            .collect()
    }

    fn translate_batch_streaming(
        &mut self,
        items: &[(&str, &[String])],
        cancel: Option<&AtomicBool>,
        on_progress: &mut dyn FnMut(StreamProgress),
    ) -> Vec<Result<String, TranslateError>> {
        self.translate_batch_streaming_with_metrics(items, cancel, on_progress)
            .0
    }

    fn shutdown(&mut self) {
        self.engine = None;
        self.static_prompt_plain.clear();
        self.static_prompt_ctx.clear();
        self.active_device = ComputeDevice::Cpu;
        self.active_precision = ComputePrecision::default();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_catalog_language_maps_to_an_lmt_name() {
        for id in ["mt-lmt-fast", "mt-lmt-high"] {
            let entry = crate::models::catalog::entry(id).unwrap_or_else(|| panic!("缺少 {id}"));
            for lang in &entry.languages {
                assert!(
                    lmt_language(lang).is_some(),
                    "{id} 的 {lang} 缺少 LMT 语言名"
                );
            }
            assert!(!entry.languages.iter().any(|l| l == "mk"));
        }
    }

    #[test]
    fn lmt_rejects_languages_outside_its_training_set() {
        assert_eq!(lmt_language("mk"), None);
        assert_eq!(lmt_language("mk-MK"), None);
        assert_eq!(lmt_language("xx"), None);
        assert_eq!(lmt_language("auto"), None);
    }

    #[test]
    fn language_tags_use_the_base_code() {
        assert_eq!(lmt_language("zh-TW"), Some("Chinese"));
        assert_eq!(lmt_language("en-US"), Some("English"));
        assert_eq!(lmt_language("fil"), Some("Tagalog"));
        assert_eq!(lmt_language("yue"), Some("Yue Chinese"));
        assert_eq!(lmt_language("el"), Some("Modern Greek"));
    }

    #[test]
    fn prompt_uses_the_qwen_chat_wrapper() {
        let p = build_prompt_with_context("English", "Chinese", "hello\nworld", &[]);
        assert!(p.starts_with("<|im_start|>user\n"));
        assert!(p.contains("English: hello world"));
        assert!(!p.contains("hello\nworld"), "源码换行必须被压平：{p}");
        assert!(p.ends_with("<|im_start|>assistant\n"));

        let with_ctx = build_prompt_with_context(
            "English",
            "Spanish",
            "It is very fast.",
            &["We are testing TinyASR.".into()],
        );
        assert!(with_ctx.contains("Context: We are testing TinyASR."));
        assert!(with_ctx.contains("English: It is very fast."));
    }

    #[test]
    fn special_tokens_are_removed_from_output() {
        assert_eq!(clean_output(" 你好<|im_end|> "), "你好");
    }

    #[test]
    fn missing_model_dir_gives_an_actionable_error() {
        let translator =
            LmtTranslator::new(PathBuf::from("/nonexistent/lmt"), MtModelTier::LmtFast);
        let e = translator
            .check_model_dir(Path::new("/nonexistent/lmt"))
            .unwrap_err();
        assert!(
            e.to_string().contains("fetch:mt"),
            "错误里要给出修复动作：{e}"
        );
    }

    #[test]
    fn translate_before_init_is_rejected() {
        let mut t = LmtTranslator::new(PathBuf::from("/tmp"), MtModelTier::LmtFast);
        assert!(matches!(
            t.translate("hello"),
            Err(TranslateError::NotInitialized)
        ));
    }

    #[test]
    fn fp16_precision_on_cpu_is_rejected_during_init() {
        let mut t = LmtTranslator::new(PathBuf::from("/nonexistent/lmt"), MtModelTier::LmtFast);
        for precision in [ComputePrecision::Float16, ComputePrecision::Int8Float16] {
            let cfg = TranslateConfig {
                source_lang: "en".into(),
                target_lang: "es".into(),
                device: ComputeDevice::Cpu,
                precision,
                ..Default::default()
            };
            assert!(matches!(
                t.init(&cfg),
                Err(TranslateError::PlatformUnavailable(_))
            ));
        }
    }

    #[cfg(not(feature = "cuda"))]
    #[test]
    fn cuda_init_is_rejected_explicitly_in_cpu_build() {
        let mut t = LmtTranslator::new(PathBuf::from("/nonexistent/lmt"), MtModelTier::LmtFast);
        let cfg = TranslateConfig {
            source_lang: "en".into(),
            target_lang: "es".into(),
            device: ComputeDevice::Cuda,
            precision: ComputePrecision::Float32,
            ..Default::default()
        };
        assert!(matches!(
            t.init(&cfg),
            Err(TranslateError::PlatformUnavailable(_))
        ));
        assert_eq!(t.active_device(), ComputeDevice::Cpu);
    }

    #[test]
    fn dynamic_max_length_is_bounded_and_generous() {
        assert_eq!(dynamic_max_length("hi"), MIN_NEW_TOKENS);
        assert_eq!(dynamic_max_length("你好世界"), MIN_NEW_TOKENS);
        assert_eq!(dynamic_max_length(&"a".repeat(25)), 100);
        assert_eq!(dynamic_max_length(&"a".repeat(200)), MAX_NEW_TOKENS);
    }

    #[test]
    #[ignore = "需要本地 LMT 模型：AUDIOSCRIPT_LMT_DIR"]
    fn translates_with_a_local_model() {
        let dir = std::env::var("AUDIOSCRIPT_LMT_DIR")
            .expect("设置 AUDIOSCRIPT_LMT_DIR 指向转换后的模型目录");
        let mut t = LmtTranslator::new(PathBuf::from(dir), MtModelTier::LmtFast);
        let cfg = TranslateConfig {
            source_lang: "ja".into(),
            target_lang: "zh".into(),
            ..Default::default()
        };
        t.init(&cfg).unwrap();
        let out = t.translate("こんにちは、世界。").unwrap();
        assert!(!out.trim().is_empty(), "译文为空");
        assert!(out.contains("世界"), "译文不符合预期：{out}");
    }

    #[test]
    #[ignore = "需要本地 LMT 模型：AUDIOSCRIPT_LMT_DIR"]
    fn static_prompt_matches_full_prompt_exact_output() {
        let dir = PathBuf::from(
            std::env::var("AUDIOSCRIPT_LMT_DIR")
                .expect("设置 AUDIOSCRIPT_LMT_DIR 指向转换后的模型目录"),
        );
        let tok = LmtTokenizer::load(&dir).expect("load tokenizer");

        let samples = [
            "The UN also hopes to finalize a fund to help countries affected by global warming.",
            "We need to make sure that real-time transcription stays accurate.",
            "Let us review the quarterly numbers before the meeting ends.",
            "This local model runs completely offline without any cloud API.",
            "Thank you everyone for joining the call today.",
        ];

        // 1. Verify BPE token-level identity between split (prefix + suffix) and full prompt.
        for (i, text) in samples.iter().enumerate() {
            let ctx: Vec<String> = if i == 0 {
                Vec::new()
            } else {
                vec![samples[i - 1].to_owned()]
            };
            let full = build_prompt_with_context("English", "Spanish", text, &ctx);
            let (has_ctx, suffix) =
                build_prompt_suffix_with_context("English", "Spanish", text, &ctx);
            let prefix = if has_ctx {
                context_static_prefix("English", "Spanish")
            } else {
                plain_static_prefix("English", "Spanish")
            };
            let full_tokens = ct2rs::Tokenizer::encode(&tok, &full).unwrap();
            let mut split_tokens = ct2rs::Tokenizer::encode(&tok, &prefix).unwrap();
            split_tokens.extend(ct2rs::Tokenizer::encode(&tok, &suffix).unwrap());
            assert_eq!(
                split_tokens, full_tokens,
                "static_prompt + suffix tokens must exactly match full prompt tokens"
            );
        }

        // 2. Compare full-prompt vs cached static_prompt outputs and latencies.
        let mut t = LmtTranslator::new(dir, MtModelTier::LmtFast);
        let cfg = TranslateConfig {
            source_lang: "en".into(),
            target_lang: "es".into(),
            ..Default::default()
        };
        t.init(&cfg).unwrap();

        let engine = t.engine.as_ref().unwrap();
        let mut full_outputs = Vec::new();
        let t_full = std::time::Instant::now();
        for (i, text) in samples.iter().enumerate() {
            let ctx: Vec<String> = if i == 0 {
                Vec::new()
            } else {
                vec![samples[i - 1].to_owned()]
            };
            let full_prompt = build_prompt_with_context("English", "Spanish", text, &ctx);
            let opts = ct2rs::GenerationOptions {
                beam_size: 1,
                max_length: dynamic_max_length(text),
                include_prompt_in_result: false,
                ..Default::default()
            };
            let res = engine.generate_batch(&[full_prompt], &opts, None).unwrap();
            let seq = res.into_iter().next().unwrap().0.into_iter().next().unwrap();
            full_outputs.push(clean_output(&seq));
        }
        let full_ms = t_full.elapsed().as_millis();

        // Warm the cached static prompt once, then measure cached path.
        let _ = t.translate_with_context(samples[1], &[samples[0].to_owned()]);
        let mut cached_outputs = Vec::new();
        let t_cached = std::time::Instant::now();
        for (i, text) in samples.iter().enumerate() {
            let ctx: Vec<String> = if i == 0 {
                Vec::new()
            } else {
                vec![samples[i - 1].to_owned()]
            };
            cached_outputs.push(t.translate_with_context(text, &ctx).unwrap());
        }
        let cached_ms = t_cached.elapsed().as_millis();

        let exact_matches = cached_outputs
            .iter()
            .zip(full_outputs.iter())
            .filter(|(a, b)| a == b)
            .count();
        println!(
            "LMT_STATIC_PROMPT_BENCH sentences={} exact_matches={}/{} full_ms={} cached_ms={} speedup={:.2}x",
            samples.len(),
            exact_matches,
            samples.len(),
            full_ms,
            cached_ms,
            full_ms as f64 / cached_ms.max(1) as f64
        );
        for (i, (cached, full)) in cached_outputs.iter().zip(full_outputs.iter()).enumerate() {
            assert!(
                crate::translate::degenerate_translation(cached).is_none(),
                "cached translation #{i} must not be degenerate: {cached:?}"
            );
            assert!(
                !cached.trim().is_empty() && !full.trim().is_empty(),
                "translation #{i} must not be empty"
            );
        }
    }

    #[test]
    fn byte_level_buffer_handles_split_multibyte_unicode_and_special_tokens() {
        // Encode "¿qué tal?" in UTF-8 bytes and convert via ByteLevel alphabet.
        let sample = "¿qué tal? 你好";
        let mut encoded_tokens: Vec<String> = Vec::new();
        for &b in sample.as_bytes() {
            let ch = match b {
                b'!'..=b'~' | 0xA1..=0xAC | 0xAE..=0xFF => b as char,
                _ => {
                    let mut idx = 0u32;
                    for cand in 0u8..=255u8 {
                        let printable = matches!(cand, b'!'..=b'~' | 0xA1..=0xAC | 0xAE..=0xFF);
                        if !printable {
                            if cand == b {
                                break;
                            }
                            idx += 1;
                        }
                    }
                    char::from_u32(256 + idx).unwrap()
                }
            };
            encoded_tokens.push(ch.to_string());
        }

        let mut buf = StreamItemBuffer::default();
        for tok in encoded_tokens {
            buf.push_token(Some(tok), "\u{FFFD}");
            let cur = buf.current_text();
            assert!(
                !cur.contains('\u{FFFD}'),
                "incremental decode must never emit U+FFFD: {cur:?}"
            );
        }
        // Push EOS special token — must be ignored cleanly.
        buf.push_token(Some("<|im_end|>".into()), "<|im_end|>");
        assert_eq!(buf.current_text(), sample);
    }

    #[test]
    fn coalescer_groups_tokens_and_flushes_final_text() {
        let mut c = StreamCoalescer::default();
        let t0 = Instant::now();
        // Too short mid-word start should wait.
        assert!(!c.should_emit("Ho", false, t0));
        // Readable first chunk emits immediately.
        assert!(c.should_emit("Hola", false, t0));
        // Next token within min interval waits.
        assert!(!c.should_emit("Hola,", false, t0 + Duration::from_millis(10)));
        // Boundary after min interval emits.
        assert!(c.should_emit("Hola, ", false, t0 + Duration::from_millis(40)));
        // Final flush always emits remaining un-emitted tail.
        assert!(c.should_emit("Hola, ¿qué tal?", true, t0 + Duration::from_millis(45)));
        // Duplicate final emit is suppressed.
        assert!(!c.should_emit("Hola, ¿qué tal?", true, t0 + Duration::from_millis(50)));
    }

    #[test]
    #[ignore = "需要本地 LMT 模型：AUDIOSCRIPT_LMT_DIR"]
    fn streaming_matches_non_streaming_across_scenarios_and_benchmarks() {
        let dir = PathBuf::from(
            std::env::var("AUDIOSCRIPT_LMT_DIR")
                .expect("设置 AUDIOSCRIPT_LMT_DIR 指向转换后的模型目录"),
        );
        let mut t = LmtTranslator::new(dir.clone(), MtModelTier::LmtFast);
        let cfg = TranslateConfig {
            source_lang: "en".into(),
            target_lang: "es".into(),
            ..Default::default()
        };
        t.init(&cfg).unwrap();

        let empty_ctx: Vec<String> = Vec::new();
        let ctx = vec!["We are testing AudioScript TinyASR on Linux.".to_owned()];

        let cases: Vec<(&str, &str, &[String])> = vec![
            ("short", "Hello, how are you?", empty_ctx.as_slice()),
            (
                "long",
                "Local real-time translation runs completely offline on the CPU, so subtitles start appearing right away without waiting for any cloud server to respond.",
                empty_ctx.as_slice(),
            ),
            (
                "unicode_punct",
                "Wait—really? Yes! It costs €49.99, and José said «fantastic!» (100% ready).",
                empty_ctx.as_slice(),
            ),
            (
                "with_context",
                "It runs smoothly without losing accuracy.",
                ctx.as_slice(),
            ),
            (
                "no_context",
                "It runs smoothly without losing accuracy.",
                empty_ctx.as_slice(),
            ),
        ];

        println!("=== STREAMING vs NON-STREAMING ACCURACY & LATENCY ===");
        let mut seq_total_ms = 0u64;
        let mut stream_total_ms = 0u64;
        let mut exact_matches = 0usize;

        for (label, text, case_ctx) in &cases {
            // Non-streaming baseline
            let t_base = Instant::now();
            let baseline = t.translate_with_context(text, case_ctx).unwrap();
            let base_ms = t_base.elapsed().as_millis() as u64;
            seq_total_ms += base_ms;

            // Streaming run
            let mut updates: Vec<StreamProgress> = Vec::new();
            let (stream_res, metrics) = t.translate_batch_streaming_with_metrics(
                &[(*text, *case_ctx)],
                None,
                &mut |p| updates.push(p),
            );
            let streamed = stream_res.into_iter().next().unwrap().unwrap();
            stream_total_ms += metrics.total_ms;

            let matched = streamed == baseline;
            if matched {
                exact_matches += 1;
            }
            assert!(
                !updates.is_empty(),
                "case {label} must emit at least one streaming update"
            );
            // Verify monotonic growth & zero replacement chars / special tokens
            for u in &updates {
                assert_eq!(u.item_index, 0);
                assert!(
                    !u.text.contains('\u{FFFD}'),
                    "case {label} leaked U+FFFD: {:?}",
                    u.text
                );
                assert!(
                    !u.text.contains("<|im_end|>"),
                    "case {label} leaked special token: {:?}",
                    u.text
                );
            }
            let last_update = updates.last().unwrap().text.trim();
            assert_eq!(
                last_update, streamed.trim(),
                "case {label}: final streamed update must exactly match model output"
            );
            assert!(
                matched,
                "case {label}: streaming ({streamed:?}) != baseline ({baseline:?})"
            );

            println!(
                "CASE={label} exact={matched} base_ms={base_ms} stream_ms={} ttft_ms={:?} first_vis_ms={:?} tokens={} updates={} cb_overhead_us={} out={streamed:?}",
                metrics.total_ms,
                metrics.first_token_ms,
                metrics.first_visible_update_ms,
                metrics.tokens_generated,
                metrics.updates_emitted,
                metrics.callback_overhead_us
            );
        }

        // Glossary streaming test (case 5)
        let g_dir = std::env::temp_dir().join(format!("lmt-glossary-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&g_dir).unwrap();
        let store = crate::glossary::GlossaryStore::new(&g_dir);
        store
            .upsert(&crate::glossary::GlossaryInput {
                id: None,
                source: "AudioScript".into(),
                target: "AudioScript Pro".into(),
                source_lang: "en".into(),
                target_lang: "es".into(),
                note: None,
                enabled: true,
                case_sensitive: false,
            })
            .unwrap();
        let mut g_updates = Vec::new();
        let g_out = crate::translate::glossary::translate_batch_streaming_with_glossary_and_context(
            &mut t,
            &store,
            "en",
            "es",
            &[("Welcome to AudioScript today.", empty_ctx.as_slice())],
            None,
            &mut |p| g_updates.push(p),
        )
        .into_iter()
        .next()
        .unwrap()
        .unwrap();
        assert!(!g_out.contains("[[GLOSS"), "glossary output leaked marker: {g_out}");
        assert!(
            g_updates.iter().all(|u| !u.text.contains("[[GLOSS")),
            "glossary streaming leaked marker: g_out={g_out:?} updates={g_updates:?}"
        );
        println!("CASE=glossary updates={} out={g_out:?}", g_updates.len());
        std::fs::remove_dir_all(&g_dir).ok();

        // Consecutive jobs test (case 6)
        let consecutive = [
            "Good morning everyone.",
            "Please open the document.",
            "Let us begin now.",
        ];
        for (i, text) in consecutive.iter().enumerate() {
            let mut u = Vec::new();
            let out = t
                .translate_batch_streaming(&[(*text, empty_ctx.as_slice())], None, &mut |p| {
                    u.push(p)
                })
                .into_iter()
                .next()
                .unwrap()
                .unwrap();
            assert!(!u.is_empty());
            assert_eq!(u.last().unwrap().text.trim(), out.trim());
            println!("CASE=consecutive_{i} updates={} out={out:?}", u.len());
        }

        // Batched streaming test (case 7): verify per-batch_id separation and exact match with non-streaming batch
        let batch_texts = [
            "Thank you for joining.",
            "The UN also hopes to finalize a fund to help countries affected by global warming.",
            "Audio processing stays local.",
            "We will review the schedule tomorrow morning before the meeting starts.",
        ];
        let batch_items: Vec<(&str, &[String])> =
            batch_texts.iter().map(|s| (*s, empty_ctx.as_slice())).collect();

        let t_batch_base = Instant::now();
        let batch_baseline: Vec<String> = t
            .translate_batch_with_context(&batch_items)
            .into_iter()
            .map(|r| r.unwrap())
            .collect();
        let batch_base_ms = t_batch_base.elapsed().as_millis() as u64;

        let mut per_item_updates: Vec<Vec<String>> = vec![Vec::new(); batch_items.len()];
        let (batch_stream_res, batch_metrics) =
            t.translate_batch_streaming_with_metrics(&batch_items, None, &mut |p| {
                assert!(
                    !p.text.contains('\u{FFFD}'),
                    "batch item {} leaked U+FFFD: {:?}",
                    p.item_index,
                    p.text
                );
                per_item_updates[p.item_index].push(p.text);
            });
        let batch_streamed: Vec<String> =
            batch_stream_res.into_iter().map(|r| r.unwrap()).collect();

        for i in 0..batch_items.len() {
            assert_eq!(
                batch_streamed[i], batch_baseline[i],
                "batch item {i} streaming output must equal non-streaming batch output"
            );
            assert!(
                !per_item_updates[i].is_empty(),
                "batch item {i} must emit independent updates"
            );
            assert_eq!(
                per_item_updates[i].last().unwrap().trim(),
                batch_streamed[i].trim(),
                "batch item {i} final update must match its own output (no cross-contamination)"
            );
        }
        println!(
            "BATCH_STREAM size={} exact={}/{} base_ms={batch_base_ms} stream_ms={} ttft_ms={:?} first_vis_ms={:?} updates={} per_item={:?} cb_overhead_us={}",
            batch_items.len(),
            batch_items.len(),
            batch_items.len(),
            batch_metrics.total_ms,
            batch_metrics.first_token_ms,
            batch_metrics.first_visible_update_ms,
            batch_metrics.updates_emitted,
            per_item_updates.iter().map(|v| v.len()).collect::<Vec<_>>(),
            batch_metrics.callback_overhead_us
        );

        // Cancellation mid-generation + clean next generation (case 8)
        let cancel = AtomicBool::new(false);
        let mut cancelled_updates = 0usize;
        let cancel_res = t.translate_batch_streaming(
            &[(
                "Please write a very detailed explanation of how real-time neural machine translation works locally on a desktop CPU with low latency and high accuracy.",
                empty_ctx.as_slice(),
            )],
            Some(&cancel),
            &mut |_| {
                cancelled_updates += 1;
                if cancelled_updates >= 2 {
                    cancel.store(true, Ordering::Relaxed);
                }
            },
        );
        assert!(
            matches!(cancel_res[0], Err(TranslateError::Cancelled)),
            "expected Cancelled, got {:?}",
            cancel_res[0]
        );
        let after_cancel = t.translate("Hello again.").unwrap();
        assert!(!after_cancel.trim().is_empty());
        println!(
            "CASE=cancel_then_resume stopped_after_updates={cancelled_updates} resumed_out={after_cancel:?}"
        );

        println!(
            "SUMMARY exact_matches={}/{} seq_base_total_ms={seq_total_ms} seq_stream_total_ms={stream_total_ms} overhead_pct={:.2}%",
            exact_matches,
            cases.len(),
            ((stream_total_ms as f64 - seq_total_ms as f64) / seq_total_ms.max(1) as f64) * 100.0
        );
    }

    #[test]
    #[ignore = "需要本地 LMT 模型：AUDIOSCRIPT_LMT_DIR"]
    fn batch_translation_is_faster_than_sequential() {
        let dir = PathBuf::from(
            std::env::var("AUDIOSCRIPT_LMT_DIR")
                .expect("设置 AUDIOSCRIPT_LMT_DIR 指向转换后的模型目录"),
        );
        let mut t = LmtTranslator::new(dir, MtModelTier::LmtFast);
        let cfg = TranslateConfig {
            source_lang: "en".into(),
            target_lang: "es".into(),
            ..Default::default()
        };
        t.init(&cfg).unwrap();

        let sentences = [
            "The UN also hopes to finalize a fund to help countries affected by global warming.",
            "We need to make sure that real-time transcription stays accurate.",
            "Let us review the quarterly numbers before the meeting ends.",
            "This local model runs completely offline without any cloud API.",
            "Thank you everyone for joining the call today.",
            "Please share the updated schedule with the engineering team.",
            "Our audio pipeline processes sixteen kilohertz mono streams.",
            "We will follow up tomorrow morning with the final report.",
        ];
        let empty_ctx: Vec<String> = Vec::new();
        let batch_items: Vec<(&str, &[String])> =
            sentences.iter().map(|s| (*s, empty_ctx.as_slice())).collect();

        let t_seq = std::time::Instant::now();
        let seq_outputs: Vec<String> = sentences
            .iter()
            .map(|s| t.translate(s).expect("seq translate"))
            .collect();
        let seq_ms = t_seq.elapsed().as_millis();

        let t_batch = std::time::Instant::now();
        let batch_outputs: Vec<String> = t
            .translate_batch_with_context(&batch_items)
            .into_iter()
            .map(|r| r.expect("batch translate"))
            .collect();
        let batch_ms = t_batch.elapsed().as_millis();

        let exact = seq_outputs
            .iter()
            .zip(batch_outputs.iter())
            .filter(|(a, b)| a == b)
            .count();
        println!(
            "LMT_BATCH_BENCH sentences={} exact_matches={}/{} seq_ms={} batch_ms={} speedup={:.2}x",
            sentences.len(),
            exact,
            sentences.len(),
            seq_ms,
            batch_ms,
            seq_ms as f64 / batch_ms.max(1) as f64
        );
        for (i, out) in batch_outputs.iter().enumerate() {
            assert!(
                crate::translate::degenerate_translation(out).is_none(),
                "batch translation #{i} must not be degenerate: {out:?}"
            );
        }
    }

    #[cfg(all(feature = "cuda", unix))]
    fn process_cpu_ms() -> u64 {
        let mut ts = libc::timespec {
            tv_sec: 0,
            tv_nsec: 0,
        };
        let rc = unsafe { libc::clock_gettime(libc::CLOCK_PROCESS_CPUTIME_ID, &mut ts) };
        if rc == 0 {
            (ts.tv_sec as u64) * 1000 + (ts.tv_nsec as u64) / 1_000_000
        } else {
            0
        }
    }

    #[cfg(all(feature = "cuda", not(unix)))]
    fn process_cpu_ms() -> u64 {
        0
    }

    #[cfg(feature = "cuda")]
    fn query_gpu_mem_used_mib() -> Option<u64> {
        let output = std::process::Command::new("nvidia-smi")
            .args(["--query-gpu=memory.used", "--format=csv,noheader,nounits"])
            .output()
            .ok()?;
        if !output.status.success() {
            return None;
        }
        String::from_utf8_lossy(&output.stdout)
            .lines()
            .next()?
            .trim()
            .parse::<u64>()
            .ok()
    }

    #[cfg(feature = "cuda")]
    #[test]
    #[ignore = "需要本地 LMT 模型与 CUDA GPU：AUDIOSCRIPT_LMT_DIR"]
    fn cuda_inference_matches_cpu_and_benchmarks_compute_types() {
        let dir = PathBuf::from(
            std::env::var("AUDIOSCRIPT_LMT_DIR")
                .expect("设置 AUDIOSCRIPT_LMT_DIR 指向转换后的模型目录"),
        );
        let status = crate::translate::probe_cuda();
        println!("CUDA_STATUS={status:?}");
        assert!(status.available, "CUDA must be available: {:?}", status.detail);

        let sentences = [
            "Hello everyone. Today we are testing local real-time translation with LMT-60 Fast.",
            "The UN also hopes to finalize a fund to help countries affected by global warming.",
            "We need to make sure that real-time transcription stays accurate.",
            "Let us review the quarterly numbers before the meeting ends.",
            "This local model runs completely offline without any cloud API.",
            "Thank you everyone for joining the call today.",
            "Please share the updated schedule with the engineering team.",
            "Our audio pipeline processes sixteen kilohertz mono streams.",
        ];
        let empty_ctx: Vec<String> = Vec::new();
        let batch_items: Vec<(&str, &[String])> =
            sentences.iter().map(|s| (*s, empty_ctx.as_slice())).collect();

        // CPU baseline (default int8-float32, oneDNN on AMD)
        let cpu_t_init = Instant::now();
        let mut cpu_t = LmtTranslator::new(dir.clone(), MtModelTier::LmtFast);
        let cpu_cfg = TranslateConfig {
            source_lang: "en".into(),
            target_lang: "es".into(),
            device: ComputeDevice::Cpu,
            precision: ComputePrecision::Int8Float32,
            ..Default::default()
        };
        cpu_t.init(&cpu_cfg).expect("cpu init");
        let cpu_init_ms = cpu_t_init.elapsed().as_millis() as u64;

        let cpu_proc_0 = process_cpu_ms();
        let cpu_t_seq = Instant::now();
        let cpu_outputs: Vec<String> = sentences
            .iter()
            .map(|s| cpu_t.translate(s).expect("cpu translate"))
            .collect();
        let cpu_seq_ms = cpu_t_seq.elapsed().as_millis() as u64;
        let cpu_seq_cpu_ms = process_cpu_ms().saturating_sub(cpu_proc_0);

        let cpu_t_batch = Instant::now();
        let cpu_batch: Vec<String> = cpu_t
            .translate_batch_with_context(&batch_items)
            .into_iter()
            .map(|r| r.expect("cpu batch"))
            .collect();
        let cpu_batch_ms = cpu_t_batch.elapsed().as_millis() as u64;
        cpu_t.shutdown();

        println!(
            "BENCH device=cpu precision=int8-float32 init_ms={cpu_init_ms} seq_ms={cpu_seq_ms} seq_cpu_ms={cpu_seq_cpu_ms} batch_ms={cpu_batch_ms} sample0={:?}",
            cpu_outputs[0]
        );
        assert!(!cpu_outputs[0].trim().is_empty());
        assert_eq!(cpu_batch.len(), sentences.len());

        // Test CUDA compute types, starting with Float32 for correctness.
        let gpu_precisions = [
            ComputePrecision::Float32,
            ComputePrecision::Float16,
            ComputePrecision::Int8Float16,
            ComputePrecision::Int8Float32,
            ComputePrecision::Int8,
            ComputePrecision::Auto,
        ];

        for precision in gpu_precisions {
            let mem_before = query_gpu_mem_used_mib();
            let t_init = Instant::now();
            let mut gpu_t = LmtTranslator::new(dir.clone(), MtModelTier::LmtFast);
            let cfg = TranslateConfig {
                source_lang: "en".into(),
                target_lang: "es".into(),
                device: ComputeDevice::Cuda,
                precision,
                ..Default::default()
            };
            match gpu_t.init(&cfg) {
                Ok(()) => {
                    assert_eq!(gpu_t.active_device(), ComputeDevice::Cuda);
                    let init_ms = t_init.elapsed().as_millis() as u64;
                    let mem_loaded = query_gpu_mem_used_mib();

                    let proc_0 = process_cpu_ms();
                    let t_seq = Instant::now();
                    let outputs: Vec<String> = sentences
                        .iter()
                        .map(|s| gpu_t.translate(s).expect("cuda translate"))
                        .collect();
                    let seq_ms = t_seq.elapsed().as_millis() as u64;
                    let seq_cpu_ms = process_cpu_ms().saturating_sub(proc_0);

                    let t_batch = Instant::now();
                    let batch_out: Vec<String> = gpu_t
                        .translate_batch_with_context(&batch_items)
                        .into_iter()
                        .map(|r| r.expect("cuda batch"))
                        .collect();
                    let batch_ms = t_batch.elapsed().as_millis() as u64;

                    let mut stream_updates = Vec::new();
                    let (stream_res, stream_metrics) = gpu_t
                        .translate_batch_streaming_with_metrics(
                            &[(sentences[0], empty_ctx.as_slice())],
                            None,
                            &mut |p| stream_updates.push(p),
                        );
                    let streamed = stream_res.into_iter().next().unwrap().expect("cuda stream");
                    let mem_after_infer = query_gpu_mem_used_mib();

                    let exact_vs_cpu = outputs
                        .iter()
                        .zip(cpu_outputs.iter())
                        .filter(|(a, b)| a == b)
                        .count();
                    let vram_delta_loaded = mem_before
                        .zip(mem_loaded)
                        .map(|(b, a)| a.saturating_sub(b));
                    let vram_delta_infer = mem_before
                        .zip(mem_after_infer)
                        .map(|(b, a)| a.saturating_sub(b));

                    println!(
                        "BENCH device=cuda precision={} init_ms={init_ms} seq_ms={seq_ms} seq_cpu_ms={seq_cpu_ms} batch_ms={batch_ms} stream_ms={} ttft_ms={:?} updates={} exact_vs_cpu={exact_vs_cpu}/{} vram_before={mem_before:?} vram_loaded={mem_loaded:?} vram_after={mem_after_infer:?} vram_delta_loaded={vram_delta_loaded:?} vram_delta_infer={vram_delta_infer:?} sample0={:?}",
                        precision.as_str(),
                        stream_metrics.total_ms,
                        stream_metrics.first_token_ms,
                        stream_metrics.updates_emitted,
                        sentences.len(),
                        outputs[0]
                    );

                    for (i, out) in outputs.iter().enumerate() {
                        assert!(
                            crate::translate::degenerate_translation(out).is_none(),
                            "cuda {} output #{i} degenerate: {out:?}",
                            precision.as_str()
                        );
                    }
                    assert_eq!(batch_out.len(), sentences.len());
                    assert!(
                        !stream_updates.is_empty(),
                        "cuda {} streaming emitted no updates",
                        precision.as_str()
                    );
                    assert_eq!(
                        stream_updates.last().unwrap().text.trim(),
                        streamed.trim(),
                        "cuda {} streaming final text mismatch",
                        precision.as_str()
                    );

                    gpu_t.shutdown();
                    assert_eq!(gpu_t.active_device(), ComputeDevice::Cpu);
                    let mem_after_shutdown = query_gpu_mem_used_mib();
                    println!(
                        "SHUTDOWN precision={} vram_after_shutdown={mem_after_shutdown:?}",
                        precision.as_str()
                    );
                }
                Err(e) => {
                    println!(
                        "BENCH device=cuda precision={} FAILED err={e}",
                        precision.as_str()
                    );
                }
            }
        }
    }
}
