use crate::config::base_lang;
use crate::glossary::{GlossaryStore, GlossaryTerm};

use super::{StreamProgress, TranslateError, Translator};
use std::sync::atomic::AtomicBool;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TermMatch {
    pub start: usize,
    pub end: usize,
    pub target: String,
}

struct PreparedTerm<'a> {
    chars: Vec<char>,
    target: &'a str,
    case_sensitive: bool,
    key: String,
}

fn char_eq(a: char, b: char, case_sensitive: bool) -> bool {
    if case_sensitive {
        a == b
    } else {
        a == b || a.to_lowercase().eq(b.to_lowercase())
    }
}

fn is_word_char(c: char) -> bool {
    c.is_ascii_alphanumeric() || c == '_'
}

fn boundary_ok(chars: &[char], start: usize, len: usize, first: char, last: char) -> bool {
    if is_word_char(first) && start > 0 && is_word_char(chars[start - 1]) {
        return false;
    }
    let end = start + len;
    if is_word_char(last) && end < chars.len() && is_word_char(chars[end]) {
        return false;
    }
    true
}

pub fn match_terms(
    text: &str,
    terms: &[GlossaryTerm],
    source_lang: &str,
    target_lang: &str,
) -> Vec<TermMatch> {
    let src = base_lang(source_lang);
    let target_lang = base_lang(target_lang);
    let mut prepared: Vec<PreparedTerm<'_>> = terms
        .iter()
        .filter(|term| {
            term.enabled
                && base_lang(&term.source_lang) == src
                && base_lang(&term.target_lang) == target_lang
        })
        .filter_map(|term| {
            let source = term.source.trim();
            let target = term.target.trim();
            if source.is_empty() || target.is_empty() {
                return None;
            }
            let chars: Vec<char> = source.chars().collect();
            Some(PreparedTerm {
                key: source.to_lowercase(),
                chars,
                target,
                case_sensitive: term.case_sensitive,
            })
        })
        .collect();
    if prepared.is_empty() || text.is_empty() {
        return Vec::new();
    }
    prepared.sort_by(|a, b| {
        b.chars
            .len()
            .cmp(&a.chars.len())
            .then_with(|| a.key.cmp(&b.key))
    });

    let chars: Vec<char> = text.chars().collect();
    let mut byte_of_char: Vec<usize> = text.char_indices().map(|(index, _)| index).collect();
    byte_of_char.push(text.len());

    let mut out = Vec::new();
    let mut position = 0usize;
    while position < chars.len() {
        let mut found: Option<(usize, &str)> = None;
        for term in &prepared {
            let len = term.chars.len();
            if position + len > chars.len() {
                continue;
            }
            let mut matches = true;
            for offset in 0..len {
                if !char_eq(
                    chars[position + offset],
                    term.chars[offset],
                    term.case_sensitive,
                ) {
                    matches = false;
                    break;
                }
            }
            if !matches {
                continue;
            }
            let Some(&first) = term.chars.first() else {
                continue;
            };
            let Some(&last) = term.chars.last() else {
                continue;
            };
            if !boundary_ok(&chars, position, len, first, last) {
                continue;
            }
            found = Some((len, term.target));
            break;
        }
        if let Some((len, target)) = found {
            out.push(TermMatch {
                start: byte_of_char[position],
                end: byte_of_char[position + len],
                target: target.to_owned(),
            });
            position += len;
        } else {
            position += 1;
        }
    }
    out
}

pub fn translate_with_glossary(
    translator: &mut dyn Translator,
    store: &GlossaryStore,
    source_lang: &str,
    target_lang: &str,
    text: &str,
) -> Result<String, TranslateError> {
    translate_with_glossary_and_context(translator, store, source_lang, target_lang, text, &[])
}

pub fn translate_with_glossary_and_context(
    translator: &mut dyn Translator,
    store: &GlossaryStore,
    source_lang: &str,
    target_lang: &str,
    text: &str,
    context: &[String],
) -> Result<String, TranslateError> {
    let terms = store.load_cached();
    if terms.is_empty() {
        return translator.translate_with_context(text, context);
    }
    let matches = match_terms(text, &terms, source_lang, target_lang);
    if matches.is_empty() {
        return translator.translate_with_context(text, context);
    }

    let mut prefix = "GLOSSARY".to_owned();
    while text.contains(&prefix) {
        prefix.push('_');
    }
    let mut protected = String::with_capacity(text.len() + matches.len() * 14);
    let mut replacements: Vec<(String, String)> = Vec::with_capacity(matches.len());
    let mut cursor = 0usize;
    for (index, matched) in matches.iter().enumerate() {
        protected.push_str(&text[cursor..matched.start]);
        let placeholder = format!("[[{prefix}{index}]]");
        protected.push_str(&placeholder);
        replacements.push((placeholder, matched.target.clone()));
        cursor = matched.end;
    }
    protected.push_str(&text[cursor..]);

    match translator.translate_with_context(&protected, context) {
        Ok(output)
            if replacements
                .iter()
                .all(|(placeholder, _)| output.contains(placeholder)) =>
        {
            let mut restored = output;
            for (placeholder, target) in &replacements {
                restored = restored.replace(placeholder, target);
            }
            Ok(restored)
        }
        Ok(_) => {
            tracing::warn!(
                "glossary placeholders were not preserved by the translator; falling back to plain translation"
            );
            translator.translate_with_context(text, context)
        }
        Err(e) => {
            tracing::warn!(
                "glossary-protected translation failed ({e}); retrying without glossary"
            );
            translator.translate_with_context(text, context)
        }
    }
}

fn prepare_glossary_batch(
    items: &[(&str, &[String])],
    terms: &[GlossaryTerm],
    source_lang: &str,
    target_lang: &str,
) -> (Vec<String>, Vec<Vec<(String, String)>>) {
    let mut protected_texts: Vec<String> = Vec::with_capacity(items.len());
    let mut item_replacements: Vec<Vec<(String, String)>> = Vec::with_capacity(items.len());
    for (text, _) in items {
        let matches = match_terms(text, terms, source_lang, target_lang);
        if matches.is_empty() {
            protected_texts.push((*text).to_owned());
            item_replacements.push(Vec::new());
            continue;
        }
        let mut prefix = "GLOSSARY".to_owned();
        while text.contains(&prefix) {
            prefix.push('_');
        }
        let mut protected = String::with_capacity(text.len() + matches.len() * 14);
        let mut replacements: Vec<(String, String)> = Vec::with_capacity(matches.len());
        let mut cursor = 0usize;
        for (index, matched) in matches.iter().enumerate() {
            protected.push_str(&text[cursor..matched.start]);
            let placeholder = format!("[[{prefix}{index}]]");
            protected.push_str(&placeholder);
            replacements.push((placeholder, matched.target.clone()));
            cursor = matched.end;
        }
        protected.push_str(&text[cursor..]);
        protected_texts.push(protected);
        item_replacements.push(replacements);
    }
    (protected_texts, item_replacements)
}

/// Restores completed glossary placeholders for provisional streaming text and hides
/// any incomplete trailing or malformed placeholder marker (e.g. `[[GLOSS` or `[[GLOSSARY0]`).
pub fn restore_glossary_streaming(text: &str, replacements: &[(String, String)]) -> String {
    if replacements.is_empty() {
        return text.to_owned();
    }
    let mut restored = text.to_owned();
    for (placeholder, target) in replacements {
        if restored.contains(placeholder) {
            restored = restored.replace(placeholder, target);
        }
    }
    // Strip any malformed marker sharing a placeholder prefix (e.g. single closing `]`).
    for (placeholder, _) in replacements {
        if let Some(stem_end) = placeholder.rfind("]]") {
            let prefix = &placeholder[..stem_end];
            while let Some(pos) = restored.find(prefix) {
                let after = &restored[pos + prefix.len()..];
                let skip = after
                    .find(|c: char| c.is_whitespace())
                    .unwrap_or(after.len());
                restored.replace_range(pos..pos + prefix.len() + skip, "");
            }
        }
    }
    if let Some(open) = restored.rfind("[[") {
        let tail = &restored[open..];
        if !tail.contains("]]") && replacements.iter().any(|(ph, _)| ph.starts_with(tail)) {
            restored.truncate(open);
        }
    } else if restored.ends_with('[') {
        restored.pop();
    }
    restored
}

pub fn translate_batch_with_glossary_and_context(
    translator: &mut dyn Translator,
    store: &GlossaryStore,
    source_lang: &str,
    target_lang: &str,
    items: &[(&str, &[String])],
) -> Vec<Result<String, TranslateError>> {
    if items.is_empty() {
        return Vec::new();
    }
    if items.len() == 1 {
        return vec![translate_with_glossary_and_context(
            translator,
            store,
            source_lang,
            target_lang,
            items[0].0,
            items[0].1,
        )];
    }

    let terms = store.load_cached();
    if terms.is_empty() {
        return translator.translate_batch_with_context(items);
    }

    let (protected_texts, item_replacements) =
        prepare_glossary_batch(items, &terms, source_lang, target_lang);
    let batch_refs: Vec<(&str, &[String])> = protected_texts
        .iter()
        .zip(items.iter())
        .map(|(text, (_, ctx))| (text.as_str(), *ctx))
        .collect();
    let raw_results = translator.translate_batch_with_context(&batch_refs);

    finalize_glossary_batch(translator, items, &item_replacements, raw_results)
}

/// Streaming variant of `translate_batch_with_glossary_and_context`.
/// Immediately restores completed glossary placeholders in progressive updates and
/// suppresses incomplete trailing placeholder prefixes so users never see raw markers.
pub fn translate_batch_streaming_with_glossary_and_context(
    translator: &mut dyn Translator,
    store: &GlossaryStore,
    source_lang: &str,
    target_lang: &str,
    items: &[(&str, &[String])],
    cancel: Option<&AtomicBool>,
    on_progress: &mut dyn FnMut(StreamProgress),
) -> Vec<Result<String, TranslateError>> {
    if items.is_empty() {
        return Vec::new();
    }

    let terms = store.load_cached();
    if terms.is_empty() {
        return translator.translate_batch_streaming(items, cancel, on_progress);
    }

    let (protected_texts, item_replacements) =
        prepare_glossary_batch(items, &terms, source_lang, target_lang);
    let batch_refs: Vec<(&str, &[String])> = protected_texts
        .iter()
        .zip(items.iter())
        .map(|(text, (_, ctx))| (text.as_str(), *ctx))
        .collect();

    let mut last_emitted: Vec<Option<String>> = vec![None; items.len()];
    let mut wrapped = |mut progress: StreamProgress| {
        if let Some(replacements) = item_replacements.get(progress.item_index) {
            if !replacements.is_empty() {
                progress.text = restore_glossary_streaming(&progress.text, replacements);
            }
        }
        let trimmed = progress.text.trim_end();
        if trimmed.is_empty() {
            return;
        }
        if let Some(prev) = last_emitted.get_mut(progress.item_index) {
            if prev.as_deref() == Some(trimmed) {
                return;
            }
            *prev = Some(trimmed.to_owned());
        }
        on_progress(progress);
    };

    let raw_results = translator.translate_batch_streaming(&batch_refs, cancel, &mut wrapped);
    finalize_glossary_batch(translator, items, &item_replacements, raw_results)
}

fn finalize_glossary_batch(
    translator: &mut dyn Translator,
    items: &[(&str, &[String])],
    item_replacements: &[Vec<(String, String)>],
    raw_results: Vec<Result<String, TranslateError>>,
) -> Vec<Result<String, TranslateError>> {
    raw_results
        .into_iter()
        .enumerate()
        .map(|(idx, res)| {
            let replacements = &item_replacements[idx];
            if replacements.is_empty() {
                return res;
            }
            let (orig_text, orig_ctx) = items[idx];
            match res {
                Ok(output)
                    if replacements
                        .iter()
                        .all(|(placeholder, _)| output.contains(placeholder)) =>
                {
                    let mut restored = output;
                    for (placeholder, target) in replacements {
                        restored = restored.replace(placeholder, target);
                    }
                    Ok(restored)
                }
                Err(TranslateError::Cancelled) => Err(TranslateError::Cancelled),
                Ok(_) => {
                    tracing::warn!(
                        "glossary placeholders were not preserved in batch translation; falling back to plain translation"
                    );
                    translator.translate_with_context(orig_text, orig_ctx)
                }
                Err(e) => {
                    tracing::warn!(
                        "glossary-protected batch translation failed ({e}); retrying without glossary"
                    );
                    translator.translate_with_context(orig_text, orig_ctx)
                }
            }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::TranslateConfig;
    use crate::translate::TranslateCaps;
    use std::time::Duration;

    fn term(source: &str, target: &str, source_lang: &str, target_lang: &str) -> GlossaryTerm {
        GlossaryTerm {
            id: uuid::Uuid::new_v4().to_string(),
            source: source.into(),
            target: target.into(),
            source_lang: source_lang.into(),
            target_lang: target_lang.into(),
            note: None,
            enabled: true,
            case_sensitive: false,
            created_at: "2026-12-18T09:00:00+08:00".into(),
            updated_at: "2026-12-18T09:00:00+08:00".into(),
        }
    }

    struct EchoTranslator {
        calls: usize,
        keep_placeholders: bool,
    }

    impl Translator for EchoTranslator {
        fn init(&mut self, _cfg: &TranslateConfig) -> Result<(), TranslateError> {
            Ok(())
        }

        fn capabilities(&self) -> TranslateCaps {
            TranslateCaps::LOCAL_NMT
        }

        fn translate(&mut self, text: &str) -> Result<String, TranslateError> {
            self.calls += 1;
            if self.keep_placeholders {
                Ok(format!("译:{text}"))
            } else {
                Ok("译".into())
            }
        }

        fn shutdown(&mut self) {}
    }

    #[test]
    fn longest_match_wins_and_respects_word_boundaries() {
        let terms = vec![
            term("latency", "延迟", "en", "zh"),
            term("latency budget", "延迟预算", "en", "zh"),
        ];
        let matches = match_terms("the latency budget and latency.", &terms, "en", "zh");
        assert_eq!(matches.len(), 2, "应合并为长词并在边界匹配");
        assert_eq!(matches[0].target, "延迟预算");
        assert_eq!(matches[1].target, "延迟");

        let inside = match_terms("latencies", &terms, "en", "zh");
        assert!(inside.is_empty(), "英文术语不应匹配单词内部片段");
    }

    #[test]
    fn filters_by_enabled_and_direction_and_honors_case() {
        let mut disabled = term("AudioScript", "声稿", "en", "zh");
        disabled.enabled = false;
        let mut sensitive = term("API", "接口", "en", "zh");
        sensitive.case_sensitive = true;
        let terms = vec![
            term("latency", "延迟", "en", "zh"),
            term("latency", "遅延", "en", "ja"),
            disabled,
            sensitive,
        ];
        let matches = match_terms("Latency and api and API", &terms, "en-US", "zh-CN");
        assert_eq!(matches.len(), 2, "只匹配启用且方向一致的术语");
        assert_eq!(matches[0].target, "延迟");
        assert_eq!(matches[1].target, "接口");
        assert!(match_terms("Latency", &terms, "zh", "en").is_empty());
    }

    #[test]
    fn translates_with_placeholder_restoration() {
        let dir = std::env::temp_dir().join(format!("glossary-tr-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&dir).unwrap();
        let store = GlossaryStore::new(&dir);
        store
            .upsert(&crate::glossary::GlossaryInput {
                id: None,
                source: "AudioScript".into(),
                target: "声稿".into(),
                source_lang: "en".into(),
                target_lang: "zh".into(),
                note: None,
                enabled: true,
                case_sensitive: false,
            })
            .unwrap();
        let mut translator = EchoTranslator {
            calls: 0,
            keep_placeholders: true,
        };
        let out = translate_with_glossary(&mut translator, &store, "en", "zh", "AudioScript rocks")
            .unwrap();
        assert!(out.contains("声稿"), "{out}");
        assert!(!out.contains("[[GLOSSARY"), "{out}");
        assert_eq!(translator.calls, 1);
        std::fs::remove_dir_all(dir).ok();
    }

    #[test]
    fn falls_back_when_placeholders_are_lost() {
        let dir = std::env::temp_dir().join(format!("glossary-fb-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&dir).unwrap();
        let store = GlossaryStore::new(&dir);
        store
            .upsert(&crate::glossary::GlossaryInput {
                id: None,
                source: "latency".into(),
                target: "延迟".into(),
                source_lang: "en".into(),
                target_lang: "zh".into(),
                note: None,
                enabled: true,
                case_sensitive: false,
            })
            .unwrap();
        let mut translator = EchoTranslator {
            calls: 0,
            keep_placeholders: false,
        };
        let out = translate_with_glossary(&mut translator, &store, "en", "zh", "latency").unwrap();
        assert_eq!(out, "译", "占位符丢失时应回退为普通翻译");
        assert_eq!(translator.calls, 2, "回退应重新翻译原文一次");
        std::fs::remove_dir_all(dir).ok();
    }

    #[test]
    fn plain_translation_when_no_terms_match() {
        let dir = std::env::temp_dir().join(format!("glossary-none-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&dir).unwrap();
        let store = GlossaryStore::new(&dir);
        let mut translator = EchoTranslator {
            calls: 0,
            keep_placeholders: true,
        };
        let out = translate_with_glossary(&mut translator, &store, "en", "zh", "hello").unwrap();
        assert_eq!(out, "译:hello");
        assert_eq!(translator.calls, 1);
        std::fs::remove_dir_all(dir).ok();
    }

    #[test]
    fn mock_translator_preserves_glossary_terms() {
        let dir = std::env::temp_dir().join(format!("glossary-mock-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&dir).unwrap();
        let store = GlossaryStore::new(&dir);
        store
            .upsert(&crate::glossary::GlossaryInput {
                id: None,
                source: "latency".into(),
                target: "延迟".into(),
                source_lang: "en".into(),
                target_lang: "zh".into(),
                note: None,
                enabled: true,
                case_sensitive: false,
            })
            .unwrap();
        let mut translator = crate::translate::mock::MockTranslator::new(Duration::ZERO, 0);
        translator.init(&TranslateConfig::default()).unwrap();
        let out =
            translate_with_glossary(&mut translator, &store, "en", "zh", "low latency").unwrap();
        assert!(out.contains("延迟"), "{out}");
        assert!(!out.contains("[[GLOSSARY"), "{out}");
    }

    #[test]
    fn streaming_glossary_restores_complete_and_hides_partial_placeholders() {
        let repl = vec![("[[GLOSSARY0]]".into(), "声稿".into())];
        assert_eq!(restore_glossary_streaming("使用 [[GLOSS", &repl), "使用 ");
        assert_eq!(restore_glossary_streaming("使用 [", &repl), "使用 ");
        assert_eq!(
            restore_glossary_streaming("使用 [[GLOSSARY0]] 很快", &repl),
            "使用 声稿 很快"
        );
        assert_eq!(
            restore_glossary_streaming("使用 [ejemplo] normal", &repl),
            "使用 [ejemplo] normal"
        );
        assert_eq!(
            restore_glossary_streaming("Bienvenidos a [[GLOSSARY0] hoy.", &repl),
            "Bienvenidos a  hoy."
        );
    }

    struct StreamingEchoTranslator {
        chunks: Vec<Vec<String>>,
        fail_on_cancel: bool,
    }

    impl Translator for StreamingEchoTranslator {
        fn init(&mut self, _cfg: &TranslateConfig) -> Result<(), TranslateError> {
            Ok(())
        }
        fn capabilities(&self) -> TranslateCaps {
            TranslateCaps::LOCAL_LMT_FAST
        }
        fn translate(&mut self, text: &str) -> Result<String, TranslateError> {
            Ok(text.to_owned())
        }
        fn translate_batch_streaming(
            &mut self,
            items: &[(&str, &[String])],
            cancel: Option<&AtomicBool>,
            on_progress: &mut dyn FnMut(StreamProgress),
        ) -> Vec<Result<String, TranslateError>> {
            let mut results = Vec::with_capacity(items.len());
            for (idx, (text, _)) in items.iter().enumerate() {
                if self.fail_on_cancel
                    && cancel.is_some_and(|c| c.load(std::sync::atomic::Ordering::Relaxed))
                {
                    results.push(Err(TranslateError::Cancelled));
                    continue;
                }
                if let Some(steps) = self.chunks.get(idx) {
                    let mut acc = String::new();
                    for (step, part) in steps.iter().enumerate() {
                        acc.push_str(part);
                        on_progress(StreamProgress {
                            item_index: idx,
                            step,
                            text: acc.clone(),
                            is_last: step + 1 == steps.len(),
                        });
                    }
                    results.push(Ok(acc));
                } else {
                    results.push(Ok((*text).to_owned()));
                }
            }
            results
        }
        fn shutdown(&mut self) {}
    }

    #[test]
    fn batch_streaming_glossary_never_leaks_placeholders() {
        let dir = std::env::temp_dir().join(format!("glossary-stream-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&dir).unwrap();
        let store = GlossaryStore::new(&dir);
        store
            .upsert(&crate::glossary::GlossaryInput {
                id: None,
                source: "AudioScript".into(),
                target: "声稿".into(),
                source_lang: "en".into(),
                target_lang: "es".into(),
                note: None,
                enabled: true,
                case_sensitive: false,
            })
            .unwrap();

        let mut translator = StreamingEchoTranslator {
            chunks: vec![
                vec!["Usando [[GLOSS".into(), "ARY0]] en ".into(), "vivo.".into()],
                vec!["Hola mundo.".into()],
            ],
            fail_on_cancel: false,
        };
        let empty: Vec<String> = Vec::new();
        let items = [
            ("Using AudioScript live.", empty.as_slice()),
            ("Hello world.", empty.as_slice()),
        ];
        let mut seen: Vec<(usize, String)> = Vec::new();
        let results = translate_batch_streaming_with_glossary_and_context(
            &mut translator,
            &store,
            "en",
            "es",
            &items,
            None,
            &mut |p| seen.push((p.item_index, p.text)),
        );

        assert_eq!(results[0].as_deref().unwrap(), "Usando 声稿 en vivo.");
        assert_eq!(results[1].as_deref().unwrap(), "Hola mundo.");
        assert!(
            seen.iter().all(|(_, text)| !text.contains("[[GLOSS")),
            "streaming updates must never leak partial glossary placeholder: {seen:?}"
        );
        assert!(
            seen.iter().any(|(i, text)| *i == 0 && text.contains("声稿")),
            "completed glossary term should appear during streaming: {seen:?}"
        );
        std::fs::remove_dir_all(dir).ok();
    }

    #[test]
    fn streaming_glossary_propagates_cancellation_without_fallback() {
        let dir = std::env::temp_dir().join(format!("glossary-cancel-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&dir).unwrap();
        let store = GlossaryStore::new(&dir);
        store
            .upsert(&crate::glossary::GlossaryInput {
                id: None,
                source: "AudioScript".into(),
                target: "声稿".into(),
                source_lang: "en".into(),
                target_lang: "es".into(),
                note: None,
                enabled: true,
                case_sensitive: false,
            })
            .unwrap();
        let cancel = AtomicBool::new(true);
        let mut translator = StreamingEchoTranslator {
            chunks: vec![],
            fail_on_cancel: true,
        };
        let empty: Vec<String> = Vec::new();
        let items = [("Using AudioScript.", empty.as_slice())];
        let results = translate_batch_streaming_with_glossary_and_context(
            &mut translator,
            &store,
            "en",
            "es",
            &items,
            Some(&cancel),
            &mut |_| {},
        );
        assert!(matches!(results[0], Err(TranslateError::Cancelled)));
        std::fs::remove_dir_all(dir).ok();
    }
}
