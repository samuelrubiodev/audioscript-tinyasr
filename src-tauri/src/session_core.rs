use crate::language_guard::{segment_mismatched, LanguageAlert, LanguageGuard};
use crate::segment_manager::{SegmentManager, SegmentManagerConfig};
use crate::transcript::{
    SegmentState, StoreError, TranscriptSegment, TranscriptStore, TranslationState,
};
use crate::translate::queue::Job;

#[derive(Debug, Clone)]
pub struct CoreConfig {
    pub source_lang: String,
    pub translate_enabled: bool,
    pub merge_pause_ms: u64,
    pub context_window: usize,
}

impl Default for CoreConfig {
    fn default() -> Self {
        Self {
            source_lang: "en".into(),
            translate_enabled: false,
            merge_pause_ms: 1_200,
            context_window: 2,
        }
    }
}

#[derive(Debug, Default)]
pub struct CoreOutcome {
    pub changed: Vec<TranscriptSegment>,
    pub jobs: Vec<Job>,
    pub persisted: Vec<TranscriptSegment>,
    pub language_alert: Option<LanguageAlert>,
}

pub struct SessionCore {
    cfg: CoreConfig,
    store: TranscriptStore,
    guard: LanguageGuard,
    segment_mgr: SegmentManager,
}

impl Default for SessionCore {
    fn default() -> Self {
        Self::new(CoreConfig::default())
    }
}

impl SessionCore {
    pub fn new(cfg: CoreConfig) -> Self {
        let guard = LanguageGuard::new(&cfg.source_lang);
        let segment_mgr = SegmentManager::new(SegmentManagerConfig {
            merge_pause_ms: cfg.merge_pause_ms,
            context_window: cfg.context_window,
            ..Default::default()
        });
        Self {
            cfg,
            store: TranscriptStore::new(),
            guard,
            segment_mgr,
        }
    }

    pub fn rearm(&mut self, cfg: CoreConfig) {
        self.guard = LanguageGuard::new(&cfg.source_lang);
        self.segment_mgr.rearm(SegmentManagerConfig {
            merge_pause_ms: cfg.merge_pause_ms,
            context_window: cfg.context_window,
            ..Default::default()
        });
        self.cfg = cfg;
    }

    pub fn clear(&mut self) {
        self.store = TranscriptStore::new();
        self.guard = LanguageGuard::new(&self.cfg.source_lang);
        self.segment_mgr.reset();
    }

    pub fn restore(&mut self, segments: Vec<TranscriptSegment>) {
        self.store = TranscriptStore::new();
        let _ = self.store.apply(segments);
        self.guard = LanguageGuard::new(&self.cfg.source_lang);
        self.segment_mgr.reset();
    }

    pub fn snapshot(&self) -> Vec<TranscriptSegment> {
        self.store.snapshot().to_vec()
    }

    pub fn segment_count(&self) -> usize {
        self.store.segment_count()
    }

    pub fn get(&self, id: &str) -> Option<&TranscriptSegment> {
        self.store.get(id)
    }

    pub fn on_audio(&mut self, rms: f64, chunk_ms: u64, audio_ms: u64) -> Option<LanguageAlert> {
        self.guard.observe_audio(rms, chunk_ms, audio_ms)
    }

    pub fn apply_deltas(
        &mut self,
        deltas: Vec<TranscriptSegment>,
        audio_ms: u64,
    ) -> Result<CoreOutcome, StoreError> {
        let mut changed = self.store.apply(deltas)?;
        let mut alert = None;
        let mut jobs = Vec::new();
        let mut pending_ids = Vec::new();

        for seg in &changed {
            if !seg.state.is_frozen() {
                continue;
            }
            if seg.state == SegmentState::Final {
                if let Some(found) = self.guard.observe_final(&seg.text, seg.end_ms, audio_ms) {
                    alert = Some(found);
                }
            }
            if self.cfg.translate_enabled
                && seg.translation_state == TranslationState::Idle
                && !segment_mismatched(&seg.text, &self.cfg.source_lang)
            {
                let ready = self.segment_mgr.push_final(seg, audio_ms);
                for job in ready {
                    pending_ids.push(job.segment_id.clone());
                    jobs.push(job);
                }
            }
        }

        if !pending_ids.is_empty() {
            let marked = self.store.mark_pending_translation(&pending_ids);
            changed.extend(marked);
        }

        let persisted = changed
            .iter()
            .filter(|s| s.is_persistable())
            .cloned()
            .collect();

        Ok(CoreOutcome {
            changed,
            jobs,
            persisted,
            language_alert: alert,
        })
    }

    /// Flushes any short unpunctuated fragment whose wait or pause window elapsed.
    pub fn flush_expired(&mut self, audio_ms: u64) -> CoreOutcome {
        if !self.cfg.translate_enabled {
            return CoreOutcome::default();
        }
        let jobs = self.segment_mgr.flush_expired(audio_ms);
        self.mark_jobs_pending(jobs)
    }

    /// Flushes all buffered fragments unconditionally (called when stopping a session).
    pub fn flush_pending(&mut self) -> CoreOutcome {
        if !self.cfg.translate_enabled {
            return CoreOutcome::default();
        }
        let jobs = self.segment_mgr.flush_all();
        self.mark_jobs_pending(jobs)
    }

    fn mark_jobs_pending(&mut self, jobs: Vec<Job>) -> CoreOutcome {
        if jobs.is_empty() {
            return CoreOutcome::default();
        }
        let ids: Vec<String> = jobs.iter().map(|j| j.segment_id.clone()).collect();
        let changed = self.store.mark_pending_translation(&ids);
        let persisted = changed
            .iter()
            .filter(|s| s.is_persistable())
            .cloned()
            .collect();
        CoreOutcome {
            changed,
            jobs,
            persisted,
            language_alert: None,
        }
    }

    pub fn on_speaker(&mut self, segment_id: &str, speaker: &str) -> Option<TranscriptSegment> {
        self.store.set_speaker(segment_id, speaker).ok().flatten()
    }

    pub fn on_translation(
        &mut self,
        segment_id: &str,
        result: Result<String, String>,
    ) -> CoreOutcome {
        self.on_translation_sequenced(0, segment_id, result)
    }

    /// Applies a translation result only if its monotonic sequence number is not
    /// stale relative to previously applied translations (prevents out-of-order UI).
    pub fn on_translation_sequenced(
        &mut self,
        seq: u64,
        segment_id: &str,
        result: Result<String, String>,
    ) -> CoreOutcome {
        if !self.segment_mgr.accept_seq(seq) {
            tracing::warn!(seq, id = segment_id, "discarded stale out-of-order translation result");
            return CoreOutcome::default();
        }
        match self.store.set_translation(segment_id, result) {
            Ok(seg) => {
                let persisted = vec![seg.clone()];
                CoreOutcome {
                    changed: vec![seg],
                    jobs: Vec::new(),
                    persisted,
                    language_alert: None,
                }
            }
            Err(_) => CoreOutcome::default(),
        }
    }

    pub fn edit(&mut self, id: &str, text: String) -> Result<CoreOutcome, StoreError> {
        self.store.edit(id, text)?;
        let Some(seg) = self.store.get(id) else {
            return Ok(CoreOutcome::default());
        };
        let changed = vec![seg.clone()];
        let persisted = changed
            .iter()
            .filter(|s| s.is_persistable())
            .cloned()
            .collect();
        Ok(CoreOutcome {
            changed,
            jobs: Vec::new(),
            persisted,
            language_alert: None,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn seg(id: &str, text: &str, state: SegmentState, rev: u32) -> TranscriptSegment {
        TranscriptSegment {
            id: id.into(),
            start_ms: 0,
            end_ms: 1_000,
            text: text.into(),
            translation: None,
            translation_state: TranslationState::Idle,
            state,
            revision: rev,
            speaker: None,
        }
    }

    fn core() -> SessionCore {
        SessionCore::new(CoreConfig {
            source_lang: "en".into(),
            translate_enabled: true,
            merge_pause_ms: 1_200,
            context_window: 2,
        })
    }

    #[test]
    fn partial_is_broadcast_but_neither_translated_nor_persisted() {
        let mut c = core();
        let out = c
            .apply_deltas(vec![seg("a", "还在变", SegmentState::Partial, 1)], 500)
            .unwrap();
        assert_eq!(out.changed.len(), 1);
        assert!(out.jobs.is_empty());
        assert!(out.persisted.is_empty());
    }

    #[test]
    fn final_matching_language_is_queued_and_persisted() {
        let mut c = core();
        let out = c
            .apply_deltas(
                vec![seg(
                    "a",
                    "hello world this is a test.",
                    SegmentState::Final,
                    2,
                )],
                2_000,
            )
            .unwrap();
        assert_eq!(out.jobs.len(), 1);
        assert_eq!(out.jobs[0].segment_id, "a");
        assert_eq!(
            c.get("a").unwrap().translation_state,
            TranslationState::Pending
        );
        assert!(out
            .persisted
            .iter()
            .any(|s| s.id == "a" && s.state == SegmentState::Final));
        assert!(out
            .persisted
            .iter()
            .any(|s| s.id == "a" && s.translation_state == TranslationState::Pending));
    }

    #[test]
    fn mismatched_text_is_not_sent_to_translation() {
        let mut c = core();
        let out = c
            .apply_deltas(
                vec![seg("a", "这是一个中文句子", SegmentState::Final, 1)],
                2_000,
            )
            .unwrap();
        assert!(out.jobs.is_empty(), "语言不符的段落不该浪费翻译");
        assert_eq!(
            c.get("a").unwrap().translation_state,
            TranslationState::Idle
        );
    }

    #[test]
    fn translation_result_updates_store_and_is_persisted() {
        let mut c = core();
        c.apply_deltas(
            vec![seg(
                "a",
                "hello world this is a test",
                SegmentState::Final,
                1,
            )],
            2_000,
        )
        .unwrap();
        let out = c.on_translation("a", Ok("你好世界".into()));
        assert_eq!(out.changed.len(), 1);
        assert_eq!(out.changed[0].translation.as_deref(), Some("你好世界"));
        assert_eq!(out.persisted.len(), 1);
        let out = c.on_translation("missing", Ok("x".into()));
        assert!(out.changed.is_empty());
    }

    #[test]
    fn frozen_segment_rejects_later_engine_output() {
        let mut c = core();
        c.apply_deltas(
            vec![seg(
                "a",
                "hello world this is a test",
                SegmentState::Final,
                1,
            )],
            2_000,
        )
        .unwrap();
        let err = c
            .apply_deltas(
                vec![seg("a", "engine tries", SegmentState::Partial, 2)],
                3_000,
            )
            .unwrap_err();
        assert!(matches!(err, StoreError::FrozenSegment { .. }));
    }

    #[test]
    fn lexical_evidence_surfaces_alert_through_core() {
        let mut c = core();
        let fr = "bonjour tout le monde je suis très content de vous voir aujourd'hui";
        for i in 0..3 {
            let out = c
                .apply_deltas(
                    vec![seg(&format!("s{i}"), fr, SegmentState::Final, 1)],
                    (i + 1) * 5_000,
                )
                .unwrap();
            if i < 2 {
                assert!(out.language_alert.is_none());
            } else {
                let alert = out.language_alert.expect("第三块应触发");
                assert_eq!(alert.detected.as_deref(), Some("fr"));
            }
        }
    }

    #[test]
    fn alert_does_not_repeat_for_same_evidence() {
        let mut c = core();
        let fr = "bonjour tout le monde je suis très content de vous voir aujourd'hui";
        let mut alerts = 0;
        for i in 0..6 {
            let out = c
                .apply_deltas(
                    vec![seg(&format!("s{i}"), fr, SegmentState::Final, 1)],
                    (i + 1) * 5_000,
                )
                .unwrap();
            if out.language_alert.is_some() {
                alerts += 1;
            }
        }
        assert_eq!(alerts, 1);
    }

    #[test]
    fn clear_resets_segments_and_detector() {
        let mut c = core();
        c.apply_deltas(
            vec![seg(
                "a",
                "hello world this is a test",
                SegmentState::Final,
                1,
            )],
            2_000,
        )
        .unwrap();
        assert_eq!(c.segment_count(), 1);
        c.clear();
        assert_eq!(c.segment_count(), 0);
    }
}
