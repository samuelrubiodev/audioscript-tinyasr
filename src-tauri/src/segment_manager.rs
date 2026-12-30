//! Discourse-level segment grouping, context windowing, and translation ordering.
//!
//! Decoupled from both ASR engines and UI rendering:
//! - Never translates `Partial` provisional drafts.
//! - Groups short consecutive `Final` fragments into cohesive translation units
//!   while respecting sentence punctuation, pauses, speaker turns, and size caps.
//! - Maintains a bounded history of confirmed source sentences as translation context.
//! - Assigns monotonic sequence numbers so late/out-of-order translations cannot
//!   corrupt discourse order.

use std::collections::VecDeque;

use crate::transcript::TranscriptSegment;
use crate::translate::queue::Job;

/// Pause threshold (ms) above which consecutive fragments start a new paragraph.
pub const PARAGRAPH_PAUSE_MS: u64 = 3_000;

/// Maximum characters accumulated into a single grouped translation unit.
pub const MAX_GROUP_CHARS: usize = 220;

/// Maximum time (ms) a buffered incomplete fragment waits before forced flush.
pub const MAX_GROUP_WAIT_MS: u64 = 2_500;

#[derive(Debug, Clone)]
pub struct SegmentManagerConfig {
    /// Pause duration (ms) below which incomplete fragments may coalesce.
    pub merge_pause_ms: u64,
    /// Number of previous confirmed source units sent as translation context.
    pub context_window: usize,
    /// Hard character limit for a single translation unit.
    pub max_group_chars: usize,
    /// Hard wait limit (ms) for flushing an open fragment without punctuation.
    pub max_wait_ms: u64,
}

impl Default for SegmentManagerConfig {
    fn default() -> Self {
        Self {
            merge_pause_ms: 1_200,
            context_window: 2,
            max_group_chars: MAX_GROUP_CHARS,
            max_wait_ms: MAX_GROUP_WAIT_MS,
        }
    }
}

#[derive(Debug, Clone)]
struct PendingUnit {
    /// Primary segment ID that owns the translated output in `TranscriptStore`.
    primary_id: String,
    /// All confirmed segment IDs coalesced into this translation unit.
    member_ids: Vec<String>,
    /// Combined confirmed source text.
    text: String,
    end_ms: u64,
    speaker: Option<String>,
    queued_at_audio_ms: u64,
}

/// Manages translation grouping, context history, deduplication, and ordering.
pub struct SegmentManager {
    cfg: SegmentManagerConfig,
    pending: Option<PendingUnit>,
    /// Bounded ring buffer of recent confirmed source utterances used as context.
    context_history: VecDeque<String>,
    next_seq: u64,
    last_applied_seq: u64,
    last_emitted_end_ms: Option<u64>,
    last_emitted_speaker: Option<String>,
}

impl Default for SegmentManager {
    fn default() -> Self {
        Self::new(SegmentManagerConfig::default())
    }
}

impl SegmentManager {
    pub fn new(cfg: SegmentManagerConfig) -> Self {
        Self {
            cfg,
            pending: None,
            context_history: VecDeque::new(),
            next_seq: 1,
            last_applied_seq: 0,
            last_emitted_end_ms: None,
            last_emitted_speaker: None,
        }
    }

    pub fn rearm(&mut self, cfg: SegmentManagerConfig) {
        self.cfg = cfg;
        self.reset();
    }

    pub fn reset(&mut self) {
        self.pending = None;
        self.context_history.clear();
        self.next_seq = 1;
        self.last_applied_seq = 0;
        self.last_emitted_end_ms = None;
        self.last_emitted_speaker = None;
    }

    /// Returns `true` when `seg` follows a pause long enough or a speaker turn
    /// change that merits a paragraph break in the continuous reading view.
    pub fn is_paragraph_break(&self, seg: &TranscriptSegment) -> bool {
        let speaker_changed = match (&self.last_emitted_speaker, &seg.speaker) {
            (Some(prev), Some(next)) => prev != next,
            _ => false,
        };
        if speaker_changed {
            return true;
        }
        if let Some(prev_end) = self.last_emitted_end_ms {
            if seg.start_ms.saturating_sub(prev_end) >= PARAGRAPH_PAUSE_MS {
                return true;
            }
        }
        false
    }

    /// Feeds a newly finalized (`Final` / `Edited`) segment into the grouper.
    /// Returns zero or more ready `Job`s to submit to the translation worker.
    pub fn push_final(&mut self, seg: &TranscriptSegment, audio_ms: u64) -> Vec<Job> {
        let trimmed = seg.text.trim();
        if trimmed.is_empty() {
            return Vec::new();
        }

        let mut ready = Vec::new();
        let mut can_merge = false;

        if let Some(cur) = &self.pending {
            let gap_ms = seg.start_ms.saturating_sub(cur.end_ms);
            let same_speaker = cur.speaker == seg.speaker;
            let combined_len = cur.text.chars().count() + 1 + trimmed.chars().count();
            let ends_sentence = ends_with_terminal_punct(&cur.text);

            can_merge = same_speaker
                && !ends_sentence
                && gap_ms <= self.cfg.merge_pause_ms
                && combined_len <= self.cfg.max_group_chars;
        }

        if let Some(cur) = self.pending.as_mut().filter(|_| can_merge) {
            // Avoid appending an exact duplicate fragment.
            if cur.text != trimmed && !cur.text.ends_with(trimmed) {
                cur.text.push(' ');
                cur.text.push_str(trimmed);
                cur.member_ids.push(seg.id.clone());
                // Prefer the latest segment ID as the primary anchor so the translation
                // attaches cleanly at the end of the grouped phrase in continuous prose.
                cur.primary_id = seg.id.clone();
                cur.end_ms = seg.end_ms.max(cur.end_ms);
            }
        } else {
            if let Some(done) = self.pending.take() {
                ready.push(self.build_job(done));
            }
            self.pending = Some(PendingUnit {
                primary_id: seg.id.clone(),
                member_ids: vec![seg.id.clone()],
                text: trimmed.to_owned(),
                end_ms: seg.end_ms,
                speaker: seg.speaker.clone(),
                queued_at_audio_ms: audio_ms,
            });
        }

        self.last_emitted_end_ms = Some(
            self.last_emitted_end_ms
                .map_or(seg.end_ms, |prev| prev.max(seg.end_ms)),
        );
        if seg.speaker.is_some() {
            self.last_emitted_speaker = seg.speaker.clone();
        }

        // Flush immediately when the unit forms a complete sentence or fills the cap.
        let should_flush = self.pending.as_ref().is_some_and(|cur| {
            ends_with_terminal_punct(&cur.text) || cur.text.chars().count() >= self.cfg.max_group_chars
        });
        if should_flush {
            if let Some(done) = self.pending.take() {
                ready.push(self.build_job(done));
            }
        }

        ready
    }

    /// Periodic tick driven by the audio capture loop so short unpunctuated
    /// fragments never stall waiting for more speech.
    pub fn flush_expired(&mut self, audio_ms: u64) -> Vec<Job> {
        let expired = self.pending.as_ref().is_some_and(|cur| {
            audio_ms.saturating_sub(cur.queued_at_audio_ms) >= self.cfg.max_wait_ms
                || audio_ms.saturating_sub(cur.end_ms) > self.cfg.merge_pause_ms
        });
        if expired {
            return self.flush_all();
        }
        Vec::new()
    }

    /// Forces emission of any buffered fragment (e.g. session stop / silence).
    pub fn flush_all(&mut self) -> Vec<Job> {
        match self.pending.take() {
            Some(done) => vec![self.build_job(done)],
            None => Vec::new(),
        }
    }

    /// Records the sequence number of a received translation result.
    /// Returns `false` if this result is stale (strictly older than an already
    /// applied result) and should be discarded to preserve ordering.
    pub fn accept_seq(&mut self, seq: u64) -> bool {
        if seq == 0 {
            // Unsequenced legacy jobs are always accepted.
            return true;
        }
        if seq < self.last_applied_seq {
            return false;
        }
        self.last_applied_seq = seq;
        true
    }

    /// Exposes the current bounded context window (oldest to newest).
    pub fn context(&self) -> Vec<String> {
        self.context_history.iter().cloned().collect()
    }

    fn build_job(&mut self, unit: PendingUnit) -> Job {
        let seq = self.next_seq;
        self.next_seq = self.next_seq.saturating_add(1);
        let context = if self.cfg.context_window > 0 {
            self.context_history.iter().cloned().collect()
        } else {
            Vec::new()
        };

        if self.cfg.context_window > 0 {
            self.context_history.push_back(unit.text.clone());
            while self.context_history.len() > self.cfg.context_window {
                self.context_history.pop_front();
            }
        }

        Job {
            seq,
            segment_id: unit.primary_id,
            grouped_ids: unit.member_ids,
            text: unit.text,
            context,
        }
    }
}

/// Returns `true` when `text` ends with terminal sentence punctuation.
pub fn ends_with_terminal_punct(text: &str) -> bool {
    let trimmed = text.trim_end();
    if trimmed.is_empty() {
        return false;
    }
    trimmed.ends_with(['.', '?', '!', '。', '？', '！', '…'])
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::transcript::{SegmentState, TranslationState};

    fn fin(id: &str, text: &str, start_ms: u64, end_ms: u64) -> TranscriptSegment {
        TranscriptSegment {
            id: id.into(),
            start_ms,
            end_ms,
            text: text.into(),
            translation: None,
            translation_state: TranslationState::Idle,
            state: SegmentState::Final,
            revision: 1,
            speaker: None,
        }
    }

    #[test]
    fn merges_short_incomplete_fragments_within_pause_window() {
        let mut mgr = SegmentManager::new(SegmentManagerConfig {
            merge_pause_ms: 1_200,
            context_window: 2,
            max_group_chars: 220,
            max_wait_ms: 2_500,
        });

        let j1 = mgr.push_final(&fin("s1", "Today we are going to", 0, 1_000), 1_000);
        assert!(j1.is_empty(), "incomplete clause should wait to merge");

        let j2 = mgr.push_final(&fin("s2", "talk about local AI.", 1_400, 2_600), 2_600);
        assert_eq!(j2.len(), 1, "sentence punctuation should flush merged unit");
        assert_eq!(j2[0].text, "Today we are going to talk about local AI.");
        assert_eq!(j2[0].segment_id, "s2");
        assert_eq!(j2[0].grouped_ids, vec!["s1", "s2"]);
        assert_eq!(j2[0].seq, 1);
    }

    #[test]
    fn splits_on_long_pause_and_detects_paragraph_break() {
        let mut mgr = SegmentManager::new(SegmentManagerConfig {
            merge_pause_ms: 1_000,
            ..Default::default()
        });

        assert!(mgr.push_final(&fin("s1", "First thought", 0, 1_000), 1_000).is_empty());

        let second = fin("s2", "Second thought.", 5_000, 6_200);
        assert!(
            mgr.is_paragraph_break(&second),
            "4s gap must mark a paragraph break"
        );
        let jobs = mgr.push_final(&second, 6_200);
        assert_eq!(jobs.len(), 2, "previous buffer flushes before new sentence");
        assert_eq!(jobs[0].text, "First thought");
        assert_eq!(jobs[1].text, "Second thought.");
        assert_eq!(jobs[1].context, vec!["First thought"]);
    }

    #[test]
    fn respects_max_group_chars_cap() {
        let mut mgr = SegmentManager::new(SegmentManagerConfig {
            merge_pause_ms: 2_000,
            max_group_chars: 25,
            ..Default::default()
        });

        let a = fin("s1", "One two three four", 0, 500);
        assert!(mgr.push_final(&a, 500).is_empty());

        let b = fin("s2", "five six seven eight", 700, 1_200);
        let jobs = mgr.push_final(&b, 1_200);
        assert_eq!(jobs.len(), 1, "exceeding max chars must flush previous unit");
        assert_eq!(jobs[0].text, "One two three four");
    }

    #[test]
    fn flushes_stalled_fragment_on_timeout() {
        let mut mgr = SegmentManager::new(SegmentManagerConfig {
            merge_pause_ms: 1_200,
            max_wait_ms: 2_000,
            ..Default::default()
        });

        assert!(mgr.push_final(&fin("s1", "Hello everyone", 0, 800), 800).is_empty());
        assert!(mgr.flush_expired(1_500).is_empty());

        let flushed = mgr.flush_expired(2_900);
        assert_eq!(flushed.len(), 1);
        assert_eq!(flushed[0].text, "Hello everyone");
    }

    #[test]
    fn context_window_is_bounded() {
        let mut mgr = SegmentManager::new(SegmentManagerConfig {
            context_window: 2,
            ..Default::default()
        });

        let j1 = mgr.push_final(&fin("1", "One.", 0, 400), 400);
        let j2 = mgr.push_final(&fin("2", "Two.", 600, 1_000), 1_000);
        let j3 = mgr.push_final(&fin("3", "Three.", 1_200, 1_600), 1_600);
        let j4 = mgr.push_final(&fin("4", "Four.", 1_800, 2_200), 2_200);

        assert!(j1[0].context.is_empty());
        assert_eq!(j2[0].context, vec!["One."]);
        assert_eq!(j3[0].context, vec!["One.", "Two."]);
        assert_eq!(j4[0].context, vec!["Two.", "Three."]);
    }

    #[test]
    fn rejects_stale_out_of_order_translation_seq() {
        let mut mgr = SegmentManager::default();
        assert!(mgr.accept_seq(2));
        assert!(!mgr.accept_seq(1), "late seq 1 must not overwrite seq 2");
        assert!(mgr.accept_seq(3));
    }

    #[test]
    fn deduplicates_identical_tail_fragment() {
        let mut mgr = SegmentManager::default();
        mgr.push_final(&fin("1", "Good morning", 0, 500), 500);
        mgr.push_final(&fin("2", "Good morning", 700, 1_000), 1_000);
        let jobs = mgr.flush_all();
        assert_eq!(jobs.len(), 1);
        assert_eq!(jobs[0].text, "Good morning");
    }
}
