use std::collections::VecDeque;
use std::sync::{Condvar, Mutex};
use std::time::Instant;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Job {
    /// Monotonic sequence assigned by `SegmentManager` to enforce output ordering.
    pub seq: u64,
    /// Anchor segment ID where the translated text is stored.
    pub segment_id: String,
    /// All confirmed segment IDs coalesced into this translation unit.
    pub grouped_ids: Vec<String>,
    /// Source text (potentially coalesced from consecutive short fragments).
    pub text: String,
    /// Recent confirmed source sentences preceding this unit (oldest to newest).
    pub context: Vec<String>,
}

struct QueuedJob {
    job: Job,
    enqueued_at: Instant,
}

struct Inner {
    items: VecDeque<QueuedJob>,
    closed: bool,
}

pub struct JobQueue {
    inner: Mutex<Inner>,
    ready: Condvar,
    capacity: usize,
}

impl JobQueue {
    pub fn new(capacity: usize) -> Self {
        Self {
            inner: Mutex::new(Inner {
                items: VecDeque::new(),
                closed: false,
            }),
            ready: Condvar::new(),
            capacity: capacity.max(1),
        }
    }

    pub fn push(&self, job: Job) -> Option<Job> {
        let mut g = self.inner.lock().expect("job queue mutex poisoned");
        if g.closed {
            return Some(job);
        }

        let dropped = if g.items.len() >= self.capacity {
            g.items.pop_front().map(|q| q.job)
        } else {
            None
        };

        g.items.push_back(QueuedJob {
            job,
            enqueued_at: Instant::now(),
        });
        drop(g);
        self.ready.notify_one();
        dropped
    }

    pub fn pop_blocking(&self) -> Option<Job> {
        let mut g = self.inner.lock().expect("job queue mutex poisoned");
        loop {
            if let Some(item) = g.items.pop_front() {
                return Some(item.job);
            }
            if g.closed {
                return None;
            }
            g = self.ready.wait(g).expect("job queue mutex poisoned");
        }
    }

    /// Blocks until at least one job is queued (or the queue closes), then
    /// immediately drains up to `max_batch` already-queued jobs with zero extra wait.
    pub fn pop_batch_blocking(&self, max_batch: usize) -> Vec<Job> {
        self.pop_batch_timed_blocking(max_batch)
            .into_iter()
            .map(|(job, _)| job)
            .collect()
    }

    /// Same as `pop_batch_blocking`, also returning the instant each job was enqueued
    /// so the worker can measure queue wait and end-to-end streaming latency.
    pub fn pop_batch_timed_blocking(&self, max_batch: usize) -> Vec<(Job, Instant)> {
        let limit = max_batch.max(1);
        let mut g = self.inner.lock().expect("job queue mutex poisoned");
        loop {
            if !g.items.is_empty() {
                let count = g.items.len().min(limit);
                let mut batch = Vec::with_capacity(count);
                for _ in 0..count {
                    if let Some(item) = g.items.pop_front() {
                        batch.push((item.job, item.enqueued_at));
                    }
                }
                return batch;
            }
            if g.closed {
                return Vec::new();
            }
            g = self.ready.wait(g).expect("job queue mutex poisoned");
        }
    }

    pub fn clear(&self) -> usize {
        let mut g = self.inner.lock().expect("job queue mutex poisoned");
        let n = g.items.len();
        g.items.clear();
        n
    }

    pub fn close(&self) {
        let mut g = self.inner.lock().expect("job queue mutex poisoned");
        g.closed = true;
        drop(g);
        self.ready.notify_all();
    }

    pub fn is_closed(&self) -> bool {
        self.inner.lock().expect("job queue mutex poisoned").closed
    }
}

impl Drop for JobQueue {
    fn drop(&mut self) {
        self.close();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;
    use std::time::Duration;

    fn job(id: &str) -> Job {
        Job {
            seq: 0,
            segment_id: id.into(),
            grouped_ids: vec![id.into()],
            text: format!("text-{id}"),
            context: Vec::new(),
        }
    }

    #[test]
    fn overflow_drops_the_oldest_not_the_newest() {
        let q = JobQueue::new(3);
        assert!(q.push(job("1")).is_none());
        assert!(q.push(job("2")).is_none());
        assert!(q.push(job("3")).is_none());

        let dropped = q.push(job("4")).expect("第 4 条应挤掉最旧的");
        assert_eq!(dropped.segment_id, "1", "丢的必须是最旧的");

        assert_eq!(q.pop_blocking().unwrap().segment_id, "2");
        assert_eq!(q.pop_blocking().unwrap().segment_id, "3");
        assert_eq!(q.pop_blocking().unwrap().segment_id, "4");
    }

    #[test]
    fn closed_queue_returns_none_so_consumer_can_exit() {
        let q = JobQueue::new(4);
        q.push(job("1"));
        q.close();

        assert_eq!(q.pop_blocking().unwrap().segment_id, "1");
        assert!(
            q.pop_blocking().is_none(),
            "关闭且空后应返回 None 让线程退出"
        );
    }

    #[test]
    fn push_after_close_is_rejected() {
        let q = JobQueue::new(4);
        q.close();
        assert!(q.push(job("1")).is_some(), "关闭后入队应被拒并归还任务");
    }

    #[test]
    fn consumer_blocks_then_wakes_on_push() {
        let q = Arc::new(JobQueue::new(4));
        let q2 = Arc::clone(&q);

        let h = std::thread::spawn(move || q2.pop_blocking().map(|j| j.segment_id));

        std::thread::sleep(Duration::from_millis(50));
        q.push(job("late"));

        assert_eq!(h.join().unwrap().as_deref(), Some("late"));
    }

    #[test]
    fn close_wakes_a_blocked_consumer() {
        let q = Arc::new(JobQueue::new(4));
        let q2 = Arc::clone(&q);

        let h = std::thread::spawn(move || q2.pop_blocking());

        std::thread::sleep(Duration::from_millis(50));
        q.close();

        assert!(h.join().unwrap().is_none());
    }

    #[test]
    fn pop_batch_drains_queued_jobs_in_order() {
        let q = JobQueue::new(8);
        q.push(job("1"));
        q.push(job("2"));
        q.push(job("3"));
        q.push(job("4"));
        q.close();

        let first = q.pop_batch_blocking(3);
        let ids: Vec<&str> = first.iter().map(|j| j.segment_id.as_str()).collect();
        assert_eq!(ids, vec!["1", "2", "3"]);

        let rest = q.pop_batch_blocking(3);
        assert_eq!(rest.len(), 1);
        assert_eq!(rest[0].segment_id, "4");

        assert!(q.pop_batch_blocking(3).is_empty());
    }
}
