//! Where a long load or generation is, for a front end that shows it: one process-wide hook,
//! called from the loader and the traced generator. Without a hook (the default) a report costs
//! one atomic load.

use std::sync::{OnceLock, RwLock};

/// A step of a load or a generation, `done` of `total` (`done` counts the finished ones, so a
/// report with `done == total` closes the phase).
#[derive(Clone, Debug, PartialEq)]
pub enum Progress {
    /// Decoder layers loaded, prepared and stored ([`crate::qwen35::Qwen35::streamed`]): the
    /// last one's name (`layers.5`), kind (`DeltaNet`, `Attention`), its bytes in the checkpoint
    /// and the seconds it took from read to stored.
    Layer {
        done: usize,
        total: usize,
        name: String,
        kind: &'static str,
        bytes: u64,
        secs: f64,
    },
    /// Traces warmed up and captured (`TracedGenerator::new`), the last one named.
    Trace {
        done: usize,
        total: usize,
        key: String,
    },

    TraceStage {
        key: String,
        stage: Stage,
        secs: Option<f64>,
    },
    /// The GDDR-image weight cache ([`crate::qwen35::Qwen35::streamed_cached`]): bytes of the
    /// file read and uploaded (or written), records so far, seconds since the stage began.
    Cache {
        stage: CacheStage,
        done: u64,
        total: u64,
        records: usize,
        secs: f64,
    },
    /// Prompt chunks fed.
    Prefill { done: usize, total: usize },
    /// Tokens generated after the prompt, the last one given.
    Token {
        done: usize,
        total: usize,
        token: i32,
    },
}

/// What the weight cache is doing ([`Progress::Cache`]).
#[derive(Clone, Debug, PartialEq)]
pub enum CacheStage {
    /// A file that matches is being uploaded; `total` is its length.
    Read,
    /// No usable file (the reason); the weights are packed from the checkpoint.
    Miss(String),
    /// The packed weights are being written for the next start; `total` is 0 until finished.
    Write,
    /// Finished: `done` bytes in `secs`.
    Done { wrote: bool },
}

/// What a trace's build is doing ([`Progress::TraceStage`]).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Stage {
    WarmUp,
    /// The `n`th capture pass, from 1.
    Capture(usize),
}

type Hook = Box<dyn Fn(&Progress) + Send + Sync>;

fn hook() -> &'static RwLock<Option<Hook>> {
    static HOOK: OnceLock<RwLock<Option<Hook>>> = OnceLock::new();
    HOOK.get_or_init(|| RwLock::new(None))
}

static SET: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Call `f` with every report from now on (replacing an earlier hook); `None` removes it.
pub fn set_hook(f: Option<Hook>) {
    let on = f.is_some();
    *hook().write().unwrap_or_else(|e| e.into_inner()) = f;
    SET.store(on, std::sync::atomic::Ordering::Release);
}

/// A generator's build of `total` traces begins; `ready` of them are there already (put back from a
/// snapshot).
pub(crate) fn traces(total: usize, ready: usize) {
    use std::sync::atomic::Ordering::Relaxed;
    TRACES.0.store(ready, Relaxed);
    TRACES.1.store(total, Relaxed);
    if ready > 0 {
        report(Progress::Trace {
            done: ready,
            total,
            key: "snapshot".into(),
        });
    }
}

/// The traces captured of the build under way, and its traces.
static TRACES: (
    std::sync::atomic::AtomicUsize,
    std::sync::atomic::AtomicUsize,
) = (
    std::sync::atomic::AtomicUsize::new(0),
    std::sync::atomic::AtomicUsize::new(0),
);

/// A step of a generator's build, by its note (`warm-up <key>` or `capture <key>`, a pipeline's with
/// `stage <s>, ` before it): begun (`took` `None`) or done.
pub(crate) fn build(note: &str, took: Option<std::time::Duration>) {
    let note = match note.split_once(", ") {
        Some((stage, of)) if stage.starts_with("stage ") => of,
        _ => note,
    };
    let (stage, key) = match note.split_once(' ') {
        Some(("warm-up", key)) => (Stage::WarmUp, key),
        Some(("capture", key)) => (Stage::Capture(1), key),
        _ => return,
    };
    report(Progress::TraceStage {
        key: key.into(),
        stage,
        secs: took.map(|t| t.as_secs_f64()),
    });
    if took.is_some() && stage != Stage::WarmUp {
        use std::sync::atomic::Ordering::Relaxed;
        let done = TRACES.0.fetch_add(1, Relaxed) + 1;
        report(Progress::Trace {
            done,
            total: TRACES.1.load(Relaxed).max(done),
            key: key.into(),
        });
    }
}

/// Report `p` to the hook, if one is set.
pub(crate) fn report(p: Progress) {
    if !SET.load(std::sync::atomic::Ordering::Acquire) {
        return;
    }
    if let Some(f) = hook().read().unwrap_or_else(|e| e.into_inner()).as_ref() {
        f(&p);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::{Arc, Mutex};

    #[test]
    fn a_hook_sees_reports_until_it_is_removed() {
        let seen = Arc::new(Mutex::new(Vec::new()));
        let s = seen.clone();
        set_hook(Some(Box::new(move |p| s.lock().unwrap().push(p.clone()))));
        let prefill = |done| Progress::Prefill { done, total: 2 };
        report(prefill(1));
        build("stage 0, capture Step(64)", None);
        set_hook(None);
        report(prefill(2));
        let began = Progress::TraceStage {
            key: "Step(64)".into(),
            stage: Stage::Capture(1),
            secs: None,
        };
        assert_eq!(*seen.lock().unwrap(), [prefill(1), began]);
    }
}
