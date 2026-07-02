use std::{
    collections::HashSet,
    sync::{Arc, Mutex},
};

use crate::{basic::Diagnostic, consumer::Consumer};

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CollectionPolicy {
    pub error_limit: Option<usize>,
    pub deduplicate: bool,
    pub suppress_cascades_at_same_span: bool,
    pub stop_after_fatal: bool,
    pub emit_limit_diagnostic: bool,
}

impl Default for CollectionPolicy {
    fn default() -> Self {
        Self {
            error_limit: Some(100),
            deduplicate: true,
            suppress_cascades_at_same_span: true,
            stop_after_fatal: true,
            emit_limit_diagnostic: true,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct CollectionStats {
    pub accepted: usize,
    pub emitted: usize,
    pub suppressed_duplicates: usize,
    pub suppressed_cascades: usize,
    pub suppressed_by_limit: usize,
}

#[derive(Default)]
struct State {
    queued: Vec<Diagnostic>,
    fingerprints: HashSet<String>,
    error_spans: HashSet<String>,
    errors: usize,
    saw_fatal: bool,
    limit_notice_emitted: bool,
    stats: CollectionStats,
}

pub struct CollectingConsumer {
    downstream: Arc<dyn Consumer>,
    policy: CollectionPolicy,
    state: Mutex<State>,
}

impl CollectingConsumer {
    pub fn new(downstream: Arc<dyn Consumer>, policy: CollectionPolicy) -> Arc<Self> {
        Arc::new(Self {
            downstream,
            policy,
            state: Mutex::new(State::default()),
        })
    }

    pub fn stats(&self) -> CollectionStats {
        self.state.lock().expect("diagnostic collection lock").stats
    }

    pub fn reset(&self) {
        *self.state.lock().expect("diagnostic collection lock") = State::default();
    }

    pub fn drain(&self) -> Vec<Diagnostic> {
        let mut queued = {
            let mut state = self.state.lock().expect("diagnostic collection lock");
            std::mem::take(&mut state.queued)
        };
        queued.sort_by_key(sort_key);
        queued
    }
}

impl Consumer for CollectingConsumer {
    fn consume(&self, diagnostic: Diagnostic) -> std::io::Result<()> {
        let mut state = self.state.lock().expect("diagnostic collection lock");
        if self.policy.stop_after_fatal && state.saw_fatal {
            state.stats.suppressed_cascades += 1;
            return Ok(());
        }

        let primary = diagnostic.primary_label();
        let is_error = diagnostic.is_error();
        let is_fatal = primary.is_some_and(|label| label.level() == crate::basic::Level::Fatal);
        if is_error
            && self
                .policy
                .error_limit
                .is_some_and(|limit| state.errors >= limit)
        {
            state.stats.suppressed_by_limit += 1;
            return Ok(());
        }

        let span_key = primary.map(|label| {
            let span = label.span().unwrap_or_default();
            format!(
                "{}:{}:{}",
                label.source().unwrap_or(""),
                span.start(),
                span.end()
            )
        });
        if is_error
            && self.policy.suppress_cascades_at_same_span
            && span_key
                .as_ref()
                .is_some_and(|key| state.error_spans.contains(key))
        {
            state.stats.suppressed_cascades += 1;
            return Ok(());
        }

        let fingerprint = primary.map(|label| {
            let span = label.span().unwrap_or_default();
            format!(
                "{:?}:{}:{}:{}:{}",
                label.level(),
                label.source().unwrap_or(""),
                span.start(),
                span.end(),
                label.message().to_plain_string()
            )
        });
        if self.policy.deduplicate
            && fingerprint
                .as_ref()
                .is_some_and(|key| !state.fingerprints.insert(key.clone()))
        {
            state.stats.suppressed_duplicates += 1;
            return Ok(());
        }

        if let Some(key) = span_key
            && is_error
        {
            state.error_spans.insert(key);
        }
        state.errors += is_error as usize;
        state.saw_fatal |= is_fatal;
        state.stats.accepted += 1;
        state.queued.push(diagnostic);
        Ok(())
    }

    fn flush(&self) -> std::io::Result<()> {
        let queued = self.drain();
        let emitted = queued.len();
        for diagnostic in queued {
            self.downstream.consume(diagnostic)?;
        }
        self.downstream.flush()?;
        let mut state = self.state.lock().expect("diagnostic collection lock");
        state.stats.emitted += emitted;
        if self.policy.emit_limit_diagnostic
            && state.stats.suppressed_by_limit > 0
            && !state.limit_notice_emitted
        {
            state.limit_notice_emitted = true;
            drop(state);
            self.downstream.consume(Diagnostic::message(
                crate::basic::Level::Fatal,
                "diagnostic error limit reached; suppressing further errors",
            ))?;
            self.downstream.flush()?;
        }
        Ok(())
    }
}

fn sort_key(diagnostic: &Diagnostic) -> (String, usize, crate::basic::Level) {
    let primary = diagnostic.primary_label();
    let span = primary.and_then(|label| label.span()).unwrap_or_default();
    (
        primary
            .and_then(|label| label.source())
            .unwrap_or("")
            .to_owned(),
        span.start(),
        primary
            .map(|label| label.level())
            .unwrap_or(crate::basic::Level::Note),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        basic::{Label, Level},
        location::Location,
        span::Span,
    };

    #[derive(Default)]
    struct Capture(Mutex<Vec<Diagnostic>>);

    impl Consumer for Capture {
        fn consume(&self, diagnostic: Diagnostic) -> std::io::Result<()> {
            self.0.lock().unwrap().push(diagnostic);
            Ok(())
        }
    }

    fn diagnostic(source: &str, start: usize, message: &str) -> Diagnostic {
        let mut diagnostic = Diagnostic::default();
        diagnostic
            .lines
            .push(Location::plain(source, 1, 0, "bad", 0));
        diagnostic.labels.push(Label::primary_in(
            source,
            Span::from_size(start, 1),
            message,
            Level::Error,
        ));
        diagnostic
    }

    #[test]
    fn collection_deduplicates_limits_and_sorts() {
        let capture = Arc::new(Capture::default());
        let downstream: Arc<dyn Consumer> = capture.clone();
        let collection = CollectingConsumer::new(
            downstream,
            CollectionPolicy {
                error_limit: Some(2),
                suppress_cascades_at_same_span: false,
                emit_limit_diagnostic: false,
                ..CollectionPolicy::default()
            },
        );
        collection.consume(diagnostic("b.dl", 2, "b")).unwrap();
        collection.consume(diagnostic("b.dl", 2, "b")).unwrap();
        collection.consume(diagnostic("a.dl", 1, "a")).unwrap();
        collection.consume(diagnostic("c.dl", 3, "c")).unwrap();
        collection.flush().unwrap();

        let captured = capture.0.lock().unwrap();
        assert_eq!(captured.len(), 2);
        assert_eq!(captured[0].primary_label().unwrap().source(), Some("a.dl"));
        assert_eq!(captured[1].primary_label().unwrap().source(), Some("b.dl"));
        assert_eq!(collection.stats().suppressed_duplicates, 1);
        assert_eq!(collection.stats().suppressed_by_limit, 1);
    }

    #[test]
    fn limit_notice_is_emitted_once_and_reset_clears_state() {
        let capture = Arc::new(Capture::default());
        let downstream: Arc<dyn Consumer> = capture.clone();
        let collection = CollectingConsumer::new(
            downstream,
            CollectionPolicy {
                error_limit: Some(1),
                suppress_cascades_at_same_span: false,
                ..CollectionPolicy::default()
            },
        );
        collection.consume(diagnostic("a.dl", 0, "a")).unwrap();
        collection.consume(diagnostic("b.dl", 1, "b")).unwrap();
        collection.flush().unwrap();
        collection.flush().unwrap();
        assert_eq!(capture.0.lock().unwrap().len(), 2);
        collection.reset();
        assert_eq!(collection.stats(), CollectionStats::default());
    }
}
