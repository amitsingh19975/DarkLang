//! The front end's source, for the locations of ops it made.
//!
//! A front end hands over the token buffer it lexed from (or any `TokenSource`), and gives each op
//! it makes a `Loc::Source` naming tokens of that buffer. A diagnostic about the op then points at
//! the front end's own source text, rendered by the front end's own buffer, not at IR text. This is
//! what rustc does with its one `SourceMap`: MIR carries the same spans the front end made.
//!
//! ```text
//! let source = ctx.extension::<SourceRegistry>().add(Arc::new(buffer));   // once
//! builder.loc(Loc::Source { source, first: 12, last: 14 });                // for the ops that follow
//! ```

use std::sync::{Arc, RwLock};

use dark_lang_common::{
    index::Index,
    lexer::token_buffer::{TokenDiagnosticConverter, TokenIndex, TokenKind, TokenizedBuffer},
};
use dark_lang_diagnostics::{
    basic::DiagnosticBuilderContext, converter::LocationConverter, span::Span,
};

/// Where a run of tokens is written, for a stack trace: the file, the line (0 based) with its text, and the column and width of the run on it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SourcePosition {
    pub file: String,
    pub line: usize,
    pub col: usize,
    pub len: usize,
    /// The text of the line.
    pub text: String,
}

/// A token buffer that can show a run of its tokens.
pub trait TokenSource: Send + Sync {
    /// The name to show for it (a file name).
    fn name(&self) -> String;

    /// The span of tokens `first..=last`, in a form a diagnostic can show.
    fn span(&self, first: u32, last: u32, cx: &mut dyn DiagnosticBuilderContext) -> Option<Span>;

    /// The text of tokens `first..=last`, as written (a variable's name).
    fn text(&self, first: u32, last: u32) -> String;

    /// Where tokens `first..=last` are written: what a stack trace shows of an op the front end made. `None` for a source that cannot say.
    fn position(&self, _first: u32, _last: u32) -> Option<SourcePosition> {
        None
    }
}

impl<K: TokenKind + Send + Sync> TokenSource for TokenizedBuffer<K> {
    fn name(&self) -> String {
        // the name the front end gave the source it lexed (a path)
        self.source().id().to_owned()
    }

    fn span(&self, first: u32, last: u32, cx: &mut dyn DiagnosticBuilderContext) -> Option<Span> {
        let (a, b) = (
            TokenIndex::new(first as i32),
            TokenIndex::new(last.max(first) as i32),
        );
        if a.value() as usize >= self.size() {
            return None;
        }
        let marker = TokenDiagnosticConverter::new(self).convert(a, cx)?;
        // the whole run when it is on one line, not just its first token
        let b = if (b.value() as usize) < self.size() {
            b
        } else {
            a
        };
        if b != a && self.get_line(a) == self.get_line(b) {
            let end = self.get_token_offset(b) as usize + self.get_token_text(b).len();
            let start = marker.start();
            if end > start {
                return Some(Span::from_size(start, end - start));
            }
        }
        Some(marker)
    }

    fn position(&self, first: u32, last: u32) -> Option<SourcePosition> {
        let (a, b) = (
            TokenIndex::new(first as i32),
            TokenIndex::new(last.max(first).min(self.size().saturating_sub(1) as u32) as i32),
        );
        if a.value() as usize >= self.size() {
            return None;
        }
        let line = usize::try_from(self.get_line_number_from_token_index(a)).ok()?;
        let col = usize::try_from(self.get_column_number(a))
            .ok()?
            .saturating_sub(1);
        let text = self.source().as_str().lines().nth(line)?.to_owned();
        // the whole run when it is on one line, else the first token
        let len = if self.get_line_number_from_token_index(b)
            == self.get_line_number_from_token_index(a)
        {
            let end = self.get_token_offset(b) as usize + self.get_token_text(b).chars().count();
            end.saturating_sub(self.get_token_offset(a) as usize)
        } else {
            self.get_token_text(a).chars().count()
        };
        Some(SourcePosition {
            file: self.name(),
            line,
            col,
            len: len.max(1),
            text,
        })
    }

    fn text(&self, first: u32, last: u32) -> String {
        (first..=last.max(first))
            .filter(|&i| (i as usize) < self.size())
            .map(|i| self.get_token_text(TokenIndex::new(i as i32)).into_owned())
            .collect()
    }
}

/// The front-end sources of a context: a `Loc::Source` names one by its index.
#[derive(Default)]
pub struct SourceRegistry {
    sources: RwLock<Vec<Arc<dyn TokenSource>>>,
}

impl SourceRegistry {
    pub fn add(&self, source: Arc<dyn TokenSource>) -> u32 {
        let mut sources = self.sources.write().expect("sources are not poisoned");
        sources.push(source);
        (sources.len() - 1) as u32
    }

    pub fn get(&self, index: u32) -> Option<Arc<dyn TokenSource>> {
        self.sources
            .read()
            .expect("sources are not poisoned")
            .get(index as usize)
            .cloned()
    }
}
