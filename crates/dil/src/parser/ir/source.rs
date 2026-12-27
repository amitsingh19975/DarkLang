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

use std::sync::{Arc, Mutex, OnceLock};

use dark_lang_adt::map::{AppendVec, ConcurrentMap};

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

    /// The stretch of tokens `first..=last` as a file, a start and an end (lines and columns 1 based, the end exclusive): the whole run, over lines when it
    /// has them. The default is the single line `position` gives.
    fn range(&self, first: u32, last: u32) -> Option<(String, u32, u32, u32, u32)> {
        let p = self.position(first, last)?;
        Some((p.file, p.line as u32 + 1, p.col as u32 + 1, p.line as u32 + 1, (p.col + p.len) as u32 + 1))
    }

    /// The full source text of this file, when backed by an in-memory source buffer.
    fn full_text(&self) -> Option<&str> {
        None
    }
}

impl<K: TokenKind + Send + Sync> TokenSource for TokenizedBuffer<K> {
    fn name(&self) -> String {
        // the name the front end gave the source it lexed (a path)
        self.source().id().to_owned()
    }

    fn full_text(&self) -> Option<&str> {
        Some(self.source().as_str())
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
        let at = self.get_line(a);
        let line = usize::try_from(self.get_line_number_from_line_index(at)).ok()?;
        let col = usize::try_from(self.get_column_number(a))
            .ok()?
            .saturating_sub(1);
        // (from where the line starts: this is asked once for every check of a program, so not by counting lines)
        let text = self.source().as_str().get(self.get_line_offset(at) as usize..)?.lines().next().unwrap_or_default().to_owned();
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

    fn range(&self, first: u32, last: u32) -> Option<(String, u32, u32, u32, u32)> {
        let size = self.size();
        let (a, b) = (
            TokenIndex::new(first as i32),
            TokenIndex::new(last.max(first).min(size.saturating_sub(1) as u32) as i32),
        );
        if a.value() as usize >= size {
            return None;
        }
        let line = |t: TokenIndex| usize::try_from(self.get_line_number_from_token_index(t)).ok();
        let col = |t: TokenIndex| usize::try_from(self.get_column_number(t)).ok();
        let (start_line, start_col) = (line(a)?, col(a)?);
        let (end_line, end_col) = (line(b)?, col(b)? + self.get_token_text(b).chars().count());
        Some((self.name(), start_line as u32 + 1, start_col as u32, end_line as u32 + 1, end_col as u32))
    }

    fn text(&self, first: u32, last: u32) -> String {
        (first..=last.max(first))
            .filter(|&i| (i as usize) < self.size())
            .map(|i| self.get_token_text(TokenIndex::new(i as i32)).into_owned())
            .collect()
    }
}

/// The front-end sources of a context: a `Loc::Source` names one by its index.
pub struct SourceRegistry {
    /// By number; empty while a number is reserved and nothing has asked for its source.
    sources: AppendVec<Slot>,
    /// The number of each key of [`SourceRegistry::add_keyed`].
    keyed: Mutex<Vec<u32>>,
}

type Slot = OnceLock<Arc<dyn TokenSource>>;

/// The sources a new context starts with (see [`SourceRegistry::hand_down`]).
static HANDED_DOWN: OnceLock<Vec<Option<Arc<dyn TokenSource>>>> = OnceLock::new();

impl Default for SourceRegistry {
    fn default() -> Self {
        let sources = AppendVec::default();
        for source in HANDED_DOWN.get().into_iter().flatten() {
            sources.push(source.clone().map(OnceLock::from).unwrap_or_default());
        }
        Self { sources, keyed: Mutex::default() }
    }
}

impl SourceRegistry {
    /// Every context made from now on starts with these sources, under the same numbers. IR written as text names a source
    /// only by number (`source(3, ..)`), so a program that hands its text to something that reads it into its own context
    /// (the VM, the JIT, a debugger) calls this first, or their reports can't show the code. For the process, once.
    pub fn hand_down(&self) {
        HANDED_DOWN.get_or_init(|| (0..).map_while(|i| self.sources.get(i).map(|s| s.get().cloned())).collect());
    }

    pub fn add(&self, source: Arc<dyn TokenSource>) -> u32 {
        self.sources.push(OnceLock::from(source)) as u32
    }

    /// As [`SourceRegistry::add`], with a number that follows `key` (a front end's file id) and not who asks first: the numbers
    /// of the keys up to it are reserved in order, so threads that reach the files in another order write the same text.
    pub fn add_keyed(&self, key: usize, source: Arc<dyn TokenSource>) -> u32 {
        let mut keyed = self.keyed.lock().unwrap_or_else(|e| e.into_inner());
        while keyed.len() <= key {
            keyed.push(self.sources.push(Slot::new()) as u32);
        }
        let number = keyed[key];
        let held = self.sources.get(number as usize).map(|s| s.get_or_init(|| source.clone()));
        // (another front end on the same context has its own file under this key)
        if held.is_some_and(|h| Arc::ptr_eq(h, &source)) { number } else { self.add(source) }
    }

    pub fn get(&self, index: u32) -> Option<Arc<dyn TokenSource>> {
        self.sources.get(index as usize)?.get().cloned()
    }
}

/// The lines of a text file, kept after the first read (a report names the same file for each of its spans).
fn file_lines(file: &str) -> Option<std::sync::Arc<Vec<String>>> {
    static FILES: OnceLock<ConcurrentMap<String, Option<Arc<Vec<String>>>>> = OnceLock::new();
    let files = FILES.get_or_init(ConcurrentMap::default);
    if let Some(cached) = files.get(file) {
        return cached.clone();
    }
    files
        .entry(file.to_owned())
        .or_insert_with(|| {
            std::fs::read_to_string(file)
                .ok()
                .map(|text| Arc::new(text.lines().map(str::to_owned).collect()))
        })
        .clone()
}

/// The text of `file` from `line:col` to `end_line:end_col` (1 based, the end exclusive); `None` when the file cannot be read.
pub fn file_text(file: &str, line: u32, col: u32, end_line: u32, end_col: u32) -> Option<String> {
    let lines = file_lines(file)?;
    let (first, last) = (
        line.checked_sub(1)? as usize,
        end_line.checked_sub(1)? as usize,
    );
    let mut out = String::new();
    for at in first..=last {
        let text = lines.get(at)?;
        let from = if at == first {
            col.saturating_sub(1) as usize
        } else {
            0
        };
        let to = if at == last {
            (end_col.saturating_sub(1) as usize).min(text.chars().count())
        } else {
            text.chars().count()
        };
        out.extend(text.chars().skip(from).take(to.saturating_sub(from)));
        if at != last {
            out.push('\n');
        }
    }
    Some(out)
}

/// A stretch of a text file as a position for a report: the first line of it, with the columns (0 based) the stretch covers on that line.
pub fn file_position(
    file: &str,
    line: u32,
    col: u32,
    end_line: u32,
    end_col: u32,
) -> Option<SourcePosition> {
    let lines = file_lines(file)?;
    let at = line.checked_sub(1)? as usize;
    let text = lines.get(at)?.clone();
    let first = col.saturating_sub(1) as usize;
    let width = if end_line == line {
        end_col.saturating_sub(col) as usize
    } else {
        text.chars().count().saturating_sub(first)
    };
    Some(SourcePosition {
        file: file.to_owned(),
        line: at,
        col: first,
        len: width.max(1),
        text,
    })
}

/// Where the location `loc` of `module` is written, for a report: the front end's source for a `Loc::Source`, a stretch of a text file for a
/// `Loc::FileRange`; through a call site's callee, the first fused location and a capture tag. `None` for anything else (an IR text position is not a place
/// the person who wrote the program put anything).
pub fn position_of(
    ctx: &super::context::Context,
    module: &super::module::Module,
    loc: super::loc::LocId,
) -> Option<SourcePosition> {
    use super::loc::Loc;
    fn go(
        ctx: &super::context::Context,
        module: &super::module::Module,
        loc: super::loc::LocId,
        depth: usize,
    ) -> Option<SourcePosition> {
        if !dark_lang_common::index::Index::is_valid(&loc) || depth > 8 {
            return None;
        }
        match module.location(loc) {
            Loc::Source {
                source,
                first,
                last,
            } => ctx
                .extension::<SourceRegistry>()
                .get(*source)?
                .position(*first, *last),
            Loc::FileRange {
                file,
                line,
                col,
                end_line,
                end_col,
            } => file_position(module.get_string(*file), *line, *col, *end_line, *end_col),
            Loc::Callsite { callee, caller } => {
                go(ctx, module, *callee, depth + 1).or_else(|| go(ctx, module, *caller, depth + 1))
            }
            Loc::Fused { locs, .. } => locs.iter().find_map(|l| go(ctx, module, *l, depth + 1)),
            Loc::Tagged { base, .. } => go(ctx, module, *base, depth + 1),
            Loc::File { .. } | Loc::Name(_) | Loc::Unknown => None,
        }
    }
    go(ctx, module, loc, 0)
}

/// Returns `(file_name, full_source_text)` for a front-end location (`Loc::Source` or `Loc::FileRange`),
/// unwrapping call sites, fused locations, and tags.
pub fn source_text_of(
    ctx: &super::context::Context,
    module: &super::module::Module,
    loc: super::loc::LocId,
) -> Option<(String, String)> {
    use super::loc::Loc;
    fn go(
        ctx: &super::context::Context,
        module: &super::module::Module,
        loc: super::loc::LocId,
        depth: usize,
    ) -> Option<(String, String)> {
        if !dark_lang_common::index::Index::is_valid(&loc) || depth > 8 {
            return None;
        }
        match module.location(loc) {
            Loc::Source { source, .. } => {
                let src = ctx.extension::<SourceRegistry>().get(*source)?;
                let name = src.name();
                if let Some(text) = src.full_text() {
                    return Some((name, text.to_owned()));
                }
                std::fs::read_to_string(&name).ok().map(|t| (name, t))
            }
            Loc::FileRange { file, .. } => {
                let name = module.get_string(*file).to_owned();
                std::fs::read_to_string(&name).ok().map(|t| (name, t))
            }
            Loc::Callsite { callee, caller } => {
                go(ctx, module, *callee, depth + 1).or_else(|| go(ctx, module, *caller, depth + 1))
            }
            Loc::Fused { locs, .. } => locs.iter().find_map(|l| go(ctx, module, *l, depth + 1)),
            Loc::Tagged { base, .. } => go(ctx, module, *base, depth + 1),
            Loc::File { .. } | Loc::Name(_) | Loc::Unknown => None,
        }
    }
    go(ctx, module, loc, 0)
}

/// Where `op` is, for the table of the sites native code reports: the function it is in and the line and column (0 based) of its name in the IR text
/// (`usize::MAX` for the line when there is none).
pub fn op_place(module: &super::module::Module, op: super::ids::OpId) -> (String, usize, usize) {
    let mut func = super::ids::OpId::INVALID;
    let mut at = module.op(op).parent;
    while at.is_valid() {
        let owner = module.region(module.block(at).parent).parent;
        if !owner.is_valid() {
            break;
        }
        if module.get_string(module.op(owner).name) == "func.func" {
            func = owner;
            break;
        }
        at = module.op(owner).parent;
    }
    let function = if func.is_valid() {
        module.get_ident(module.op(func).sym_name).to_owned()
    } else {
        String::new()
    };
    let span = module.op(op).name_span;
    let position = span
        .is_valid()
        .then(|| module.get_token_span(span))
        .filter(|s| s.is_valid())
        .and_then(|s| {
            let first = s.start_index();
            let line = usize::try_from(module.buf.get_line_number_from_token_index(first)).ok()?;
            let col = usize::try_from(module.buf.get_column_number(first))
                .ok()?
                .saturating_sub(1);
            Some((line, col))
        });
    let (line, col) = position.unwrap_or((usize::MAX, 0));
    (function, line, col)
}
