//! Parsing a file in parallel.
//!
//! The file is cut into chunks at items (a token that starts a line outside every bracket) and,
//! inside a big top-level `module`, at the statements of its body. Each chunk is parsed on its
//! own thread. What is left (the file start and end, the header and the closing brace of a
//! `module`) is parsed by the ordinary parser in one pass that skips the chunks, leaving a
//! `Splice` event where each one goes, and the tree builder puts the chunks' trees in at those
//! points. The result is the tree [`parse_cst`](super::parse_cst) would have built, node for
//! node.
//!
//! The cut is a guess; the result is checked, never trusted. The parallel result is used only if
//! every chunk
//! - parsed without a diagnostic,
//! - ended exactly on its boundary (no item ran past it, none started inside another), and
//! - saw the aliases the sequential parse would have seen (the one thing an item takes from the
//!   items before it).
//!
//! Anything else returns `None` and the caller parses sequentially, so an erroneous file reports
//! its diagnostics in source order, exactly as before. Chunks report to a consumer that discards.

use std::sync::Arc;

use dark_lang_adt::map::FastMap;
use rayon::prelude::*;

use dark_lang_common::{
    index::Index,
    lexer::token_buffer::{TokenDiagnosticConverter, TokenIndex, TokenKind},
};
use dark_lang_diagnostics::{
    basic::Diagnostic, code_registry::DiagnosticCodeRegistry, consumer::Consumer, emitter::Emitter,
};

use crate::{
    lexer::{lex::TokenizedBuffer, tokens::IrTokenKind},
    parser::{
        cst::{Cst, CstOutput, builder, grammar, parser::Parser},
        ir::{
            context::Context,
            dialect::{builtins, reg::DialectRegistry},
        },
    },
};

/// When to parse in parallel.
#[derive(Debug, Clone, Copy)]
pub struct ParallelConfig {
    /// Files with fewer tokens are parsed sequentially: threads cost more than they save.
    pub min_tokens: usize,
    /// Worker threads; `0` asks the OS.
    pub threads: usize,
    /// No chunk is smaller than this many tokens.
    pub min_chunk_tokens: usize,
    /// Sources with fewer bytes are lexed sequentially.
    pub min_bytes: usize,
    /// No lexed chunk is smaller than this many bytes.
    pub min_chunk_bytes: usize,
}

impl Default for ParallelConfig {
    fn default() -> Self {
        Self {
            min_tokens: 200_000,
            threads: 0,
            min_chunk_tokens: 20_000,
            min_bytes: 1 << 20,
            min_chunk_bytes: 256 << 10,
        }
    }
}

impl ParallelConfig {
    /// Every file with at least two items, split as finely as `chunk_tokens` allows. For tests.
    pub fn always(threads: usize, chunk_tokens: usize) -> Self {
        Self {
            min_tokens: 0,
            threads,
            min_chunk_tokens: chunk_tokens,
            min_bytes: 0,
            // a token is a few bytes
            min_chunk_bytes: chunk_tokens * 4,
        }
    }

    /// When to lex in chunks.
    pub fn lex_chunks(&self) -> dark_lang_common::lexer::chunks::ChunkConfig {
        dark_lang_common::lexer::chunks::ChunkConfig {
            threads: self.threads,
            min_bytes: self.min_bytes,
            min_chunk_bytes: self.min_chunk_bytes,
        }
    }

    pub(crate) fn thread_count(&self) -> usize {
        dark_lang_common::par::threads(self.threads)
    }
}

/// Aliases by name and the token that first names each, as the sequential parse would know them.
#[derive(Debug, Default, PartialEq, Eq)]
pub struct AliasSeed {
    attrs: FastMap<String, TokenIndex>,
    types: FastMap<String, TokenIndex>,
}

impl AliasSeed {
    pub fn attr(&self, name: &str) -> Option<TokenIndex> {
        self.attrs.get(name).copied()
    }

    pub fn ty(&self, name: &str) -> Option<TokenIndex> {
        self.types.get(name).copied()
    }
}

pub(crate) struct Discard;

impl Consumer for Discard {
    fn consume(&self, _: Diagnostic) -> std::io::Result<()> {
        Ok(())
    }
}

/// What a chunk holds.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ChunkKind {
    /// Top-level items.
    Items,
    /// The statements in the body of a `module`.
    Statements,
}

/// A chunk of the file: tokens `start..end`.
#[derive(Debug, Clone, Copy)]
struct Chunk {
    start: i32,
    end: i32,
    kind: ChunkKind,
}

struct Plan {
    /// In file order, never overlapping.
    chunks: Vec<Chunk>,
    seed: AliasSeed,
}

/// The name an alias definition at `at` (just past its `#`/`!`) declares, read the way the
/// grammar reads a value name; `None` if no name starts there.
fn alias_name(buf: &TokenizedBuffer, at: i32) -> Option<String> {
    use IrTokenKind::*;
    let kind = |i: i32| buf.get_kind(TokenIndex::new(i));
    let t = kind(at);
    if t == StringLiteral {
        return Some(buf.get_token_text(TokenIndex::new(at)).into_owned());
    }
    let literal = |t| {
        matches!(
            t,
            StringLiteral
                | IntLiteral
                | CharLiteral
                | FloatLiteral
                | TrueBoolLiteral
                | FalseBoolLiteral
        )
    };
    if t != Identifier && !literal(t) {
        return None;
    }
    let mut name = buf.get_token_text(TokenIndex::new(at)).into_owned();
    let mut i = at + 1;
    while kind(i) == Dot
        && matches!(
            kind(i + 1),
            Identifier | TrueBoolLiteral | IntLiteral | FalseBoolLiteral | FloatLiteral
        )
    {
        name.push('.');
        name.push_str(&buf.get_token_text(TokenIndex::new(i + 1)));
        i += 2;
    }
    Some(name)
}

/// The items (or statements) between tokens `lo` and `hi`, as `(start, end)` token ranges: each
/// runs to the first line break outside every bracket. `None` when the brackets do not pair up
/// (the sequential parse will say why).
fn split(buf: &TokenizedBuffer, lo: i32, hi: i32) -> Option<Vec<(i32, i32)>> {
    if hi - lo >= SPLIT_PAR_MIN {
        return split_parallel(buf, lo, hi);
    }
    split_sequential(buf, lo, hi)
}

/// Ranges this long (in tokens) are cut by several threads.
const SPLIT_PAR_MIN: i32 = 1 << 18;

/// [`split`] on several threads. An item starts at `lo` and at every token that is outside every
/// bracket and the first on its line, so the range is cut into pieces, the depth at the start of
/// each is the sum of what the pieces before it open and close, and every piece finds its own
/// starts. The same cuts as the sequential walk, or `None` where it would give `None`.
pub(crate) fn split_parallel(buf: &TokenizedBuffer, lo: i32, hi: i32) -> Option<Vec<(i32, i32)>> {
    let kind = |i: i32| buf.get_kind(TokenIndex::new(i));
    let pieces = rayon::current_num_threads() * 4;
    let size = ((hi - lo) as usize).div_ceil(pieces).max(1) as i32;
    let bounds: Vec<(i32, i32)> = (0..pieces as i32)
        .map(|k| (lo + k * size, (lo + (k + 1) * size).min(hi)))
        .filter(|(a, b)| a < b)
        .collect();

    // what each piece opens and closes: its net change of depth and the lowest it goes
    let shape: Vec<Option<(i64, i64)>> = bounds
        .par_iter()
        .map(|&(a, b)| {
            let (mut depth, mut lowest) = (0i64, 0i64);
            for i in a..b {
                let k = kind(i);
                if k.is_file_end() {
                    return None;
                }
                if k.is_opening_symbol() {
                    depth += 1;
                } else if k.is_closing_symbol() {
                    depth -= 1;
                    lowest = lowest.min(depth);
                }
            }
            Some((depth, lowest))
        })
        .collect();
    let mut starts_at = Vec::with_capacity(shape.len());
    let mut depth = 0i64;
    for s in &shape {
        let (delta, lowest) = (*s)?;
        if depth + lowest < 0 {
            return None;
        }
        starts_at.push(depth);
        depth += delta;
    }
    if depth != 0 {
        return None;
    }

    let found: Vec<Vec<i32>> = bounds
        .par_iter()
        .zip(starts_at.par_iter())
        .map(|(&(a, b), &d)| {
            let mut depth = d;
            let mut lines = Lines::new(buf, if a > lo { a - 1 } else { a });
            let mut out = Vec::new();
            for i in a..b {
                if depth == 0 && (i == lo || lines.line_of(i - 1) != lines.line_of(i)) {
                    out.push(i);
                }
                let k = kind(i);
                if k.is_opening_symbol() {
                    depth += 1;
                } else if k.is_closing_symbol() {
                    depth -= 1;
                }
            }
            out
        })
        .collect();
    let starts: Vec<i32> = found.into_iter().flatten().collect();
    let mut out = Vec::with_capacity(starts.len());
    for (n, &start) in starts.iter().enumerate() {
        out.push((start, starts.get(n + 1).copied().unwrap_or(hi)));
    }
    Some(out)
}

pub(crate) fn split_sequential(buf: &TokenizedBuffer, lo: i32, hi: i32) -> Option<Vec<(i32, i32)>> {
    let kind = |i: i32| buf.get_kind(TokenIndex::new(i));
    // The line of a token, found by walking forward from the last one asked about: the tokens
    // asked about only go forward, so the walk over all of them is one pass over the lines.
    let mut cursor = Lines::new(buf, lo);
    let mut out = Vec::new();
    let mut i = lo;
    while i < hi {
        let mut j = i;
        loop {
            let k = kind(j);
            let last = if k.is_opening_symbol() {
                let close = buf.get_matched_closing_token(TokenIndex::new(j));
                if !close.is_valid() || close.value() <= j || close.value() >= hi {
                    return None;
                }
                j = close.value() + 1;
                close.value()
            } else if k.is_closing_symbol() || k.is_file_end() {
                return None;
            } else {
                j += 1;
                j - 1
            };
            if j >= hi {
                break;
            }
            let before = cursor.line_of(last);
            if cursor.line_of(j) != before {
                break;
            }
        }
        out.push((i, j));
        i = j;
    }
    Some(out)
}

/// Lines of increasing token positions, without a search for each.
struct Lines<'a> {
    buf: &'a TokenizedBuffer,
    line: usize,
}

impl<'a> Lines<'a> {
    fn new(buf: &'a TokenizedBuffer, from: i32) -> Self {
        let line = buf.get_line(TokenIndex::new(from)).value() as usize;
        Self { buf, line }
    }

    /// The line of token `t`, which is not before any token asked about earlier.
    fn line_of(&mut self, t: i32) -> usize {
        let offset = self.buf.get_token_offset(TokenIndex::new(t));
        while self
            .buf
            .try_get_line_info(dark_lang_common::lexer::token_buffer::LineIndex::new(
                self.line as i32 + 1,
            ))
            .is_some_and(|next| next.start <= offset)
        {
            self.line += 1;
        }
        self.line
    }
}

/// Groups consecutive ranges into chunks of about `target` tokens.
fn group(ranges: &[(i32, i32)], target: i32, kind: ChunkKind, out: &mut Vec<Chunk>) {
    let mut start: Option<(i32, i32)> = None; // first token of the chunk, tokens so far
    for (n, &(s, e)) in ranges.iter().enumerate() {
        let (from, size) = start.get_or_insert((s, 0));
        *size += e - s;
        if *size >= target || n + 1 == ranges.len() {
            out.push(Chunk {
                start: *from,
                end: e,
                kind,
            });
            start = None;
        }
    }
}

/// Finds what can be parsed apart. `None` when there is nothing worth splitting or the brackets
/// do not pair up.
fn plan(buf: &TokenizedBuffer, cfg: &ParallelConfig, threads: usize) -> Option<Plan> {
    use IrTokenKind::*;
    let total = buf.size() as i32;
    let eof = total - 1;
    let kind = |i: i32| buf.get_kind(TokenIndex::new(i));
    if total < 3 || kind(0) != FileStart || !kind(eof).is_file_end() {
        return None;
    }
    let items = split(buf, 1, eof)?;

    let mut seed = AliasSeed::default();
    for &(s, _) in &items {
        let sigil = kind(s);
        if sigil == Hash || sigil == Bang {
            if let Some(name) = alias_name(buf, s + 1) {
                let table = if sigil == Hash {
                    &mut seed.attrs
                } else {
                    &mut seed.types
                };
                table.entry(name).or_insert(TokenIndex::new(s + 1));
            }
        }
    }

    let target = (eof as usize / (threads * 8)).max(cfg.min_chunk_tokens) as i32;
    let big_module = (cfg.min_chunk_tokens.saturating_mul(4)) as i32;
    // `module` as an id, so that each item is not asked for its spelling
    let module_word = buf.value_store.identifiers().intern("module");
    let mut chunks = Vec::new();
    let mut run: Vec<(i32, i32)> = Vec::new();
    for &(s, e) in &items {
        // `module … { body }` with a body worth splitting: its statements are chunks, and the
        // module itself is left to the ordinary parser
        let body = (kind(s) == Identifier
            && buf.get_identifier(TokenIndex::new(s)) == module_word
            && kind(e - 1) == RBrace)
            .then(|| {
                buf.get_matched_opening_token(TokenIndex::new(e - 1))
                    .value()
            })
            .filter(|&open| open > s && (e - 1) - (open + 1) >= big_module);
        match body {
            Some(open) => {
                group(&run, target, ChunkKind::Items, &mut chunks);
                run.clear();
                group(
                    &split(buf, open + 1, e - 1)?,
                    target,
                    ChunkKind::Statements,
                    &mut chunks,
                );
            }
            None => run.push((s, e)),
        }
    }
    group(&run, target, ChunkKind::Items, &mut chunks);
    (chunks.len() >= 2).then_some(Plan { chunks, seed })
}

struct ChunkOut {
    cst: Cst,
    attrs: Vec<(String, TokenIndex)>,
    types: Vec<(String, TokenIndex)>,
}

fn parse_chunk(
    ctx: &Arc<Context>,
    registry: Arc<DialectRegistry>,
    buf: &TokenizedBuffer,
    codes: &Arc<DiagnosticCodeRegistry>,
    seed: &Arc<AliasSeed>,
    chunk: Chunk,
    depth: u32,
) -> Option<ChunkOut> {
    let consumer: Arc<dyn Consumer> = Arc::new(Discard);
    let conv = TokenDiagnosticConverter::new(buf);
    let emitter = Emitter::with_registry(&consumer, &conv, codes.clone());
    let alloc = dark_lang_adt::sync_bump::SyncBump::with_first_chunk(4096);

    let mut p = Parser::new(ctx.clone(), buf, &emitter, &alloc);
    p.registry = registry;
    p.set_range(
        TokenIndex::new(chunk.start),
        TokenIndex::new(chunk.end),
        seed.clone(),
    );
    p.set_depth(depth);
    match chunk.kind {
        ChunkKind::Items => grammar::parse_items_chunk(&mut p),
        ChunkKind::Statements => super::op::parse_statements_chunk(&mut p),
    };

    if p.had_error() || p.pos().value() != chunk.end {
        return None;
    }
    let (attrs, types) = p.declared_aliases();
    Some(ChunkOut {
        cst: builder::build(p.finish()),
        attrs,
        types,
    })
}

/// Parses `buf` in parallel, or `None` if the file is too small, has no usable cut, or any check
/// in the module docs fails.
pub fn parse_cst_parallel(
    ctx: Arc<Context>,
    buf: &TokenizedBuffer,
    codes: Arc<DiagnosticCodeRegistry>,
    cfg: &ParallelConfig,
) -> Option<CstOutput> {
    if buf.size() < cfg.min_tokens || buf.has_error() {
        return None;
    }
    let threads = cfg.thread_count();
    if threads < 2 {
        return None;
    }
    let plan = plan(buf, cfg, threads)?;
    let seed = Arc::new(plan.seed);

    // one registry for the pass over the rest of the file and for the converter after: ids from
    // it mean the same everywhere, and registering creates each dialect's store before the
    // threads can race to
    let mut registry = DialectRegistry::default();
    crate::parser::ir::dialect::register_builtins(&mut registry, &ctx);
    let registry = Arc::new(registry);

    // the rest of the file, skipping the chunks: where they go, and how deep the parser is there
    let consumer: Arc<dyn Consumer> = Arc::new(Discard);
    let conv = TokenDiagnosticConverter::new(buf);
    let emitter = Emitter::with_registry(&consumer, &conv, codes.clone());
    let alloc = dark_lang_adt::sync_bump::SyncBump::new();
    let mut main = Parser::new(ctx.clone(), buf, &emitter, &alloc);
    main.registry = registry.clone();
    main.set_range(TokenIndex::new(0), TokenIndex::new(i32::MAX), seed.clone());
    main.set_splices(Arc::new(
        plan.chunks.iter().map(|c| (c.start, c.end)).collect(),
    ));
    grammar::parse(&mut main);
    let (spliced, depths) = main.spliced();
    if main.had_error() || spliced != plan.chunks.len() {
        return None;
    }
    let depths = depths.to_vec();
    let (main_attrs, main_types) = main.declared_aliases();
    let events = main.finish();

    // each worker parses with its own copy of the dialects (same ids, but no reference counts
    // shared with the other workers)
    let parsed: Option<Vec<ChunkOut>> = dark_lang_common::par::install(cfg.threads, || {
        plan.chunks
            .par_iter()
            .zip(depths.par_iter())
            .map_init(
                || registry.fork_with(builtins()).map(Arc::new),
                |own, (chunk, &depth)| {
                    parse_chunk(&ctx, own.clone()?, buf, &codes, &seed, *chunk, depth)
                },
            )
            .collect()
    });
    let parts = parsed?;

    // the aliases that were declared must be exactly the ones the chunks were told about
    let mut declared = AliasSeed::default();
    let mut total = main_attrs.len() + main_types.len();
    for (name, at) in main_attrs.iter() {
        declared.attrs.entry(name.clone()).or_insert(*at);
    }
    for (name, at) in main_types.iter() {
        declared.types.entry(name.clone()).or_insert(*at);
    }
    for part in &parts {
        total += part.attrs.len() + part.types.len();
        for (name, at) in &part.attrs {
            declared.attrs.entry(name.clone()).or_insert(*at);
        }
        for (name, at) in &part.types {
            declared.types.entry(name.clone()).or_insert(*at);
        }
    }
    if declared != *seed || declared.attrs.len() + declared.types.len() != total {
        return None;
    }

    let chunks = parts.into_iter().map(|p| p.cst).collect();
    let cst = dark_lang_common::par::install(cfg.threads, || builder::build_with(events, chunks));
    Some(CstOutput {
        cst,
        registry,
        has_error: false,
    })
}
