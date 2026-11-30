//! Lexing a file in chunks, in parallel, for any [`Language`].
//!
//! The source is cut at line starts into chunks, each chunk is lexed on its own thread into a
//! buffer of its own, and the buffers are joined into the buffer one thread would have made,
//! value ids included.
//!
//! Like the parallel parse and conversion this is a fast path that checks itself, and it gives
//! up (`None`, so the sequential lexer does the whole file and reports in order) unless
//! - nothing was reported by any chunk,
//! - every chunk ended exactly where the next begins (a comment or string that crosses a cut, or
//!   a cut inside one, shows up here), its own brackets match, and the ones left open at the ends
//!   of chunks pair up across the cuts, and
//! - the token indices fit.
//!
//! What a chunk cannot know about is what comes before it. Lexing starts fresh at a line start,
//! which is the state after a newline, so nothing is assumed; the one thing that crosses a cut
//! is the ids of values (identifiers, strings, numbers), which each chunk numbers from zero and
//! the join renumbers: the chunks' stores are absorbed into the real one in file order, which
//! gives every value the id it would have had.

use std::sync::Arc;

use dark_lang_diagnostics::{
    basic::Diagnostic, code_registry::DiagnosticCodeRegistry, consumer::Consumer, span::Span,
};
use memchr::memchr;
use rayon::prelude::*;

use super::{
    engine::{ChunkLex, lex_chunk},
    language::Language,
    source_manager::SourceManager,
    token_buffer::{TokenIndex, TokenKind, TokenizedBuffer},
    token_info::TokenInfo,
};
use crate::{
    index::Index,
    value_store::{IdMap, SharedValueStores},
};

/// When a file is lexed in chunks.
#[derive(Debug, Clone, Copy)]
pub struct ChunkConfig {
    /// Worker threads; `0` asks the pool.
    pub threads: usize,
    /// Sources with fewer bytes are lexed on one thread.
    pub min_bytes: usize,
    /// No chunk is smaller than this many bytes.
    pub min_chunk_bytes: usize,
}

impl Default for ChunkConfig {
    /// Files of 1 MiB and more, in chunks of at least 256 KiB, on the pool's threads.
    fn default() -> Self {
        ChunkConfig {
            threads: 0,
            min_bytes: 1 << 20,
            min_chunk_bytes: 256 << 10,
        }
    }
}

/// Counts what a chunk reports instead of printing it: any report sends the file to the
/// sequential lexer.
#[derive(Default)]
struct Reports(std::sync::atomic::AtomicUsize);

impl Consumer for Reports {
    fn consume(&self, _: Diagnostic) -> std::io::Result<()> {
        self.0.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        Ok(())
    }
}

/// A chunk's tokens, its own store of values, and what it reported.
type Lexed<K> = (ChunkLex<K>, Arc<SharedValueStores>, Arc<Reports>);

/// How far past a wanted cut to look for a line that can start a chunk.
const SEARCH: usize = 64 * 1024;

/// Whether a chunk can start at `start`: a line with code on it. Not a blank line or a comment
/// (a comment block continues over the lines that follow, which the next chunk would own).
fn can_start(source: &[u8], start: usize) -> bool {
    source[start..]
        .iter()
        .find(|&&b| !matches!(b, b' ' | b'\t'))
        .is_some_and(|&b| !matches!(b, b'\n' | b'\r' | b'/'))
}

/// Cuts `source` into chunks `(start, end)` at line starts, about `target` bytes each.
///
/// Anywhere between lines will do for the lexer: it does not care what is open (brackets that
/// cross a cut are linked when the chunks are joined). The checks after lexing decide whether a
/// cut fell inside a string or a comment.
fn plan<L: Language>(source: &[u8], target: usize) -> Vec<(usize, usize)> {
    let mut cuts = vec![0usize];
    let mut want = target;
    while want < source.len() {
        let window = &source[want..(want + SEARCH).min(source.len())];
        let (mut at, mut found) = (0, None);
        while let Some(nl) = memchr(b'\n', &window[at..]) {
            let start = want + at + nl + 1;
            if start >= source.len() {
                break;
            }
            if can_start(source, start) && L::can_cut(source, start) {
                found = Some(start);
                break;
            }
            at += nl + 1;
        }
        match found {
            Some(start) if start > *cuts.last().expect("starts with 0") => {
                cuts.push(start);
                want = start + target;
            }
            _ => want += SEARCH,
        }
    }
    cuts.iter()
        .zip(cuts.iter().skip(1).chain(std::iter::once(&source.len())))
        .map(|(&s, &e)| (s, e))
        .collect()
}

/// Lexes `source` in chunks, or `None` if it is too small, has no usable cut, or any check in
/// the module docs fails. Nothing is reported on the way.
pub fn lex_parallel<L: Language>(
    store: &Arc<SharedValueStores>,
    source: &Arc<SourceManager>,
    codes: &Arc<DiagnosticCodeRegistry>,
    cfg: &ChunkConfig,
) -> Option<TokenizedBuffer<L::Kind>> {
    let text = source.as_str().as_bytes();
    let threads = crate::par::threads(cfg.threads);
    if text.len() < cfg.min_bytes || threads < 2 || text.len() >= (i32::MAX / 2) as usize {
        return None;
    }
    let target = (text.len() / (threads * 4)).max(cfg.min_chunk_bytes).max(1);
    let chunks = plan::<L>(text, target);
    if chunks.len() < 2 {
        return None;
    }
    let count = chunks.len();

    let lexed: Vec<Lexed<L::Kind>> =
        crate::par::install(cfg.threads, || {
            chunks
                .par_iter()
                .enumerate()
                .map(|(i, &(start, end))| {
                    let local = Arc::new(SharedValueStores::new());
                    let reports = Arc::new(Reports::default());
                    let consumer: Arc<dyn Consumer> = reports.clone();
                    let chunk = lex_chunk::<L>(
                        local.clone(),
                        source.clone(),
                        consumer,
                        codes.clone(),
                        start,
                        end,
                        i == 0,
                        i + 1 == count,
                    );
                    (chunk, local, reports)
                })
                .collect()
        });
    let usable = lexed
        .iter()
        .all(|(c, _, r)| c.clean && r.0.load(std::sync::atomic::Ordering::Relaxed) == 0);
    if !usable {
        return None;
    }
    let total: usize = lexed.iter().map(|(c, ..)| c.buffer.token_infos.len()).sum();
    if total >= TokenIndex::MAX.value() as usize {
        return None;
    }
    let mut bases = Vec::with_capacity(count);
    let mut base = 0usize;
    for (c, ..) in &lexed {
        bases.push(base);
        base += c.buffer.token_infos.len();
    }

    // brackets that were open at the end of a chunk are closed by a later one: link them as one
    // thread reading the file in order would have (a closer with nothing open, a pair of
    // different kinds, or an opener never closed is for the sequential lexer to report)
    let mut open: Vec<(i32, L::Kind)> = Vec::new();
    let mut links: Vec<(usize, usize)> = Vec::new();
    for (i, (c, ..)) in lexed.iter().enumerate() {
        let kind_of = |t: TokenIndex| {
            c.buffer.token_infos[t.value() as usize].kind
        };
        for &closer in &c.orphan_closers {
            let (opener, opening_kind) = open.pop()?;
            if opening_kind.closing_symbol() != Some(kind_of(closer)) {
                return None;
            }
            links.push((opener as usize, bases[i] + closer.value() as usize));
        }
        open.extend(
            c.orphan_openers
                .iter()
                .map(|&t| (bases[i] as i32 + t.value(), kind_of(t))),
        );
    }
    if !open.is_empty() {
        return None;
    }

    // from here on nothing can fail: give every value the id it would have had
    let maps: Vec<_> = lexed
        .iter()
        .map(|(_, local, _)| store.absorb(local))
        .collect();

    let mut out = TokenizedBuffer::new(store.clone(), source.clone());

    // lines: each chunk's own, without the entry that names what follows it (the next chunk has
    // that line itself), except for the last, whose entry is the end of the file
    for (i, (c, ..)) in lexed.iter().enumerate() {
        let keep = if i + 1 == count {
            c.buffer.line_infos.len()
        } else {
            c.lines
        };
        out.line_infos
            .extend_from_slice(&c.buffer.line_infos[..keep]);
    }

    // comments: the first of a chunk continues the last of the chunks before it if it starts
    // where that ended, as when one thread adds them in order
    for (c, ..) in &lexed {
        let mut spans = c.buffer.comments.iter().copied();
        if let Some(first) = spans.next() {
            match out.comments.last_mut() {
                Some(last)
                    if last.end_u32()
                        == (first.start() as u32).saturating_sub(c.first_comment_indent) =>
                {
                    *last = Span::new(last.start(), first.end());
                }
                _ => out.comments.push(first),
            }
        }
        out.comments.extend(spans);
    }
    out.expected_parse_tree_size = lexed
        .iter()
        .map(|(c, ..)| c.buffer.expected_parse_tree_size)
        .sum();

    // tokens: copied into place, renumbered on the way, each chunk by its own thread
    let mut tokens: Vec<TokenInfo<L::Kind>> = Vec::with_capacity(total);
    {
        let mut room = tokens.spare_capacity_mut();
        let mut parts = Vec::with_capacity(count);
        for (c, ..) in &lexed {
            let (mine, rest) = room.split_at_mut(c.buffer.token_infos.len());
            parts.push(mine);
            room = rest;
        }
        crate::par::install(cfg.threads, || {
            // each chunk's tokens are freed as soon as they are copied, so the two copies of the
            // tokens are never all alive at once
            parts
                .into_par_iter()
                .zip(
                    lexed
                        .into_par_iter()
                        .zip(maps.par_iter())
                        .zip(bases.par_iter()),
                )
                .for_each(|(slot, (((c, ..), map), &base))| {
                    for (dst, src) in slot.iter_mut().zip(c.buffer.token_infos.iter()) {
                        dst.write(renumber(*src, map, base as i32));
                    }
                });
        });
    }
    // SAFETY: every slot of `0..total` was written above, each by exactly one chunk.
    unsafe { tokens.set_len(total) };
    for (opener, closer) in links {
        tokens[opener].payload = closer as i32;
        tokens[closer].payload = opener as i32;
    }
    out.token_infos = tokens;
    Some(out)
}

/// A chunk's token, as it reads in the whole file: ids of values from the real store, matching
/// brackets by file-wide token index.
fn renumber<K: TokenKind + Copy>(mut t: TokenInfo<K>, map: &IdMap, base: i32) -> TokenInfo<K> {
    let kind = t.kind;
    if kind.is_identifier() || kind.is_string_literal() || kind.is_format_text() {
        t.payload = map.strings[t.payload as usize];
    } else if kind.is_integer_literal() {
        t.payload = map.ints[t.payload as usize];
    } else if kind.is_real_literal() {
        t.payload = map.reals[t.payload as usize];
    } else if (kind.is_opening_symbol() || kind.is_closing_symbol()) && t.payload >= 0 {
        t.payload += base;
    }
    t
}
