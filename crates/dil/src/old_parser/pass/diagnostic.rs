use std::{
    collections::hash_map::DefaultHasher,
    hash::{Hash, Hasher},
    sync::Arc,
};

use ahash::AHashMap;
use dark_lang_adt::arena::ArenaKey;
use dark_lang_common::{
    index::Index,
    lexer::token_buffer::{SourceBufferDiagnosticConverter, TokenIndex},
    value_store::ValueStore,
};
use dark_lang_diagnostics::{
    basic::{DiagnosticBuilder, DiagnosticBuilderContext},
    code_registry::DiagnosticCodeRegistry,
    consumer::Consumer,
    converter::LocationConverter,
    emitter::Emitter,
    errors::IntoDiag,
    location::{Location, LocationBuilder},
    span::Span,
};

use crate::{
    lexer::lex::TokenizedBuffer,
    parser::ir::{
        context::Context,
        dumper::Writer,
        ids::{BlockId, OpId, RegionId, ValueId},
        loc::{TokenSpan, TokenSpanIndex},
        module::Module,
    },
};

/// Semantic diagnostic locations emitted by parser passes.
///
/// Parsed IR can keep the original token span in `source`; generated or manual
/// IR can leave it invalid and still get a useful diagnostic by falling back to
/// a small generated IR snippet.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum IrDiagnosticLoc {
    Source(TokenSpanIndex),
    OpName {
        op: OpId,
        source: TokenSpanIndex,
    },
    Operand {
        op: OpId,
        index: usize,
        source: TokenSpanIndex,
    },
    Result(ValueId),
    BlockLabel {
        block: BlockId,
        source: TokenSpanIndex,
    },
    Symbol {
        op: OpId,
        source: TokenSpanIndex,
    },
    Region(RegionId),
    Unknown,
}

impl From<TokenSpanIndex> for IrDiagnosticLoc {
    fn from(value: TokenSpanIndex) -> Self {
        Self::Source(value)
    }
}

impl IrDiagnosticLoc {
    pub fn source(self) -> Option<TokenSpanIndex> {
        match self {
            Self::Source(source)
            | Self::OpName { source, .. }
            | Self::Operand { source, .. }
            | Self::BlockLabel { source, .. }
            | Self::Symbol { source, .. } => source.is_valid().then_some(source),
            Self::Result(_) | Self::Region(_) | Self::Unknown => None,
        }
    }
}

/// Converts IR token-span handles into source spans for pass diagnostics.
///
/// Parser passes generally store source locations as `TokenSpanIndex`, not bare
/// token starts. Using this converter lets diagnostics underline the recorded
/// span directly without each pass manually expanding the marker length.
pub struct TokenDiagnosticConverter<'a> {
    buf: &'a TokenizedBuffer,
    spans: &'a ValueStore<TokenSpan, TokenSpanIndex>,
}

impl<'a> TokenDiagnosticConverter<'a> {
    pub fn new(buf: &'a TokenizedBuffer, spans: &'a ValueStore<TokenSpan, TokenSpanIndex>) -> Self {
        Self { buf, spans }
    }
}

impl LocationConverter for TokenDiagnosticConverter<'_> {
    type LocT = TokenSpanIndex;

    fn convert(
        &self,
        loc: Self::LocT,
        context: &mut dyn DiagnosticBuilderContext,
    ) -> Option<dark_lang_diagnostics::span::Span> {
        if !loc.is_valid() {
            return None;
        }

        let span = *self.spans.try_get(&loc)?;
        if !span.is_valid() {
            return None;
        }

        let start = span.start_index();
        if !start.is_valid() {
            return None;
        }

        let offset = self.buf.get_token_info(start).offset as usize;
        let byte_len = token_span_byte_len(self.buf, span, offset)?;
        let token_ptr = self.buf.source.as_bytes()[offset..].as_ptr();
        SourceBufferDiagnosticConverter::new(self.buf)
            .with_highlighter(highlight_line)
            .convert((token_ptr, byte_len), context)
    }
}

pub type TokenSpanDiagnosticConverter<'a> = TokenDiagnosticConverter<'a>;

/// Diagnostic construction owned by a pass session.
///
/// This keeps the `IrDiagnosticConverter` and `Emitter` short-lived. Passes can
/// emit diagnostics against the current IR without holding a long immutable
/// borrow of `Module` while the pass manager also owns `&mut Module`.
pub struct PassDiagnostics<'a> {
    ctx: &'a Context,
    module: &'a Module,
    consumer: Arc<dyn Consumer>,
    registry: Arc<DiagnosticCodeRegistry>,
}

impl<'a> PassDiagnostics<'a> {
    pub fn new(
        ctx: &'a Context,
        module: &'a Module,
        consumer: Arc<dyn Consumer>,
        registry: Arc<DiagnosticCodeRegistry>,
    ) -> Self {
        Self {
            ctx,
            module,
            consumer,
            registry,
        }
    }

    pub fn error(&self, loc: impl Into<IrDiagnosticLoc>, diag: impl IntoDiag) {
        self.error_with(loc, diag, |builder| builder);
    }

    pub fn error_with<F>(&self, loc: impl Into<IrDiagnosticLoc>, diag: impl IntoDiag, enrich: F)
    where
        F: for<'d> FnOnce(
            DiagnosticBuilder<'d, IrDiagnosticLoc>,
        ) -> DiagnosticBuilder<'d, IrDiagnosticLoc>,
    {
        let converter = IrDiagnosticConverter::new(self.ctx, self.module);
        let emitter = Emitter::with_registry(&self.consumer, &converter, self.registry.clone());
        enrich(emitter.error(loc.into(), diag)).emit().ok();
    }
}

/// Converts semantic IR diagnostic locations to either original source spans or
/// generated in-memory IR snippets.
pub struct IrDiagnosticConverter<'a> {
    ctx: &'a Context,
    module: &'a Module,
    token: TokenDiagnosticConverter<'a>,
}

impl<'a> IrDiagnosticConverter<'a> {
    pub fn new(ctx: &'a Context, module: &'a Module) -> Self {
        Self {
            ctx,
            module,
            token: TokenDiagnosticConverter::new(&module.buf, &module.token_spans),
        }
    }
}

impl LocationConverter for IrDiagnosticConverter<'_> {
    type LocT = IrDiagnosticLoc;

    fn convert(&self, loc: Self::LocT, context: &mut dyn DiagnosticBuilderContext) -> Option<Span> {
        if let Some(source) = loc.source() {
            if let Some(span) = self.token.convert(source, context) {
                return Some(span);
            }
        }

        if matches!(loc, IrDiagnosticLoc::Unknown | IrDiagnosticLoc::Source(_)) {
            return None;
        }

        self.convert_generated(loc, context)
    }
}

impl IrDiagnosticConverter<'_> {
    fn convert_generated(
        &self,
        loc: IrDiagnosticLoc,
        context: &mut dyn DiagnosticBuilderContext,
    ) -> Option<Span> {
        let snippet = self.snippet(loc)?;
        let span = *snippet
            .spans
            .get(&loc)
            .or_else(|| snippet.spans.get(&snippet.focus))?;
        let (line_number, line_start, line_end) = line_bounds(&snippet.source.text, span.start());
        let line = &snippet.source.text[line_start..line_end];

        let mut builder = Location::builder(&snippet.source.name, line_number, line_start);
        highlight_line(&mut builder, line, line_start as u32);
        context.add_line(builder.build());

        Some(span)
    }

    fn snippet(&self, loc: IrDiagnosticLoc) -> Option<IrSnippet> {
        let rendered = render_snippet(self.ctx, self.module, loc)?;

        Some(IrSnippet {
            focus: rendered.focus,
            source: IrSnippetSource {
                name: rendered.name,
                text: rendered.text,
            },
            spans: rendered.spans,
        })
    }
}

struct IrRenderedSnippet {
    focus: IrDiagnosticLoc,
    name: String,
    text: String,
    spans: AHashMap<IrDiagnosticLoc, Span>,
}

struct IrSnippetSource {
    name: String,
    text: String,
}

struct IrSnippet {
    focus: IrDiagnosticLoc,
    source: IrSnippetSource,
    spans: AHashMap<IrDiagnosticLoc, Span>,
}

fn render_snippet(
    ctx: &Context,
    module: &Module,
    loc: IrDiagnosticLoc,
) -> Option<IrRenderedSnippet> {
    match loc {
        IrDiagnosticLoc::OpName { op, .. }
        | IrDiagnosticLoc::Operand { op, .. }
        | IrDiagnosticLoc::Symbol { op, .. } => render_op_snippet(ctx, module, op, loc),
        IrDiagnosticLoc::BlockLabel { block, .. } => render_block_snippet(ctx, module, block, loc),
        IrDiagnosticLoc::Region(region) => render_region_snippet(ctx, module, region),
        IrDiagnosticLoc::Result(_) | IrDiagnosticLoc::Source(_) | IrDiagnosticLoc::Unknown => None,
    }
}

fn render_op_snippet(
    ctx: &Context,
    module: &Module,
    op: OpId,
    loc: IrDiagnosticLoc,
) -> Option<IrRenderedSnippet> {
    if !module.ops.contains(op) {
        return None;
    }

    let mut text = String::new();
    Writer::new(&mut text).write_op(ctx, module, op).ok()?;
    text.push('\n');

    let mut spans = AHashMap::new();
    let focus = IrDiagnosticLoc::OpName {
        op,
        source: TokenSpanIndex::INVALID,
    };
    let op_data = module.op(op);
    // Anchor the operand search after the op name so a value that also appears
    // in the result list is not mistaken for an operand.
    let mut operand_cursor = 0;
    if op_data.op_name.is_valid() {
        if let Some(op_name) = valid_string(module.get_string(op_data.op_name)) {
            if let Some(start) = text.find(op_name) {
                spans.insert(focus, Span::from_size(start, op_name.len()));
                operand_cursor = start + op_name.len();
            }
        }
    }

    if let IrDiagnosticLoc::Operand { index, .. } = loc {
        // Operands render in order, so walk them left to right advancing a
        // cursor. This maps operand `index` to its own occurrence even when the
        // same operand text (e.g. `%0`) appears more than once.
        for (position, operand) in op_data.operands.iter().enumerate() {
            let mut operand_text = String::new();
            Writer::new(&mut operand_text)
                .write_operand(ctx, module, operand)
                .ok()?;
            let Some(relative) = text[operand_cursor..].find(&operand_text) else {
                break;
            };
            let start = operand_cursor + relative;
            if position == index {
                spans.insert(loc, Span::from_size(start, operand_text.len()));
                break;
            }
            operand_cursor = start + operand_text.len();
        }
    }

    if let IrDiagnosticLoc::Symbol { .. } = loc {
        if op_data.sym_name.is_valid() {
            let name = module.get_ident(op_data.sym_name);
            let symbol = format!("@{name}");
            if let Some(start) = text.find(&symbol) {
                spans.insert(loc, Span::from_size(start, symbol.len()));
            }
        }
    }

    let hash = text_hash(&text);
    let identity = arena_key_identity("op", op);
    Some(IrRenderedSnippet {
        focus,
        name: format!("generated-ir:op:{hash:016x}:{identity}"),
        text,
        spans,
    })
}

fn render_block_snippet(
    ctx: &Context,
    module: &Module,
    block: BlockId,
    loc: IrDiagnosticLoc,
) -> Option<IrRenderedSnippet> {
    if !module.blocks.contains(block) {
        return None;
    }

    let mut text = String::new();
    Writer::new(&mut text)
        .write_block(ctx, module, block)
        .ok()?;

    let mut spans = AHashMap::new();
    let label = module.get_ident(module.block(block).label);
    let rendered_label = format!("^{label}");
    let focus = IrDiagnosticLoc::BlockLabel {
        block,
        source: TokenSpanIndex::INVALID,
    };
    if let Some(start) = text.find(&rendered_label) {
        let span = Span::from_size(start, rendered_label.len());
        spans.insert(focus, span);
        spans.insert(loc, span);
    }

    let hash = text_hash(&text);
    let identity = arena_key_identity("block", block);
    Some(IrRenderedSnippet {
        focus,
        name: format!("generated-ir:block:{hash:016x}:{identity}"),
        text,
        spans,
    })
}

fn render_region_snippet(
    ctx: &Context,
    module: &Module,
    region: RegionId,
) -> Option<IrRenderedSnippet> {
    if !module.regions.contains(region) {
        return None;
    }

    let mut text = String::new();
    let mut writer = Writer::new(&mut text);
    for &block in &module.region(region).blocks {
        writer.write_block(ctx, module, block).ok()?;
    }

    let loc = IrDiagnosticLoc::Region(region);
    let mut spans = AHashMap::new();
    spans.insert(
        loc,
        Span::from_size(0, text.lines().next().unwrap_or("").len()),
    );

    let hash = text_hash(&text);
    let identity = arena_key_identity("region", region);
    Some(IrRenderedSnippet {
        focus: loc,
        name: format!("generated-ir:region:{hash:016x}:{identity}"),
        text,
        spans,
    })
}

/// Classify one line of DIL surface syntax into styled tokens for a source
/// snippet. Sigil-driven, so it works identically on real source lines and on
/// generated-IR dumps (they share the same syntax). Every byte of `line` is
/// covered — whitespace is emitted as `Plain` — so token carets tile the line
/// exactly; `abs_start` is the absolute byte offset of `line[0]`.
pub fn highlight_line(builder: &mut LocationBuilder, line: &str, abs_start: u32) {
    let bytes = line.as_bytes();
    let n = bytes.len();
    let base = abs_start as usize;
    let mut i = 0;
    while i < n {
        let start = i;
        let caret = base + start;
        let c = bytes[i];

        // Whitespace run — kept as Plain so the line reconstructs faithfully.
        if c.is_ascii_whitespace() {
            while i < n && bytes[i].is_ascii_whitespace() {
                i += 1;
            }
            builder.add_plain(&line[start..i], caret);
            continue;
        }

        // Line comment — the rest of the line.
        if c == b'/' && bytes.get(i + 1) == Some(&b'/') {
            builder.add_comment(&line[start..], caret);
            break;
        }

        // String literal (only `"` and `\` matter, both ASCII — UTF-8 safe).
        if c == b'"' {
            i += 1;
            while i < n {
                match bytes[i] {
                    b'\\' if i + 1 < n => i += 2,
                    b'"' => {
                        i += 1;
                        break;
                    }
                    _ => i += 1,
                }
            }
            builder.add_string(&line[start..i], caret);
            continue;
        }

        // Sigil-scoped names: `%value @global !type ^block #attr`.
        if matches!(c, b'%' | b'@' | b'!' | b'^' | b'#') {
            i += 1;
            while i < n && is_name_byte(bytes[i]) {
                i += 1;
            }
            let text = &line[start..i];
            match c {
                b'%' => builder.add_value(text, caret),
                b'@' => builder.add_global(text, caret),
                b'!' => builder.add_type(text, caret),
                b'^' => builder.add_block(text, caret),
                _ => builder.add_attribute(text, caret),
            };
            continue;
        }

        // Numeric literal (incl. a leading `-` and `0x…`/`1e5`/`3.14` shapes).
        if c.is_ascii_digit() || (c == b'-' && bytes.get(i + 1).is_some_and(u8::is_ascii_digit)) {
            i += 1;
            while i < n && is_number_byte(bytes[i]) {
                i += 1;
            }
            builder.add_number(&line[start..i], caret);
            continue;
        }

        // Bare word: a dialect op name if it is dotted (`arith.const`), else plain.
        if c.is_ascii_alphabetic() || c == b'_' {
            let mut dotted = false;
            while i < n && is_name_byte(bytes[i]) {
                dotted |= bytes[i] == b'.';
                i += 1;
            }
            let text = &line[start..i];
            if dotted {
                builder.add_operation(text, caret);
            } else {
                builder.add_plain(text, caret);
            }
            continue;
        }

        // `->` arrow, else a single punctuation char.
        if c == b'-' && bytes.get(i + 1) == Some(&b'>') {
            i += 2;
        } else {
            i += 1;
        }
        builder.add_punctuation(&line[start..i], caret);
    }
}

fn is_name_byte(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_' || b == b'.'
}

fn is_number_byte(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_' || b == b'.'
}

fn line_bounds(text: &str, offset: usize) -> (usize, usize, usize) {
    let mut line_number = 1;
    let mut line_start = 0;
    for (index, byte) in text.bytes().enumerate() {
        if index >= offset {
            break;
        }
        if byte == b'\n' {
            line_number += 1;
            line_start = index + 1;
        }
    }

    let line_end = text[line_start..]
        .find('\n')
        .map_or(text.len(), |relative| line_start + relative);
    (line_number, line_start, line_end)
}

fn text_hash(text: &str) -> u64 {
    let mut hasher = DefaultHasher::new();
    text.hash(&mut hasher);
    hasher.finish()
}

fn arena_key_identity(prefix: &str, key: impl ArenaKey) -> String {
    format!("{prefix}-{}-{}", key.index(), key.generation())
}

fn valid_string(value: &str) -> Option<&str> {
    (!value.is_empty()).then_some(value)
}

fn token_span_byte_len(
    buf: &TokenizedBuffer,
    span: TokenSpan,
    start_offset: usize,
) -> Option<usize> {
    let len = span.len();
    if len == 0 {
        return Some(1);
    }

    let last = TokenIndex::new(span.end_index().value() - 1);
    if !last.is_valid() {
        return Some(1);
    }

    let last_info = buf.try_get_token_info(last)?;
    let end_offset = last_info.offset as usize + buf.get_token_text(last).len();
    Some(end_offset.saturating_sub(start_offset).max(1))
}

/// Convenience for diagnostics that still need to anchor on a single token while
/// running in the pass emitter's `TokenSpanIndex` location space.
pub fn intern_token_loc(
    spans: &mut ValueStore<TokenSpan, TokenSpanIndex>,
    token: TokenIndex,
) -> TokenSpanIndex {
    if token.is_valid() {
        spans.add(TokenSpan::new(token, 1))
    } else {
        TokenSpanIndex::INVALID
    }
}

/// Resolve a parsed token span to the absolute byte span used by a source
/// fix-it. Generated IR has no such span and returns `None`.
pub fn token_source_span(module: &Module, loc: TokenSpanIndex) -> Option<Span> {
    if !loc.is_valid() {
        return None;
    }
    let token_span = *module.token_spans.try_get(&loc)?;
    let first = token_span.start_index();
    let start = module.buf.try_get_token_info(first)?.offset as usize;
    let len = token_span_byte_len(&module.buf, token_span, start)?;
    Some(Span::from_size(start, len))
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use dark_lang_common::{
        lexer::{source_manager::SourceManager, token_buffer::TokenIndex},
        value_store::SharedValueStores,
    };
    use dark_lang_diagnostics::{
        code_registry::DiagnosticCodeRegistry,
        consumer::{Consumer, StringConsumer},
        emitter::Emitter,
    };

    use dark_lang_diagnostics::location::{Location, TokenKind};

    use super::{IrDiagnosticConverter, IrDiagnosticLoc, highlight_line};

    /// Classify a line and return its non-whitespace `(text, kind)` tokens.
    fn classify(line: &str) -> Vec<(String, TokenKind)> {
        let mut builder = Location::builder("t.dil", 1, 0);
        highlight_line(&mut builder, line, 0);
        builder
            .build()
            .token_kinds()
            .filter(|(text, _)| !text.trim().is_empty())
            .map(|(text, kind)| (text.to_owned(), kind))
            .collect()
    }

    #[test]
    fn highlight_line_classifies_dil_syntax() {
        assert_eq!(
            classify("%p2 = agg.set %p, %v : !Point // note"),
            vec![
                ("%p2".to_owned(), TokenKind::Value),
                ("=".to_owned(), TokenKind::Punctuation),
                ("agg.set".to_owned(), TokenKind::Operation),
                ("%p".to_owned(), TokenKind::Value),
                (",".to_owned(), TokenKind::Punctuation),
                ("%v".to_owned(), TokenKind::Value),
                (":".to_owned(), TokenKind::Punctuation),
                ("!Point".to_owned(), TokenKind::Type),
                ("// note".to_owned(), TokenKind::Comment),
            ]
        );
    }

    #[test]
    fn highlight_line_classifies_globals_blocks_attrs_numbers_strings() {
        assert_eq!(
            classify("^bb: @foo #{ n = 42 s = \"x\" } -> !i32"),
            vec![
                ("^bb".to_owned(), TokenKind::Block),
                (":".to_owned(), TokenKind::Punctuation),
                ("@foo".to_owned(), TokenKind::Global),
                ("#".to_owned(), TokenKind::Attribute),
                ("{".to_owned(), TokenKind::Punctuation),
                ("n".to_owned(), TokenKind::Plain),
                ("=".to_owned(), TokenKind::Punctuation),
                ("42".to_owned(), TokenKind::NumberLiteral),
                ("s".to_owned(), TokenKind::Plain),
                ("=".to_owned(), TokenKind::Punctuation),
                ("\"x\"".to_owned(), TokenKind::StringLiteral),
                ("}".to_owned(), TokenKind::Punctuation),
                ("->".to_owned(), TokenKind::Punctuation),
                ("!i32".to_owned(), TokenKind::Type),
            ]
        );
    }

    #[test]
    fn highlight_line_reconstructs_the_full_line() {
        let line = "  %p2 = agg.set %p, %v  ";
        let mut builder = Location::builder("t.dil", 1, 0);
        highlight_line(&mut builder, line, 0);
        let rebuilt: String = builder
            .build()
            .token_kinds()
            .map(|(t, _)| t.to_owned())
            .collect();
        assert_eq!(rebuilt, line);
    }
    use crate::{
        lexer::lex::lex,
        parser::{
            dialect_reg::DialectRegistry,
            ir::{context::Context, loc::TokenSpan, module::Module, op::Op},
        },
    };

    fn empty_module() -> (Context, Module) {
        let stores = Arc::new(SharedValueStores::new());
        let source = Arc::new(SourceManager::from_string("<manual-ir>", String::new()));
        let buf = crate::lexer::lex::TokenizedBuffer::new(stores, source);
        (Context::new(), Module::new(buf, DialectRegistry::new()))
    }

    #[test]
    fn ir_diagnostic_converter_prefers_valid_source_span() {
        let capture = StringConsumer::new();
        let consumer: Arc<dyn Consumer> = capture.clone();
        let codes = Arc::new(DiagnosticCodeRegistry::new());
        let stores = Arc::new(SharedValueStores::new());
        let source = Arc::new(SourceManager::from_string(
            "source-test.dil",
            "source_token\n".to_owned(),
        ));
        let buf = lex(stores, source, consumer.clone(), codes);
        let token = (0..buf.size())
            .map(|index| TokenIndex::new(index as i32))
            .find(|&token| buf.get_token_text(token) == "source_token")
            .expect("test source should contain identifier token");

        let ctx = Context::new();
        let mut module = Module::new(buf, DialectRegistry::new());
        let loc = module.intern_token_span(TokenSpan::new(token, 1));
        let converter = IrDiagnosticConverter::new(&ctx, &module);
        let emitter = Emitter::new(&consumer, &converter);

        emitter
            .error(IrDiagnosticLoc::Source(loc), "source-backed diagnostic")
            .emit()
            .unwrap();

        let output = capture.take();
        assert!(output.contains("source-test.dil"), "{output}");
        assert!(output.contains("source_token"), "{output}");
        assert!(!output.contains("generated-ir:"), "{output}");
    }

    #[test]
    fn ir_diagnostic_converter_falls_back_to_generated_op_snippet() {
        let capture = StringConsumer::new();
        let consumer: Arc<dyn Consumer> = capture.clone();
        let (ctx, mut module) = empty_module();
        let op_name = module.intern_string("test.generated");
        let op = module.add_op(Op::new(op_name));
        let converter = IrDiagnosticConverter::new(&ctx, &module);
        let emitter = Emitter::new(&consumer, &converter);

        emitter
            .error(
                IrDiagnosticLoc::OpName {
                    op,
                    source: crate::parser::ir::loc::TokenSpanIndex::INVALID,
                },
                "generated diagnostic",
            )
            .emit()
            .unwrap();

        let output = capture.take();
        assert!(output.contains("generated-ir:op:"), "{output}");
        assert!(output.contains("test.generated"), "{output}");
        assert!(output.contains("generated diagnostic"), "{output}");
    }

    #[test]
    fn ir_diagnostic_converter_can_point_at_generated_operand() {
        let capture = StringConsumer::new();
        let consumer: Arc<dyn Consumer> = capture.clone();
        let (ctx, mut module) = empty_module();
        let op_name = module.intern_string("test.use");
        let callee = module.intern_ident("callee");
        let mut operation = Op::new(op_name);
        operation
            .operands
            .push(crate::parser::ir::operand::Operand::Global(
                smallvec::smallvec![callee],
            ));
        let op = module.add_op(operation);
        let converter = IrDiagnosticConverter::new(&ctx, &module);
        let emitter = Emitter::new(&consumer, &converter);

        emitter
            .error(
                IrDiagnosticLoc::Operand {
                    op,
                    index: 0,
                    source: crate::parser::ir::loc::TokenSpanIndex::INVALID,
                },
                "operand diagnostic",
            )
            .emit()
            .unwrap();

        let output = capture.take();
        assert!(output.contains("generated-ir:op:"), "{output}");
        assert!(output.contains("@callee"), "{output}");
        assert!(output.contains("operand diagnostic"), "{output}");
    }
}
