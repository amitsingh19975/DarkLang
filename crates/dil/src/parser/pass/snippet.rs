//! Putting an op in front of the user when it has no source: a few lines of the IR printed, with
//! the part the diagnostic is about marked. Also the syntax highlighter for those lines.

use std::{
    collections::hash_map::DefaultHasher,
    hash::{Hash, Hasher},
};

use dark_lang_adt::arena::ArenaKey;
use dark_lang_diagnostics::{
    basic::DiagnosticBuilderContext,
    location::{Location, LocationBuilder},
    span::Span,
};

use crate::parser::ir::{
    context::Context,
    dumper::Writer,
    ids::{BlockId, OpId, RegionId},
    module::Module,
};

/// IR text with the span the diagnostic points at.
pub(crate) struct Snippet {
    pub name: String,
    pub text: String,
    pub focus: Span,
}

impl Snippet {
    /// Adds the line holding the focus to the diagnostic and returns the focus as its marker.
    pub(crate) fn show(&self, context: &mut dyn DiagnosticBuilderContext) -> Span {
        let (line_number, line_start, line_end) = line_bounds(&self.text, self.focus.start());
        let line = &self.text[line_start..line_end];
        let mut builder = Location::builder(&self.name, line_number, line_start);
        highlight_line(&mut builder, line, line_start as u32);
        context.add_line(builder.build());
        self.focus
    }
}

/// `op` printed, focused on its name, or on operand `operand` when given.
pub(crate) fn op_snippet(
    ctx: &Context,
    module: &Module,
    op: OpId,
    operand: Option<usize>,
) -> Option<Snippet> {
    if !module.ops.contains(op) {
        return None;
    }
    let mut text = String::new();
    Writer::new(&mut text).write_op(ctx, module, op).ok()?;
    text.push('\n');

    let data = module.op(op);
    let name = module.get_string(data.name);
    // the op name is the first thing after the results, so searching for it finds it even when a
    // result is named like it
    let name_at = text.find(name).unwrap_or(0);
    let mut focus = Span::from_size(name_at, name.len().max(1));

    if let Some(index) = operand {
        // operands print in order: walk them left to right so the same text twice (`%0, %0`)
        // maps to its own occurrence
        let mut cursor = name_at + name.len();
        for (position, used) in data.operands.iter().enumerate() {
            let mut shown = String::new();
            Writer::new(&mut shown)
                .write_uses(module, std::slice::from_ref(used))
                .ok()?;
            let Some(found) = text[cursor..].find(&shown) else {
                break;
            };
            let start = cursor + found;
            if position == index {
                focus = Span::from_size(start, shown.len());
                break;
            }
            cursor = start + shown.len();
        }
    }
    Some(Snippet {
        name: generated_name("op", &text, op),
        text,
        focus,
    })
}

/// `op` printed, focused on the symbol it names (`@malloc` of a call, `@worker` of `func.constant`): what an unresolved or mismatched callee is
/// about is the name, not the op that holds it. An op that names no symbol is focused on its own name.
pub(crate) fn symbol_snippet(ctx: &Context, module: &Module, op: OpId) -> Option<Snippet> {
    let mut snippet = op_snippet(ctx, module, op, None)?;
    let name = match ctx.get_attr(module.op(op).attrs) {
        Some(crate::parser::ir::attr::AttrValue::Dict(items, _)) => {
            items.iter().find_map(|(_, v)| match ctx.get_attr(*v) {
                Some(crate::parser::ir::attr::AttrValue::SymbolRef(path, _)) => {
                    path.last().map(|id| module.get_ident(*id).to_owned())
                }
                _ => None,
            })
        }
        _ => None,
    };
    if let Some(name) = name {
        let wanted = format!("@{name}");
        // the symbol comes after the op's name (a result can be named like it)
        let after =
            snippet.focus.start() + snippet.focus.end().saturating_sub(snippet.focus.start());
        if let Some(found) = snippet.text[after.min(snippet.text.len())..].find(&wanted) {
            snippet.focus = Span::from_size(after + found, wanted.len());
        }
    }
    Some(snippet)
}

/// `block` printed, focused on its label.
pub(crate) fn block_snippet(ctx: &Context, module: &Module, block: BlockId) -> Option<Snippet> {
    if !module.blocks.contains(block) {
        return None;
    }
    let mut text = String::new();
    Writer::new(&mut text)
        .write_block(ctx, module, block)
        .ok()?;
    let label = format!("^{}", module.get_ident(module.block(block).label));
    let focus = text
        .find(&label)
        .map_or(Span::from_size(0, 1), |at| Span::from_size(at, label.len()));
    Some(Snippet {
        name: generated_name("block", &text, block),
        text,
        focus,
    })
}

/// `region` printed, focused on its first line.
pub(crate) fn region_snippet(ctx: &Context, module: &Module, region: RegionId) -> Option<Snippet> {
    if !module.regions.contains(region) {
        return None;
    }
    let mut text = String::new();
    let mut writer = Writer::new(&mut text);
    for &block in &module.region(region).blocks {
        writer.write_block(ctx, module, block).ok()?;
    }
    let first = text.lines().next().unwrap_or("").len().max(1);
    Some(Snippet {
        name: generated_name("region", &text, region),
        text,
        focus: Span::from_size(0, first),
    })
}

/// A name that is the same for the same text of the same thing, and different otherwise, so the
/// renderer can tell snippets apart.
fn generated_name(kind: &str, text: &str, key: impl ArenaKey) -> String {
    let mut hasher = DefaultHasher::new();
    text.hash(&mut hasher);
    format!(
        "generated-ir:{kind}:{:016x}:{}-{}",
        hasher.finish(),
        key.index(),
        key.generation()
    )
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
