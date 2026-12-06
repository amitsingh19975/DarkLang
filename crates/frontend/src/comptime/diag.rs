//! Compile-time diagnostic builder (`core.diag.Diag`, `core.meta.report`) and emitter.
//!
//! Collects structured [`CtDiag`] diagnostics emitted during compile-time evaluation (`Code` macros,
//! `fn.lang` embedded language blocks, `#if`/`#run`/`#insert`, `Schema`, `core.meta`) without
//! side-effecting speculative folds, then renders them through `dark_lang_diagnostics::Emitter`
//! with full multi-token / byte-range spans, secondary labels, notes, help, and fix-its.

use std::cell::RefCell;
use std::hash::{Hash, Hasher};
use std::sync::Arc;

use dark_lang_common::lexer::token_buffer::TokenIndex;
use dark_lang_diagnostics::basic::{DiagnosticBuilderContext, Fix};
use dark_lang_diagnostics::converter::LocationConverter;
use dark_lang_diagnostics::emitter::Emitter;
use dark_lang_diagnostics::location::Location;
use dark_lang_diagnostics::span::Span as DiagSpan;

use super::value::{CtDiag, CtDiagLevel, CtTokenSpan, CtValue};
use crate::ids::FileId;
use crate::session::Session;

/// One user diagnostic emitted during a `Folder` evaluation, paired with the call site it came from.
#[derive(Clone, Debug)]
pub struct EmittedDiag {
    pub fallback_file: FileId,
    pub fallback_at: TokenIndex,
    pub diag: CtDiag,
}

pub(crate) fn new_ct_diag(level: CtDiagLevel, message: String) -> CtDiag {
    CtDiag {
        level,
        message: Arc::from(message),
        code: None,
        primary: None,
        labels: Vec::new(),
        notes: Vec::new(),
        helps: Vec::new(),
        fixes: Vec::new(),
    }
}

pub(crate) fn decode_ct_span(val: &CtValue) -> Option<CtTokenSpan> {
    match val {
        CtValue::Span { file, start, end } => {
            if *start == *end {
                Some(CtTokenSpan::FileToken { file: *file, index: *start })
            } else {
                Some(CtTokenSpan::FileRange { file: *file, start: *start, end: *end })
            }
        }
        CtValue::ByteSpan { file, byte_start, byte_len, line, col } => Some(CtTokenSpan::ByteRange {
            file: *file,
            byte_start: *byte_start,
            byte_len: *byte_len,
            line: *line,
            col: *col,
        }),
        _ => None,
    }
}

/// Converter mapping [`CtTokenSpan`] (Dark token ranges and byte ranges) into `dark_lang_diagnostics`.
struct UserDiagConverter<'a> {
    s: &'a Session,
    fallback_file: FileId,
    fallback_at: TokenIndex,
    shown_lines: RefCell<Vec<(FileId, usize)>>,
}

impl<'a> UserDiagConverter<'a> {
    fn resolve_bytes(&self, loc: CtTokenSpan) -> (FileId, usize, usize) {
        match loc {
            CtTokenSpan::FileToken { file, index } => {
                let tokens = self.s.sources.lexed(file);
                let start = tokens.get_token_offset(index) as usize;
                let len = tokens.get_token_text(index).len().max(1);
                (file, start, start + len)
            }
            CtTokenSpan::FileRange { file, start, end } => {
                let tokens = self.s.sources.lexed(file);
                let s = tokens.get_token_offset(start) as usize;
                let e = tokens.get_token_offset(end) as usize + tokens.get_token_text(end).len();
                (file, s, e.max(s + 1))
            }
            CtTokenSpan::ByteRange { file: Some(file), byte_start, byte_len, .. } => {
                let s = byte_start as usize;
                (file, s, s + (byte_len as usize).max(1))
            }
            CtTokenSpan::ByteRange { file: None, .. } | CtTokenSpan::Synthetic => {
                let tokens = self.s.sources.lexed(self.fallback_file);
                let s = tokens.get_token_offset(self.fallback_at) as usize;
                let len = tokens.get_token_text(self.fallback_at).len().max(1);
                (self.fallback_file, s, s + len)
            }
        }
    }

    fn byte_span(&self, loc: CtTokenSpan) -> DiagSpan {
        let (file, start, end) = self.resolve_bytes(loc);
        let text = self.s.sources.get(file).text.as_str();
        let clamped_start = start.min(text.len());
        let line_end = text[clamped_start..]
            .find('\n')
            .map(|rel| clamped_start + rel)
            .unwrap_or(text.len());
        let clamped_end = end.min(line_end).max(clamped_start + usize::from(clamped_start < line_end));
        DiagSpan::new(clamped_start, clamped_end)
    }
}

impl<'a> LocationConverter for UserDiagConverter<'a> {
    type LocT = CtTokenSpan;

    fn convert(&self, loc: CtTokenSpan, cx: &mut dyn DiagnosticBuilderContext) -> Option<DiagSpan> {
        let (file, start, end) = self.resolve_bytes(loc);
        let src = self.s.sources.get(file);
        let text = src.text.as_str();
        let clamped_start = start.min(text.len());
        let prefix = &text[..clamped_start];
        let line_start = prefix.rfind('\n').map(|i| i + 1).unwrap_or(0);
        let line_num = prefix.bytes().filter(|&b| b == b'\n').count() + 1;
        let line_end = text[line_start..]
            .find('\n')
            .map(|rel| line_start + rel)
            .unwrap_or(text.len());
        let line_text = text[line_start..line_end].trim_end_matches('\r');

        let key = (file, line_num);
        if !self.shown_lines.borrow().contains(&key) {
            self.shown_lines.borrow_mut().push(key);
            cx.add_line(Location::plain(
                src.text.id(),
                line_num,
                line_start,
                line_text,
                line_start,
            ));
        }

        let clamped_end = end.min(line_start + line_text.len()).max(clamped_start + usize::from(clamped_start < line_start + line_text.len()));
        Some(DiagSpan::new(clamped_start, clamped_end))
    }
}

/// Emits a user compile-time [`CtDiag`] through `s.consumer` (deduplicated per session).
pub fn emit_user_diag(
    s: &mut Session,
    fallback_file: FileId,
    fallback_at: TokenIndex,
    diag: &CtDiag,
) {
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    fallback_file.hash(&mut hasher);
    fallback_at.hash(&mut hasher);
    diag.hash(&mut hasher);
    if !s.reported_custom.insert(hasher.finish()) {
        return;
    }

    let primary = diag.primary.unwrap_or(CtTokenSpan::FileToken {
        file: fallback_file,
        index: fallback_at,
    });
    let converter = UserDiagConverter {
        s,
        fallback_file,
        fallback_at,
        shown_lines: RefCell::new(Vec::new()),
    };
    let emitter = Emitter::new(&s.consumer, &converter);
    let mut builder = match diag.level {
        CtDiagLevel::Error => emitter.error(primary, diag.message.as_ref()),
        CtDiagLevel::Warning => emitter.warn(primary, diag.message.as_ref()),
        CtDiagLevel::Note | CtDiagLevel::Help => emitter.note(primary, diag.message.as_ref()),
    };
    if let Some(code) = &diag.code
        && !code.is_empty()
    {
        builder = builder.code(code.as_ref());
    }
    for (sp, text) in &diag.labels {
        builder = builder.note_at_loc(*sp, text.as_ref());
    }
    for note in &diag.notes {
        builder = builder.note(note.as_ref());
    }
    for help in &diag.helps {
        builder = builder.help(help.as_ref());
    }
    for (sp, rep, msg) in &diag.fixes {
        let span = converter.byte_span(*sp);
        let desc = (!msg.is_empty()).then_some(msg.as_ref());
        builder = builder.fix(Fix::replace(span, rep.as_ref(), desc));
    }
    let _ = builder.emit();
}
