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
use dark_lang_common::value_store::IdentifierId;
use dark_lang_diagnostics::basic::{DiagnosticBuilderContext, Fix};
use dark_lang_diagnostics::converter::LocationConverter;
use dark_lang_diagnostics::emitter::Emitter;
use dark_lang_diagnostics::location::Location;
use dark_lang_diagnostics::span::Span as DiagSpan;

use super::fold::{Env, Folder, Stop};
use super::value::{CtDiag, CtDiagLevel, CtTokenSpan, CtValue};
use crate::ids::{EntityId, FileId, TypeId};
use crate::session::Session;
use crate::syntax::{NodeId, NodeKind as K};
use crate::types::ty::Type;

/// One user diagnostic emitted during a `Folder` evaluation, paired with the call site it came from.
#[derive(Clone, Debug)]
pub struct EmittedDiag {
    pub fallback_file: FileId,
    pub fallback_at: TokenIndex,
    pub diag: CtDiag,
}

impl<'a> Folder<'a> {
    /// Evaluates static methods on `core.diag.Diag` (`new`, `error`, `warning`, `note`, `help`).
    pub(crate) fn eval_diag_type_method(
        &mut self,
        env: &Env,
        n: NodeId,
        ty: TypeId,
        method_name: IdentifierId,
        args: &[NodeId],
    ) -> Result<Option<CtValue>, Stop> {
        let Some(diag_entity) = self.s.well_known.diag.diag else {
            return Ok(None);
        };
        let Type::Nominal { entity, .. } = self.s.types.get(ty) else {
            return Ok(None);
        };
        if *entity != diag_entity {
            return Ok(None);
        }
        let m = self.text(method_name);
        match (m, args) {
            ("new", &[a0, a1]) => {
                let lv = self.fold(env, a0)?;
                let mv = self.fold(env, a1)?;
                self.generic_stop(&[lv.clone(), mv.clone()])?;
                let Some(level) = self.decode_diag_level(&lv) else {
                    return self.bad(env, n, "a `Level` for `Diag.new`").map(Some);
                };
                let Some(msg) = mv.text() else {
                    return self.bad(env, n, "a `str` message for `Diag.new`").map(Some);
                };
                Ok(Some(CtValue::Diag(Box::new(new_ct_diag(level, msg)))))
            }
            ("error" | "warning" | "note" | "help", &[a0]) => {
                let mv = self.fold(env, a0)?;
                self.generic_stop(std::slice::from_ref(&mv))?;
                let Some(msg) = mv.text() else {
                    return self.bad(env, n, "a `str` message for `Diag`").map(Some);
                };
                let level = match m {
                    "error" => CtDiagLevel::Error,
                    "warning" => CtDiagLevel::Warning,
                    "note" => CtDiagLevel::Note,
                    _ => CtDiagLevel::Help,
                };
                Ok(Some(CtValue::Diag(Box::new(new_ct_diag(level, msg)))))
            }
            _ => Ok(None),
        }
    }

    /// Evaluates direct calls to `@compiler(Diag.new)` or `@compiler(Meta.report)`.
    pub(crate) fn eval_diag_fn(
        &mut self,
        env: &Env,
        n: NodeId,
        f: EntityId,
        args: &[NodeId],
    ) -> Result<Option<CtValue>, Stop> {
        let d = &self.s.well_known.diag;
        if Some(f) == d.new && args.len() == 2 {
            let lv = self.fold(env, args[0])?;
            let mv = self.fold(env, args[1])?;
            self.generic_stop(&[lv.clone(), mv.clone()])?;
            let Some(level) = self.decode_diag_level(&lv) else {
                return self.bad(env, n, "a `Level` for `Diag.new`").map(Some);
            };
            let Some(msg) = mv.text() else {
                return self.bad(env, n, "a `str` message for `Diag.new`").map(Some);
            };
            return Ok(Some(CtValue::Diag(Box::new(new_ct_diag(level, msg)))));
        }
        if Some(f) == d.meta_report {
            return self.eval_meta_report(env, n, args).map(Some);
        }
        Ok(None)
    }

    /// Evaluates `@compiler(Meta.report)` (`report(level, msg, at = .none, because = .none)`).
    fn eval_meta_report(&mut self, env: &Env, n: NodeId, args: &[NodeId]) -> Result<CtValue, Stop> {
        let tree = self.tree(env.file);
        let mut positional = smallvec::SmallVec::<[NodeId; 4]>::new();
        let mut at_arg = None;
        for &a in args {
            if tree.kind(a) == K::NamedArg {
                let (name, _) = self.ident(env.file, tree.child(a, 0));
                if self.text(name) == "at" {
                    at_arg = Some(tree.child(a, 1));
                }
            } else {
                positional.push(a);
            }
        }
        if positional.len() < 2 {
            return self.bad(env, n, "`report(level, msg, ...)`");
        }
        let lv = self.fold(env, positional[0])?;
        let mv = self.fold(env, positional[1])?;
        self.generic_stop(&[lv.clone(), mv.clone()])?;
        let Some(level) = self.decode_diag_level(&lv) else {
            return self.bad(env, n, "a `Level` for `report`");
        };
        let Some(msg) = mv.text() else {
            return self.bad(env, n, "a `str` message for `report`");
        };
        let mut diag = new_ct_diag(level, msg);
        if let Some(a_node) = at_arg.or_else(|| positional.get(2).copied()) {
            let av = self.fold(env, a_node)?;
            self.generic_stop(std::slice::from_ref(&av))?;
            if let Some(sp) = self.decode_optional_span(&av) {
                diag.primary = Some(sp);
            }
        }
        let fallback_at = self.tree(env.file).span(n).start_index();
        self.emitted_diags.push(EmittedDiag {
            fallback_file: env.file,
            fallback_at,
            diag,
        });
        Ok(CtValue::Tuple(Box::new([])))
    }

    /// Evaluates instance methods on `CtValue::Diag` (`at`, `code`, `label`, `note`, `help`, `fix`, `emit`).
    pub(crate) fn eval_diag_method(
        &mut self,
        env: &Env,
        n: NodeId,
        diag: &CtDiag,
        method_name: IdentifierId,
        args: &[NodeId],
    ) -> Result<Option<CtValue>, Stop> {
        let m = self.text(method_name);
        match (m, args) {
            ("at", &[a0]) => {
                let sv = self.fold(env, a0)?;
                self.generic_stop(std::slice::from_ref(&sv))?;
                let Some(sp) = decode_ct_span(&sv) else {
                    return self.bad(env, n, "a `Span` for `Diag.at`").map(Some);
                };
                let mut next = diag.clone();
                next.primary = Some(sp);
                Ok(Some(CtValue::Diag(Box::new(next))))
            }
            ("code", &[a0]) => {
                let cv = self.fold(env, a0)?;
                self.generic_stop(std::slice::from_ref(&cv))?;
                let Some(code) = cv.text() else {
                    return self.bad(env, n, "a `str` for `Diag.code`").map(Some);
                };
                let mut next = diag.clone();
                next.code = Some(Arc::from(code));
                Ok(Some(CtValue::Diag(Box::new(next))))
            }
            ("label", &[a0, a1]) => {
                let sv = self.fold(env, a0)?;
                let tv = self.fold(env, a1)?;
                self.generic_stop(&[sv.clone(), tv.clone()])?;
                let Some(sp) = decode_ct_span(&sv) else {
                    return self.bad(env, n, "a `Span` for `Diag.label`").map(Some);
                };
                let Some(text) = tv.text() else {
                    return self.bad(env, n, "a `str` for `Diag.label`").map(Some);
                };
                let mut next = diag.clone();
                next.labels.push((sp, Arc::from(text)));
                Ok(Some(CtValue::Diag(Box::new(next))))
            }
            ("note", &[a0]) => {
                let tv = self.fold(env, a0)?;
                self.generic_stop(std::slice::from_ref(&tv))?;
                let Some(text) = tv.text() else {
                    return self.bad(env, n, "a `str` for `Diag.note`").map(Some);
                };
                let mut next = diag.clone();
                next.notes.push(Arc::from(text));
                Ok(Some(CtValue::Diag(Box::new(next))))
            }
            ("help", &[a0]) => {
                let tv = self.fold(env, a0)?;
                self.generic_stop(std::slice::from_ref(&tv))?;
                let Some(text) = tv.text() else {
                    return self.bad(env, n, "a `str` for `Diag.help`").map(Some);
                };
                let mut next = diag.clone();
                next.helps.push(Arc::from(text));
                Ok(Some(CtValue::Diag(Box::new(next))))
            }
            ("fix", &[a0, a1]) => {
                let sv = self.fold(env, a0)?;
                let rv = self.fold(env, a1)?;
                self.generic_stop(&[sv.clone(), rv.clone()])?;
                let Some(sp) = decode_ct_span(&sv) else {
                    return self.bad(env, n, "a `Span` for `Diag.fix`").map(Some);
                };
                let Some(rep) = rv.text() else {
                    return self.bad(env, n, "a `str` replacement for `Diag.fix`").map(Some);
                };
                let mut next = diag.clone();
                next.fixes.push((sp, Arc::from(rep), Arc::from("")));
                Ok(Some(CtValue::Diag(Box::new(next))))
            }
            ("fix", &[a0, a1, a2]) => {
                let sv = self.fold(env, a0)?;
                let rv = self.fold(env, a1)?;
                let mv = self.fold(env, a2)?;
                self.generic_stop(&[sv.clone(), rv.clone(), mv.clone()])?;
                let Some(sp) = decode_ct_span(&sv) else {
                    return self.bad(env, n, "a `Span` for `Diag.fix`").map(Some);
                };
                let Some(rep) = rv.text() else {
                    return self.bad(env, n, "a `str` replacement for `Diag.fix`").map(Some);
                };
                let Some(msg) = mv.text() else {
                    return self.bad(env, n, "a `str` message for `Diag.fix`").map(Some);
                };
                let mut next = diag.clone();
                next.fixes.push((sp, Arc::from(rep), Arc::from(msg)));
                Ok(Some(CtValue::Diag(Box::new(next))))
            }
            ("emit", []) => {
                let fallback_at = self.tree(env.file).span(n).start_index();
                self.emitted_diags.push(EmittedDiag {
                    fallback_file: env.file,
                    fallback_at,
                    diag: diag.clone(),
                });
                Ok(Some(CtValue::Tuple(Box::new([]))))
            }
            _ => Ok(None),
        }
    }

    fn decode_diag_level(&self, val: &CtValue) -> Option<CtDiagLevel> {
        match val {
            CtValue::Member(id) => match self.text(*id) {
                "error" => Some(CtDiagLevel::Error),
                "warning" => Some(CtDiagLevel::Warning),
                "note" => Some(CtDiagLevel::Note),
                "help" => Some(CtDiagLevel::Help),
                _ => None,
            },
            CtValue::Variant { index, .. } => match index {
                0 => Some(CtDiagLevel::Error),
                1 => Some(CtDiagLevel::Warning),
                2 => Some(CtDiagLevel::Note),
                3 => Some(CtDiagLevel::Help),
                _ => None,
            },
            _ => None,
        }
    }

    fn decode_optional_span(&self, val: &CtValue) -> Option<CtTokenSpan> {
        match val {
            CtValue::VariantOf { payload, .. } if payload.len() == 1 => decode_ct_span(&payload[0]),
            other => decode_ct_span(other),
        }
    }
}

fn new_ct_diag(level: CtDiagLevel, message: String) -> CtDiag {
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

fn decode_ct_span(val: &CtValue) -> Option<CtTokenSpan> {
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
