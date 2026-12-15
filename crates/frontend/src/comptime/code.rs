//! Fast, zero-reparse compile-time evaluation of `Code` values, `#code { ... }` quotes,
//! `Code.*` / `Loc.of` hooks, and pure compile-time blocks/conditionals/interpolated strings.

use std::fmt::Write;
use std::sync::Arc;

use dark_lang_common::index::Index;
use dark_lang_common::value_store::IdentifierId;
use smallvec::SmallVec;

use super::fold::{Env, Folder, Problem, Stop};
use super::value::{CtCode, CtValue};
use crate::ids::{EntityId, FileId, TypeId};
use crate::syntax::forms::BuiltinForm;
use crate::syntax::{NodeId, NodeKind as K, Tok};
use crate::types::header::Header;
use crate::types::ty::Type;

/// Formats a compile-time value for interpolated strings `f"... {val} ..."` without requiring a `Folder`.
pub(crate) fn format_ct_value_in(s: &crate::session::Session, out: &mut String, val: &CtValue) {
    match val {
        CtValue::Bytes(b) => out.push_str(&String::from_utf8_lossy(b)),
        CtValue::Int(i) => {
            let _ = write!(out, "{i}");
        }
        CtValue::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
        CtValue::Float(bits) => {
            let _ = write!(out, "{}", f64::from_bits(*bits));
        }
        CtValue::Type(t) => out.push_str(&crate::types::display::name(s, *t)),
        CtValue::Member(id) => out.push_str(s.stores.identifiers().get(*id)),
        CtValue::Code(c) => out.push_str(code_source_str_in(s, c)),
        CtValue::Token(tok) => out.push_str(&tok.text),
        CtValue::TokenStream(ts) => super::token_stream::write_token_stream(ts, out),
        _ => {}
    }
}

/// Returns a zero-copy raw source slice of a [`CtCode`] fragment.
pub(crate) fn code_source_str_in<'a>(s: &'a crate::session::Session, code: &CtCode) -> &'a str {
    let (file, node) = match code {
        CtCode::Empty => return "",
        CtCode::Node { file, node } => (*file, *node),
        CtCode::Quote { file, body, .. } => (*file, *body),
    };
    let tree = s.sources.tree(file);
    let tokens = s.sources.lexed(file);
    let span = tree.span(node);
    let start = tokens.get_token_offset(span.start_index()) as usize;
    let end_tok = span.end_index();
    let end = tokens.get_token_offset(end_tok) as usize + tokens.get_token_text(end_tok).len();
    let src = s.sources.get(file).text.as_str();
    src.get(start..end.min(src.len())).unwrap_or("")
}

/// Returns the raw source text of a [`CtCode`] fragment.
pub(crate) fn code_source_text_in(s: &crate::session::Session, code: &CtCode) -> String {
    code_source_str_in(s, code).to_owned()
}

/// Returns `(file, start, end)` token span of a [`CtCode`] fragment (falling back to `(fallback_file, fallback_at)`).
pub(crate) fn code_span_tokens_in(
    s: &crate::session::Session,
    fallback_file: FileId,
    fallback_at: dark_lang_common::lexer::token_buffer::TokenIndex,
    code: &CtCode,
) -> (
    FileId,
    dark_lang_common::lexer::token_buffer::TokenIndex,
    dark_lang_common::lexer::token_buffer::TokenIndex,
) {
    let (file, node) = match code {
        CtCode::Node { file, node } => (*file, *node),
        CtCode::Quote { file, body, .. } => (*file, *body),
        CtCode::Empty => return (fallback_file, fallback_at, fallback_at),
    };
    let sp = s.sources.tree(file).span(node);
    (file, sp.start_index(), sp.end_index())
}

/// Returns the child `Slice(Code)` fragments of `code` (`Code.nodes()` / `Code.statements()`).
/// Unwraps `K::Discard` (semicolon-terminated expression statements like `Text("a");`) so
/// `FromBlock` and syntax macros receive the underlying expression cleanly.
pub(crate) fn code_nodes_in(s: &crate::session::Session, code: &CtCode) -> CtValue {
    let items: Box<[CtValue]> = match code {
        CtCode::Empty => Box::new([]),
        CtCode::Node { file, node } => {
            let tree = s.sources.tree(*file);
            tree.nodes(*node)
                .map(|c| {
                    let c = if tree.kind(c) == K::Discard { tree.child(c, 0) } else { c };
                    CtValue::Code(Box::new(CtCode::Node { file: *file, node: c }))
                })
                .collect()
        }
        CtCode::Quote { file, body, .. } => {
            let tree = s.sources.tree(*file);
            tree.nodes(*body)
                .map(|c| {
                    let c = if tree.kind(c) == K::Discard { tree.child(c, 0) } else { c };
                    CtValue::Code(Box::new(CtCode::Node { file: *file, node: c }))
                })
                .collect()
        }
    };
    CtValue::Array(items.into())
}

fn syntax_enum_entity(s: &crate::session::Session, enum_name: &str) -> EntityId {
    let Some(code_entity) = s.well_known.code else {
        return EntityId::INVALID;
    };
    let syntax_file = s.entities.get(code_entity).file;
    let enum_id = s.stores.identifiers().intern(enum_name);
    match crate::names::scope::lookup(&s.sources, &s.entities, syntax_file, enum_id) {
        crate::names::scope::Lookup::Found(ids) if ids.len() == 1 => ids[0],
        _ => EntityId::INVALID,
    }
}

/// Classifies `code` into `core.syntax.Form` (`0=expr, 1=decl, 2=ifElse, 3=forIn, 4=whileLoop, 5=matchOn, 6=call, 7=binary, 8=other`).
pub(crate) fn code_form_in(s: &crate::session::Session, code: &CtCode) -> CtValue {
    let form_ty = syntax_enum_entity(s, "Form");
    let other = || CtValue::Variant { ty: form_ty, index: 8 };
    let (file, mut node) = match code {
        CtCode::Empty => return other(),
        CtCode::Node { file, node } => (*file, *node),
        CtCode::Quote { file, body, splices } if splices.is_empty() => {
            let mut children = s.sources.tree(*file).nodes(*body);
            match (children.next(), children.next()) {
                (Some(only), None) => (*file, only),
                _ => return other(),
            }
        }
        CtCode::Quote { .. } => return other(),
    };
    let tree = s.sources.tree(file);
    while tree.kind(node) == K::Paren {
        node = tree.child(node, 0);
    }
    let wrap = |n: NodeId| CtValue::Code(Box::new(CtCode::Node { file, node: n }));
    match tree.kind(node) {
        K::Binary => {
            let Some(tok) = tree.token(node) else { return other() };
            let op = s.sources.lexed(file).get_token_text(tok);
            let op_bytes = CtValue::Bytes(Arc::from(op.as_bytes()));
            let lhs = wrap(tree.child(node, 0));
            let rhs = wrap(tree.child(node, 1));
            CtValue::VariantOf { ty: form_ty, index: 7, payload: std::sync::Arc::from([op_bytes, lhs, rhs]) }
        }
        K::Call => {
            let callee = wrap(tree.child(node, 0));
            let args: Box<[CtValue]> = tree.nodes(node).skip(1).map(wrap).collect();
            CtValue::VariantOf {
                ty: form_ty,
                index: 6,
                payload: std::sync::Arc::from([callee, CtValue::Array(args.into())]),
            }
        }
        K::Var | K::Const => CtValue::VariantOf {
            ty: form_ty,
            index: 1,
            payload: std::sync::Arc::from([wrap(node)]),
        },
        K::Form => match tree.builtin_form(node) {
            Some(BuiltinForm::If) => {
                let captures: SmallVec<[NodeId; 4]> = tree.nodes(node).collect();
                if captures.len() >= 2 {
                    let opt_ty = s.well_known.option.unwrap_or(EntityId::INVALID);
                    let else_val = match captures.get(3).copied().filter(|&en| tree.kind(en) != K::None) {
                        Some(en) => CtValue::VariantOf {
                            ty: opt_ty,
                            index: 1,
                            payload: std::sync::Arc::from([wrap(en)]),
                        },
                        None => CtValue::Variant { ty: opt_ty, index: 0 },
                    };
                    return CtValue::VariantOf {
                        ty: form_ty,
                        index: 2,
                        payload: std::sync::Arc::from([wrap(captures[0]), wrap(captures[1]), else_val]),
                    };
                }
                other()
            }
            Some(BuiltinForm::For) => {
                let captures: SmallVec<[NodeId; 4]> = tree.nodes(node).collect();
                if let (Some(&clauses), Some(&body)) = (captures.first(), captures.last())
                    && captures.len() >= 2
                {
                    let mut clause_it = tree.nodes(clauses);
                    if let (Some(clause), None) = (clause_it.next(), clause_it.next()) {
                        let mut parts = tree.nodes(clause);
                        if let (Some(pat), Some(iter)) = (parts.next(), parts.next()) {
                            return CtValue::VariantOf {
                                ty: form_ty,
                                index: 3,
                                payload: std::sync::Arc::from([wrap(pat), wrap(iter), wrap(body)]),
                            };
                        }
                    }
                }
                other()
            }
            Some(BuiltinForm::While) => {
                let mut it = tree.nodes(node);
                if let (Some(c), Some(b)) = (it.next(), it.next()) {
                    return CtValue::VariantOf {
                        ty: form_ty,
                        index: 4,
                        payload: std::sync::Arc::from([wrap(c), wrap(b)]),
                    };
                }
                other()
            }
            Some(BuiltinForm::Match) => {
                let mut it = tree.nodes(node);
                if let (Some(sc), Some(arms)) = (it.next(), it.next()) {
                    let arm_list: Box<[CtValue]> = tree.nodes(arms).map(wrap).collect();
                    return CtValue::VariantOf {
                        ty: form_ty,
                        index: 5,
                        payload: std::sync::Arc::from([wrap(sc), CtValue::Array(arm_list.into())]),
                    };
                }
                other()
            }
            _ => other(),
        },
        _ => CtValue::VariantOf {
            ty: form_ty,
            index: 0,
            payload: std::sync::Arc::from([wrap(node)]),
        },
    }
}

/// Classifies `code` into `core.syntax.Category` tag (`0=stmt, 1=expr, 2=item, 3=type, 4=pat`).
pub(crate) fn code_kind_index(s: &crate::session::Session, code: &CtCode) -> u32 {
    match code {
        CtCode::Empty => 0,
        CtCode::Quote { file, body, .. } => {
            let tree = s.sources.tree(*file);
            let mut it = tree.nodes(*body);
            match (it.next(), it.next()) {
                (Some(only), None) if !matches!(tree.kind(only), K::Var | K::Const | K::Assign | K::Return) => 1,
                _ => 0,
            }
        }
        CtCode::Node { file, node } => match s.sources.tree(*file).kind(*node) {
            K::Var | K::Const | K::Assign | K::Return | K::Break | K::Continue | K::Defer => 0,
            K::Fn | K::Struct | K::Enum | K::Union | K::Extend => 2,
            _ => 1,
        },
    }
}

/// Classifies `code` into `core.syntax.Category` (`0=stmt, 1=expr, 2=item, 3=type, 4=pat`).
pub(crate) fn code_kind_in(s: &crate::session::Session, code: &CtCode) -> CtValue {
    let cat_ty = syntax_enum_entity(s, "Category");
    CtValue::Variant { ty: cat_ty, index: code_kind_index(s, code) }
}

/// Control-flow outcome while evaluating a compile-time block or conditional.
pub(crate) enum BlockFlow {
    Value(CtValue),
    Return(CtValue),
}

impl<'a> Folder<'a> {
    /// True when `ty` is the well-known `core.syntax.Code` nominal type.
    #[inline]
    pub(crate) fn is_code_type(&self, ty: TypeId) -> bool {
        self.s.well_known.code.is_some_and(|code_e| {
            matches!(self.s.types.get(ty), Type::Nominal { entity, .. } if *entity == code_e)
        })
    }

    /// Evaluates `#code { ... }` without lexing or reparsing: uses cached top-level `#insert(...)` splice
    /// positions (skipping nested `#code { ... }` blocks) and evaluates each splice in `env`.
    pub(crate) fn fold_quote(&mut self, env: &Env, n: NodeId) -> Result<CtValue, Stop> {
        let tree = self.tree(env.file);
        let body = tree.child(n, 0);
        if tree.kind(body) != K::Block || tree.nodes(body).next().is_none() {
            return Ok(CtValue::Code(Box::new(CtCode::Empty)));
        }
        let insert_nodes: SmallVec<[NodeId; 4]> = if let Some(caches) = self.caches.as_deref()
            && let Some(cached) = caches.quote_inserts.get(&(env.file, body))
        {
            cached.clone()
        } else {
            let start = crate::check::first(tree, body).index();
            let mut found = SmallVec::<[NodeId; 4]>::new();
            let mut i = body.index();
            while i > start {
                i -= 1;
                let cur = NodeId::new(i as i32);
                match tree.kind(cur) {
                    K::Quote | K::TokenQuote => {
                        // `#insert(...)` belongs to the innermost quote (section 40).
                        i = crate::check::first(tree, cur).index();
                    }
                    K::Insert => {
                        found.push(cur);
                        i = crate::check::first(tree, cur).index();
                    }
                    _ => {}
                }
            }
            found.reverse();
            if let Some(caches) = self.caches.as_deref_mut() {
                caches.quote_inserts.insert((env.file, body), found.clone());
            }
            found
        };
        let mut splices = Vec::with_capacity(insert_nodes.len());
        for ins in insert_nodes {
            let expr = tree.child(ins, 0);
            let val = self.fold(env, expr)?;
            let hint_ty = if tree.kind(expr) == K::Name {
                let (name, _) = self.ident(env.file, expr);
                env.get_type(name)
            } else {
                None
            };
            splices.push((ins, val, hint_ty));
        }
        Ok(CtValue::Code(Box::new(CtCode::Quote {
            file: env.file,
            body,
            splices: splices.into_boxed_slice(),
        })))
    }

    /// Evaluates `#tokens { ... #insert(expr) ... }` using the pre-compiled cached [`TokenQuoteTemplate`].
    pub(crate) fn fold_token_quote(&mut self, env: &Env, n: NodeId) -> Result<CtValue, Stop> {
        let tmpl = super::token_stream::get_or_build_token_quote_template(self.s, env.file, n);
        match tmpl.as_ref() {
            super::token_stream::TokenQuoteTemplate::Static { stream, .. } => {
                Ok(CtValue::TokenStream(Box::new(stream.clone())))
            }
            super::token_stream::TokenQuoteTemplate::Dynamic { span, parts } => {
                let tree = self.tree(env.file);
                let mut splice_vals: SmallVec<[CtValue; 4]> = SmallVec::new();
                for ins in tree.nodes(n) {
                    if tree.kind(ins) == K::Insert {
                        let expr = tree.child(ins, 0);
                        let val = self.fold(env, expr)?;
                        self.generic_stop(std::slice::from_ref(&val))?;
                        splice_vals.push(val);
                    }
                }
                let seq = super::token_stream::eval_token_quote_parts(parts, &mut |idx, sspan, seq| {
                    let v = splice_vals
                        .get(idx as usize)
                        .ok_or_else(|| "token quote splice index out of bounds".to_owned())?;
                    super::token_stream::append_ct_value_to_seq(self.s, seq, v, sspan)
                })
                .map_err(|_| Stop::Failed)?;
                Ok(CtValue::TokenStream(Box::new(super::value::CtTokenStream {
                    seq,
                    trivia: super::value::empty_trivia(),
                    span: *span,
                })))
            }
        }
    }

    /// Evaluates an interpolated string `f"prefix {expr} suffix"` at compile time into a `CtValue::Bytes`.
    pub(crate) fn fold_interp(&mut self, env: &Env, n: NodeId) -> Result<CtValue, Stop> {
        let tree = self.tree(env.file);
        let tokens = self.tokens(env.file);
        let children: SmallVec<[NodeId; 4]> = tree.nodes(n).collect();
        let mut out = String::with_capacity(64);
        for c in children {
            match tree.kind(c) {
                K::InterpText => {
                    if let Some(at) = tree.token(c)
                        && tokens.get_kind(at) == Tok::FormatText
                    {
                        let lit = dark_lang_common::value_store::StringLiteralId::new(
                            tokens.get_token_info(at).payload,
                        );
                        out.push_str(self.s.stores.string_literals().get(lit));
                    }
                }
                K::Placeholder => {
                    let expr = tree.child(c, 0);
                    let val = self.fold(env, expr)?;
                    self.generic_stop(std::slice::from_ref(&val))?;
                    format_ct_value_in(self.s, &mut out, &val);
                }
                _ => {}
            }
        }
        Ok(CtValue::Bytes(out.into_bytes().into()))
    }

    /// Evaluates an array literal `[a, b, ...]` (including empty `[]`) at compile time.
    pub(crate) fn fold_array(&mut self, env: &Env, n: NodeId) -> Result<CtValue, Stop> {
        let tree = self.tree(env.file);
        let elems: SmallVec<[NodeId; 4]> = tree.nodes(n).collect();
        let mut out = Vec::with_capacity(elems.len());
        for e in elems {
            out.push(self.fold(env, e)?);
        }
        Ok(CtValue::Array(out.into()))
    }

    /// Evaluates a struct literal `T.{ a = 1 }` or `.{ a = 1 }` at compile time.
    pub(crate) fn fold_struct_lit(&mut self, env: &Env, n: NodeId) -> Result<CtValue, Stop> {
        let tree = self.tree(env.file);
        let skip = usize::from(tree.kind(n) == K::StructLit);
        let inits: SmallVec<[NodeId; 4]> = tree.nodes(n).skip(skip).collect();
        let mut fields = Vec::with_capacity(inits.len());
        let mut base = None;
        for init in inits {
            if tree.kind(init) == K::StructBase {
                let value = self.fold(env, tree.child(init, 0))?;
                self.generic_stop(std::slice::from_ref(&value))?;
                let CtValue::Record(from) = value else {
                    return self.fail(env, init, Problem::NeedsVm);
                };
                base = Some(from);
                continue;
            }
            if tree.kind(init) != K::FieldInit {
                return self.fail(env, init, Problem::NeedsVm);
            }
            let name_node = tree.child(init, 0);
            let (name, _) = self.ident(env.file, name_node);
            let val_node = tree.child(init, 1);
            let val = if tree.kind(val_node) == K::None {
                self.fold(env, name_node)?
            } else {
                self.fold(env, val_node)?
            };
            fields.push((name, val));
        }
        // `..base`: its fields, with the ones written here over them
        if let Some(from) = base {
            let mut all = from.to_vec();
            for (name, val) in fields {
                match all.iter_mut().find(|(n, _)| *n == name) {
                    Some(field) => field.1 = val,
                    None => all.push((name, val)),
                }
            }
            return Ok(CtValue::Record(all.into()));
        }
        Ok(CtValue::Record(fields.into()))
    }

    /// Evaluates `arr[i]` on a compile-time `Array` or `Bytes` value.
    pub(crate) fn fold_index(&mut self, env: &Env, n: NodeId) -> Result<CtValue, Stop> {
        let tree = self.tree(env.file);
        // `a[` with its index never typed has the base alone
        if tree.arity(n) < 2 {
            return self.fail(env, n, Problem::NeedsVm);
        }
        let base = self.fold(env, tree.child(n, 0))?;
        let idx = self.fold(env, tree.child(n, 1))?;
        self.generic_stop(&[base.clone(), idx.clone()])?;
        let CtValue::Int(i) = idx else {
            return self.fail(env, n, Problem::NeedsVm);
        };
        let Ok(i) = usize::try_from(i) else {
            return self.bad(env, n, "a non-negative index");
        };
        match base {
            CtValue::Array(items) => items
                .get(i)
                .cloned()
                .ok_or_else(|| {
                    let _ = self.bad::<()>(env, n, "an index within array bounds");
                    Stop::Failed
                }),
            CtValue::Bytes(bytes) => bytes
                .get(i)
                .map(|&b| CtValue::Int(i128::from(b)))
                .ok_or_else(|| {
                    let _ = self.bad::<()>(env, n, "an index within byte slice bounds");
                    Stop::Failed
                }),
            _ => self.fail(env, n, Problem::NeedsVm),
        }
    }

    /// Evaluates `match` / `#match` at compile time, supporting literals, wildcards, bindings,
    /// `|` or-patterns, and enum variants with or without payloads (e.g. `Form.binary(op, lhs, rhs)`).
    pub(crate) fn fold_match_flow(&mut self, env: &mut Env, n: NodeId) -> Result<BlockFlow, Stop> {
        self.fold_match_flow_expected(env, n, None)
    }

    pub(crate) fn fold_match_flow_expected(
        &mut self,
        env: &mut Env,
        n: NodeId,
        expected: Option<TypeId>,
    ) -> Result<BlockFlow, Stop> {
        let tree = self.tree(env.file);
        let captures: SmallVec<[NodeId; 2]> = tree.nodes(n).collect();
        if captures.len() < 2 {
            return self.fail(env, n, Problem::NeedsVm);
        }
        let scrutinee = self.fold(env, captures[0])?;
        self.generic_stop(std::slice::from_ref(&scrutinee))?;
        let arms: SmallVec<[NodeId; 8]> = tree.nodes(captures[1]).collect();
        for arm in arms {
            let pat = tree.child(arm, 0);
            let guard = tree.child(arm, 1);
            let body = tree.child(arm, 2);
            let mark = env.vars.len();
            let ty_mark = env.var_types.len();
            if self.match_ct_pattern(env, pat, &scrutinee)? {
                let guard_ok = if tree.kind(guard) != K::None {
                    let gv = self.fold(env, guard)?;
                    self.generic_stop(std::slice::from_ref(&gv))?;
                    matches!(gv, CtValue::Bool(true))
                } else {
                    true
                };
                if guard_ok {
                    let res = self.fold_branch_flow_expected(env, body, expected);
                    env.vars.truncate(mark);
                    env.var_types.truncate(ty_mark);
                    return res;
                }
            }
            env.vars.truncate(mark);
            env.var_types.truncate(ty_mark);
        }
        Ok(BlockFlow::Value(CtValue::Tuple(std::sync::Arc::from([]))))
    }

    pub(crate) fn match_ct_pattern(&mut self, env: &mut Env, pat: NodeId, val: &CtValue) -> Result<bool, Stop> {
        let tree = self.tree(env.file);
        let tokens = self.tokens(env.file);
        // When matching against a compile-time `type` value (`#match T { i32 => ..., Option(i64) => ... }`),
        // unwrap `PatBind`/`PatValue`/`Paren` and try resolving non-wildcard type expressions before
        // treating a pattern name as a fresh variable binding.
        if let CtValue::Type(actual_ty) = val {
            let mut inner_pat = pat;
            loop {
                match tree.kind(inner_pat) {
                    K::Paren | K::PatValue => inner_pat = tree.child(inner_pat, 0),
                    K::PatBind if tree.kind(tree.child(inner_pat, 0)) == K::None => {
                        inner_pat = tree.child(inner_pat, 1);
                    }
                    _ => break,
                }
            }
            if matches!(
                tree.kind(inner_pat),
                K::Name | K::Call | K::Member | K::Tuple | K::Array | K::FnType
            ) {
                let is_wild = tree.kind(inner_pat) == K::Name
                    && self.ident(env.file, inner_pat).0 == self.s.common.wildcard;
                if !is_wild {
                    let saved_problems = self.problems.len();
                    let saved_diags = self.emitted_diags.len();
                    match self.fold(env, inner_pat) {
                        Ok(CtValue::Type(pat_ty)) => return Ok(*actual_ty == pat_ty),
                        Err(Stop::Wait(k)) => return Err(Stop::Wait(k)),
                        _ => {
                            self.problems.truncate(saved_problems);
                            self.emitted_diags.truncate(saved_diags);
                        }
                    }
                }
            }
        }
        match tree.kind(pat) {
            K::Paren => self.match_ct_pattern(env, tree.child(pat, 0), val),
            K::Wildcard | K::Hole => Ok(true),
            K::PatBind => {
                let (id, _) = self.ident(env.file, tree.child(pat, 1));
                if id != self.s.common.wildcard {
                    env.bind(id, val.clone());
                }
                Ok(true)
            }
            K::Name => {
                let (id, _) = self.ident(env.file, pat);
                if id != self.s.common.wildcard {
                    env.bind(id, val.clone());
                }
                Ok(true)
            }
            K::PatValue => self.match_ct_pattern(env, tree.child(pat, 0), val),
            K::Suffixed if tree.kind(tree.child(pat, 0)) == K::Int => {
                self.match_ct_pattern(env, tree.child(pat, 0), val)
            }
            K::Str => {
                let at = tree.token(pat).expect("a string literal");
                let lit = tokens.get_string_literal(at);
                let s = self.s.stores.string_literals().get(lit);
                Ok(matches!(val, CtValue::Bytes(b) if b.as_ref() == s.as_bytes()))
            }
            K::Bool => {
                let at = tree.token(pat).expect("a bool literal");
                let b = tokens.get_token_text(at).as_ref() == "true";
                Ok(matches!(val, CtValue::Bool(v) if *v == b))
            }
            K::Char => {
                let at = tree.token(pat).expect("a char literal");
                let code = i128::from(tokens.get_char_literal(at) as u32);
                Ok(match val {
                    CtValue::Int(b) => *b == code,
                    CtValue::Record(fields) => {
                        matches!(fields.as_ref(), [(_, CtValue::Int(b))] if *b == code)
                    }
                    _ => false,
                })
            }
            K::Binary
                if tree.token(pat).is_some_and(|at| {
                    let id = tokens.get_identifier(at);
                    id == self.s.common.dot_dot || id == self.s.common.dot_dot_eq
                }) =>
            {
                let op = tokens.get_identifier(tree.token(pat).expect("range op"));
                let inclusive = op == self.s.common.dot_dot_eq;
                let scalar_of = |mut node: NodeId| -> Option<i128> {
                    while tree.kind(node) == K::Paren {
                        node = tree.child(node, 0);
                    }
                    match tree.kind(node) {
                        K::Int => {
                            let at = tree.token(node)?;
                            tokens.value_store.get_int(&tokens.get_int_literal(at)).to_i128()
                        }
                        K::Char => {
                            let at = tree.token(node)?;
                            Some(i128::from(tokens.get_char_literal(at) as u32))
                        }
                        K::Prefix => {
                            let tok = tree.token(node)?;
                            if tokens.get_token_text(tok).as_ref() == "-"
                                && tree.kind(tree.child(node, 0)) == K::Int
                            {
                                let at = tree.token(tree.child(node, 0))?;
                                tokens
                                    .value_store
                                    .get_int(&tokens.get_int_literal(at))
                                    .to_i128()
                                    .and_then(i128::checked_neg)
                            } else {
                                None
                            }
                        }
                        _ => None,
                    }
                };
                let val_scalar = match val {
                    CtValue::Int(b) => Some(*b),
                    CtValue::Record(fields) => match fields.as_ref() {
                        [(_, CtValue::Int(b))] => Some(*b),
                        _ => None,
                    },
                    _ => None,
                };
                if let (Some(v), Some(lo), Some(hi)) =
                    (val_scalar, scalar_of(tree.child(pat, 0)), scalar_of(tree.child(pat, 1)))
                {
                    Ok(v >= lo && if inclusive { v <= hi } else { v < hi })
                } else {
                    Ok(false)
                }
            }
            K::Int => {
                let at = tree.token(pat).expect("an int literal");
                let n = tokens.value_store.get_int(&tokens.get_int_literal(at)).to_i128();
                Ok(matches!((n, val), (Some(a), CtValue::Int(b)) if a == *b))
            }
            K::Prefix => {
                let op = tokens.get_token_text(tree.token(pat).expect("prefix op"));
                if op.as_ref() == "-" && tree.kind(tree.child(pat, 0)) == K::Int {
                    let at = tree.token(tree.child(pat, 0)).expect("int");
                    let n = tokens
                        .value_store
                        .get_int(&tokens.get_int_literal(at))
                        .to_i128()
                        .and_then(i128::checked_neg);
                    return Ok(matches!((n, val), (Some(a), CtValue::Int(b)) if a == *b));
                }
                Ok(false)
            }
            K::PatOr => {
                let alts: SmallVec<[NodeId; 4]> = tree.nodes(pat).collect();
                for alt in alts {
                    let mark = env.vars.len();
                    if self.match_ct_pattern(env, alt, val)? {
                        return Ok(true);
                    }
                    env.vars.truncate(mark);
                }
                Ok(false)
            }
            K::PatTuple => {
                let CtValue::Tuple(elems) = val else { return Ok(false) };
                let subs: SmallVec<[NodeId; 4]> = tree.nodes(pat).collect();
                if subs.len() != elems.len() {
                    return Ok(false);
                }
                for (&sp, ev) in subs.iter().zip(elems.iter()) {
                    if !self.match_ct_pattern(env, sp, ev)? {
                        return Ok(false);
                    }
                }
                Ok(true)
            }
            K::PatArray => {
                let CtValue::Array(elems) = val else { return Ok(false) };
                let subs: SmallVec<[NodeId; 4]> = tree.nodes(pat).collect();
                if subs.len() != elems.len() {
                    return Ok(false);
                }
                for (&sp, ev) in subs.iter().zip(elems.iter()) {
                    if !self.match_ct_pattern(env, sp, ev)? {
                        return Ok(false);
                    }
                }
                Ok(true)
            }
            K::ImplicitMember | K::Member => {
                let name = match tree.kind(pat) {
                    K::ImplicitMember => tree
                        .tokens(pat)
                        .find(|&t| tokens.get_kind(t) == Tok::Identifier)
                        .map(|t| tokens.get_identifier(t)),
                    K::Member => Some(self.ident(env.file, tree.child(pat, 1)).0),
                    _ => None,
                };
                let Some(name) = name else { return Ok(false) };
                match val {
                    CtValue::Member(m) => Ok(*m == name),
                    CtValue::Variant { ty, index } => {
                        let Header::Enum(h) = self.header(*ty)? else { return Ok(false) };
                        Ok(h.variants.get(*index as usize).is_some_and(|v| v.name == name))
                    }
                    _ => Ok(false),
                }
            }
            K::PatVariant => {
                let path = tree.child(pat, 0);
                let name = match tree.kind(path) {
                    K::ImplicitMember => tree
                        .tokens(path)
                        .find(|&t| tokens.get_kind(t) == Tok::Identifier)
                        .map(|t| tokens.get_identifier(t)),
                    K::Member => Some(self.ident(env.file, tree.child(path, 1)).0),
                    _ => None,
                };
                let Some(name) = name else { return Ok(false) };
                let subs: SmallVec<[NodeId; 4]> = tree.nodes(pat).skip(1).collect();
                match val {
                    CtValue::Member(m) => Ok(subs.is_empty() && *m == name),
                    CtValue::Variant { ty, index } => {
                        if !subs.is_empty() {
                            return Ok(false);
                        }
                        let Header::Enum(h) = self.header(*ty)? else { return Ok(false) };
                        Ok(h.variants.get(*index as usize).is_some_and(|v| v.name == name))
                    }
                    CtValue::VariantOf { ty, index, payload } => {
                        let Header::Enum(h) = self.header(*ty)? else { return Ok(false) };
                        let Some(var) = h.variants.get(*index as usize) else { return Ok(false) };
                        if var.name != name || subs.len() != payload.len() {
                            return Ok(false);
                        }
                        let payload_tys: SmallVec<[TypeId; 4]> = var.payload.iter().copied().collect();
                        for (idx, (&sp, pv)) in subs.iter().zip(payload.iter()).enumerate() {
                            if tree.kind(sp) == K::Name {
                                let (id, _) = self.ident(env.file, sp);
                                if id != self.s.common.wildcard {
                                    if let Some(&pty) = payload_tys.get(idx) {
                                        env.bind_typed(id, pv.clone(), pty);
                                    } else {
                                        env.bind(id, pv.clone());
                                    }
                                }
                            } else if !self.match_ct_pattern(env, sp, pv)? {
                                return Ok(false);
                            }
                        }
                        Ok(true)
                    }
                    _ => Ok(false),
                }
            }
            K::PatStruct => {
                let CtValue::Record(fields) = val else { return Ok(false) };
                for f in tree.nodes(pat).skip(1).collect::<SmallVec<[NodeId; 4]>>() {
                    let (fname, _) = self.ident(env.file, tree.child(f, 0));
                    let Some((_, fv)) = fields.iter().find(|(k, _)| *k == fname) else {
                        return Ok(false);
                    };
                    let sub = tree.child(f, 1);
                    if tree.kind(sub) == K::None {
                        if fname != self.s.common.wildcard {
                            env.bind(fname, fv.clone());
                        }
                    } else if !self.match_ct_pattern(env, sub, fv)? {
                        return Ok(false);
                    }
                }
                Ok(true)
            }
            _ => Ok(false),
        }
    }

    /// Evaluates a compile-time `#for` iterable (`a..b`, `a..=b`, array, tuple, bytes, or range record)
    /// into its concrete element sequence.
    /// Folds a `#if` condition, preserving any compile-time pattern bindings from `is` (and `&&` chains of `is`)
    /// in `env` when the condition evaluates to `true`.
    pub(crate) fn fold_ct_cond_with_bindings(&mut self, env: &mut Env, cond: NodeId) -> Result<bool, Stop> {
        let tree = self.s.sources.tree(env.file);
        match tree.kind(cond) {
            K::Paren => self.fold_ct_cond_with_bindings(env, tree.child(cond, 0)),
            K::Is => {
                let lhs = tree.child(cond, 0);
                let pat = tree.child(cond, 1);
                let val = self.fold(env, lhs)?;
                let mark = env.vars.len();
                let tmark = env.var_types.len();
                let matched = self.match_ct_pattern(env, pat, &val)?;
                if !matched {
                    env.vars.truncate(mark);
                    env.var_types.truncate(tmark);
                }
                Ok(matched)
            }
            K::NotIs => {
                let lhs = tree.child(cond, 0);
                let pat = tree.child(cond, 1);
                let val = self.fold(env, lhs)?;
                let mut tmp = env.clone();
                let matched = self.match_ct_pattern(&mut tmp, pat, &val)?;
                Ok(!matched)
            }
            K::Binary
                if tree.token(cond).is_some_and(|tok| self.tokens(env.file).get_token_text(tok).as_ref() == "&&") =>
            {
                let lhs = tree.child(cond, 0);
                let rhs = tree.child(cond, 1);
                let mark = env.vars.len();
                let tmark = env.var_types.len();
                if !self.fold_ct_cond_with_bindings(env, lhs)? {
                    env.vars.truncate(mark);
                    env.var_types.truncate(tmark);
                    return Ok(false);
                }
                let r = self.fold_ct_cond_with_bindings(env, rhs)?;
                if !r {
                    env.vars.truncate(mark);
                    env.var_types.truncate(tmark);
                }
                Ok(r)
            }
            _ => match self.fold(env, cond)? {
                CtValue::Bool(b) => Ok(b),
                _ => Err(Stop::Failed),
            },
        }
    }

    pub(crate) fn fold_ct_iter(&mut self, env: &Env, iter_node: NodeId) -> Result<Vec<CtValue>, Stop> {
        const MAX_CT_FOR_ITERS: usize = 4096;
        let tree = self.tree(env.file);
        let tokens = self.tokens(env.file);
        // Direct range literal `lo..hi` / `lo..=hi`
        if tree.kind(iter_node) == K::Binary
            && let Some(op_tok) = tree.token(iter_node)
        {
            let op_txt = tokens.get_token_text(op_tok);
            if matches!(op_txt.as_ref(), ".." | "..=") {
                let inclusive = op_txt.as_ref() == "..=";
                let lhs = self.fold(env, tree.child(iter_node, 0))?;
                let rhs = self.fold(env, tree.child(iter_node, 1))?;
                self.generic_stop(&[lhs.clone(), rhs.clone()])?;
                if let (CtValue::Int(lo), CtValue::Int(hi)) = (lhs, rhs) {
                    let end = if inclusive { hi.saturating_add(1) } else { hi };
                    let count = if end > lo { (end - lo) as usize } else { 0 };
                    if count > MAX_CT_FOR_ITERS {
                        return self.bad(env, iter_node, "`#for` range with at most 4096 iterations");
                    }
                    return Ok((0..count).map(|k| CtValue::Int(lo + k as i128)).collect());
                }
            }
        }
        let val = self.fold(env, iter_node)?;
        self.generic_stop(std::slice::from_ref(&val))?;
        match val {
            CtValue::Array(items) | CtValue::Tuple(items) => Ok(items.to_vec()),
            CtValue::Bytes(bs) => Ok(bs.iter().map(|&b| CtValue::Int(i128::from(b))).collect()),
            CtValue::Record(fields) => {
                let start = fields
                    .iter()
                    .find(|(k, _)| self.text(*k) == "start")
                    .and_then(|(_, v)| match v { CtValue::Int(n) => Some(*n), _ => None });
                let end = fields
                    .iter()
                    .find(|(k, _)| self.text(*k) == "end")
                    .and_then(|(_, v)| match v { CtValue::Int(n) => Some(*n), _ => None });
                if let (Some(lo), Some(hi)) = (start, end) {
                    let inclusive = fields
                        .iter()
                        .find(|(k, _)| self.text(*k) == "inclusive")
                        .is_some_and(|(_, v)| matches!(v, CtValue::Bool(true)));
                    let stop = if inclusive { hi.saturating_add(1) } else { hi };
                    let count = if stop > lo { (stop - lo) as usize } else { 0 };
                    if count > MAX_CT_FOR_ITERS {
                        return self.bad(env, iter_node, "`#for` range with at most 4096 iterations");
                    }
                    Ok((0..count).map(|k| CtValue::Int(lo + k as i128)).collect())
                } else {
                    self.bad(env, iter_node, "a compile-time array, tuple, bytes, or range in `#for`")
                }
            }
            _ => self.bad(env, iter_node, "a compile-time array, tuple, bytes, or range in `#for`"),
        }
    }

    /// Evaluates `#for p in it { body }` at compile time by unrolling `body` for each element.
    pub(crate) fn fold_ct_for_flow(&mut self, env: &mut Env, n: NodeId) -> Result<BlockFlow, Stop> {
        let tree = self.tree(env.file);
        let captures: SmallVec<[NodeId; 2]> = tree.nodes(n).collect();
        if captures.len() < 2 {
            return self.fail(env, n, Problem::NeedsVm);
        }
        let clauses: SmallVec<[NodeId; 2]> = tree.nodes(captures[0]).collect();
        if clauses.len() != 1 {
            return self.fail(env, n, Problem::NeedsVm);
        }
        let parts: SmallVec<[NodeId; 2]> = tree.nodes(clauses[0]).collect();
        if parts.len() < 2 {
            return self.fail(env, n, Problem::NeedsVm);
        }
        let (pat, iter_node, body) = (parts[0], parts[1], captures[1]);
        let elems = self.fold_ct_iter(env, iter_node)?;
        for elem in elems {
            let mark = env.vars.len();
            let ty_mark = env.var_types.len();
            let matched = self.match_ct_pattern(env, pat, &elem)?;
            if matched {
                let res = self.fold_branch_flow_expected(env, body, None);
                env.vars.truncate(mark);
                env.var_types.truncate(ty_mark);
                if let BlockFlow::Return(v) = res? {
                    return Ok(BlockFlow::Return(v));
                }
            } else {
                env.vars.truncate(mark);
                env.var_types.truncate(ty_mark);
            }
        }
        Ok(BlockFlow::Value(CtValue::Tuple(std::sync::Arc::from([]))))
    }

    /// Evaluates `if` / `#if` (`else if` / `else`) at compile time, visiting only the selected branch.
    pub(crate) fn fold_if_flow(&mut self, env: &mut Env, n: NodeId) -> Result<BlockFlow, Stop> {
        self.fold_if_flow_expected(env, n, None)
    }

    pub(crate) fn fold_if_flow_expected(
        &mut self,
        env: &mut Env,
        n: NodeId,
        expected: Option<TypeId>,
    ) -> Result<BlockFlow, Stop> {
        let tree = self.tree(env.file);
        let captures: SmallVec<[NodeId; 4]> = tree.nodes(n).collect();
        if captures.len() < 4 {
            return self.fail(env, n, Problem::NeedsVm);
        }
        let cond = self.fold(env, captures[0])?;
        self.generic_stop(std::slice::from_ref(&cond))?;
        match cond {
            CtValue::Bool(true) => return self.fold_branch_flow_expected(env, captures[1], expected),
            CtValue::Bool(false) => {}
            _ => return self.fail(env, captures[0], Problem::NeedsVm),
        }
        let elifs: SmallVec<[NodeId; 4]> = tree.nodes(captures[2]).collect();
        for e in elifs {
            let parts: SmallVec<[NodeId; 2]> = tree.nodes(e).collect();
            if parts.len() < 2 {
                return self.fail(env, e, Problem::NeedsVm);
            }
            let c = self.fold(env, parts[0])?;
            self.generic_stop(std::slice::from_ref(&c))?;
            match c {
                CtValue::Bool(true) => return self.fold_branch_flow_expected(env, parts[1], expected),
                CtValue::Bool(false) => {}
                _ => return self.fail(env, parts[0], Problem::NeedsVm),
            }
        }
        if tree.kind(captures[3]) != K::None {
            self.fold_branch_flow_expected(env, captures[3], expected)
        } else {
            Ok(BlockFlow::Value(CtValue::Tuple(std::sync::Arc::from([]))))
        }
    }

    fn fold_branch_flow_expected(
        &mut self,
        env: &mut Env,
        branch: NodeId,
        expected: Option<TypeId>,
    ) -> Result<BlockFlow, Stop> {
        if self.tree(env.file).kind(branch) == K::Block {
            self.fold_block_flow_expected(env, branch, expected)
        } else {
            Ok(BlockFlow::Value(self.fold_expected(env, branch, expected)?))
        }
    }

    /// Evaluates a `K::Block` at compile time without cloning `env`: pushes block-local bindings onto
    /// `env.vars` and truncates back to `mark` on exit.
    pub(crate) fn fold_block_flow(&mut self, env: &mut Env, block: NodeId) -> Result<BlockFlow, Stop> {
        self.fold_block_flow_expected(env, block, None)
    }

    pub(crate) fn fold_block_flow_expected(
        &mut self,
        env: &mut Env,
        block: NodeId,
        expected: Option<TypeId>,
    ) -> Result<BlockFlow, Stop> {
        let tree = self.tree(env.file);
        let stmts: SmallVec<[NodeId; 8]> = tree.nodes(block).collect();
        if stmts.is_empty() {
            return Ok(BlockFlow::Value(CtValue::Tuple(std::sync::Arc::from([]))));
        }
        let mark = env.vars.len();
        let ty_mark = env.var_types.len();
        let last_idx = stmts.len() - 1;
        let res = (|| {
            let mut last_val = CtValue::Tuple(std::sync::Arc::from([]));
            for (idx, &raw_stmt) in stmts.iter().enumerate() {
                let is_discard = tree.kind(raw_stmt) == K::Discard;
                let stmt = if is_discard { tree.child(raw_stmt, 0) } else { raw_stmt };
                let tail_expected = if idx == last_idx && !is_discard { expected } else { None };
                match tree.kind(stmt) {
                    K::Var | K::Const => {
                        let ty_node = tree.child(stmt, 2);
                        let ann_ty = if tree.kind(ty_node) != K::None {
                            Some(self.ty(env, ty_node)?)
                        } else {
                            None
                        };
                        let rhs = tree.child(stmt, 3);
                        let (val, rhs_ty) = if tree.kind(rhs) == K::None {
                            (CtValue::Tuple(std::sync::Arc::from([])), None)
                        } else {
                            let prev_esc = std::mem::replace(&mut self.allow_ct_escape, true);
                            let res = self.fold_expected(env, rhs, ann_ty);
                            self.allow_ct_escape = prev_esc;
                            if let Some(esc) = self.ct_escape.take() {
                                let mut esc_env = env.clone();
                                for (k, v) in esc.bindings {
                                    esc_env.bind(k, v);
                                }
                                let flow = if tree.kind(esc.body) == K::Block {
                                    self.fold_block_flow_expected(&mut esc_env, esc.body, expected)?
                                } else if tree.kind(esc.body) == K::Return {
                                    let (_, ret_val) = tree.return_parts(esc.body);
                                    let v = if tree.kind(ret_val) == K::None {
                                        CtValue::Tuple(std::sync::Arc::from([]))
                                    } else {
                                        self.fold_expected(&esc_env, ret_val, expected)?
                                    };
                                    BlockFlow::Return(v)
                                } else {
                                    BlockFlow::Value(self.fold_expected(&esc_env, esc.body, expected)?)
                                };
                                return Ok(flow);
                            }
                            (res?, self.last_expr_ty)
                        };
                        let name_node = tree.child(stmt, 1);
                        if tree.kind(name_node) == K::Name {
                            let (name, _) = self.ident(env.file, name_node);
                            if let Some(ty) = ann_ty.or(rhs_ty) {
                                env.bind_typed(name, val, ty);
                            } else {
                                env.bind(name, val);
                            }
                        }
                        last_val = CtValue::Tuple(std::sync::Arc::from([]));
                    }
                    K::ConstElse => {
                        let pat = tree.child(stmt, 0);
                        let expr_node = tree.child(stmt, 1);
                        let else_block = tree.child(stmt, 2);
                        let val = self.fold(env, expr_node)?;
                        if !self.match_ct_pattern(env, pat, &val)? {
                            return self.fold_block_flow_expected(env, else_block, expected);
                        }
                        last_val = CtValue::Tuple(std::sync::Arc::from([]));
                    }
                    K::Assign => {
                        let lhs = tree.child(stmt, 0);
                        let rhs = tree.child(stmt, 1);
                        let lhs_ty = if tree.kind(lhs) == K::Name {
                            let (name, _) = self.ident(env.file, lhs);
                            env.get_type(name)
                        } else {
                            None
                        };
                        let val = self.fold_expected(env, rhs, lhs_ty)?;
                        if tree.kind(lhs) == K::Name {
                            let (name, _) = self.ident(env.file, lhs);
                            if let Some((_, slot)) = env.vars.iter_mut().rev().find(|(k, _)| *k == name) {
                                *slot = val;
                            } else {
                                env.bind(name, val);
                            }
                        }
                        last_val = CtValue::Tuple(std::sync::Arc::from([]));
                    }
                    K::Return => {
                        let (_, vnode) = tree.return_parts(stmt);
                        let val = if tree.kind(vnode) == K::None {
                            CtValue::Tuple(std::sync::Arc::from([]))
                        } else {
                            self.fold_expected(env, vnode, env.expected_ret_ty)?
                        };
                        return Ok(BlockFlow::Return(val));
                    }
                    K::Form if matches!(tree.builtin_form(stmt), Some(BuiltinForm::If | BuiltinForm::CtIf)) => {
                        match self.fold_if_flow_expected(env, stmt, tail_expected)? {
                            BlockFlow::Return(v) => return Ok(BlockFlow::Return(v)),
                            BlockFlow::Value(v) => {
                                last_val = if is_discard { CtValue::Tuple(std::sync::Arc::from([])) } else { v };
                            }
                        }
                    }
                    K::Form if matches!(tree.builtin_form(stmt), Some(BuiltinForm::Match | BuiltinForm::CtMatch)) => {
                        match self.fold_match_flow_expected(env, stmt, tail_expected)? {
                            BlockFlow::Return(v) => return Ok(BlockFlow::Return(v)),
                            BlockFlow::Value(v) => {
                                last_val = if is_discard { CtValue::Tuple(std::sync::Arc::from([])) } else { v };
                            }
                        }
                    }
                    K::Form if tree.builtin_form(stmt) == Some(BuiltinForm::CtFor) => {
                        match self.fold_ct_for_flow(env, stmt)? {
                            BlockFlow::Return(v) => return Ok(BlockFlow::Return(v)),
                            BlockFlow::Value(_) => {
                                last_val = CtValue::Tuple(std::sync::Arc::from([]));
                            }
                        }
                    }
                    K::Block => match self.fold_block_flow_expected(env, stmt, tail_expected)? {
                        BlockFlow::Return(v) => return Ok(BlockFlow::Return(v)),
                        BlockFlow::Value(v) => {
                            last_val = if is_discard { CtValue::Tuple(std::sync::Arc::from([])) } else { v };
                        }
                    },
                    _ => {
                        let v = self.fold_expected(env, stmt, tail_expected)?;
                        last_val = if is_discard { CtValue::Tuple(std::sync::Arc::from([])) } else { v };
                    }
                }
            }
            Ok(BlockFlow::Value(last_val))
        })();
        env.vars.truncate(mark);
        env.var_types.truncate(ty_mark);
        res
    }

    /// Evaluates `@compiler(Loc.of)` on a compile-time `Span`.
    pub(crate) fn eval_loc_of(&mut self, env: &Env, n: NodeId, args: &[CtValue]) -> Result<CtValue, Stop> {
        match args {
            [CtValue::Span { file, start, end }] => Ok(CtValue::Loc { file: *file, start: *start, end: *end }),
            [_] => {
                let sp = self.tree(env.file).span(n);
                Ok(CtValue::Loc { file: env.file, start: sp.start_index(), end: sp.end_index() })
            }
            _ => self.bad(env, n, "Loc.of(span)"),
        }
    }

    /// Evaluates a member read on `Bytes`, `Array`, `Span`, or `Loc`.
    pub(crate) fn eval_value_member(
        &mut self,
        base: &CtValue,
        name: IdentifierId,
    ) -> Option<CtValue> {
        let field = self.text(name);
        match (base, field) {
            (CtValue::Bytes(_), "bytes") => Some(base.clone()),
            (CtValue::Bytes(b), "len") => Some(CtValue::Int(b.len() as i128)),
            (CtValue::Array(items), "len") => Some(CtValue::Int(items.len() as i128)),
            (CtValue::Span { file, .. } | CtValue::Loc { file, .. }, "file") => {
                let path = self.s.sources.get(*file).text.id();
                Some(CtValue::Bytes(Arc::from(path.as_bytes())))
            }
            (CtValue::Span { file, start, .. } | CtValue::Loc { file, start, .. }, "line") => {
                let tokens = self.tokens(*file);
                Some(CtValue::Int(i128::from(tokens.get_line_number_from_token_index(*start) + 1)))
            }
            (CtValue::Span { file, start, .. } | CtValue::Loc { file, start, .. }, "col") => {
                let tokens = self.tokens(*file);
                Some(CtValue::Int(i128::from(tokens.get_column_number(*start))))
            }
            (CtValue::ByteSpan { file, .. }, "file") => {
                let path = file.map(|f| self.s.sources.get(f).text.id()).unwrap_or("");
                Some(CtValue::Bytes(Arc::from(path.as_bytes())))
            }
            (CtValue::ByteSpan { line, .. }, "line") => Some(CtValue::Int(i128::from(*line))),
            (CtValue::ByteSpan { col, .. }, "col") => Some(CtValue::Int(i128::from(*col))),
            _ => None,
        }
    }

    /// Evaluates a method call on `Bytes` (`str`), `Array` (`Slice`), or `Code`.
    pub(crate) fn eval_value_method(
        &mut self,
        env: &Env,
        n: NodeId,
        base: &CtValue,
        method_name: IdentifierId,
        args: &[CtValue],
    ) -> Result<Option<CtValue>, Stop> {
        let m = self.text(method_name);
        if let CtValue::Record(fields) = base
            && matches!(m, "tag" | "defaultValue" | "doc")
            && let Some(value) = crate::types::tags::member_method(self, fields, m, args)?
        {
            return Ok(Some(value));
        }
        match (base, m, args) {
            // reflection: the type a descriptor's `Ptr(TypeInfo)` points to (`Variant.payloadType(i)`, `Member.ty()`)
            (CtValue::Record(fields), "payloadType", [CtValue::Int(i)]) => {
                let payload = fields.iter().find(|(k, _)| self.text(*k) == "payload").map(|(_, v)| v);
                let Some(CtValue::Array(items)) = payload else { return Ok(None) };
                match usize::try_from(*i).ok().and_then(|i| items.get(i)) {
                    Some(CtValue::Ptr(crate::comptime::value::CtPtr::Value(inner))) => match &**inner {
                        CtValue::Type(ty) => Ok(Some(CtValue::Type(*ty))),
                        _ => Ok(None),
                    },
                    _ => self.bad(env, n, "a payload index of this variant"),
                }
            }
            // reflection: the case path of a variant of the enum `T` (`Variant.casePath(T)`), as `\T.variant` is
            (CtValue::Record(fields), "casePath", [CtValue::Type(root)]) => {
                let get = |name: &str| fields.iter().find(|(k, _)| self.text(*k) == name).map(|(_, v)| v);
                let (Some(CtValue::Bytes(name)), Some(CtValue::Int(index)), Some(CtValue::Array(payload))) =
                    (get("name"), get("index"), get("payload"))
                else {
                    return Ok(None);
                };
                let Ok(name) = std::str::from_utf8(name) else { return Ok(None) };
                let variant = self.s.stores.identifiers().intern(name);
                let mut tys: SmallVec<[TypeId; 4]> = SmallVec::new();
                for p in payload.iter() {
                    match p {
                        CtValue::Ptr(crate::comptime::value::CtPtr::Value(inner)) => match &**inner {
                            CtValue::Type(ty) => tys.push(*ty),
                            _ => return Ok(None),
                        },
                        _ => return Ok(None),
                    }
                }
                // a case path's payload: `()` for none, the value's type for one, a tuple of them for several
                let payload = match tys.as_slice() {
                    [] => self.s.types.intern(Type::Unit),
                    [one] => *one,
                    many => self.s.types.intern(Type::Tuple { elems: many.iter().copied().collect(), names: Box::new([]) }),
                };
                Ok(Some(CtValue::KeyPath(Box::new(crate::comptime::value::CtKeyPath::Case {
                    root: *root,
                    payload,
                    variant,
                    index: *index as u32,
                }))))
            }
            // reflection: the value of a variant of the enum `E` (`Variant.rawValue(E)`)
            (CtValue::Record(fields), "rawValue", [CtValue::Type(root)]) => {
                let Some(CtValue::Int(index)) = fields.iter().find(|(k, _)| self.text(*k) == "index").map(|(_, v)| v) else {
                    return Ok(None);
                };
                let Type::Nominal { entity, .. } = self.s.types.get(*root) else { return self.bad(env, n, "an enum") };
                let Header::Enum(h) = self.header(*entity)? else { return self.bad(env, n, "an enum") };
                let Some(variant) = usize::try_from(*index).ok().and_then(|i| h.variants.get(i)) else {
                    return self.bad(env, n, "a variant of this enum");
                };
                self.last_expr_ty = Some(h.raw.unwrap_or_else(|| crate::types::header::enum_tag_type(self.s, h)));
                Ok(Some(variant.raw.clone().unwrap_or(CtValue::Int(variant.tag))))
            }
            (CtValue::Record(fields), "ty", []) => {
                let ty = fields.iter().find(|(k, _)| self.text(*k) == "type").map(|(_, v)| v);
                match ty {
                    Some(CtValue::Ptr(crate::comptime::value::CtPtr::Value(inner))) => match &**inner {
                        CtValue::Type(ty) => Ok(Some(CtValue::Type(*ty))),
                        _ => Ok(None),
                    },
                    _ => Ok(None),
                }
            }
            (CtValue::Bytes(b), "len", []) => Ok(Some(CtValue::Int(b.len() as i128))),
            (CtValue::Array(items), "len", []) => Ok(Some(CtValue::Int(items.len() as i128))),
            (CtValue::Code(code), _, _) => self.eval_code_method(env, n, code, method_name, args),
            (CtValue::TokenStream(stream), _, _) => {
                match (m, args) {
                    ("len", []) => return Ok(Some(CtValue::Int(stream.len() as i128))),
                    ("isEmpty", []) => return Ok(Some(CtValue::Bool(stream.is_empty()))),
                    ("text", []) => {
                        let txt = super::token_stream::render_token_stream(stream);
                        return Ok(Some(CtValue::Bytes(txt.into_bytes().into())));
                    }
                    ("toCode", []) => {
                        return match super::host::token_stream_to_code_in(self.s, self.stages, env.file, stream) {
                            Ok(v) => Ok(Some(v)),
                            Err(_) => {
                                if let Some(k) = super::host::take_wait_key() {
                                    Err(Stop::Wait(k))
                                } else {
                                    Err(Stop::Failed)
                                }
                            }
                        };
                    }
                    ("append", [CtValue::TokenStream(other)]) => {
                        return Ok(Some(CtValue::TokenStream(Box::new(stream.append(other)))));
                    }
                    ("slice", [CtValue::Int(lo), CtValue::Int(hi)]) => {
                        let start = (*lo).max(0) as usize;
                        let end = (*hi).max(0) as usize;
                        return Ok(Some(CtValue::TokenStream(Box::new(stream.slice(start, end)))));
                    }
                    _ => {}
                }
                let Some(ts_entity) = self.s.well_known.token_stream.stream else {
                    return Ok(None);
                };
                let ts_ty = self.s.entities.nominal_type(ts_entity, &self.s.types);
                let members = crate::types::traits::members_of(self, env.file, ts_ty, Some(method_name))?;
                let [(m_id, _)] = &members[..] else {
                    return Ok(None);
                };
                let mut full_args = SmallVec::<[CtValue; 4]>::with_capacity(args.len() + 1);
                full_args.push(CtValue::TokenStream(Box::new((**stream).clone())));
                full_args.extend(args.iter().cloned());
                let res = self.apply(env, n, *m_id, &full_args)?;
                Ok(Some(res))
            }
            (CtValue::Token(tok), _, _) => {
                match (m, args) {
                    ("text", []) => return Ok(Some(CtValue::Bytes(Arc::from(tok.text.as_bytes())))),
                    _ => {}
                }
                let Some(tok_entity) = self.s.well_known.token_stream.token else {
                    return Ok(None);
                };
                let tok_ty = self.s.entities.nominal_type(tok_entity, &self.s.types);
                let members = crate::types::traits::members_of(self, env.file, tok_ty, Some(method_name))?;
                let [(m_id, _)] = &members[..] else {
                    return Ok(None);
                };
                let mut full_args = SmallVec::<[CtValue; 4]>::with_capacity(args.len() + 1);
                full_args.push(CtValue::Token(Box::new((**tok).clone())));
                full_args.extend(args.iter().cloned());
                let res = self.apply(env, n, *m_id, &full_args)?;
                Ok(Some(res))
            }
            _ => Ok(None),
        }
    }

    /// Evaluates built-in and extension methods on `core.syntax.Code` (`span`, `text`, `isEmpty`, `then`, `inBlock`, `parens`, ...).
    fn eval_code_method(
        &mut self,
        env: &Env,
        n: NodeId,
        code: &CtCode,
        method_name: IdentifierId,
        args: &[CtValue],
    ) -> Result<Option<CtValue>, Stop> {
        match (self.text(method_name), args) {
            ("span", []) => {
                let fallback_at = self.tree(env.file).span(n).start_index();
                let (file, start, end) = code_span_tokens_in(self.s, env.file, fallback_at, code);
                Ok(Some(CtValue::Span { file, start, end }))
            }
            ("text", []) => {
                let text = code_source_text_in(self.s, code);
                Ok(Some(CtValue::Bytes(text.into_bytes().into())))
            }
            ("isEmpty", []) => {
                let empty = match code {
                    CtCode::Empty => true,
                    CtCode::Quote { file, body, .. } => self.tree(*file).nodes(*body).next().is_none(),
                    CtCode::Node { .. } => false,
                };
                Ok(Some(CtValue::Bool(empty)))
            }
            ("nodes", []) => Ok(Some(code_nodes_in(self.s, code))),
            ("form", []) => Ok(Some(code_form_in(self.s, code))),
            ("kind", []) => Ok(Some(code_kind_in(self.s, code))),
            ("tokens", []) => Ok(Some(super::token_stream::code_to_tokens_in(self.s, code))),
            _ => {
                // Fall back to extension methods defined on `Code` in `core.syntax` (e.g. `then`, `inBlock`, `parens`).
                let Some(code_entity) = self.s.well_known.code else {
                    return Ok(None);
                };
                let code_ty = self.s.entities.nominal_type(code_entity, &self.s.types);
                let members = crate::types::traits::members_of(self, env.file, code_ty, Some(method_name))?;
                let [(m, _)] = &members[..] else {
                    return Ok(None);
                };
                let mut full_args = SmallVec::<[CtValue; 4]>::with_capacity(args.len() + 1);
                full_args.push(CtValue::Code(Box::new(code.clone())));
                full_args.extend(args.iter().cloned());
                let res = self.apply(env, n, *m, &full_args)?;
                Ok(Some(res))
            }
        }
    }

    /// Evaluates a call to a `Code`-macro function `f` from a caller site `(caller_env.file, call_node)`.
    /// Arguments matching `Code` parameters are auto-quoted as `CtCode::Node` without evaluating them;
    /// non-`Code` arguments are folded in `caller_env` (or take their default values in `f`'s file).
    pub(crate) fn eval_code_call(
        &mut self,
        caller_env: &Env,
        call_node: NodeId,
        f: EntityId,
        args: &[NodeId],
    ) -> Result<CtCode, Stop> {
        let Header::Function(h) = self.header(f)? else {
            return Err(Stop::Failed);
        };
        let tree = self.tree(caller_env.file);
        let mut positional = SmallVec::<[NodeId; 4]>::new();
        let mut named = SmallVec::<[(IdentifierId, NodeId); 2]>::new();
        for &a in args {
            if tree.kind(a) == K::NamedArg {
                named.push((self.ident(caller_env.file, tree.child(a, 0)).0, tree.child(a, 1)));
            } else {
                positional.push(a);
            }
        }
        if positional.len() > h.params.len() {
            let what = format!("at most {} argument(s), not {}", h.params.len(), positional.len());
            return self.fail(caller_env, call_node, Problem::BadArguments { what });
        }
        if let Some(&(name, _)) = named.iter().find(|(name, _)| !h.params.iter().any(|p| p.name == *name)) {
            let what = format!("no parameter `{}`", self.text(name));
            return self.fail(caller_env, call_node, Problem::BadArguments { what });
        }
        let mut given: SmallVec<[Option<CtValue>; 4]> = SmallVec::with_capacity(h.params.len());
        for (i, p) in h.params.iter().enumerate() {
            let node = positional
                .get(i)
                .copied()
                .or_else(|| named.iter().find(|(name, _)| *name == p.name).map(|&(_, a)| a));
            let value = match node {
                Some(a) if self.is_code_type(p.ty) => {
                    Some(CtValue::Code(Box::new(CtCode::Node { file: caller_env.file, node: a })))
                }
                Some(a) => Some(self.fold(caller_env, a)?),
                None => None,
            };
            let value = match (value, self.s.types.get(p.ty)) {
                (Some(CtValue::Member(name)), Type::Nominal { entity, .. }) => {
                    let entity = *entity;
                    Some(self.variant(caller_env, call_node, entity, name)?.unwrap_or(CtValue::Member(name)))
                }
                (v, _) => v,
            };
            given.push(value);
        }
        let result = self.run_fn(caller_env, call_node, f, &given)?;
        match result {
            CtValue::Code(code) => Ok(*code),
            _ => self.bad(caller_env, call_node, "a `Code` result"),
        }
    }

    /// Evaluates a user-defined `fn.syntax` form body in `form_file` with its captures bound as `Code` nodes
    /// pointing to `caller_file`.
    pub(crate) fn eval_syntax_form(
        &mut self,
        caller_file: FileId,
        call_node: NodeId,
        form_file: FileId,
        form_body: NodeId,
        captures: &[(IdentifierId, NodeId)],
    ) -> Result<CtCode, Stop> {
        // Ensure the declaring file is parsed before folding its syntax form body.
        if self.s.sources.get(form_file).tree.get().is_none() {
            return Err(Stop::Wait(self.stages.key(
                crate::units::UnitId::File(form_file),
                crate::units::FileStage::Parsed,
            )));
        }
        let mut inner = Env::new(form_file);
        for &(cap_name, cap_node) in captures {
            inner.bind(
                cap_name,
                CtValue::Code(Box::new(CtCode::Node { file: caller_file, node: cap_node })),
            );
        }
        let result = if self.tree(form_file).kind(form_body) == K::Block {
            match self.fold_block_flow(&mut inner, form_body)? {
                BlockFlow::Value(v) | BlockFlow::Return(v) => v,
            }
        } else {
            self.fold(&inner, form_body)?
        };
        match result {
            CtValue::Code(code) => Ok(*code),
            _ => {
                let caller_env = Env::new(caller_file);
                self.bad(&caller_env, call_node, "a `Code` result")
            }
        }
    }
}
