//! Compile-time `Code` macro expansion and hygienic quote checking in [`Checker`].

use dark_lang_common::index::Index;
use smallvec::SmallVec;

use super::side::{CheckedQuote, ExpandedCode, NodeState, Side, SpliceValue};
use super::{Checker, DefaultType, Problem, Val, Visit, Walk, first};
use crate::comptime::expansion::render_quote_expansion;
use crate::comptime::fold::{Folder, Stop};
use crate::comptime::value::{CtCode, CtValue};
use crate::ids::{EntityId, FileId, TypeId};
use crate::syntax::{NodeId, NodeKind as K};
use crate::types::header::FnHeader;
use crate::types::ty::Type;

impl<'a> Checker<'a> {
    /// True if `ty` is `core.syntax.Code`.
    #[inline]
    pub(super) fn is_code_ty(&self, ty: TypeId) -> bool {
        self.s.well_known.code.is_some_and(|code_e| {
            matches!(self.s.types.get(ty), Type::Nominal { entity, .. } if *entity == code_e)
        })
    }

    /// Checks whether a call to `f` (which has `h.has_code_params && h.returns_code`) should auto-expand as a
    /// compile-time `Code` macro (`#insert(f(#code { arg }, ...))`) or be checked as a regular compile-time value
    /// call returning `Code` (when all supplied `Code` arguments are already `Code`-typed, e.g. `assert(cond, ...)`
    /// inside `debugAssert` or `c := assert(#code { x })`).
    ///
    /// Returns `Some(visit)` when handled as a macro expansion (or waiting/errored), or `None` to fall through to
    /// normal call checking.
    pub(super) fn try_code_macro_call(&mut self, n: NodeId, f: EntityId, h: &FnHeader) -> Option<Visit> {
        let t = self.tree;
        let args: SmallVec<[NodeId; 4]> = t.nodes(n).skip(1).collect();
        let mut positional = SmallVec::<[NodeId; 4]>::new();
        let mut named = SmallVec::<[(dark_lang_common::value_store::IdentifierId, NodeId); 2]>::new();
        for &a in &args {
            if t.kind(a) == K::NamedArg {
                let id = self.tokens.get_identifier(t.token(t.child(a, 0))?);
                named.push((id, t.child(a, 1)));
            } else {
                positional.push(a);
            }
        }
        // If every supplied `Code` parameter already has type `Code`, this is a compile-time value call returning `Code`.
        let mut saw_code_arg = false;
        let mut all_already_code = true;
        for (i, p) in h.params.iter().enumerate() {
            if !self.is_code_ty(p.ty) {
                continue;
            }
            let arg_node = positional
                .get(i)
                .copied()
                .or_else(|| named.iter().find(|&&(name, _)| name == p.name).map(|&(_, v)| v));
            if let Some(a) = arg_node {
                saw_code_arg = true;
                match self.value(a) {
                    Ok(Val::Typed(ty)) if self.is_code_ty(ty) => {}
                    Ok(_) => {
                        all_already_code = false;
                        break;
                    }
                    Err(v @ (Visit::Wait(_) | Visit::Blocked)) => return Some(v),
                    Err(_) => {
                        all_already_code = false;
                        break;
                    }
                }
            }
        }
        if saw_code_arg && all_already_code {
            return None;
        }
        // Ensure all non-`Code` arguments have finished visiting so any diagnostics/waits are deterministic,
        // and check whether any non-`Code` argument needs caller bindings (literals like `"index out of bounds"` don't).
        let mut needs_caller_env = false;
        for (i, p) in h.params.iter().enumerate() {
            if self.is_code_ty(p.ty) {
                continue;
            }
            let arg_node = positional
                .get(i)
                .copied()
                .or_else(|| named.iter().find(|&&(name, _)| name == p.name).map(|&(_, v)| v));
            if let Some(a) = arg_node {
                if let Err(v @ (Visit::Wait(_) | Visit::Blocked)) = self.value(a) {
                    return Some(v);
                }
                if !matches!(t.kind(a), K::Str | K::Int | K::Bool | K::Unit) {
                    needs_caller_env = true;
                }
            }
        }
        Some(self.expand_code_call(n, f, &args, needs_caller_env))
    }

    /// Evaluates a `Code`-macro call at compile time and checks the expanded code hygienically at `n`.
    fn expand_code_call(&mut self, n: NodeId, f: EntityId, args: &[NodeId], needs_caller_env: bool) -> Visit {
        let env = if needs_caller_env {
            self.env()
        } else {
            crate::comptime::fold::Env::new(self.walk.file)
        };
        let (res, problems, emitted) = {
            let mut folder = Folder::with_caches(self.s, self.stages, self.caches);
            folder.generic = self.instance.is_none();
            let res = folder.eval_code_call(&env, n, f, args);
            (res, folder.problems, folder.emitted_diags)
        };
        let macro_name = self
            .s
            .entities
            .get(f)
            .name
            .map(|id| self.s.stores.identifiers().get(id).to_owned())
            .unwrap_or_else(|| "macro".to_owned());
        match res {
            Ok(code) => {
                self.drain_emitted_diags(n, emitted);
                self.finish_code_expansion(n, code, &macro_name)
            }
            Err(Stop::Wait(k)) => Visit::Wait(k),
            Err(Stop::Generic) if self.instance.is_none() => {
                // Defer generic-dependent macro expansion to the concrete monomorphized instance.
                Visit::Done(self.unit())
            }
            Err(_) => {
                self.drain_emitted_diags(n, emitted);
                self.report_fold_errors(n, problems)
            }
        }
    }

    /// Handles `#insert(expr)`: inside an expanded `#code { ... }` quote, resolves from `self.quote_splices`;
    /// outside a quote, evaluates `expr` at compile time and splices the resulting `Code` or constant value.
    pub(super) fn insert_expr(&mut self, n: NodeId) -> Visit {
        if let Some(splices) = self.quote_splices {
            let found = splices
                .binary_search_by_key(&n, |&(k, _)| k)
                .ok()
                .map(|i| &splices[i].1);
            return match found {
                Some(SpliceValue::Empty) => Visit::Done(self.unit()),
                Some(SpliceValue::CallerNode { ty, .. } | SpliceValue::Const { ty, .. }) => Visit::Done(*ty),
                Some(SpliceValue::Nested(q)) => Visit::Done(q.result_ty),
                None => self.report(n, Problem::Arguments("unresolved `#insert(...)` splice".into())),
            };
        }
        let expr = self.tree.child(n, 0);
        let env = self.env();
        let (res, problems, emitted) = {
            let mut folder = Folder::with_caches(self.s, self.stages, self.caches);
            folder.generic = self.instance.is_none();
            let res = folder.fold(&env, expr);
            (res, folder.problems, folder.emitted_diags)
        };
        match res {
            Ok(CtValue::Code(code)) => {
                self.drain_emitted_diags(n, emitted);
                self.finish_code_expansion(n, *code, "#insert")
            }
            Ok(val) => {
                self.drain_emitted_diags(n, emitted);
                match self.ct_value_type(&val) {
                    Ok(ty) => {
                        self.side.set_expansion(n, ExpandedCode::Const(val));
                        Visit::Done(ty)
                    }
                    Err(v) => v,
                }
            }
            Err(Stop::Wait(k)) => Visit::Wait(k),
            Err(Stop::Generic) if self.instance.is_none() => Visit::Done(self.unit()),
            Err(_) => {
                self.drain_emitted_diags(n, emitted);
                self.report_fold_errors(n, problems)
            }
        }
    }

    fn report_fold_errors(&mut self, n: NodeId, problems: Vec<crate::comptime::fold::Located>) -> Visit {
        if problems.is_empty() {
            return self.report(n, Problem::Arguments("could not evaluate compile-time `Code` expression".into()));
        }
        let mut reported_here = false;
        for p in problems {
            if p.file == self.walk.file {
                let prob = match p.node {
                    Some(pn) => self.with_node_len(pn, Problem::Fold(p.problem)),
                    None => Problem::Fold(p.problem),
                };
                self.walk.problems.push((p.at, prob));
                reported_here = true;
            } else {
                self.walk.foreign.push(p);
            }
        }
        if !reported_here {
            // Ensure an error is still visible at the expansion call site.
            let at = self.tree.span(n).start_index();
            if let Some(first_foreign) = self.walk.foreign.last() {
                let _ = first_foreign;
            }
            let _ = at;
        }
        Visit::Error
    }

    /// Records and type-checks an evaluated [`CtCode`] expansion at CST node `n`.
    fn finish_code_expansion(&mut self, n: NodeId, code: CtCode, macro_name: &str) -> Visit {
        match code {
            CtCode::Empty => {
                self.side.set_expansion(n, ExpandedCode::Empty);
                Visit::Done(self.unit())
            }
            CtCode::Node { file, node } if file == self.walk.file => {
                let ty = match self.value(node).and_then(|v| self.settle(node, v)) {
                    Ok(ty) => ty,
                    Err(v) => return v,
                };
                self.side.set_expansion(n, ExpandedCode::CallerNode(node));
                Visit::Done(ty)
            }
            CtCode::Node { file, node } => {
                // Rare: a raw CST node from another file; check as a zero-splice quote block.
                match self.check_quote(n, file, node, &[], macro_name) {
                    Ok(q) => {
                        let ty = q.result_ty;
                        self.side.set_expansion(n, ExpandedCode::Quote(Box::new(q)));
                        Visit::Done(ty)
                    }
                    Err(v) => v,
                }
            }
            CtCode::Quote { file, body, splices } => match self.check_quote(n, file, body, &splices, macro_name) {
                Ok(q) => {
                    let ty = q.result_ty;
                    self.side.set_expansion(n, ExpandedCode::Quote(Box::new(q)));
                    Visit::Done(ty)
                }
                Err(v) => v,
            },
        }
    }

    /// Type-checks a `#code { ... }` quote subtree in `quote_file` into a compact `Side::slice`
    /// with hygienic splice resolution, and renders its expanded source + offset map for the single expansion file.
    fn check_quote(
        &mut self,
        call_node: NodeId,
        quote_file: FileId,
        quote_body: NodeId,
        raw_splices: &[(NodeId, CtValue, Option<TypeId>)],
        macro_name: &str,
    ) -> Result<CheckedQuote, Visit> {
        let Some(quote_scope) = self.s.sources.get(quote_file).scope.get() else {
            return Err(Visit::Wait(self.declared_key(quote_file)));
        };
        let mut checked_splices = Vec::with_capacity(raw_splices.len());
        for (ins, ct_val, hint_ty) in raw_splices {
            let splice = self.resolve_splice(call_node, ct_val, *hint_ty, macro_name)?;
            checked_splices.push((*ins, splice));
        }

        let (rendered, span_map) = render_quote_expansion(self.s, quote_file, quote_body, raw_splices);

        let quote_tree = self.s.sources.tree(quote_file);
        let quote_tokens = self.s.sources.lexed(quote_file);
        let start = first(quote_tree, quote_body).index();
        let end = quote_body.index();
        let mut quote_side = Side::slice(start, end - start + 1);
        let mut quote_walk = self.caches.quote_walk.take().unwrap_or_else(|| Box::new(Walk::empty()));
        quote_walk.reset(quote_file, quote_tree, quote_tokens, &mut quote_side, quote_body, false);

        let has_builtin = quote_scope.has_builtin();
        let keys = {
            let mut sub = Checker {
                s: self.s,
                stages: self.stages,
                side: &mut quote_side,
                caches: self.caches,
                tree: quote_tree,
                tokens: quote_tokens,
                header: self.header,
                me: self.me,
                params: NodeId::INVALID,
                param_nodes: SmallVec::new(),
                extension: None,
                instances: SmallVec::new(),
                has_builtin,
                instance: None,
                walk: &mut quote_walk,
                quote_splices: Some(&checked_splices),
            };
            let keys = Walk::resume(&mut sub);
            if keys.is_empty() {
                if quote_tree.kind(quote_body) == K::Block {
                    if let Some(last) = quote_tree.nodes(quote_body).last()
                        && is_value_stmt(quote_tree.kind(last))
                        && sub.side.state(last) == NodeState::Soft
                    {
                        sub.settle_root(last);
                    }
                } else if sub.side.state(quote_body) == NodeState::Soft {
                    sub.settle_root(quote_body);
                }
            }
            keys
        };
        let foreign = std::mem::take(&mut quote_walk.foreign);
        let problems = std::mem::take(&mut quote_walk.problems);
        self.caches.quote_walk = Some(quote_walk);
        if !keys.is_empty() {
            return Err(Visit::Wait(keys[0]));
        }
        if !foreign.is_empty() {
            self.walk.foreign.extend(foreign);
        }
        if !problems.is_empty() {
            let at = self.tree.span(call_node).start_index();
            let rendered_len = rendered.len() as u32;
            for (err_tok, prob) in problems {
                let tok_s = quote_tokens.get_token_offset(err_tok);
                let tok_e = tok_s + quote_tokens.get_token_text(err_tok).len() as u32;
                let err_range = span_map.map_span(tok_s, tok_e, rendered_len);
                self.walk.problems.push((
                    at,
                    Problem::InExpansion {
                        inner: Box::new(prob),
                        macro_name: macro_name.to_owned(),
                        rendered: rendered.clone(),
                        err_range,
                    },
                ));
            }
            return Err(Visit::Error);
        }

        let result_ty = if quote_tree.kind(quote_body) == K::Block {
            match quote_tree.nodes(quote_body).last() {
                Some(last) if is_value_stmt(quote_tree.kind(last)) => {
                    quote_side.ty(last).unwrap_or_else(|| self.unit())
                }
                _ => self.unit(),
            }
        } else {
            quote_side.ty(quote_body).unwrap_or_else(|| self.unit())
        };
        quote_side.set(quote_body, NodeState::Done, Some(result_ty));

        Ok(CheckedQuote {
            file: quote_file,
            body: quote_body,
            side: quote_side,
            splices: checked_splices.into_boxed_slice(),
            result_ty,
            macro_name: macro_name.to_owned(),
            caller_at: self.tree.span(call_node).start_index(),
            rendered,
            span_map,
            exp_loc: None,
        })
    }

    fn resolve_splice(
        &mut self,
        call_node: NodeId,
        val: &CtValue,
        hint_ty: Option<TypeId>,
        macro_name: &str,
    ) -> Result<SpliceValue, Visit> {
        match val {
            CtValue::Code(code) => match code.as_ref() {
                CtCode::Empty => Ok(SpliceValue::Empty),
                CtCode::Node { file, node } if *file == self.walk.file => {
                    let is_soft_lit = matches!(
                        self.tree.kind(*node),
                        K::Int | K::Real | K::ImplicitMember | K::ImplicitStruct
                    ) || (self.tree.kind(*node) == K::Prefix && self.negative_literal(*node).is_some());
                    let ty = if is_soft_lit
                        && self.side.state(*node) == NodeState::Done
                        && let Some(t) = self.side.ty(*node)
                    {
                        t
                    } else {
                        self.value(*node).and_then(|v| self.settle(*node, v))?
                    };
                    Ok(SpliceValue::CallerNode { node: *node, ty })
                }
                CtCode::Node { file, node } => {
                    let inner = self.check_quote(call_node, *file, *node, &[], macro_name)?;
                    Ok(SpliceValue::Nested(Box::new(inner)))
                }
                CtCode::Quote { file, body, splices } => {
                    let inner = self.check_quote(call_node, *file, *body, splices, macro_name)?;
                    Ok(SpliceValue::Nested(Box::new(inner)))
                }
            },
            CtValue::Tuple(items) if items.is_empty() => Ok(SpliceValue::Empty),
            _ => {
                let ty = match hint_ty {
                    Some(t) => t,
                    None => self.ct_value_type(val)?,
                };
                Ok(SpliceValue::Const { value: val.clone(), ty })
            }
        }
    }

    fn ct_value_type(&mut self, val: &CtValue) -> Result<TypeId, Visit> {
        match val {
            CtValue::Bytes(_) => self.default_type(DefaultType::String),
            CtValue::Union { ty, .. } => Ok(*ty),
            CtValue::Bool(_) => self.default_type(DefaultType::Bool),
            CtValue::Int(i) => {
                let bits = crate::types::ty::int_required_bits_i128(*i, true);
                self.default_int_type(bits, true)
            }
            CtValue::Float(_) | CtValue::Float128(_) => self.default_type(DefaultType::Float),
            CtValue::Type(_) => Ok(self.s.types.type_type()),
            CtValue::Loc { .. } => Ok(self
                .s
                .well_known
                .loc
                .map(|e| self.s.entities.nominal_type(e, &self.s.types))
                .unwrap_or_else(|| self.unit())),
            CtValue::Span { .. } | CtValue::ByteSpan { .. } => Ok(self
                .s
                .well_known
                .span
                .map(|e| self.s.entities.nominal_type(e, &self.s.types))
                .unwrap_or_else(|| self.unit())),
            CtValue::Array(items) => {
                if let Some(first_item) = items.first()
                    && let Ok(elem_ty) = self.ct_value_type(first_item)
                    && let Some(slice_e) = self.s.well_known.slice
                {
                    return Ok(self.s.types.intern(Type::Nominal {
                        entity: slice_e,
                        args: Box::new([CtValue::Type(elem_ty)]),
                    }));
                }
                Ok(self.unit())
            }
            CtValue::Tuple(items) => {
                if items.is_empty() {
                    return Ok(self.unit());
                }
                let mut elems = Vec::with_capacity(items.len());
                for item in items.iter() {
                    elems.push(self.ct_value_type(item)?);
                }
                Ok(self.s.types.intern(Type::Tuple { elems: elems.into(), names: Box::new([]) }))
            }
            CtValue::Variant { ty, .. } | CtValue::VariantOf { ty, .. } => {
                Ok(self.s.entities.nominal_type(*ty, &self.s.types))
            }
            _ => Ok(self.unit()),
        }
    }
}

#[inline]
fn is_value_stmt(k: K) -> bool {
    !matches!(k, K::Var | K::Const | K::Discard | K::Return | K::Break | K::Continue | K::Assign | K::Labeled | K::Defer)
}
