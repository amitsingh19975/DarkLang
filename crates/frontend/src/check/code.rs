//! Compile-time `Code` macro expansion and hygienic quote checking in [`Checker`].

use std::sync::Arc;

use dark_lang_adt::map::FastMap;
use dark_lang_common::index::Index;
use dark_lang_common::value_store::IdentifierId;
use smallvec::SmallVec;

use super::side::{CheckedQuote, ExpandedCode, NodeState, Resolution, Side, SpliceEffect, SpliceUse, SpliceValue, UnrolledArm};
use super::{Checker, DefaultType, Problem, Val, Visit, Walk, first};
use crate::comptime::expansion::render_quote_expansion;
use crate::comptime::fold::{Folder, Stop};
use crate::comptime::value::{CtCode, CtValue};
use crate::ids::{EntityId, FileId, TypeId};
use crate::syntax::forms::BuiltinForm;
use crate::syntax::{NodeId, NodeKind as K, Tokens, Tree};
use crate::types::header::{FnHeader, Header, Mode};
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
    /// inside `assert` or `c := assert(#code { x })`).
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
                let a = self.forwarded_node(a);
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
    pub(super) fn expand_code_call(&mut self, n: NodeId, f: EntityId, args: &[NodeId], needs_caller_env: bool) -> Visit {
        let macro_name = self
            .s
            .entities
            .get(f)
            .name
            .map(|id| self.s.stores.identifiers().get(id).to_owned())
            .unwrap_or_else(|| "macro".to_owned());
        if let Some(CtValue::Code(code)) = self.walk.evaluated_code.get(&n).cloned() {
            return self.finish_code_expansion(n, *code, &macro_name);
        }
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
        match res {
            Ok(code) => {
                self.drain_emitted_diags(n, emitted);
                self.walk.evaluated_code.insert(n, CtValue::Code(Box::new(code.clone())));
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

    /// Evaluates a user-defined `fn.syntax` form body (one that returns `#code { ... }` instead of
    /// `builtin.node.*`) and checks the expanded code hygienically at `n`.
    pub(super) fn expand_user_form(
        &mut self,
        n: NodeId,
        form: &crate::syntax::forms::Form,
        src_file: FileId,
        body_node: NodeId,
    ) -> Visit {
        if let Some(CtValue::Code(code)) = self.walk.evaluated_code.get(&n).cloned() {
            return self.finish_code_expansion(n, *code, &form.name);
        }
        let mut captures: SmallVec<[(IdentifierId, NodeId); 4]> = SmallVec::new();
        let cap_names = form.items.iter().filter_map(|item| match item {
            crate::syntax::forms::Item::Cap(name, _) => Some(name.as_str()),
            _ => None,
        });
        for (cap_name, cap_node) in cap_names.zip(self.tree.nodes(n)) {
            let id = self.s.stores.identifiers().intern(cap_name);
            captures.push((id, cap_node));
        }
        let (res, problems, emitted) = {
            let mut folder = Folder::with_caches(self.s, self.stages, self.caches);
            folder.generic = self.instance.is_none();
            let res = folder.eval_syntax_form(self.walk.file, n, src_file, body_node, &captures);
            (res, folder.problems, folder.emitted_diags)
        };
        match res {
            Ok(code) => {
                self.drain_emitted_diags(n, emitted);
                self.walk.evaluated_code.insert(n, CtValue::Code(Box::new(code.clone())));
                self.finish_code_expansion(n, code, &form.name)
            }
            Err(Stop::Wait(k)) => Visit::Wait(k),
            Err(Stop::Generic) if self.instance.is_none() => Visit::Done(self.unit()),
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
        if let Some(cached) = self.walk.evaluated_code.get(&n).cloned() {
            return match cached {
                CtValue::Code(code) => self.finish_code_expansion(n, *code, "#insert"),
                val @ CtValue::Int(_) => self.spliced_number(n, val),
                val => match self.ct_value_type(&val) {
                    Ok(ty) => {
                        self.side.set_expansion(n, ExpandedCode::Const(val));
                        Visit::Done(ty)
                    }
                    Err(v) => v,
                },
            };
        }
        let expr = self.tree.child(n, 0);
        self.ensure_base_env();
        let env = self.env();
        let (res, problems, emitted, mut folded_ty) = {
            let mut folder = Folder::with_caches(self.s, self.stages, self.caches);
            folder.generic = self.instance.is_none();
            let res = folder.fold(&env, expr);
            (res, folder.problems, folder.emitted_diags, folder.last_expr_ty)
        };
        let res = match res {
            Err(Stop::Failed) => match self.try_eval_ct_on_vm(expr, &problems) {
                Ok(Some((v, ty))) => {
                    if ty.is_some() {
                        folded_ty = ty;
                    }
                    Ok(v)
                }
                Ok(None) => Err(Stop::Failed),
                Err(key) => Err(Stop::Wait(key)),
            },
            other => other,
        };
        match res {
            Ok(CtValue::Code(code)) => {
                self.drain_emitted_diags(n, emitted);
                self.walk.evaluated_code.insert(n, CtValue::Code(code.clone()));
                self.finish_code_expansion(n, *code, "#insert")
            }
            Ok(val) => {
                self.drain_emitted_diags(n, emitted);
                self.walk.evaluated_code.insert(n, val.clone());
                if matches!(val, CtValue::Int(_)) {
                    return self.spliced_number(n, val);
                }
                // a struct's value doesn't say its struct: what was folded does (`v.rawValue(E)`)
                if matches!(val, CtValue::Record(_))
                    && let Some(ty) = folded_ty
                    && matches!(self.s.types.get(ty), Type::Nominal { .. })
                {
                    self.side.set_expansion(n, ExpandedCode::Const(val));
                    return Visit::Done(ty);
                }
                match self.ct_value_type(&val) {
                    Ok(ty) => {
                        // a key path spliced in is known to what lowers `extract` and the like
                        if let CtValue::KeyPath(kp) = &val {
                            self.side.set_keypath(n, (**kp).clone());
                        }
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

    /// A spliced integer is a literal: it takes the type of what reads it, as the number written there would.
    fn spliced_number(&mut self, n: NodeId, val: CtValue) -> Visit {
        self.side.set_expansion(n, ExpandedCode::Const(val));
        Visit::Soft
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
        let Some(quote_scope) = self.s.sources.get(quote_file).lookup_scope() else {
            return Err(Visit::Wait(self.declared_key(quote_file)));
        };
        // the types the caller's typed arguments have: a sibling with no type of its own (`.some(3)` beside an
        // `Option(i32)`, as `assert(o == .some(3))` splices them) takes the first that fits it
        let mut sibling_tys: SmallVec<[TypeId; 4]> = SmallVec::new();
        for (_, ct_val, _) in raw_splices {
            if let CtValue::Code(code) = ct_val
                && let CtCode::Node { file, node } = code.as_ref()
                && *file == self.walk.file
                && let node = self.forwarded_node(*node)
                && let Ok(Val::Typed(t)) = self.value(node)
                && !sibling_tys.contains(&t)
            {
                sibling_tys.push(t);
            }
        }
        let mut checked_splices = Vec::with_capacity(raw_splices.len());
        for (ins, ct_val, hint_ty) in raw_splices {
            let splice = self.resolve_splice(call_node, ct_val, *hint_ty, &sibling_tys, macro_name)?;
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
        quote_walk.active_from_block = self.walk.active_from_block;

        let has_builtin = quote_scope.has_builtin();
        let is_synthetic_code = self.s.sources.get(quote_file).module.starts_with("<code_parse_");
        let callsite_scope = if is_synthetic_code {
            self.callsite_scope.or_else(|| {
                let lo = first(self.tree, call_node).index();
                let hi = call_node.index();
                let scope_node = (lo..=hi)
                    .map(|i| NodeId::new(i as i32))
                    .find(|&nid| self.tree.scope_of(nid).is_some())?;
                Some(super::CallsiteScope {
                    tree: self.tree,
                    side: &*self.side,
                    call_node: scope_node,
                    param_nodes: &self.param_nodes,
                })
            })
        } else {
            None
        };
        let quote_id = {
            static NEXT_QUOTE_ID: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(1);
            NEXT_QUOTE_ID.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
        };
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
                quote_id,
                outer_sides: SmallVec::new(),
                ct_locals: &[],
                callsite_scope,
            };
            let mut keys = Walk::resume(&mut sub);
            if keys.is_empty() {
                let tail = if quote_tree.kind(quote_body) == K::Block {
                    quote_tree
                        .nodes(quote_body)
                        .last()
                        .filter(|&last| is_value_stmt(quote_tree.kind(last)))
                } else {
                    Some(quote_body)
                };
                if let Some(tail) = tail
                    && (sub.side.state(tail) == NodeState::Soft
                        || matches!(quote_tree.kind(tail), K::Name | K::Paren))
                {
                    match sub.value(tail).and_then(|v| sub.settle(tail, v)) {
                        Ok(t) => sub.side.set(tail, NodeState::Done, Some(t)),
                        Err(Visit::Wait(k)) => keys.push(k),
                        Err(_) => {}
                    }
                }
            }
            keys
        };
        let foreign = std::mem::take(&mut quote_walk.foreign);
        let problems = std::mem::take(&mut quote_walk.problems);
        let written = std::mem::take(&mut quote_walk.written_inserts);
        self.caches.quote_walk = Some(quote_walk);
        if !keys.is_empty() {
            return Err(Visit::Wait(keys[0]));
        }
        if !foreign.is_empty() {
            self.walk.foreign.extend(foreign);
        }
        for node in written {
            self.place(node)?;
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

        let (effects, value) = self.splice_effects(quote_tree, quote_tokens, &quote_side, quote_body, &checked_splices);
        Ok(CheckedQuote {
            effects,
            value,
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

    /// What the checked quote at `body` does with the caller's expressions it inserts, and which of them it gives.
    fn splice_effects(
        &self,
        tree: &Tree,
        tokens: &Tokens,
        side: &Side,
        body: NodeId,
        splices: &[(NodeId, SpliceValue)],
    ) -> (Box<[SpliceEffect]>, Option<NodeId>) {
        let at = |n: NodeId| splices.binary_search_by_key(&n, |&(k, _)| k).ok().map(|i| &splices[i].1);
        // the `#insert` at `n`, seen through brackets and markers
        let insert = |mut n: NodeId| {
            while matches!(tree.kind(n), K::Paren | K::WithMode) {
                n = tree.child(n, 0);
            }
            (tree.kind(n) == K::Insert).then_some(n)
        };
        let start = first(tree, body).index();
        let mut moved = SmallVec::<[NodeId; 4]>::new();
        let mut written = SmallVec::<[NodeId; 2]>::new();
        // inserts that a macro call inside the quote takes: what it does with them is what its own quote does
        let mut forwarded = SmallVec::<[NodeId; 2]>::new();
        let mut loops = SmallVec::<[(usize, usize); 2]>::new();
        let nodes = || (start..=body.index()).map(|i| NodeId::new(i as i32)).filter(|&n| side.contains(n));
        for n in nodes() {
            let mut moves = |e: NodeId| moved.extend(insert(e));
            match tree.kind(n) {
                K::Var => moves(tree.child(n, 3)),
                K::Return => moves(tree.return_parts(n).1),
                K::Yield => moves(tree.yield_value(n)),
                K::Break => moves(tree.child(n, 1)),
                K::Tuple | K::Array => tree.nodes(n).for_each(moves),
                K::FieldInit => moves(tree.child(n, 1)),
                K::WithMode if tree.token(n).is_some_and(|t| tokens.get_identifier(t) == self.s.common.move_) => {
                    moves(tree.child(n, 0))
                }
                K::WithMode if tree.token(n).is_some_and(|t| tokens.get_identifier(t) == self.s.common.out) => {
                    written.extend(insert(tree.child(n, 0)))
                }
                K::Assign => {
                    moves(tree.child(n, 1));
                    written.extend(insert(tree.child(n, 0)));
                }
                K::Form
                    if matches!(tree.builtin_form(n), Some(BuiltinForm::For | BuiltinForm::While | BuiltinForm::Loop)) =>
                {
                    loops.push((first(tree, n).index(), n.index()));
                }
                K::Call => {
                    if let Some(ExpandedCode::Quote(_)) = side.expansion(n) {
                        forwarded.extend(tree.nodes(n).skip(1).filter_map(insert));
                        continue;
                    }
                    let callee = tree.child(n, 0);
                    let res = match side.res(n) {
                        Resolution::None if side.contains(callee) => side.res(callee),
                        r => r,
                    };
                    let header = match res {
                        Resolution::Entity(f) => self.s.entities.header(f),
                        _ => None,
                    };
                    let Some(Header::Function(h)) = header else {
                        // a variant or a constructor takes what it is given
                        if tree.kind(callee) == K::ImplicitMember || matches!(res, Resolution::Entity(_)) {
                            tree.nodes(n).skip(1).for_each(moves);
                        }
                        continue;
                    };
                    let mut next = 0;
                    if tree.kind(callee) == K::Member && h.params.first().is_some_and(|p| p.name == self.s.common.self_) {
                        if h.params[0].mode == Mode::Move {
                            moves(tree.child(callee, 0));
                        }
                        next = 1;
                    }
                    for a in tree.nodes(n).skip(1) {
                        let (param, value) = if tree.kind(a) == K::NamedArg {
                            let name = tree.token(tree.child(a, 0)).map(|t| tokens.get_identifier(t));
                            (h.params.iter().find(|p| Some(p.name) == name), tree.child(a, 1))
                        } else {
                            next += 1;
                            (h.params.get(next - 1), a)
                        };
                        if param.is_some_and(|p| p.mode == Mode::Move) {
                            moves(value);
                        }
                    }
                }
                _ => {}
            }
        }
        let mut effects = Vec::new();
        for n in nodes() {
            let looped = loops.iter().any(|&(lo, hi)| lo <= n.index() && n.index() <= hi);
            match tree.kind(n) {
                K::Insert if !forwarded.contains(&n) => match at(n) {
                    Some(&SpliceValue::CallerNode { node, .. }) => {
                        let usage = if moved.contains(&n) {
                            SpliceUse::Move
                        } else if written.contains(&n) {
                            SpliceUse::Write
                        } else {
                            SpliceUse::Read
                        };
                        effects.push(SpliceEffect { node, usage, looped });
                    }
                    Some(SpliceValue::Nested(q)) => {
                        effects.extend(q.effects.iter().map(|e| SpliceEffect { looped: e.looped || looped, ..*e }));
                    }
                    _ => {}
                },
                K::Call => {
                    let Some(ExpandedCode::Quote(q)) = side.expansion(n) else { continue };
                    for e in q.effects.iter() {
                        // the inner macro's caller is this quote: what it names here is an insert of ours, or our own
                        let Some(SpliceValue::CallerNode { node, .. }) = insert(e.node).and_then(at) else { continue };
                        effects.push(SpliceEffect { node: *node, usage: e.usage, looped: e.looped || looped });
                    }
                }
                _ => {}
            }
        }
        let value = if tree.kind(body) == K::Block { tree.nodes(body).last() } else { Some(body) };
        let value = value.and_then(|v| match insert(v).and_then(at) {
            Some(SpliceValue::CallerNode { node, .. }) => Some(*node),
            Some(SpliceValue::Nested(q)) => q.value,
            _ => match side.contains(v).then(|| side.expansion(v)).flatten() {
                Some(ExpandedCode::Quote(q)) => {
                    q.value.and_then(|inner| match insert(inner).and_then(at) {
                        Some(SpliceValue::CallerNode { node, .. }) => Some(*node),
                        _ => None,
                    })
                }
                _ => None,
            },
        });
        (effects.into_boxed_slice(), value)
    }

    /// Evaluates `#match scrutinee { arms... }` at compile time, checking only the first matching arm
    /// with its pattern bindings injected as compile-time constants (`ExpandedCode::Unrolled`).
    pub(super) fn check_ct_match(&mut self, n: NodeId, scrutinee_node: NodeId, arms_node: NodeId) -> Visit {
        self.ensure_base_env();
        let env = self.env();
        let generic = self.instance.is_none()
            && (self.header.has_generic_params
                || self.extension.is_some_and(|x| {
                    matches!(self.s.entities.header(x), Some(crate::types::header::Header::Extension { binders, .. }) if !binders.is_empty())
                }));
        let (scrutinee_res, scrutinee_problems, emitted) = {
            let mut folder = Folder::with_caches(self.s, self.stages, self.caches);
            folder.generic = self.instance.is_none();
            let res = folder.fold(&env, scrutinee_node);
            (res, folder.problems, folder.emitted_diags)
        };
        let scrutinee_res = match scrutinee_res {
            Err(Stop::Failed) if !generic => match self.try_eval_ct_on_vm(scrutinee_node, &scrutinee_problems) {
                Ok(Some((v, _))) => Ok(v),
                Ok(None) => Err(Stop::Failed),
                Err(key) => Err(Stop::Wait(key)),
            },
            other => other,
        };
        if !matches!(scrutinee_res, Err(Stop::Wait(_))) {
            self.drain_emitted_diags(scrutinee_node, emitted);
        }
        let scrutinee = match scrutinee_res {
            Ok(v) => v,
            Err(Stop::Wait(k)) => return Visit::Wait(k),
            Err(Stop::Generic | Stop::Failed) if generic => return Visit::Soft,
            Err(_) => {
                return self.report(
                    scrutinee_node,
                    Problem::Arguments("`#match` scrutinee must be known at compile time".into()),
                );
            }
        };
        if matches!(scrutinee, CtValue::Param { .. }) {
            return if generic {
                Visit::Soft
            } else {
                self.report(
                    scrutinee_node,
                    Problem::Arguments("`#match` scrutinee must be known at compile time".into()),
                )
            };
        }
        let arms: SmallVec<[NodeId; 8]> = self.tree.nodes(arms_node).collect();
        for arm in arms {
            let pat = self.tree.child(arm, 0);
            let guard = self.tree.child(arm, 1);
            let body = self.tree.child(arm, 2);
            let mut arm_env = env.clone();
            let mark = arm_env.vars.len();
            let (matched_res, guard_res, emitted_arm) = {
                let mut folder = Folder::with_caches(self.s, self.stages, self.caches);
                folder.generic = self.instance.is_none();
                let m = folder.match_ct_pattern(&mut arm_env, pat, &scrutinee);
                let g = match &m {
                    Ok(true) if self.tree.kind(guard) != K::None => Some(folder.fold(&arm_env, guard)),
                    _ => None,
                };
                (m, g, folder.emitted_diags)
            };
            if !matches!(matched_res, Err(Stop::Wait(_))) && !matches!(guard_res, Some(Err(Stop::Wait(_)))) {
                self.drain_emitted_diags(arm, emitted_arm);
            }
            let matched = match matched_res {
                Ok(b) => b,
                Err(Stop::Wait(k)) => return Visit::Wait(k),
                Err(Stop::Generic | Stop::Failed) if generic => return Visit::Soft,
                Err(_) => false,
            };
            if !matched {
                continue;
            }
            if let Some(gr) = guard_res {
                match gr {
                    Ok(CtValue::Bool(true)) => {}
                    Ok(CtValue::Bool(false)) => continue,
                    Err(Stop::Wait(k)) => return Visit::Wait(k),
                    Err(Stop::Generic | Stop::Failed) if generic => return Visit::Soft,
                    _ => {
                        return self.report(
                            guard,
                            Problem::Arguments("`#match` guard must evaluate to a compile-time `bool`".into()),
                        );
                    }
                }
            }
            let mut bindings: SmallVec<[(IdentifierId, CtValue, TypeId); 4]> = SmallVec::new();
            for (bname, bval) in &arm_env.vars[mark..] {
                let bty = match arm_env.var_types.iter().rev().find(|&&(k, _)| k == *bname) {
                    Some(&(_, t)) => t,
                    None => match self.ct_value_type(bval) {
                        Ok(t) => t,
                        Err(v) => return v,
                    },
                };
                bindings.push((*bname, bval.clone(), bty));
            }
            match self.check_unrolled_body(body, &bindings, self.walk.in_ct_for) {
                Ok((checked, exit)) => {
                    if let Some(ex) = exit {
                        self.walk.ct_loop_exit = Some(ex);
                        let root = NodeId::new(self.walk.end as i32);
                        self.cut_enclosing_ct_blocks(n, root);
                    }
                    let ty = checked.result_ty;
                    self.side.set_expansion(n, ExpandedCode::Unrolled(Box::new([checked])));
                    return Visit::Done(ty);
                }
                Err(v) => return v,
            }
        }
        self.report(n, Problem::Arguments("no arm of `#match` matched this compile-time value".into()))
    }

    /// Evaluates `#for p in it { body }` at compile time, unrolling `body` once per element with `p`
    /// bound to each compile-time element (`ExpandedCode::Unrolled`).
    pub(super) fn check_ct_for(&mut self, n: NodeId, clauses_node: NodeId, body: NodeId) -> Visit {
        let generic = self.instance.is_none()
            && (self.header.has_generic_params
                || self.extension.is_some_and(|x| {
                    matches!(self.s.entities.header(x), Some(crate::types::header::Header::Extension { binders, .. }) if !binders.is_empty())
                }));
        let clauses: SmallVec<[NodeId; 2]> = self.tree.nodes(clauses_node).collect();
        if clauses.len() != 1 {
            return self.report(n, Problem::Arguments("`#for` expects a single `pat in iterable` clause".into()));
        }
        let parts: SmallVec<[NodeId; 2]> = self.tree.nodes(clauses[0]).collect();
        if parts.len() < 2 {
            return Visit::Error;
        }
        let (pat, iter_node) = (parts[0], parts[1]);
        self.ensure_base_env();
        let env = self.env();
        let (elems_res, problems, emitted) = {
            let mut folder = Folder::with_caches(self.s, self.stages, self.caches);
            folder.generic = self.instance.is_none();
            let res = folder.fold_ct_iter(&env, iter_node);
            (res, folder.problems, folder.emitted_diags)
        };
        let elems_res = match elems_res {
            Err(Stop::Failed) if !generic => match self.try_eval_ct_on_vm(iter_node, &problems) {
                Ok(Some((v, _))) => match crate::comptime::code::ct_iter_elements(self.s, &v) {
                    Some(items) => Ok(items),
                    None => Err(Stop::Failed),
                },
                Ok(None) => Err(Stop::Failed),
                Err(key) => Err(Stop::Wait(key)),
            },
            other => other,
        };
        if !matches!(elems_res, Err(Stop::Wait(_))) {
            self.drain_emitted_diags(iter_node, emitted);
        }
        let elems = match elems_res {
            Ok(v) => v,
            Err(Stop::Wait(k)) => return Visit::Wait(k),
            Err(Stop::Generic | Stop::Failed) if generic => return Visit::Done(self.unit()),
            Err(_) => return self.report_fold_errors(iter_node, problems),
        };
        let start = first(self.tree, body).index();
        if self.reads_untyped_local(body, start) {
            return Visit::Blocked;
        }
        // Fast path for the common `#for m in ...` (`K::PatBind`) and `#for _ in ...` (`K::PatWildcard`) patterns:
        // avoids cloning `env` and constructing a `Folder` on every iteration.
        let simple_bind = match self.tree.kind(pat) {
            K::Wildcard => Some(None),
            K::PatBind => {
                let name_node = self.tree.child(pat, 1);
                self.tree.token(name_node).map(|tok| {
                    let id = self.tokens.get_identifier(tok);
                    (id != self.s.common.wildcard).then_some(id)
                })
            }
            _ => None,
        };
        let mut env = env;
        let mut unrolled = Vec::with_capacity(elems.len());
        let mut reuse_side: Option<Side> = None;
        let mut cached_record_ty: Option<TypeId> = None;
        let mut bindings: SmallVec<[(IdentifierId, CtValue, TypeId); 4]> = SmallVec::new();
        // Memoize checked arms by exact comptime bindings (e.g. `#for _ in v.variants` checks once
        // and shares `Arc<Side>` across all remaining iterations).
        type ArmKey = SmallVec<[(IdentifierId, CtValue, TypeId); 4]>;
        type ArmCacheVal = (Option<UnrolledArm>, Option<super::CtLoopExit>);
        let mut arm_cache: FastMap<ArmKey, ArmCacheVal> = FastMap::default();
        for elem in elems {
            bindings.clear();
            if let Some(opt_id) = simple_bind {
                if let Some(id) = opt_id {
                    let bty = if matches!(&elem, CtValue::Record(_))
                        && let Some(ty) = cached_record_ty
                    {
                        ty
                    } else {
                        let ty = match self.ct_value_type(&elem) {
                            Ok(t) => t,
                            Err(v) => return v,
                        };
                        if matches!(&elem, CtValue::Record(_)) {
                            cached_record_ty = Some(ty);
                        }
                        ty
                    };
                    bindings.push((id, elem, bty));
                }
            } else {
                let var_mark = env.vars.len();
                let ty_mark = env.var_types.len();
                let matched = {
                    let mut folder = Folder::with_caches(self.s, self.stages, self.caches);
                    folder.generic = self.instance.is_none();
                    folder.match_ct_pattern(&mut env, pat, &elem)
                };
                match matched {
                    Ok(true) => {}
                    Ok(false) => {
                        env.vars.truncate(var_mark);
                        env.var_types.truncate(ty_mark);
                        continue;
                    }
                    Err(Stop::Wait(k)) => return Visit::Wait(k),
                    Err(Stop::Generic | Stop::Failed) if generic => return Visit::Done(self.unit()),
                    Err(_) => return Visit::Error,
                }
                for (bname, bval) in &env.vars[var_mark..] {
                    let bty = match env.var_types[ty_mark..].iter().rev().find(|&&(k, _)| k == *bname) {
                        Some(&(_, t)) => t,
                        None => match self.ct_value_type(bval) {
                            Ok(t) => t,
                            Err(v) => return v,
                        },
                    };
                    bindings.push((*bname, bval.clone(), bty));
                }
                env.vars.truncate(var_mark);
                env.var_types.truncate(ty_mark);
            }
            if let Some((cached_arm, exit)) = arm_cache.get(&bindings) {
                if let Some(arm) = cached_arm {
                    unrolled.push(arm.clone());
                }
                if *exit == Some(super::CtLoopExit::Break) {
                    break;
                }
                continue;
            }
            match self.check_unrolled_body_with_side(body, &bindings, true, true, &mut reuse_side) {
                Ok((checked, exit)) => {
                    if is_empty_unrolled_arm(self.tree, &checked.side, checked.body) {
                        // Iteration produced no runtime code (e.g. skipped immediately via `#continue`):
                        // drop the arm and recycle its `Side` buffer for the next iteration.
                        arm_cache.insert(bindings.clone(), (None, exit));
                        reuse_side = Arc::try_unwrap(checked.side).ok();
                    } else {
                        if !side_has_quote(&checked.side) {
                            arm_cache.insert(bindings.clone(), (Some(checked.clone()), exit));
                        }
                        unrolled.push(checked);
                    }
                    if exit == Some(super::CtLoopExit::Break) {
                        break;
                    }
                }
                Err(v) => return v,
            }
        }
        self.side.set_expansion(n, ExpandedCode::Unrolled(unrolled.into_boxed_slice()));
        Visit::Done(self.unit())
    }

    /// Evaluates `pat :: expr else { ... }` at compile time.
    ///
    /// When `pat` matches the folded value of `expr`, binds the pattern's variables as compile-time constants
    /// and skips the `else` block. When it does not match, checks/emits only the `else` block and skips
    /// all subsequent statements in the enclosing block.
    pub(super) fn check_const_else(&mut self, n: NodeId) -> Visit {
        let pat = self.tree.child(n, 0);
        let expr_node = self.tree.child(n, 1);
        let else_block = self.tree.child(n, 2);
        let enclosing_block = self.parent(n);
        let generic = self.instance.is_none()
            && (self.header.has_generic_params
                || self.extension.is_some_and(|x| {
                    matches!(self.s.entities.header(x), Some(crate::types::header::Header::Extension { binders, .. }) if !binders.is_empty())
                }));
        let mut env = self.env();
        let (val_res, val_problems, emitted, escape) = {
            let mut folder = Folder::with_caches(self.s, self.stages, self.caches);
            folder.generic = generic;
            folder.allow_ct_escape = true;
            let res = folder.fold(&env, expr_node);
            (res, folder.problems, folder.emitted_diags, folder.ct_escape)
        };
        let val_res = match val_res {
            Err(Stop::Failed) if !generic => match self.try_eval_ct_on_vm(expr_node, &val_problems) {
                Ok(Some((v, _))) => Ok(v),
                Ok(None) => Err(Stop::Failed),
                Err(key) => Err(Stop::Wait(key)),
            },
            other => other,
        };
        if !matches!(val_res, Err(Stop::Wait(_))) {
            self.drain_emitted_diags(expr_node, emitted);
        }
        if let Some(esc) = escape {
            return self.finish_ct_escape(n, enclosing_block, esc);
        }
        let val = match val_res {
            Ok(v) => v,
            Err(Stop::Wait(k)) => return Visit::Wait(k),
            Err(Stop::Generic | Stop::Failed) if generic => {
                if let Some(blk) = enclosing_block
                    && self.tree.kind(blk) == K::Block
                {
                    self.cut_enclosing_ct_blocks(n, blk);
                }
                return Visit::Done(self.unit());
            }
            Err(_) => {
                return self.report(
                    expr_node,
                    Problem::Arguments("`pat :: expr else { ... }` value must be known at compile time".into()),
                );
            }
        };
        if matches!(val, CtValue::Param { .. }) {
            if generic {
                if let Some(blk) = enclosing_block
                    && self.tree.kind(blk) == K::Block
                {
                    self.cut_enclosing_ct_blocks(n, blk);
                }
                return Visit::Done(self.unit());
            }
            return self.report(
                expr_node,
                Problem::Arguments("`pat :: expr else { ... }` value must be known at compile time".into()),
            );
        }
        let mark = env.vars.len();
        let (matched_res, emitted_pat) = {
            let mut folder = Folder::with_caches(self.s, self.stages, self.caches);
            folder.generic = self.instance.is_none();
            let m = folder.match_ct_pattern(&mut env, pat, &val);
            (m, folder.emitted_diags)
        };
        if !matches!(matched_res, Err(Stop::Wait(_))) {
            self.drain_emitted_diags(pat, emitted_pat);
        }
        let matched = match matched_res {
            Ok(b) => b,
            Err(Stop::Wait(k)) => return Visit::Wait(k),
            Err(Stop::Generic | Stop::Failed) if generic => {
                if let Some(blk) = enclosing_block
                    && self.tree.kind(blk) == K::Block
                {
                    self.cut_enclosing_ct_blocks(n, blk);
                }
                return Visit::Done(self.unit());
            }
            Err(_) => false,
        };
        if matched {
            for (bname, bval) in &env.vars[mark..] {
                let bty = match env.var_types.iter().rev().find(|&&(k, _)| k == *bname) {
                    Some(&(_, t)) => t,
                    None => match self.ct_value_type(bval) {
                        Ok(t) => t,
                        Err(v) => return v,
                    },
                };
                self.walk.local_consts.push((*bname, bval.clone(), bty));
            }
            for j in first(self.tree, pat).index()..=pat.index() {
                let m = NodeId::new(j as i32);
                if self.tree.kind(m) == K::PatBind {
                    self.walk.ct_const_decls.insert(m);
                }
            }
            self.side.set_expansion(n, ExpandedCode::Empty);
            return Visit::Done(self.unit());
        }
        match self.check_unrolled_body(else_block, &[], self.walk.in_ct_for) {
            Ok((checked, exit)) => {
                if let Some(ex) = exit {
                    self.walk.ct_loop_exit = Some(ex);
                }
                self.side.set_expansion(n, ExpandedCode::Unrolled(Box::new([checked])));
                if let Some(blk) = enclosing_block
                    && self.tree.kind(blk) == K::Block
                {
                    self.cut_enclosing_ct_blocks(n, blk);
                }
                Visit::Done(self.unit())
            }
            Err(v) => v,
        }
    }

    /// Emits a comptime escape block (e.g. a diverging `?? { return ... }` / `?? { |e| ... }` fallback)
    /// and truncates all subsequent statements in the enclosing block.
    fn finish_ct_escape(
        &mut self,
        n: NodeId,
        enclosing_block: Option<NodeId>,
        esc: crate::comptime::fold::CtEscape,
    ) -> Visit {
        let mut bindings: SmallVec<[(IdentifierId, CtValue, TypeId); 2]> = SmallVec::new();
        for (id, val) in esc.bindings {
            let ty = match self.ct_value_type(&val) {
                Ok(t) => t,
                Err(v) => return v,
            };
            bindings.push((id, val, ty));
        }
        match self.check_unrolled_body(esc.body, &bindings, self.walk.in_ct_for) {
            Ok((checked, exit)) => {
                if let Some(ex) = exit {
                    self.walk.ct_loop_exit = Some(ex);
                }
                self.side.set_expansion(n, ExpandedCode::Unrolled(Box::new([checked])));
                if let Some(blk) = enclosing_block
                    && self.tree.kind(blk) == K::Block
                {
                    self.cut_enclosing_ct_blocks(n, blk);
                }
                Visit::Done(self.unit())
            }
            Err(v) => v,
        }
    }

    /// Evaluates any local `name :: expr` (or `_ :: expr`) at compile time.
    ///
    /// Everything on the right of `::` must fold at compile time (including arbitrary `??` unwraps,
    /// comptime calls, reflection, types, and constants). If evaluation triggers a diverging escape
    /// block (`expr ?? { return ... }`), emits only that block and truncates the enclosing block;
    /// if evaluation is not possible at compile time, reports an error.
    pub(super) fn check_ct_const(
        &mut self,
        n: NodeId,
        name_node: NodeId,
        written_ty: Option<TypeId>,
        value: NodeId,
    ) -> Visit {
        let enclosing_block = self.parent(n);
        let generic = self.instance.is_none()
            && (self.header.has_generic_params
                || self.extension.is_some_and(|x| {
                    matches!(self.s.entities.header(x), Some(crate::types::header::Header::Extension { binders, .. }) if !binders.is_empty())
                }));
        self.ensure_base_env();
        let mut env = self.env();
        if let Err(v) = self.bind_local_vars_for_type_query(&mut env, value) {
            return v;
        }
        let (val_res, problems, emitted, mut folded_ty, escape) = {
            let mut folder = Folder::with_caches(self.s, self.stages, self.caches);
            folder.generic = generic;
            folder.allow_ct_escape = true;
            let res = match written_ty {
                Some(ty) => folder.fold_expected(&env, value, Some(ty)),
                None => folder.fold_constant(&env, value),
            };
            (res, folder.problems, folder.emitted_diags, folder.last_expr_ty, folder.ct_escape)
        };
        if !matches!(val_res, Err(Stop::Wait(_))) {
            self.drain_emitted_diags(value, emitted);
        }
        if let Some(esc) = escape {
            return self.finish_ct_escape(n, enclosing_block, esc);
        }
        let ct_val = match val_res {
            Ok(v) => v,
            Err(Stop::Wait(k)) => return Visit::Wait(k),
            Err(Stop::Generic) if generic => {
                if let Some(blk) = enclosing_block
                    && self.tree.kind(blk) == K::Block
                {
                    self.cut_enclosing_ct_blocks(n, blk);
                }
                return Visit::Done(self.unit());
            }
            Err(_)
                if generic
                    && !problems.is_empty()
                    && problems
                        .iter()
                        .all(|p| matches!(p.problem, crate::comptime::fold::Problem::NeedsVm))
                    && !self.expr_refs_enclosing_local_or_run_param(value) =>
            {
                if let Some(blk) = enclosing_block
                    && self.tree.kind(blk) == K::Block
                {
                    self.cut_enclosing_ct_blocks(n, blk);
                }
                return Visit::Done(self.unit());
            }
            Err(_) => {
                if !generic {
                    match self.try_eval_ct_on_vm(value, &problems) {
                        Err(key) => return Visit::Wait(key),
                        Ok(Some((v, ty))) => {
                            if ty.is_some() {
                                folded_ty = ty;
                            }
                            v
                        }
                        Ok(None) => {
                            if !problems.is_empty() {
                                return self.report_fold_errors(value, problems);
                            }
                            return self.report(
                                value,
                                Problem::Arguments(
                                    "constant declaration `::` requires a compile-time value (use `:=` for a runtime binding)"
                                        .into(),
                                ),
                            );
                        }
                    }
                } else if !problems.is_empty() {
                    return self.report_fold_errors(value, problems);
                } else {
                    return self.report(
                        value,
                        Problem::Arguments(
                            "constant declaration `::` requires a compile-time value (use `:=` for a runtime binding)"
                                .into(),
                        ),
                    );
                }
            }
        };
        if matches!(ct_val, CtValue::Param { .. }) && generic {
            if let Some(blk) = enclosing_block
                && self.tree.kind(blk) == K::Block
            {
                self.cut_enclosing_ct_blocks(n, blk);
            }
            return Visit::Done(self.unit());
        }
        let resolved = if let Some(ty) = written_ty {
            ty
        } else if matches!(ct_val, CtValue::Type(_)) {
            self.s.types.type_type()
        } else if let Some(ty) = folded_ty
            && ty != self.unit()
        {
            ty
        } else {
            match self.ct_value_type(&ct_val) {
                Ok(t) => t,
                Err(v) => return v,
            }
        };
        if self.tree.kind(name_node) == K::Name
            && let Some(tok) = self.tree.token(name_node)
        {
            let name_id = self.tokens.get_identifier(tok);
            if name_id != self.s.common.wildcard {
                self.walk.local_consts.push((name_id, ct_val, resolved));
                self.walk.ct_const_decls.insert(n);
            }
        }
        self.side.set_expansion(n, ExpandedCode::Empty);
        Visit::Done(resolved)
    }

    /// Evaluates a compile-time expression inside a checked body on the DIL VM when `Folder` returned
    /// only `Problem::NeedsVm` and `expr` does not reference enclosing runtime locals/parameters.
    pub(super) fn try_eval_ct_on_vm(
        &mut self,
        mut expr: NodeId,
        problems: &[crate::comptime::fold::Located],
    ) -> Result<Option<(CtValue, Option<TypeId>)>, crate::units::Key> {
        while self.tree.kind(expr) == K::Paren {
            expr = self.tree.child(expr, 0);
        }
        let in_core = self.s.workspace.core == Some(self.s.sources.get(self.walk.file).package);
        if in_core
            || problems.is_empty()
            || !problems
                .iter()
                .all(|p| matches!(p.problem, crate::comptime::fold::Problem::NeedsVm))
            || self.expr_refs_enclosing_local_or_run_param(expr)
        {
            return Ok(None);
        }
        let of = self.instance.clone().unwrap_or_else(|| {
            std::sync::Arc::new(crate::units::entity::InstanceOf {
                f: self.me,
                binders: Box::new([]),
                const_binders: Box::new([]),
                ext: Box::new([]),
                run: None,
            })
        });
        let cid = self.s.entities.get_or_create_run_instance(self.stages, &of, expr);
        self.s.entities.mark_implicit_comptime(cid);
        match self.stages.check_stage(
            crate::units::UnitId::Entity(cid),
            crate::units::EntityStage::Runnable,
        ) {
            Err(Some(key)) => Err(key),
            Ok(()) => {
                if let Some(v) = self.s.comptime.get(&cid) {
                    let ty = self
                        .s
                        .instance_sides
                        .get(&cid)
                        .and_then(|side| side.ty(expr));
                    Ok(Some((v.clone(), ty)))
                } else {
                    Ok(None)
                }
            }
            Err(None) => Ok(None),
        }
    }

    /// Whether `expr` references a local variable declared outside `expr` (in this function) or a runtime
    /// (`ParamKind::Run`) parameter of the enclosing function.
    fn expr_refs_enclosing_local_or_run_param(&self, expr: NodeId) -> bool {
        let t = self.tree;
        let start = super::first(t, expr).index();
        (start..=expr.index()).map(|i| NodeId::new(i as i32)).any(|node| {
            if t.kind(node) != K::Name {
                return false;
            }
            let Some(at) = t.token(node) else {
                return false;
            };
            let id = self.tokens.get_identifier(at);
            if let Some(decl) = t.local(id, node) {
                if decl.index() < start {
                    if t.kind(decl) == K::Param {
                        return self.header.params.iter().any(|p| {
                            p.name == id && matches!(p.kind, crate::types::header::ParamKind::Run)
                        });
                    }
                    return true;
                }
                return false;
            }
            self.header
                .params
                .iter()
                .any(|p| p.name == id && matches!(p.kind, crate::types::header::ParamKind::Run))
        })
    }

    /// Type-checks an in-file CST subtree (`#match` chosen arm or one `#for` iteration) into its own
    /// `Side::slice`, keeping access to enclosing runtime locals, parameters, and compile-time bindings.
    /// Whether `body` (nodes from `start`) reads a local declared before it, in this walk, that has no type yet.
    fn reads_untyped_local(&self, body: NodeId, start: usize) -> bool {
        let t = self.tree;
        (start..=body.index()).map(|i| NodeId::new(i as i32)).any(|n| {
            t.kind(n) == K::Name
                && t.token(n)
                    .and_then(|at| t.local(self.tokens.get_identifier(at), n))
                    .is_some_and(|decl| {
                        (self.walk.start..start).contains(&decl.index())
                            && matches!(self.side.state(decl), NodeState::Deferred | NodeState::Unvisited)
                    })
        })
    }

    fn check_unrolled_body(
        &mut self,
        body: NodeId,
        new_bindings: &[(IdentifierId, CtValue, TypeId)],
        in_ct_for: bool,
    ) -> Result<(UnrolledArm, Option<super::CtLoopExit>), Visit> {
        let mut no_reuse = None;
        self.check_unrolled_body_with_side(body, new_bindings, in_ct_for, false, &mut no_reuse)
    }

    fn check_unrolled_body_with_side(
        &mut self,
        body: NodeId,
        new_bindings: &[(IdentifierId, CtValue, TypeId)],
        in_ct_for: bool,
        skip_untyped_check: bool,
        reuse_side: &mut Option<Side>,
    ) -> Result<(UnrolledArm, Option<super::CtLoopExit>), Visit> {
        let mut all_ct: SmallVec<[(IdentifierId, CtValue, TypeId); 8]> =
            SmallVec::with_capacity(self.ct_locals.len() + new_bindings.len());
        all_ct.extend(self.ct_locals.iter().cloned());
        all_ct.extend(new_bindings.iter().cloned());

        let start = first(self.tree, body).index();
        let end = body.index();
        // The body is checked by a walk of its own, which can't move this one along: a call in it on a local still waiting
        // here would find nothing to wait for and be left unresolved. So the expansion waits.
        if !skip_untyped_check && self.reads_untyped_local(body, start) {
            return Err(Visit::Blocked);
        }
        let len = end - start + 1;
        let mut sub_side = match reuse_side.take() {
            Some(mut s) => {
                s.reset_slice(start, len);
                s
            }
            None => Side::slice(start, len),
        };
        let mut sub_walk = self.caches.quote_walk.take().unwrap_or_else(|| Box::new(Walk::empty()));
        sub_walk.reset_cached(
            self.caches,
            self.walk.file,
            self.tree,
            self.tokens,
            &mut sub_side,
            body,
            self.instance.is_some(),
        );
        sub_walk.local_consts.extend(self.walk.local_consts.iter().cloned());
        sub_walk.ct_const_decls.extend(self.walk.ct_const_decls.iter().copied());
        sub_walk.in_ct_for = in_ct_for;
        sub_walk.base_env = self.walk.base_env.take();

        let keys = {
            let mut outer_sides: SmallVec<[&Side; 2]> = SmallVec::with_capacity(self.outer_sides.len() + 1);
            outer_sides.extend(self.outer_sides.iter().copied());
            outer_sides.push(&*self.side);
            let mut sub = Checker {
                s: self.s,
                stages: self.stages,
                side: &mut sub_side,
                caches: self.caches,
                tree: self.tree,
                tokens: self.tokens,
                header: self.header,
                me: self.me,
                params: self.params,
                param_nodes: self.param_nodes.clone(),
                extension: self.extension,
                instances: self.instances.clone(),
                has_builtin: self.has_builtin,
                instance: self.instance.clone(),
                walk: &mut sub_walk,
                quote_splices: self.quote_splices,
                quote_id: self.quote_id,
                outer_sides,
                ct_locals: &all_ct,
                callsite_scope: self.callsite_scope,
            };
            let mut keys = Walk::resume(&mut sub);
            if keys.is_empty() {
                if self.tree.kind(body) == K::Block {
                    if let Some(last) = self.tree.nodes(body).last()
                        && is_value_stmt(self.tree.kind(last))
                        && sub.side.state(last) == NodeState::Soft
                    {
                        keys.extend(sub.settle_root(last));
                    }
                } else if sub.side.state(body) == NodeState::Soft {
                    keys.extend(sub.settle_root(body));
                }
            }
            keys
        };

        self.walk.base_env = sub_walk.base_env.take();
        let foreign = std::mem::take(&mut sub_walk.foreign);
        let problems = std::mem::take(&mut sub_walk.problems);
        let ct_exit = sub_walk.ct_loop_exit;
        if self.caches.quote_walk.is_none() {
            self.caches.quote_walk = Some(sub_walk);
        }
        if !keys.is_empty() {
            return Err(Visit::Wait(keys[0]));
        }
        if !foreign.is_empty() {
            self.walk.foreign.extend(foreign);
        }
        if !problems.is_empty() {
            self.walk.problems.extend(problems);
            return Err(Visit::Error);
        }
        let result_ty = if self.tree.kind(body) == K::Block {
            match self.tree.nodes(body).last() {
                Some(last) if is_value_stmt(self.tree.kind(last)) => {
                    sub_side.ty(last).unwrap_or_else(|| self.unit())
                }
                _ => self.unit(),
            }
        } else {
            sub_side.ty(body).unwrap_or_else(|| self.unit())
        };
        sub_side.set(body, NodeState::Done, Some(result_ty));
        Ok((
            UnrolledArm {
                body,
                side: Arc::new(sub_side),
                result_ty,
            },
            ct_exit,
        ))
    }

    /// The expression of the macro argument `n`: `move`/`inout` before it says how it is passed where it is inserted.
    fn forwarded_node(&self, n: NodeId) -> NodeId {
        match self.tree.kind(n) {
            K::WithMode
                if self.arg_mode_marker(n).is_some_and(|(m, _)| {
                    matches!(m, super::expr::CallArgMarker::Move | super::expr::CallArgMarker::Inout)
                }) =>
            {
                self.tree.child(n, 0)
            }
            _ => n,
        }
    }

    fn resolve_splice(
        &mut self,
        call_node: NodeId,
        val: &CtValue,
        hint_ty: Option<TypeId>,
        sibling_tys: &[TypeId],
        macro_name: &str,
    ) -> Result<SpliceValue, Visit> {
        match val {
            CtValue::Code(code) => match code.as_ref() {
                CtCode::Empty => Ok(SpliceValue::Empty),
                CtCode::Node { file, node } if *file == self.walk.file => {
                    let node = &self.forwarded_node(*node);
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
                        let v = self.value(*node)?;
                        match v {
                            Val::Variant(_) | Val::Member(_) | Val::Struct(_) => {
                                match sibling_tys.iter().copied().find(|&t| self.fits(v, t)) {
                                    Some(t) => {
                                        self.fit(*node, v, t)?;
                                        t
                                    }
                                    None => self.settle(*node, v)?,
                                }
                            }
                            _ => self.settle(*node, v)?,
                        }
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

    pub(super) fn ct_value_type(&mut self, val: &CtValue) -> Result<TypeId, Visit> {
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
            // a key path made at compile time (`variant.casePath(T)`) has the type its literal `\T.variant` has
            CtValue::KeyPath(kp) => {
                let wk = &self.s.well_known;
                let (entity, args): (Option<EntityId>, [TypeId; 2]) = match &**kp {
                    crate::comptime::value::CtKeyPath::Field { root, value, .. } => (wk.key_path, [*root, *value]),
                    crate::comptime::value::CtKeyPath::Member { root, sig, .. } => (wk.member_path, [*root, *sig]),
                    crate::comptime::value::CtKeyPath::Case { root, payload, .. } => (wk.case_path, [*root, *payload]),
                };
                match entity {
                    Some(entity) => Ok(self.s.types.intern(Type::Nominal {
                        entity,
                        args: Box::new([CtValue::Type(args[0]), CtValue::Type(args[1])]),
                    })),
                    None => Ok(self.unit()),
                }
            }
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
            CtValue::Ptr(crate::comptime::value::CtPtr::Value(inner)) => {
                if let Some(ptr_e) = self.s.well_known.ptr {
                    let pointee = if matches!(**inner, CtValue::Type(_)) {
                        crate::lower::typeinfo::type_info_struct_ty(self.s).unwrap_or_else(|| self.unit())
                    } else {
                        self.ct_value_type(inner)?
                    };
                    return Ok(self.s.types.intern(Type::Nominal {
                        entity: ptr_e,
                        args: Box::new([CtValue::Type(pointee)]),
                    }));
                }
                Ok(self.unit())
            }
            CtValue::Record(fields) => {
                let ids = self.s.stores.identifiers();
                // how the folder writes a `char` (`fold_char_value`)
                if let [(name, CtValue::Int(code))] = &**fields
                    && ids.get(*name) == "raw"
                    && u32::try_from(*code).is_ok_and(|c| char::from_u32(c).is_some())
                    && let Some(e) = self.s.well_known.char_type
                {
                    return Ok(self.s.entities.nominal_type(e, &self.s.types));
                }
                let has = |k: &str| fields.iter().any(|(f, _)| ids.get(*f) == k);
                let rname = if has("isPinned") && has("offset") {
                    Some("Member")
                } else if has("members") && has("isUnion") {
                    Some("RecordInfo")
                } else if has("payload") && has("value") {
                    Some("Variant")
                } else if has("variants") && has("tagBits") {
                    Some("VariantsInfo")
                } else if has("params") && has("isUnsafe") {
                    Some("FunctionInfo")
                } else if has("mode") && has("type") {
                    Some("Param")
                } else if has("elem") && has("len") {
                    Some("ArrayInfo")
                } else if has("lo") && has("hi") {
                    Some("IntRangeInfo")
                } else {
                    None
                };
                if let Some(name) = rname
                    && let Some(ent) = crate::lower::typeinfo::reflection_entity(self.s, name)
                {
                    return Ok(self.s.entities.nominal_type(ent, &self.s.types));
                }
                Ok(self.unit())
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
    !matches!(k, K::Var | K::Const | K::Discard | K::Return | K::Yield | K::Break | K::Continue | K::Assign | K::Labeled | K::Defer)
}

/// Whether an unrolled `#for` body emitted zero runtime statements (for example, an iteration that
/// only evaluated `::` constants and exited via `#continue` / `#break` or an empty `#if` branch).
fn is_empty_unrolled_arm(tree: &crate::syntax::tree::Tree, side: &Side, node: NodeId) -> bool {
    match tree.kind(node) {
        K::None => true,
        K::Block => {
            let limit = side.ct_block_cut(node).map(|c| c + 1);
            for (idx, st) in tree.nodes(node).enumerate() {
                if limit.is_some_and(|l| idx >= l) {
                    break;
                }
                if !is_empty_unrolled_stmt(tree, side, st) {
                    return false;
                }
            }
            true
        }
        _ => is_empty_unrolled_stmt(tree, side, node),
    }
}

fn is_empty_unrolled_stmt(tree: &crate::syntax::tree::Tree, side: &Side, st: NodeId) -> bool {
    if matches!(side.expansion(st), Some(ExpandedCode::Empty)) {
        return true;
    }
    if let Some(ExpandedCode::Unrolled(arms)) = side.expansion(st) {
        return arms.is_empty();
    }
    match tree.kind(st) {
        K::Block => is_empty_unrolled_arm(tree, side, st),
        K::Form => match tree.builtin_form(st) {
            Some(crate::syntax::forms::BuiltinForm::CtContinue | crate::syntax::forms::BuiltinForm::CtBreak) => true,
            Some(crate::syntax::forms::BuiltinForm::CtIf) => {
                let caps: SmallVec<[NodeId; 4]> = tree.nodes(st).collect();
                if caps.len() < 4 {
                    return false;
                }
                if side.known(caps[0]) == Some(true) {
                    return is_empty_unrolled_arm(tree, side, caps[1]);
                }
                if side.known(caps[0]) != Some(false) {
                    return false;
                }
                for arm in tree.nodes(caps[2]) {
                    let c = tree.child(arm, 0);
                    if side.known(c) == Some(true) {
                        return is_empty_unrolled_arm(tree, side, tree.child(arm, 1));
                    }
                    if side.known(c) != Some(false) {
                        return false;
                    }
                }
                if tree.kind(caps[3]) == K::None {
                    true
                } else {
                    is_empty_unrolled_arm(tree, side, caps[3])
                }
            }
            _ => false,
        },
        _ => false,
    }
}

/// True when `side` (or any nested `Unrolled` arm inside it) contains an `ExpandedCode::Quote`
/// that needs unique expansion-file registration.
fn side_has_quote(side: &Side) -> bool {
    side.has_quote_expansion()
}
