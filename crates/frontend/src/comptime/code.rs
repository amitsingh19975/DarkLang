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
                    K::Quote => {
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
                    self.format_ct_value(&mut out, &val);
                }
                _ => {}
            }
        }
        Ok(CtValue::Bytes(out.into_bytes().into()))
    }

    fn format_ct_value(&self, out: &mut String, val: &CtValue) {
        match val {
            CtValue::Bytes(b) => out.push_str(&String::from_utf8_lossy(b)),
            CtValue::Int(i) => {
                let _ = write!(out, "{i}");
            }
            CtValue::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
            CtValue::Float(bits) => {
                let _ = write!(out, "{}", f64::from_bits(*bits));
            }
            CtValue::Type(t) => out.push_str(&crate::types::display::name(self.s, *t)),
            CtValue::Member(id) => out.push_str(self.text(*id)),
            CtValue::Code(c) => out.push_str(&self.code_source_text(c)),
            _ => {}
        }
    }

    /// Evaluates an array literal `[a, b, ...]` (including empty `[]`) at compile time.
    pub(crate) fn fold_array(&mut self, env: &Env, n: NodeId) -> Result<CtValue, Stop> {
        let tree = self.tree(env.file);
        let elems: SmallVec<[NodeId; 4]> = tree.nodes(n).collect();
        let mut out = Vec::with_capacity(elems.len());
        for e in elems {
            out.push(self.fold(env, e)?);
        }
        Ok(CtValue::Array(out.into_boxed_slice()))
    }

    /// Evaluates a struct literal `T.{ a = 1 }` or `.{ a = 1 }` at compile time.
    pub(crate) fn fold_struct_lit(&mut self, env: &Env, n: NodeId) -> Result<CtValue, Stop> {
        let tree = self.tree(env.file);
        let skip = usize::from(tree.kind(n) == K::StructLit);
        let inits: SmallVec<[NodeId; 4]> = tree.nodes(n).skip(skip).collect();
        let mut fields = Vec::with_capacity(inits.len());
        for init in inits {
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
        Ok(CtValue::Record(fields.into_boxed_slice()))
    }

    /// Evaluates `if` / `#if` (`else if` / `else`) at compile time, visiting only the selected branch.
    pub(crate) fn fold_if_flow(&mut self, env: &mut Env, n: NodeId) -> Result<BlockFlow, Stop> {
        let tree = self.tree(env.file);
        let captures: SmallVec<[NodeId; 4]> = tree.nodes(n).collect();
        if captures.len() < 4 {
            return self.fail(env, n, Problem::NeedsVm);
        }
        let cond = self.fold(env, captures[0])?;
        self.generic_stop(std::slice::from_ref(&cond))?;
        match cond {
            CtValue::Bool(true) => return self.fold_branch_flow(env, captures[1]),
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
                CtValue::Bool(true) => return self.fold_branch_flow(env, parts[1]),
                CtValue::Bool(false) => {}
                _ => return self.fail(env, parts[0], Problem::NeedsVm),
            }
        }
        if tree.kind(captures[3]) != K::None {
            self.fold_branch_flow(env, captures[3])
        } else {
            Ok(BlockFlow::Value(CtValue::Tuple(Box::new([]))))
        }
    }

    fn fold_branch_flow(&mut self, env: &mut Env, branch: NodeId) -> Result<BlockFlow, Stop> {
        if self.tree(env.file).kind(branch) == K::Block {
            self.fold_block_flow(env, branch)
        } else {
            Ok(BlockFlow::Value(self.fold(env, branch)?))
        }
    }

    /// Evaluates a `K::Block` at compile time without cloning `env`: pushes block-local bindings onto
    /// `env.vars` and truncates back to `mark` on exit.
    pub(crate) fn fold_block_flow(&mut self, env: &mut Env, block: NodeId) -> Result<BlockFlow, Stop> {
        let tree = self.tree(env.file);
        let stmts: SmallVec<[NodeId; 8]> = tree.nodes(block).collect();
        if stmts.is_empty() {
            return Ok(BlockFlow::Value(CtValue::Tuple(Box::new([]))));
        }
        let mark = env.vars.len();
        let ty_mark = env.var_types.len();
        let res = (|| {
            let mut last_val = CtValue::Tuple(Box::new([]));
            for &stmt in &stmts {
                match tree.kind(stmt) {
                    K::Var | K::Const => {
                        let rhs = tree.child(stmt, 3);
                        let val = if tree.kind(rhs) == K::None {
                            CtValue::Tuple(Box::new([]))
                        } else {
                            self.fold(env, rhs)?
                        };
                        let name_node = tree.child(stmt, 1);
                        if tree.kind(name_node) == K::Name {
                            let (name, _) = self.ident(env.file, name_node);
                            env.bind(name, val);
                        }
                        last_val = CtValue::Tuple(Box::new([]));
                    }
                    K::Assign => {
                        let lhs = tree.child(stmt, 0);
                        let rhs = tree.child(stmt, 1);
                        let val = self.fold(env, rhs)?;
                        if tree.kind(lhs) == K::Name {
                            let (name, _) = self.ident(env.file, lhs);
                            if let Some((_, slot)) = env.vars.iter_mut().rev().find(|(k, _)| *k == name) {
                                *slot = val;
                            } else {
                                env.bind(name, val);
                            }
                        }
                        last_val = CtValue::Tuple(Box::new([]));
                    }
                    K::Return => {
                        let vnode = tree.child(stmt, 0);
                        let val = if tree.kind(vnode) == K::None {
                            CtValue::Tuple(Box::new([]))
                        } else {
                            self.fold(env, vnode)?
                        };
                        return Ok(BlockFlow::Return(val));
                    }
                    K::Discard => {
                        let _ = self.fold(env, tree.child(stmt, 0))?;
                        last_val = CtValue::Tuple(Box::new([]));
                    }
                    K::Form if matches!(tree.builtin_form(stmt), Some(BuiltinForm::If | BuiltinForm::CtIf)) => {
                        match self.fold_if_flow(env, stmt)? {
                            BlockFlow::Return(v) => return Ok(BlockFlow::Return(v)),
                            BlockFlow::Value(v) => last_val = v,
                        }
                    }
                    K::Block => match self.fold_block_flow(env, stmt)? {
                        BlockFlow::Return(v) => return Ok(BlockFlow::Return(v)),
                        BlockFlow::Value(v) => last_val = v,
                    },
                    _ => {
                        last_val = self.fold(env, stmt)?;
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
            [CtValue::Span { file, token }] => Ok(CtValue::Loc { file: *file, token: *token }),
            [_] => {
                let token = self.tree(env.file).span(n).start_index();
                Ok(CtValue::Loc { file: env.file, token })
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
            (CtValue::Span { file, token } | CtValue::Loc { file, token }, "line") => {
                let tokens = self.tokens(*file);
                Some(CtValue::Int(i128::from(tokens.get_line_number_from_token_index(*token) + 1)))
            }
            (CtValue::Span { file, token } | CtValue::Loc { file, token }, "col") => {
                let tokens = self.tokens(*file);
                Some(CtValue::Int(i128::from(tokens.get_column_number(*token))))
            }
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
        match (base, m, args) {
            (CtValue::Bytes(b), "len", []) => Ok(Some(CtValue::Int(b.len() as i128))),
            (CtValue::Array(items), "len", []) => Ok(Some(CtValue::Int(items.len() as i128))),
            (CtValue::Code(code), _, _) => self.eval_code_method(env, n, code, method_name, args),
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
                let (file, token) = self.code_span_token(env.file, n, code);
                Ok(Some(CtValue::Span { file, token }))
            }
            ("text", []) => {
                let text = self.code_source_text(code);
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

    fn code_span_token(
        &self,
        fallback_file: FileId,
        fallback_node: NodeId,
        code: &CtCode,
    ) -> (FileId, dark_lang_common::lexer::token_buffer::TokenIndex) {
        match code {
            CtCode::Node { file, node } => (*file, self.tree(*file).span(*node).start_index()),
            CtCode::Quote { file, body, .. } => (*file, self.tree(*file).span(*body).start_index()),
            CtCode::Empty => (fallback_file, self.tree(fallback_file).span(fallback_node).start_index()),
        }
    }

    fn code_source_text(&self, code: &CtCode) -> String {
        let (file, node) = match code {
            CtCode::Empty => return String::new(),
            CtCode::Node { file, node } => (*file, *node),
            CtCode::Quote { file, body, .. } => (*file, *body),
        };
        let tree = self.tree(file);
        let tokens = self.tokens(file);
        let span = tree.span(node);
        let start = tokens.get_token_offset(span.start_index()) as usize;
        let end_tok = span.end_index();
        let end = tokens.get_token_offset(end_tok) as usize + tokens.get_token_text(end_tok).len();
        let src = self.s.sources.get(file).text.as_str();
        src.get(start..end.min(src.len())).unwrap_or("").to_owned()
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
}
