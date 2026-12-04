//! Post-typecheck linear mode & initialization checks (`move`, `out`, uninitialized locals, and projection escapes).
//!
//! Runs once after a function body finishes type checking with zero type errors:
//! - Rejects moving out of borrowed (`in` / `Default` / `inout`) parameters for non-`@copy` types.
//! - Rejects using a non-`@copy` local (or `move` parameter) after moving it, until reassigned or re-initialized via `out`.
//! - Rejects reading an uninitialized `out` parameter or uninitialized local (`x: T`) before first write.
//! - Rejects returning (or falling through) while any `out` parameter remains uninitialized.
//! - Rejects returning a reference to a local variable from an `-> inout T` (or non-copy/pinned `-> in T`) projection.
//!
//! Designed to stay completely frictionless for normal code: primitives, `@copy` types, and normal `in`/`inout` calls
//! incur zero extra ceremony and zero heap allocations when no `out`/uninit/`move` state is tracked.

use dark_lang_adt::map::FastMap;
use dark_lang_common::index::Index;
use dark_lang_common::lexer::token_buffer::TokenIndex;
use smallvec::SmallVec;

use super::side::{NodeState, Resolution};
use super::{Checker, Problem};
use crate::ids::TypeId;
use crate::syntax::forms::BuiltinForm;
use crate::syntax::{NodeId, NodeKind as K};
use crate::types::header::{Header, Mode, ParamKind, is_copy, is_pinned};

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum VarState {
    Uninit,
    Moved(TokenIndex),
}

#[derive(Clone, Default)]
struct ModeState {
    /// Only non-`Init` variables (`Uninit` or `Moved`) are stored; absent means initialized and live.
    vars: FastMap<NodeId, VarState>,
    /// True once control flow has unconditionally exited (`return`, `break`, `continue`, `panic`).
    diverged: bool,
}

impl ModeState {
    fn merge(a: &ModeState, b: &ModeState) -> ModeState {
        match (a.diverged, b.diverged) {
            (true, true) => ModeState { vars: FastMap::default(), diverged: true },
            (true, false) => b.clone(),
            (false, true) => a.clone(),
            (false, false) => {
                let mut vars = FastMap::default();
                for (&decl, &st) in &a.vars {
                    vars.insert(decl, st);
                }
                for (&decl, &st) in &b.vars {
                    vars.entry(decl)
                        .and_modify(|cur| {
                            // `Uninit` dominates: must be initialized on EVERY path.
                            if st == VarState::Uninit {
                                *cur = VarState::Uninit;
                            }
                        })
                        .or_insert(st);
                }
                ModeState { vars, diverged: false }
            }
        }
    }
}

impl<'a> Checker<'a> {
    /// Runs the linear mode, initialization, and projection-escape pass on the checked body.
    pub(super) fn check_modes(&mut self) {
        let body = NodeId::new(self.walk.end as i32);
        let mut state = ModeState::default();
        for (i, p) in self.header.params.iter().enumerate() {
            if p.mode == Mode::Out
                && let Some(&pnode) = self.param_nodes.get(i)
            {
                state.vars.insert(pnode, VarState::Uninit);
            }
        }
        self.mode_node(body, &mut state);
        if !state.diverged {
            self.check_out_params_initialized(body, &state);
        }
    }

    fn mode_error(&mut self, n: NodeId, p: Problem) {
        let at = self.tree.span(n).start_index();
        self.walk.problems.push((at, p));
    }

    fn decl_name(&self, decl: NodeId) -> String {
        let t = self.tree;
        match t.kind(decl) {
            K::Var => {
                let name = t.child(decl, 1);
                if t.kind(name) == K::Name {
                    return self.text(name);
                }
            }
            K::Param | K::VariadicParam => {
                let name = t.child(decl, 2);
                if t.kind(name) == K::Name {
                    return self.text(name);
                }
            }
            _ => {}
        }
        self.text(decl)
    }

    /// Resolves a variable/field/index expression `n` back to `(decl_node, is_whole_var, enclosing_param_index)`.
    fn root_decl(&self, mut n: NodeId) -> Option<(NodeId, bool, Option<usize>)> {
        let t = self.tree;
        let mut is_whole = true;
        loop {
            match t.kind(n) {
                K::Paren => n = t.child(n, 0),
                K::Member | K::Index => {
                    is_whole = false;
                    n = t.child(n, 0);
                }
                _ => break,
            }
        }
        if t.kind(n) != K::Name {
            return None;
        }
        let decl = match self.side.res(n) {
            Resolution::Local(d) => d,
            Resolution::Param(i) => *self.param_nodes.get(i as usize)?,
            _ => {
                let at = t.token(n)?;
                t.local(self.tokens.get_identifier(at), n)?
            }
        };
        let param_idx = self.param_nodes.iter().position(|&p| p == decl);
        Some((decl, is_whole, param_idx))
    }

    fn expr_type(&self, mut n: NodeId) -> Option<TypeId> {
        let t = self.tree;
        while t.kind(n) == K::Paren {
            n = t.child(n, 0);
        }
        // `K::Name` carries placeholder `()` in `side.ty` on the fast walk; always read its declaration's real type first!
        if t.kind(n) == K::Name
            && let Some((decl, true, param_idx)) = self.root_decl(n)
        {
            if let Some(idx) = param_idx {
                return self.header.params.get(idx).map(|p| p.ty);
            }
            if let Some(ty) = self.side.ty(decl) {
                return Some(ty);
            }
        }
        self.side.ty(n)
    }

    fn check_readable(&mut self, n: NodeId, decl: NodeId, state: &ModeState) {
        let Some(&vs) = state.vars.get(&decl) else {
            return;
        };
        let name = self.decl_name(decl);
        match vs {
            VarState::Uninit => {
                let p = Problem::BadArgMode(format!("cannot read uninitialized `{name}`"))
                    .help(format!("assign `{name} = ...` or pass `&{name}` to an `out` parameter before reading it"));
                self.mode_error(n, p);
            }
            VarState::Moved(moved_at) => {
                let p = Problem::BadArgMode(format!("use of moved value `{name}`"))
                    .note(moved_at, format!("`{name}` was moved here"))
                    .help(format!("reassign `{name}` before using it again, or mark its type `@copy`"));
                self.mode_error(n, p);
            }
        }
    }

    fn check_out_params_initialized(&mut self, at_node: NodeId, state: &ModeState) {
        for (i, p) in self.header.params.iter().enumerate() {
            if p.mode == Mode::Out
                && let Some(&pnode) = self.param_nodes.get(i)
                && state.vars.get(&pnode) == Some(&VarState::Uninit)
            {
                let name = self.s.stores.identifiers().get(p.name).to_owned();
                let decl_tok = self.tree.span(pnode).start_index();
                let err = Problem::BadArgMode(format!("`out` parameter `{name}` must be initialized before returning"))
                    .note(decl_tok, format!("`{name}` is declared `out` here"))
                    .help(format!("assign `{name} = ...` or pass `&{name}` to an `out` parameter on all return paths"));
                self.mode_error(at_node, err);
            }
        }
    }

    fn check_projection_return(&mut self, val_node: NodeId) {
        let mode = self.header.result_mode;
        if !matches!(mode, Mode::In | Mode::Inout) {
            return;
        }
        let res_ty = self.result();
        // `-> inout T` always returns a pointer; `-> in T` returns a pointer for `@pinned` or non-copy/large types.
        let check_escape = mode == Mode::Inout || is_pinned(self.s, res_ty) || !is_copy(self.s, res_ty);
        if !check_escape {
            return;
        }
        // Only reject expressions rooted at a local `K::Var` (not parameters, not `p.*` derefs, not projection calls).
        if let Some((decl, _, None)) = self.root_decl(val_node)
            && self.tree.kind(decl) == K::Var
        {
            let name = self.decl_name(decl);
            let err = Problem::BadArgMode(format!("cannot return reference to local variable `{name}`"))
                .help("return a field/element borrowed from a parameter, or return by value instead");
            self.mode_error(val_node, err);
        }
    }

    fn mode_node(&mut self, n: NodeId, state: &mut ModeState) {
        if state.diverged {
            return;
        }
        let t = self.tree;
        if self.side.state(n) == NodeState::Skipped && !matches!(t.kind(n), K::Name) {
            return;
        }
        match t.kind(n) {
            K::None | K::Int | K::Real | K::Bool | K::Str | K::Unit | K::Quote | K::KeyPath | K::ImplicitMember => {}
            // Nested functions/closures have their own control flow and parameters; don't mix their `return`s with ours.
            K::Fn | K::Closure | K::MoveClosure | K::Run | K::Const => {}
            K::ExprBody => {
                let inner = t.child(n, 0);
                self.mode_node(inner, state);
                self.check_projection_return(inner);
                self.check_out_params_initialized(n, state);
                state.diverged = true;
            }
            K::Block => {
                // Skip shorthand closure blocks (`{ it + 1 }`), whose returns/bindings belong to the closure.
                if n.index() != self.walk.end
                    && (self.walk.shorthand_blocks.contains_key(&n) || self.walk.closure_ret.contains_key(&n))
                {
                    return;
                }
                let stmts: SmallVec<[NodeId; 8]> = t.nodes(n).collect();
                for s in stmts {
                    if state.diverged {
                        break;
                    }
                    self.mode_node(s, state);
                }
            }
            K::Unsafe | K::Paren | K::Discard | K::Ascribe | K::Suffixed | K::Prefixed | K::Spread => {
                let children: SmallVec<[NodeId; 2]> = t.nodes(n).collect();
                for c in children {
                    self.mode_node(c, state);
                }
            }
            K::Labeled => {
                let inner = t.child(n, 1);
                self.mode_node(inner, state);
            }
            K::Defer => {
                let inner = t.child(n, 0);
                let mut defer_state = state.clone();
                self.mode_node(inner, &mut defer_state);
            }
            K::Var => {
                let value = t.child(n, 3);
                if t.kind(value) == K::None {
                    state.vars.insert(n, VarState::Uninit);
                } else {
                    self.mode_node(value, state);
                }
            }
            K::Name => {
                if let Some((decl, true, _)) = self.root_decl(n) {
                    self.check_readable(n, decl, state);
                }
            }
            K::Assign => {
                let (lhs, rhs) = (t.child(n, 0), t.child(n, 1));
                self.mode_node(rhs, state);
                if t.kind(lhs) == K::Name
                    && t.token(lhs).is_some_and(|at| self.tokens.get_identifier(at) == self.s.common.wildcard)
                {
                    return;
                }
                if let Some((decl, true, _)) = self.root_decl(lhs) {
                    // Whole-variable assignment initializes an `out`/uninit variable and restores a moved variable.
                    state.vars.remove(&decl);
                } else {
                    // Partial place assignment (`s.x = v`, `m[r, c] = v`, `p.* = v`): check base and index expressions.
                    self.mode_place_expr(lhs, state);
                }
            }
            K::Return => {
                let value = t.child(n, 0);
                if t.kind(value) != K::None {
                    self.mode_node(value, state);
                    self.check_projection_return(value);
                }
                self.check_out_params_initialized(n, state);
                state.diverged = true;
            }
            K::Break => {
                let value = t.child(n, 1);
                if t.kind(value) != K::None {
                    self.mode_node(value, state);
                }
                state.diverged = true;
            }
            K::Continue => {
                state.diverged = true;
            }
            K::Call => self.mode_call(n, state),
            K::Binary => {
                let ops: SmallVec<[NodeId; 2]> = t.nodes(n).collect();
                if ops.len() == 2 {
                    self.mode_node(ops[0], state);
                    self.mode_node(ops[1], state);
                }
            }
            K::Prefix | K::Postfix | K::WithMode => {
                let children: SmallVec<[NodeId; 2]> = t.nodes(n).collect();
                for c in children {
                    self.mode_node(c, state);
                }
            }
            K::Member => {
                let base = t.child(n, 0);
                self.mode_node(base, state);
            }
            K::Index => {
                let children: SmallVec<[NodeId; 4]> = t.nodes(n).collect();
                for c in children {
                    self.mode_node(c, state);
                }
            }
            K::Tuple | K::Array | K::Interp => {
                let children: SmallVec<[NodeId; 4]> = t.nodes(n).collect();
                for c in children {
                    self.mode_node(c, state);
                }
            }
            K::StructLit | K::ImplicitStruct => {
                let children: SmallVec<[NodeId; 4]> = t.nodes(n).collect();
                for c in children {
                    if t.kind(c) == K::FieldInit {
                        let val = t.child(c, 1);
                        self.mode_node(val, state);
                    } else if t.kind(c) == K::StructBase {
                        let base = t.child(c, 0);
                        self.mode_node(base, state);
                    }
                }
            }
            K::Is | K::NotIs => {
                let subject = t.child(n, 0);
                self.mode_node(subject, state);
            }
            K::Form => self.mode_form(n, state),
            _ => {}
        }
    }

    /// Walks sub-expressions inside a partial LHS place (`s.x = v`, `m[i, j] = v`, `p.* = v`).
    fn mode_place_expr(&mut self, mut n: NodeId, state: &mut ModeState) {
        let t = self.tree;
        loop {
            match t.kind(n) {
                K::Paren => n = t.child(n, 0),
                K::Member => n = t.child(n, 0),
                K::Index => {
                    let children: SmallVec<[NodeId; 4]> = t.nodes(n).collect();
                    for &idx in children.iter().skip(1) {
                        self.mode_node(idx, state);
                    }
                    n = children[0];
                }
                K::Postfix => {
                    if let Some(op) = t.nodes(n).next() {
                        self.mode_node(op, state);
                    }
                    return;
                }
                K::Call => {
                    self.mode_call(n, state);
                    return;
                }
                K::Name => {
                    if let Some((decl, true, _)) = self.root_decl(n) {
                        self.check_readable(n, decl, state);
                    }
                    return;
                }
                _ => {
                    self.mode_node(n, state);
                    return;
                }
            }
        }
    }

    fn mode_call(&mut self, n: NodeId, state: &mut ModeState) {
        let t = self.tree;
        let callee = t.child(n, 0);
        // Check `builtin.panic(...)` divergence.
        let res = match self.side.res(n) {
            Resolution::None => self.side.res(callee),
            r => r,
        };
        let raw_args: SmallVec<[NodeId; 6]> = t.nodes(n).skip(1).collect();
        let mut all_args: SmallVec<[NodeId; 6]> = SmallVec::new();
        if t.kind(callee) == K::Member {
            let base = t.child(callee, 0);
            let named_trait = t.kind(base) == K::Name && self.side.res(base) == Resolution::None;
            if matches!(self.side.state(base), NodeState::Done)
                && self.side.ty(base) != Some(self.s.types.type_type())
                && !named_trait
            {
                all_args.push(base);
            }
        } else if !matches!(res, Resolution::Entity(_)) {
            // Indirect call through function value: check callee expression itself.
            self.mode_node(callee, state);
        }
        all_args.extend_from_slice(&raw_args);

        let Resolution::Entity(f) = res else {
            for a in all_args {
                let inner = self.unwrap_call_arg(a);
                self.mode_node(inner, state);
            }
            return;
        };

        let diverges = self.side.ty(n) == Some(self.s.types.never());
        if diverges {
            for a in all_args {
                let inner = self.unwrap_call_arg(a);
                self.mode_node(inner, state);
            }
            state.diverged = true;
            return;
        }

        let Some(Header::Function(h)) = self.s.entities.header(f) else {
            for a in all_args {
                let inner = self.unwrap_call_arg(a);
                self.mode_node(inner, state);
            }
            return;
        };

        // Align arguments with `h.params` (matching positional + named args, including named variadic packs).
        let mut out_inits: SmallVec<[NodeId; 2]> = SmallVec::new();
        let mut moves: SmallVec<[(NodeId, TokenIndex); 2]> = SmallVec::new();
        let variadic_idx = h.variadic_index();
        let named_v_pos = variadic_idx.and_then(|vi| {
            let v_name = h.params[vi].name;
            all_args.iter().position(|&a| {
                t.kind(a) == K::NamedArg
                    && t.token(t.child(a, 0)).map(|tok| self.tokens.get_identifier(tok)) == Some(v_name)
            })
        });
        let mut pos_idx = 0usize;

        for (arg_i, &a) in all_args.iter().enumerate() {
            let (param_opt, inner) = if t.kind(a) == K::NamedArg {
                let pname = t.token(t.child(a, 0)).map(|tok| self.tokens.get_identifier(tok));
                let p = pname.and_then(|id| h.params.iter().find(|p| p.name == id));
                if named_v_pos == Some(arg_i)
                    && let Some(vi) = variadic_idx
                {
                    pos_idx = vi + 1;
                }
                (p, self.unwrap_call_arg(t.child(a, 1)))
            } else {
                while h.params.get(pos_idx).is_some_and(|p| matches!(p.kind, ParamKind::Const | ParamKind::Bake)) {
                    pos_idx += 1;
                }
                let p = h.params.get(pos_idx);
                if p.is_some_and(|p| p.variadic.is_none() || named_v_pos.is_some()) {
                    pos_idx += 1;
                }
                (p, self.unwrap_call_arg(a))
            };
            let mode = param_opt.map_or(Mode::Default, |p| p.mode);
            match mode {
                Mode::Out => {
                    if let Some((decl, true, _)) = self.root_decl(inner) {
                        // Whole variable passed to `out`: do NOT require initialized; mark initialized after call.
                        out_inits.push(decl);
                    } else {
                        self.mode_place_expr(inner, state);
                    }
                }
                Mode::Move => {
                    if let Some((decl, is_whole, param_idx)) = self.root_decl(inner) {
                        let ty = self.expr_type(inner).unwrap_or_else(|| self.s.types.error());
                        if !is_copy(self.s, ty) {
                            if let Some(pi) = param_idx
                                && matches!(h_param_mode(self.header, pi), Mode::Default | Mode::In | Mode::Inout)
                            {
                                let name = self.decl_name(decl);
                                let err = Problem::BadArgMode(format!(
                                    "cannot move out of borrowed parameter `{name}`"
                                ))
                                .help(format!(
                                    "change parameter `{name}` to `move`, or mark its type `@copy`"
                                ));
                                self.mode_error(a, err);
                            } else if is_whole {
                                self.check_readable(inner, decl, state);
                                moves.push((decl, t.span(a).start_index()));
                            } else {
                                self.mode_node(inner, state);
                            }
                        } else {
                            self.mode_node(inner, state);
                        }
                    } else {
                        self.mode_node(inner, state);
                    }
                }
                Mode::Default | Mode::In | Mode::Inout => {
                    self.mode_node(inner, state);
                }
            }
        }
        for (decl, tok) in moves {
            state.vars.insert(decl, VarState::Moved(tok));
        }
        for decl in out_inits {
            state.vars.remove(&decl);
        }
    }

    fn unwrap_call_arg(&self, mut n: NodeId) -> NodeId {
        let t = self.tree;
        loop {
            match t.kind(n) {
                K::Paren => n = t.child(n, 0),
                K::WithMode => n = t.child(n, 0),
                K::Prefix if t.token(n).is_some_and(|at| self.tokens.get_identifier(at) == self.s.common.amp) => {
                    n = t.child(n, 0);
                }
                _ => return n,
            }
        }
    }

    fn mode_form(&mut self, n: NodeId, state: &mut ModeState) {
        let t = self.tree;
        match t.builtin_form(n) {
            Some(BuiltinForm::If | BuiltinForm::CtIf) => {
                let captures: SmallVec<[NodeId; 4]> = t.nodes(n).collect();
                if captures.len() < 4 {
                    return;
                }
                let mut arms: SmallVec<[(NodeId, NodeId); 4]> = SmallVec::new();
                arms.push((captures[0], captures[1]));
                for arm in t.nodes(captures[2]) {
                    let parts: SmallVec<[NodeId; 2]> = t.nodes(arm).collect();
                    if parts.len() >= 2 {
                        arms.push((parts[0], parts[1]));
                    }
                }
                let else_node = (t.kind(captures[3]) != K::None).then_some(captures[3]);
                let mut fallthrough = state.clone();
                let mut merged: Option<ModeState> = None;
                let mut unconditional_taken = false;
                for (cond, body) in arms {
                    if self.side.known(cond) == Some(false) {
                        continue;
                    }
                    self.mode_node(cond, &mut fallthrough);
                    let mut branch = fallthrough.clone();
                    self.mode_node(body, &mut branch);
                    merged = Some(match merged {
                        None => branch,
                        Some(acc) => ModeState::merge(&acc, &branch),
                    });
                    if self.side.known(cond) == Some(true) {
                        unconditional_taken = true;
                        break;
                    }
                }
                if !unconditional_taken {
                    if let Some(els) = else_node {
                        let mut branch = fallthrough;
                        self.mode_node(els, &mut branch);
                        merged = Some(match merged {
                            None => branch,
                            Some(acc) => ModeState::merge(&acc, &branch),
                        });
                    } else {
                        merged = Some(match merged {
                            None => fallthrough,
                            Some(acc) => ModeState::merge(&acc, &fallthrough),
                        });
                    }
                }
                if let Some(m) = merged {
                    *state = m;
                }
            }
            Some(BuiltinForm::Match) => {
                let captures: SmallVec<[NodeId; 3]> = t.nodes(n).collect();
                if captures.len() < 2 {
                    return;
                }
                self.mode_node(captures[0], state);
                let base = state.clone();
                let mut merged: Option<ModeState> = None;
                for arm in t.nodes(captures[1]) {
                    // Match arm: (pat, guard | None, body)
                    let parts: SmallVec<[NodeId; 3]> = t.nodes(arm).collect();
                    if parts.len() < 3 {
                        continue;
                    }
                    let mut branch = base.clone();
                    if t.kind(parts[1]) != K::None {
                        self.mode_node(parts[1], &mut branch);
                    }
                    self.mode_node(parts[2], &mut branch);
                    merged = Some(match merged {
                        None => branch,
                        Some(acc) => ModeState::merge(&acc, &branch),
                    });
                }
                if let Some(m) = merged {
                    *state = m;
                }
            }
            Some(BuiltinForm::While) => {
                let captures: SmallVec<[NodeId; 3]> = t.nodes(n).collect();
                if captures.len() < 3 {
                    return;
                }
                self.mode_node(captures[0], state);
                self.mode_loop_body(captures[2], state);
            }
            Some(BuiltinForm::For) => {
                let captures: SmallVec<[NodeId; 4]> = t.nodes(n).collect();
                let Some(&body) = captures.last() else { return };
                // Check iterator expressions before the loop body.
                if let Some(&clauses) = captures.first() {
                    for clause in t.nodes(clauses) {
                        let parts: SmallVec<[NodeId; 2]> = t.nodes(clause).collect();
                        if parts.len() >= 2 {
                            self.mode_node(parts[1], state);
                        }
                    }
                }
                self.mode_loop_body(body, state);
            }
            Some(BuiltinForm::Loop) => {
                let Some(body) = t.nodes(n).last() else { return };
                self.mode_loop_body(body, state);
            }
            _ => {}
        }
    }

    fn mode_loop_body(&mut self, body: NodeId, state: &mut ModeState) {
        let before = state.clone();
        let mut iter1 = before.clone();
        self.mode_node(body, &mut iter1);
        // If an outer variable that was live before the loop became moved on iteration 1 and wasn't
        // reinitialized before the end of the body, check iteration 2 so repeated moves in loops are caught.
        let newly_moved = !iter1.diverged
            && iter1.vars.iter().any(|(d, st)| {
                matches!(st, VarState::Moved(_)) && !matches!(before.vars.get(d), Some(VarState::Moved(_)))
            });
        if newly_moved {
            let mut iter2 = iter1.clone();
            self.mode_node(body, &mut iter2);
        }
        // Conservative loop exit: `Uninit` from before persists (loop may run 0 times); any move in body persists.
        for (&decl, &st) in &iter1.vars {
            if matches!(st, VarState::Moved(_)) {
                state.vars.entry(decl).or_insert(st);
            }
        }
    }
}

#[inline]
fn h_param_mode(h: &crate::types::header::FnHeader, idx: usize) -> Mode {
    h.params.get(idx).map_or(Mode::Default, |p| p.mode)
}
