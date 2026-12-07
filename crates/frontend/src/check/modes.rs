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
use dark_lang_common::lexer::token_buffer::{TokenIndex, TokenKind};
use smallvec::SmallVec;

use super::side::{CLOSURE_ESCAPE_COPY, NodeState, Resolution};
use super::{Checker, Problem, first};
use crate::ids::TypeId;
use crate::syntax::forms::BuiltinForm;
use crate::syntax::{NodeId, NodeKind as K};
use crate::types::header::{Header, Mode, ParamKind, ResultRegionResolution, is_copy, is_pinned, is_view_type};
use crate::types::ty::Type;

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug)]
enum ClosureReqMode {
    In,
    Inout,
    Move,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum CaptureKind {
    InBorrow,
    InoutBorrow,
    ByValue,
}

#[derive(Clone, Copy, Debug)]
struct CaptureFact {
    outer_decl: NodeId,
    at: NodeId,
    ty: TypeId,
    kind: CaptureKind,
}

#[derive(Clone, Default)]
struct ClosureSummary {
    req_mode: Option<ClosureReqMode>,
    mut_culprit: Option<NodeId>,
    move_culprit: Option<NodeId>,
    captures: SmallVec<[CaptureFact; 4]>,
    has_any_capture: bool,
}

impl ClosureSummary {
    fn req(&self) -> ClosureReqMode {
        self.req_mode.unwrap_or(ClosureReqMode::In)
    }

    fn bump_mode(&mut self, m: ClosureReqMode, culprit: NodeId) {
        if m > self.req() {
            self.req_mode = Some(m);
        }
        match m {
            ClosureReqMode::Inout if self.mut_culprit.is_none() => self.mut_culprit = Some(culprit),
            ClosureReqMode::Move if self.move_culprit.is_none() => self.move_culprit = Some(culprit),
            _ => {}
        }
    }
}

#[derive(Default)]
struct ClosureTracker {
    summaries: FastMap<NodeId, ClosureSummary>,
    var_closures: FastMap<NodeId, NodeId>,
}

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
    /// Runs the linear mode, initialization, closure capture/mode, and escape pass on the checked body.
    pub(super) fn check_modes(&mut self) {
        let body = NodeId::new(self.walk.end as i32);
        let mut state = ModeState::default();
        let mut closures = ClosureTracker::default();
        for (i, p) in self.header.params.iter().enumerate() {
            if p.mode == Mode::Out
                && let Some(&pnode) = self.param_nodes.get(i)
            {
                state.vars.insert(pnode, VarState::Uninit);
            }
        }
        self.check_return_region_ambiguity(body);
        self.mode_node(body, &mut state, &mut closures);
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
                if !self.tokens.get_kind(at).is_identifier() {
                    return None;
                }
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

    fn returns_borrowed_view(&self) -> bool {
        let mode = self.header.result_mode;
        let res_ty = self.result();
        mode == Mode::Inout
            || (mode == Mode::In && (is_pinned(self.s, res_ty) || !is_copy(self.s, res_ty)))
            || is_view_type(self.s, res_ty)
    }

    fn check_return_region_ambiguity(&mut self, body: NodeId) {
        if !self.returns_borrowed_view() {
            return;
        }
        let res_ty = self.result();
        if let ResultRegionResolution::Ambiguous(cands) =
            self.header.resolve_result_regions(self.s, None, Some(res_ty))
        {
            let names: Vec<String> = cands
                .iter()
                .filter_map(|&idx| self.header.params.get(idx as usize))
                .map(|p| self.s.stores.identifiers().get(p.name).to_owned())
                .collect();
            let list = names.iter().map(|n| format!("`{n}`")).collect::<Vec<_>>().join(", ");
            let first = names.first().map(String::as_str).unwrap_or("a");
            let all = names.join(", ");
            let err = Problem::BadArgMode(format!(
                "ambiguous return region: returned view could borrow from any of {list}"
            ))
            .help(format!(
                "write `from({first})` or `from({all})` after the return type to name which parameter it borrows from"
            ));
            self.mode_error(body, err);
        }
    }

    fn check_projection_return(&mut self, val_node: NodeId) {
        let mode = self.header.result_mode;
        let res_ty = self.result();
        let is_ptr_projection = mode == Mode::Inout
            || (mode == Mode::In && (is_pinned(self.s, res_ty) || !is_copy(self.s, res_ty)))
            || self.header.result_mode_binder.is_some();
        let is_view = is_view_type(self.s, res_ty);
        if !is_ptr_projection && !is_view {
            return;
        }
        let Some((decl, _, param_idx)) = self.root_decl(val_node) else {
            return;
        };
        // 1. Reject returning a pointer projection rooted at a local variable (`K::Var`).
        if is_ptr_projection && param_idx.is_none() && self.tree.kind(decl) == K::Var {
            let name = self.decl_name(decl);
            let err = Problem::BadArgMode(format!("cannot return reference to local variable `{name}`"))
                .help("return a field/element borrowed from a parameter, or return by value instead");
            self.mode_error(val_node, err);
            return;
        }
        // 2. Reject escalating a read-only (`in` / default) or owned (`move`) parameter into an `-> inout`
        //    (or mode-polymorphic `-> $m` without matching `$m` on that parameter) direct field/index projection.
        if let Some(p_idx) = param_idx {
            let param_has_mode_binder = self.header.params.get(p_idx).is_some_and(|p| p.mode_binder.is_some());
            let returns_mut = mode == Mode::Inout || (self.header.result_mode_binder.is_some() && !param_has_mode_binder);
            if returns_mut {
                let mut cur = val_node;
                let mut via_deref = false;
                loop {
                    if self.side.deref_plan(cur).is_some() {
                        via_deref = true;
                        break;
                    }
                    match self.tree.kind(cur) {
                        K::Paren | K::Member | K::Index => cur = self.tree.child(cur, 0),
                        _ => break,
                    }
                }
                if !via_deref {
                    let pmode = h_param_mode(self.header, p_idx);
                    if pmode != Mode::Inout {
                        let pname = self.decl_name(decl);
                        let err = if pmode == Mode::Move {
                            Problem::BadArgMode(format!(
                                "cannot return `inout` mutable projection from `move` parameter `{pname}`"
                            ))
                            .help(format!("change `{pname}` to `inout`, or return by value instead"))
                        } else {
                            Problem::BadArgMode(format!(
                                "cannot return `inout` mutable projection from read-only parameter `{pname}`"
                            ))
                            .help(format!(
                                "change `{pname}` to `inout` (or `$m {pname}` to match `-> m`), or return `in` instead"
                            ))
                        };
                        self.mode_error(val_node, err);
                        return;
                    }
                }
            }
        }
        // 3. When returning a projection/view rooted at a parameter, verify it belongs to the resolved region(s).
        if let Some(p_idx) = param_idx {
            match self.header.resolve_result_regions(self.s, None, Some(res_ty)) {
                ResultRegionResolution::Params(allowed) => {
                    if !allowed.contains(&(p_idx as u16)) {
                        let pname = self.decl_name(decl);
                        let allowed_names: Vec<String> = allowed
                            .iter()
                            .filter_map(|&i| self.header.params.get(i as usize))
                            .map(|p| format!("`{}`", self.s.stores.identifiers().get(p.name)))
                            .collect();
                        let mut suggestion: Vec<String> = allowed
                            .iter()
                            .filter_map(|&i| self.header.params.get(i as usize))
                            .map(|p| self.s.stores.identifiers().get(p.name).to_owned())
                            .collect();
                        suggestion.push(pname.clone());
                        let err = Problem::BadArgMode(format!(
                            "cannot return view borrowed from `{pname}`; return borrows from {}",
                            allowed_names.join(", ")
                        ))
                        .help(format!(
                            "write `from({pname})` or `from({})` after the return type",
                            suggestion.join(", ")
                        ));
                        self.mode_error(val_node, err);
                    }
                }
                ResultRegionResolution::None if self.header.has_explicit_result_from => {
                    let pname = self.decl_name(decl);
                    let err = Problem::BadArgMode(format!(
                        "cannot return view borrowed from parameter `{pname}` when return provenance is not from a parameter"
                    ))
                    .help(format!("change the return clause to `from({pname})` or return an owned/static value"));
                    self.mode_error(val_node, err);
                }
                _ => {}
            }
        }
    }

    fn mode_node(&mut self, n: NodeId, state: &mut ModeState, closures: &mut ClosureTracker) {
        if state.diverged {
            return;
        }
        let t = self.tree;
        if self.side.state(n) == NodeState::Skipped && !matches!(t.kind(n), K::Name) {
            return;
        }
        if !self.walk.curried_exprs.is_empty() && self.walk.curried_exprs.contains(&n) {
            self.analyze_closure(n, state, closures);
            return;
        }
        match t.kind(n) {
            K::None | K::Int | K::Real | K::Bool | K::Char | K::Str | K::Unit | K::KeyPath | K::ImplicitMember | K::Hole | K::Rest => {}
            K::Quote => {
                let body = t.child(n, 0);
                if t.kind(body) == K::Block {
                    let bstart = super::first(t, body).index();
                    let mut k = body.index();
                    let mut exprs: SmallVec<[NodeId; 4]> = SmallVec::new();
                    while k > bstart {
                        k -= 1;
                        let cur = NodeId::new(k as i32);
                        match t.kind(cur) {
                            K::Quote => k = super::first(t, cur).index(),
                            K::Insert => {
                                let expr = t.child(cur, 0);
                                if expr.is_valid() && t.kind(expr) != K::None {
                                    exprs.push(expr);
                                }
                                k = super::first(t, cur).index();
                            }
                            _ => {}
                        }
                    }
                    for expr in exprs.into_iter().rev() {
                        self.mode_node(expr, state, closures);
                    }
                }
            }
            K::Run | K::Const => {}
            K::Closure | K::MoveClosure => {
                self.analyze_closure(n, state, closures);
            }
            K::Fn => {
                if t.kind(t.child(n, 4)) != K::None {
                    self.analyze_closure(n, state, closures);
                }
            }
            K::ExprBody => {
                let inner = t.child(n, 0);
                self.mode_node(inner, state, closures);
                self.check_projection_return(inner);
                self.check_closure_escape(inner, true, closures);
                self.check_out_params_initialized(n, state);
                state.diverged = true;
            }
            K::Block => {
                // Shorthand `{ $0 + 1 }` or 0-arg `{ work() }` closure block: analyze captures/modes as a closure.
                if n.index() != self.walk.end
                    && (self.walk.shorthand_blocks.contains_key(&n) || self.walk.closure_ret.contains_key(&n))
                {
                    self.analyze_closure(n, state, closures);
                    return;
                }
                let stmts: SmallVec<[NodeId; 8]> = t.nodes(n).collect();
                for s in stmts {
                    if state.diverged {
                        break;
                    }
                    self.mode_node(s, state, closures);
                }
            }
            K::Unsafe | K::Paren | K::Discard | K::Ascribe | K::Suffixed | K::Prefixed | K::Spread => {
                let children: SmallVec<[NodeId; 2]> = t.nodes(n).collect();
                for c in children {
                    self.mode_node(c, state, closures);
                }
            }
            K::Labeled => {
                let inner = t.child(n, 1);
                self.mode_node(inner, state, closures);
            }
            K::Defer => {
                let inner = t.child(n, 0);
                let mut defer_state = state.clone();
                self.mode_node(inner, &mut defer_state, closures);
            }
            K::Var => {
                let value = t.child(n, 3);
                if t.kind(value) == K::None {
                    state.vars.insert(n, VarState::Uninit);
                } else {
                    self.mode_node(value, state, closures);
                    // Re-executing a local declaration inside a loop freshly initializes it.
                    state.vars.remove(&n);
                    if let Some(cl) = self.resolve_closure_node(value, closures) {
                        closures.var_closures.insert(n, cl);
                    }
                }
            }
            K::Name => {
                if let Some((decl, true, _)) = self.root_decl(n) {
                    self.check_readable(n, decl, state);
                }
            }
            K::Assign => {
                let (lhs, rhs) = (t.child(n, 0), t.child(n, 1));
                self.mode_node(rhs, state, closures);
                if t.kind(lhs) == K::Name
                    && t.token(lhs).is_some_and(|at| self.tokens.get_identifier(at) == self.s.common.wildcard)
                {
                    return;
                }
                if let Some((decl, true, param_idx)) = self.root_decl(lhs) {
                    // Whole-variable assignment initializes an `out`/uninit variable and restores a moved variable.
                    state.vars.remove(&decl);
                    if param_idx.is_some() {
                        // Storing a closure into an `inout`/`out` parameter lets it escape this function!
                        self.check_closure_escape(rhs, false, closures);
                    } else if let Some(cl) = self.resolve_closure_node(rhs, closures) {
                        closures.var_closures.insert(decl, cl);
                    } else {
                        closures.var_closures.remove(&decl);
                    }
                } else {
                    // Partial place assignment (`s.x = v`, `m[r, c] = v`, `p.* = v`): check base and index expressions.
                    let escapes = self.place_escapes_function(lhs);
                    if escapes {
                        self.check_closure_escape(rhs, false, closures);
                    }
                    self.mode_place_expr(lhs, state, closures);
                }
            }
            K::Return => {
                let (_, value) = t.return_parts(n);
                if t.kind(value) != K::None {
                    self.mode_node(value, state, closures);
                    self.check_projection_return(value);
                    self.check_closure_escape(value, true, closures);
                }
                self.check_out_params_initialized(n, state);
                state.diverged = true;
            }
            K::Break => {
                let value = t.child(n, 1);
                if t.kind(value) != K::None {
                    self.mode_node(value, state, closures);
                }
                state.diverged = true;
            }
            K::Continue => {
                state.diverged = true;
            }
            K::Call => self.mode_call(n, state, closures),
            K::Binary => {
                let ops: SmallVec<[NodeId; 2]> = t.nodes(n).collect();
                if ops.len() == 2 {
                    self.mode_node(ops[0], state, closures);
                    self.mode_node(ops[1], state, closures);
                }
            }
            K::Prefix | K::WithMode => {
                let children: SmallVec<[NodeId; 2]> = t.nodes(n).collect();
                for c in children {
                    self.mode_node(c, state, closures);
                }
            }
            K::Postfix => {
                let children: SmallVec<[NodeId; 2]> = t.nodes(n).collect();
                for &c in &children {
                    self.mode_node(c, state, closures);
                }
                if let Some(plan) = self.side.deref_plan(n)
                    && plan.steps.first().is_some_and(|st| st.mode == super::side::DerefUseMode::Move)
                    && let Some(&op) = children.first()
                    && let Some((decl, true, param_idx)) = self.root_decl(op)
                {
                    let op_ty = self.expr_type(op).unwrap_or_else(|| self.s.types.unit());
                    if !is_copy(self.s, op_ty) {
                        if let Some(pi) = param_idx
                            && matches!(h_param_mode(self.header, pi), Mode::Default | Mode::In | Mode::Inout)
                        {
                            let name = self.decl_name(decl);
                            self.mode_error(
                                n,
                                Problem::BadArgMode(format!(
                                    "cannot move out of borrowed parameter `{name}` via `DerefMove`"
                                ))
                                .help(format!("change parameter `{name}` to `move`")),
                            );
                        } else {
                            state.vars.insert(decl, VarState::Moved(t.span(n).start_index()));
                        }
                    }
                }
            }
            K::Member => {
                let base = t.child(n, 0);
                self.mode_node(base, state, closures);
            }
            K::Index => {
                let children: SmallVec<[NodeId; 4]> = t.nodes(n).collect();
                for c in children {
                    self.mode_node(c, state, closures);
                }
            }
            K::Tuple | K::Array | K::Interp => {
                let children: SmallVec<[NodeId; 4]> = t.nodes(n).collect();
                for c in children {
                    self.mode_node(c, state, closures);
                }
            }
            K::StructLit | K::ImplicitStruct => {
                let children: SmallVec<[NodeId; 4]> = t.nodes(n).collect();
                for c in children {
                    if t.kind(c) == K::FieldInit {
                        let val = t.child(c, 1);
                        self.mode_node(val, state, closures);
                    } else if t.kind(c) == K::StructBase {
                        let base = t.child(c, 0);
                        self.mode_node(base, state, closures);
                    }
                }
            }
            K::Is | K::NotIs => {
                let subject = t.child(n, 0);
                self.mode_node(subject, state, closures);
            }
            K::Form => self.mode_form(n, state, closures),
            _ => {}
        }
    }

    /// Walks sub-expressions inside a partial LHS place (`s.x = v`, `m[i, j] = v`, `p.* = v`).
    fn mode_place_expr(&mut self, mut n: NodeId, state: &mut ModeState, closures: &mut ClosureTracker) {
        let t = self.tree;
        loop {
            match t.kind(n) {
                K::Paren => n = t.child(n, 0),
                K::Member => n = t.child(n, 0),
                K::Index => {
                    let children: SmallVec<[NodeId; 4]> = t.nodes(n).collect();
                    for &idx in children.iter().skip(1) {
                        self.mode_node(idx, state, closures);
                    }
                    n = children[0];
                }
                K::Postfix => {
                    if let Some(op) = t.nodes(n).next() {
                        self.mode_node(op, state, closures);
                    }
                    return;
                }
                K::Call => {
                    self.mode_call(n, state, closures);
                    return;
                }
                K::Name => {
                    if let Some((decl, true, _)) = self.root_decl(n) {
                        self.check_readable(n, decl, state);
                    }
                    return;
                }
                _ => {
                    self.mode_node(n, state, closures);
                    return;
                }
            }
        }
    }

    fn mode_call(&mut self, n: NodeId, state: &mut ModeState, closures: &mut ClosureTracker) {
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
            self.mode_node(callee, state, closures);
        }
        all_args.extend_from_slice(&raw_args);

        let diverges = self.side.ty(n) == Some(self.s.types.never());
        if diverges {
            for a in all_args {
                let inner = self.unwrap_call_arg(a);
                self.mode_node(inner, state, closures);
            }
            state.diverged = true;
            return;
        }

        let Resolution::Entity(f) = res else {
            for a in all_args {
                let inner = self.unwrap_call_arg(a);
                self.mode_node(inner, state, closures);
            }
            return;
        };

        let Some(Header::Function(h)) = self.s.entities.header(f) else {
            for a in all_args {
                let inner = self.unwrap_call_arg(a);
                self.mode_node(inner, state, closures);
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
            let call_mode_acc = self.side.call_mode(n).and_then(|(_, src)| match src {
                super::side::ModeSource::Const(acc) => Some(acc),
                super::side::ModeSource::Caller(_) => None,
            });
            let mode = param_opt.map_or(Mode::Default, |p| {
                if p.mode_binder.is_some()
                    && let Some(acc) = call_mode_acc
                {
                    crate::types::header::access_to_param_mode(acc)
                } else {
                    p.mode
                }
            });
            match mode {
                Mode::Out => {
                    if let Some((decl, true, _)) = self.root_decl(inner) {
                        // Whole variable passed to `out`: do NOT require initialized; mark initialized after call.
                        out_inits.push(decl);
                    } else {
                        self.mode_place_expr(inner, state, closures);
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
                                self.mode_node(inner, state, closures);
                            }
                        } else {
                            self.mode_node(inner, state, closures);
                        }
                    } else {
                        self.mode_node(inner, state, closures);
                    }
                }
                Mode::Default | Mode::In | Mode::Inout => {
                    self.mode_node(inner, state, closures);
                }
            }
            // Enforce closure capture mutability (`in` / `inout` / `move`) against the callee parameter's mode.
            self.check_closure_arg_mode(a, inner, mode, closures);
            // Reject capturing closures passed as thin C (`cc = .c`) function pointers.
            let callee_is_c_abi = h.extern_.as_ref().is_some_and(|e| e.cc == "c")
                || h.export.as_ref().is_some_and(|e| e.cc == "c");
            if callee_is_c_abi
                && param_opt.is_some_and(|p| matches!(self.s.types.get(p.ty), Type::Fn { .. }))
            {
                if let Some(summary) =
                    self.resolve_closure_node(inner, closures).and_then(|cid| closures.summaries.get(&cid))
                    && summary.has_any_capture
                {
                    self.mode_error(
                        a,
                        Problem::ClosureEscape(
                            "capturing closure cannot be passed to a C (`cc = .c`) function".into(),
                        )
                        .help("remove captures or write `{ [] ... }` for a captureless thin C function pointer"),
                    );
                } else if self
                    .expr_type(inner)
                    .is_some_and(|ty| matches!(self.s.types.get(ty), Type::SomeFn { .. }))
                {
                    self.mode_error(
                        a,
                        Problem::ClosureEscape(
                            "cannot pass a `some fn` value closure to a C (`cc = .c`) function".into(),
                        )
                        .help("pass a captureless `{ [] ... }` closure or a plain function instead"),
                    );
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

    fn mode_form(&mut self, n: NodeId, state: &mut ModeState, closures: &mut ClosureTracker) {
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
                    self.mode_node(cond, &mut fallthrough, closures);
                    let mut branch = fallthrough.clone();
                    self.mode_node(body, &mut branch, closures);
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
                        self.mode_node(els, &mut branch, closures);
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
                self.mode_node(captures[0], state, closures);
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
                        self.mode_node(parts[1], &mut branch, closures);
                    }
                    self.mode_node(parts[2], &mut branch, closures);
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
                self.mode_node(captures[0], state, closures);
                self.mode_loop_body(captures[2], state, closures);
            }
            Some(BuiltinForm::For) => {
                let captures: SmallVec<[NodeId; 4]> = t.nodes(n).collect();
                let Some(&body) = captures.last() else { return };
                // Check iterator expressions before the loop body.
                if let Some(&clauses) = captures.first() {
                    for clause in t.nodes(clauses) {
                        let parts: SmallVec<[NodeId; 2]> = t.nodes(clause).collect();
                        if parts.len() >= 2 {
                            self.mode_node(parts[1], state, closures);
                        }
                    }
                }
                self.mode_loop_body(body, state, closures);
            }
            Some(BuiltinForm::Loop) => {
                let Some(body) = t.nodes(n).last() else { return };
                self.mode_loop_body(body, state, closures);
            }
            _ => {}
        }
    }

    fn mode_loop_body(&mut self, body: NodeId, state: &mut ModeState, closures: &mut ClosureTracker) {
        let before = state.clone();
        let mut iter1 = before.clone();
        self.mode_node(body, &mut iter1, closures);
        // If an outer variable that was live before the loop became moved on iteration 1 and wasn't
        // reinitialized before the end of the body, check iteration 2 so repeated moves in loops are caught.
        let newly_moved = !iter1.diverged
            && iter1.vars.iter().any(|(d, st)| {
                matches!(st, VarState::Moved(_)) && !matches!(before.vars.get(d), Some(VarState::Moved(_)))
            });
        if newly_moved {
            let mut iter2 = iter1.clone();
            self.mode_node(body, &mut iter2, closures);
        }
        // Conservative loop exit: `Uninit` from before persists (loop may run 0 times); any move in body persists.
        for (&decl, &st) in &iter1.vars {
            if matches!(st, VarState::Moved(_)) {
                state.vars.entry(decl).or_insert(st);
            }
        }
    }

    // ── Closure capture analysis, mode checking (`E328`/`E329`), and escape analysis (`E330`) ──

    fn resolve_closure_node(&self, mut n: NodeId, closures: &ClosureTracker) -> Option<NodeId> {
        let t = self.tree;
        loop {
            match t.kind(n) {
                K::Paren | K::WithMode => n = t.child(n, 0),
                K::Labeled => n = t.child(n, 1),
                _ => break,
            }
        }
        if closures.summaries.contains_key(&n) {
            return Some(n);
        }
        if t.kind(n) == K::Name
            && let Some((decl, true, None)) = self.root_decl(n)
            && let Some(&cl) = closures.var_closures.get(&decl)
        {
            return Some(cl);
        }
        None
    }

    fn place_escapes_function(&self, mut lhs: NodeId) -> bool {
        let t = self.tree;
        loop {
            match t.kind(lhs) {
                K::Paren | K::Member => lhs = t.child(lhs, 0),
                K::Index => lhs = t.child(lhs, 0),
                K::Postfix => return true, // `p.* = ...` writes through raw pointer
                K::Name => {
                    return matches!(self.root_decl(lhs), Some((_, _, Some(_))));
                }
                _ => return false,
            }
        }
    }

    fn analyze_closure(&mut self, c: NodeId, outer_state: &mut ModeState, closures: &mut ClosureTracker) {
        if closures.summaries.contains_key(&c) {
            return;
        }
        let t = self.tree;
        let (is_move, inner) = if t.kind(c) == K::MoveClosure {
            (true, t.child(c, 0))
        } else {
            (false, c)
        };
        let (captures_node, body_node) = match t.kind(inner) {
            K::Closure => (Some(t.child(inner, 0)).filter(|&n| t.kind(n) != K::None), t.child(inner, 3)),
            K::Fn => (None, t.child(inner, 4)),
            K::Block => (None, inner),
            _ if self.walk.curried_exprs.contains(&inner) => (None, inner),
            _ => return,
        };

        let lo = first(t, c).index();
        let hi = c.index();
        let mut summary = ClosureSummary::default();
        let mut has_explicit_list = false;
        let mut has_rest = false;
        let mut explicit_items: FastMap<NodeId, (CaptureKind, NodeId, TypeId)> = FastMap::default();
        let mut seen_cap_names: SmallVec<[dark_lang_common::value_store::IdentifierId; 4]> = SmallVec::new();

        if let Some(cap_list) = captures_node {
            has_explicit_list = true;
            let list_children: SmallVec<[NodeId; 4]> = t.nodes(cap_list).collect();
            for item in list_children {
                match t.kind(item) {
                    K::CaptureRest => has_rest = true,
                    K::CaptureItem => {
                        let (mode_node, name_node, init_node) = t.children3(item);
                        if let Some(tok) = t.token(name_node)
                            && self.tokens.get_kind(tok).is_identifier()
                        {
                            let id = self.tokens.get_identifier(tok);
                            if seen_cap_names.contains(&id) {
                                let name = self.text(name_node);
                                self.mode_error(
                                    name_node,
                                    Problem::ClosureCaptureNotAllowed(format!(
                                        "duplicate capture `{name}` in capture list"
                                    )),
                                );
                            } else {
                                seen_cap_names.push(id);
                            }
                        }
                        let ty = self.side.ty(item).unwrap_or_else(|| self.s.types.error());
                        if t.kind(init_node) != K::None {
                            self.mode_node(init_node, outer_state, closures);
                            summary.has_any_capture = true;
                            summary.captures.push(CaptureFact {
                                outer_decl: item,
                                at: item,
                                ty,
                                kind: CaptureKind::ByValue,
                            });
                            explicit_items.insert(item, (CaptureKind::ByValue, item, ty));
                        } else {
                            let mode_txt = (t.kind(mode_node) != K::None)
                                .then(|| t.token(mode_node).map(|tok| self.tokens.get_token_text(tok)))
                                .flatten();
                            let outer_decl = self.root_decl(name_node);
                            let kind = match mode_txt.as_deref() {
                                Some("move") => {
                                    if let Some((decl, is_whole, param_idx)) = outer_decl {
                                        if !is_copy(self.s, ty) {
                                            if let Some(pi) = param_idx
                                                && matches!(
                                                    h_param_mode(self.header, pi),
                                                    Mode::Default | Mode::In | Mode::Inout
                                                )
                                            {
                                                let name = self.decl_name(decl);
                                                self.mode_error(
                                                    item,
                                                    Problem::BadArgMode(format!(
                                                        "cannot move out of borrowed parameter `{name}`"
                                                    ))
                                                    .help(format!(
                                                        "change `{name}` to `move`, or mark its type `@copy`"
                                                    )),
                                                );
                                            } else if is_whole {
                                                self.check_readable(name_node, decl, outer_state);
                                                outer_state.vars.insert(
                                                    decl,
                                                    VarState::Moved(t.span(item).start_index()),
                                                );
                                            }
                                        } else {
                                            self.check_readable(name_node, decl, outer_state);
                                        }
                                    }
                                    CaptureKind::ByValue
                                }
                                Some("inout" | "&") => {
                                    if let Some((decl, _, _)) = outer_decl {
                                        self.check_readable(name_node, decl, outer_state);
                                    }
                                    summary.bump_mode(ClosureReqMode::Inout, item);
                                    CaptureKind::InoutBorrow
                                }
                                Some("in") => {
                                    if let Some((decl, _, _)) = outer_decl {
                                        self.check_readable(name_node, decl, outer_state);
                                    }
                                    CaptureKind::InBorrow
                                }
                                _ => {
                                    if let Some((decl, _, _)) = outer_decl {
                                        self.check_readable(name_node, decl, outer_state);
                                    }
                                    if is_copy(self.s, ty) && !is_pinned(self.s, ty) {
                                        CaptureKind::ByValue
                                    } else {
                                        CaptureKind::InBorrow
                                    }
                                }
                            };
                            let decl = outer_decl.map_or(item, |(d, _, _)| d);
                            summary.has_any_capture = true;
                            summary.captures.push(CaptureFact { outer_decl: decl, at: item, ty, kind });
                            explicit_items.insert(item, (kind, decl, ty));
                        }
                    }
                    _ => {}
                }
            }
        }

        // Walk the closure body to collect implicit captures, detect unlisted captures under closed `[...]`,
        // and infer the closure's required receiver mode (`in` / `inout` / `move`).
        let mut recorded_outer: FastMap<NodeId, usize> = FastMap::default();
        if t.kind(body_node) == K::Block {
            let stmts: SmallVec<[NodeId; 8]> = t.nodes(body_node).collect();
            for stmt in stmts {
                self.scan_closure_body(
                    stmt,
                    lo,
                    hi,
                    is_move,
                    has_explicit_list && !has_rest,
                    &explicit_items,
                    &mut recorded_outer,
                    &mut summary,
                    outer_state,
                    closures,
                );
            }
        } else {
            self.scan_closure_body(
                body_node,
                lo,
                hi,
                is_move,
                has_explicit_list && !has_rest,
                &explicit_items,
                &mut recorded_outer,
                &mut summary,
                outer_state,
                closures,
            );
        }
        closures.summaries.insert(c, summary.clone());
        if c != inner {
            closures.summaries.insert(inner, summary);
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn scan_closure_body(
        &mut self,
        n: NodeId,
        lo: usize,
        hi: usize,
        is_move: bool,
        closed_list: bool,
        explicit_items: &FastMap<NodeId, (CaptureKind, NodeId, TypeId)>,
        recorded_outer: &mut FastMap<NodeId, usize>,
        summary: &mut ClosureSummary,
        outer_state: &mut ModeState,
        closures: &mut ClosureTracker,
    ) {
        let t = self.tree;
        if self.side.state(n) == NodeState::Skipped && !matches!(t.kind(n), K::Name) {
            return;
        }
        if !self.walk.curried_exprs.is_empty() && n.index() != hi && self.walk.curried_exprs.contains(&n) {
            self.analyze_closure(n, outer_state, closures);
            if let Some(child_sum) = closures.summaries.get(&n).cloned() {
                for cap in child_sum.captures {
                    if cap.outer_decl.index() < lo || cap.outer_decl.index() > hi {
                        self.record_outer_use(
                            cap.at,
                            cap.outer_decl,
                            cap.ty,
                            cap.kind == CaptureKind::InoutBorrow,
                            cap.kind == CaptureKind::ByValue && !is_copy(self.s, cap.ty),
                            is_move,
                            closed_list,
                            explicit_items,
                            recorded_outer,
                            summary,
                            outer_state,
                        );
                    }
                }
            }
            return;
        }
        match t.kind(n) {
            K::None | K::Int | K::Real | K::Bool | K::Char | K::Str | K::Unit | K::KeyPath | K::ImplicitMember | K::Hole | K::Rest => {}
            K::Quote => {
                let body = t.child(n, 0);
                if t.kind(body) == K::Block {
                    let bstart = super::first(t, body).index();
                    let mut k = body.index();
                    let mut exprs: SmallVec<[NodeId; 4]> = SmallVec::new();
                    while k > bstart {
                        k -= 1;
                        let cur = NodeId::new(k as i32);
                        match t.kind(cur) {
                            K::Quote => k = super::first(t, cur).index(),
                            K::Insert => {
                                let expr = t.child(cur, 0);
                                if expr.is_valid() && t.kind(expr) != K::None {
                                    exprs.push(expr);
                                }
                                k = super::first(t, cur).index();
                            }
                            _ => {}
                        }
                    }
                    for expr in exprs.into_iter().rev() {
                        self.scan_closure_body(
                            expr,
                            lo,
                            hi,
                            is_move,
                            closed_list,
                            explicit_items,
                            recorded_outer,
                            summary,
                            outer_state,
                            closures,
                        );
                    }
                }
            }
            K::Closure | K::MoveClosure => {
                // Analyze nested closure first, then propagate any outer captures that belong outside `[lo..=hi]`.
                self.analyze_closure(n, outer_state, closures);
                if let Some(child_sum) = closures.summaries.get(&n).cloned() {
                    for cap in child_sum.captures {
                        if cap.outer_decl.index() < lo || cap.outer_decl.index() > hi {
                            self.record_outer_use(
                                cap.at,
                                cap.outer_decl,
                                cap.ty,
                                cap.kind == CaptureKind::InoutBorrow,
                                cap.kind == CaptureKind::ByValue && !is_copy(self.s, cap.ty),
                                is_move,
                                closed_list,
                                explicit_items,
                                recorded_outer,
                                summary,
                                outer_state,
                            );
                        }
                    }
                }
            }
            K::Fn if t.kind(t.child(n, 4)) != K::None => {
                self.analyze_closure(n, outer_state, closures);
            }
            K::Assign => {
                let (lhs, rhs) = (t.child(n, 0), t.child(n, 1));
                self.scan_closure_body(
                    rhs,
                    lo,
                    hi,
                    is_move,
                    closed_list,
                    explicit_items,
                    recorded_outer,
                    summary,
                    outer_state,
                    closures,
                );
                self.record_place_mutation(
                    lhs,
                    lo,
                    hi,
                    is_move,
                    closed_list,
                    explicit_items,
                    recorded_outer,
                    summary,
                    outer_state,
                    closures,
                );
            }
            K::Call => {
                let callee = t.child(n, 0);
                if let Some(plan) = self.side.partial_call(n).cloned() {
                    if let Some(recv) = plan.receiver {
                        self.scan_closure_body(
                            recv,
                            lo,
                            hi,
                            is_move,
                            closed_list,
                            explicit_items,
                            recorded_outer,
                            summary,
                            outer_state,
                            closures,
                        );
                    } else if plan.callee.is_none() {
                        self.scan_closure_body(
                            callee,
                            lo,
                            hi,
                            is_move,
                            closed_list,
                            explicit_items,
                            recorded_outer,
                            summary,
                            outer_state,
                            closures,
                        );
                    }
                    let fn_header = plan.callee.and_then(|f| match self.s.entities.header(f) {
                        Some(Header::Function(h)) => Some(h),
                        _ => None,
                    });
                    let skip = usize::from(plan.receiver.is_some());
                    for (si, slot) in plan.slots.iter().enumerate() {
                        let crate::check::side::PartialSlot::Expr(arg_node) = *slot else { continue };
                        let mode = fn_header
                            .and_then(|h| h.params.get(si + skip))
                            .map_or(Mode::Default, |p| p.mode);
                        let inner = self.unwrap_call_arg(arg_node);
                        match mode {
                            Mode::Inout | Mode::Out => {
                                self.record_place_mutation(
                                    inner,
                                    lo,
                                    hi,
                                    is_move,
                                    closed_list,
                                    explicit_items,
                                    recorded_outer,
                                    summary,
                                    outer_state,
                                    closures,
                                );
                            }
                            Mode::Move => {
                                if let Some((decl, _, _)) = self.resolve_decl_for_capture(inner) {
                                    let ty = self.expr_type(inner).unwrap_or_else(|| self.s.types.error());
                                    if explicit_items.contains_key(&decl) || decl.index() < lo || decl.index() > hi {
                                        self.record_outer_use(
                                            inner,
                                            decl,
                                            ty,
                                            false,
                                            !is_copy(self.s, ty),
                                            is_move,
                                            closed_list,
                                            explicit_items,
                                            recorded_outer,
                                            summary,
                                            outer_state,
                                        );
                                        continue;
                                    }
                                }
                                self.scan_closure_body(
                                    inner,
                                    lo,
                                    hi,
                                    is_move,
                                    closed_list,
                                    explicit_items,
                                    recorded_outer,
                                    summary,
                                    outer_state,
                                    closures,
                                );
                            }
                            Mode::Default | Mode::In => {
                                self.scan_closure_body(
                                    inner,
                                    lo,
                                    hi,
                                    is_move,
                                    closed_list,
                                    explicit_items,
                                    recorded_outer,
                                    summary,
                                    outer_state,
                                    closures,
                                );
                            }
                        }
                        self.check_closure_arg_mode(arg_node, inner, mode, closures);
                    }
                    return;
                }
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
                    self.scan_closure_body(
                        callee,
                        lo,
                        hi,
                        is_move,
                        closed_list,
                        explicit_items,
                        recorded_outer,
                        summary,
                        outer_state,
                        closures,
                    );
                }
                all_args.extend_from_slice(&raw_args);
                let fn_header = match res {
                    Resolution::Entity(f) => match self.s.entities.header(f) {
                        Some(Header::Function(h)) => Some(h),
                        _ => None,
                    },
                    _ => None,
                };
                let mut pos_idx = 0usize;
                for &a in &all_args {
                    let (mode, inner) = if let Some(h) = fn_header {
                        if t.kind(a) == K::NamedArg {
                            let pname = t
                                .token(t.child(a, 0))
                                .filter(|&tok| self.tokens.get_kind(tok).is_identifier())
                                .map(|tok| self.tokens.get_identifier(tok));
                            let m = pname
                                .and_then(|id| h.params.iter().find(|p| p.name == id))
                                .map_or(Mode::Default, |p| p.mode);
                            (m, self.unwrap_call_arg(t.child(a, 1)))
                        } else {
                            while h.params.get(pos_idx).is_some_and(|p| matches!(p.kind, ParamKind::Const | ParamKind::Bake)) {
                                pos_idx += 1;
                            }
                            let p = h.params.get(pos_idx);
                            if p.is_some_and(|p| p.variadic.is_none()) {
                                pos_idx += 1;
                            }
                            (p.map_or(Mode::Default, |p| p.mode), self.unwrap_call_arg(a))
                        }
                    } else {
                        (Mode::Default, self.unwrap_call_arg(a))
                    };
                    match mode {
                        Mode::Inout | Mode::Out => {
                            self.record_place_mutation(
                                inner,
                                lo,
                                hi,
                                is_move,
                                closed_list,
                                explicit_items,
                                recorded_outer,
                                summary,
                                outer_state,
                                closures,
                            );
                        }
                        Mode::Move => {
                            if let Some((decl, _, _)) = self.resolve_decl_for_capture(inner) {
                                let ty = self.expr_type(inner).unwrap_or_else(|| self.s.types.error());
                                if explicit_items.contains_key(&decl) || decl.index() < lo || decl.index() > hi {
                                    self.record_outer_use(
                                        inner,
                                        decl,
                                        ty,
                                        false,
                                        !is_copy(self.s, ty),
                                        is_move,
                                        closed_list,
                                        explicit_items,
                                        recorded_outer,
                                        summary,
                                        outer_state,
                                    );
                                    continue;
                                }
                            }
                            self.scan_closure_body(
                                inner,
                                lo,
                                hi,
                                is_move,
                                closed_list,
                                explicit_items,
                                recorded_outer,
                                summary,
                                outer_state,
                                closures,
                            );
                        }
                        Mode::Default | Mode::In => {
                            self.scan_closure_body(
                                inner,
                                lo,
                                hi,
                                is_move,
                                closed_list,
                                explicit_items,
                                recorded_outer,
                                summary,
                                outer_state,
                                closures,
                            );
                        }
                    }
                    self.check_closure_arg_mode(a, inner, mode, closures);
                }
            }
            K::Name => {
                if let Some((decl, _, _)) = self.resolve_decl_for_capture(n)
                    && (explicit_items.contains_key(&decl) || decl.index() < lo || decl.index() > hi)
                {
                    let ty = self.expr_type(n).unwrap_or_else(|| self.s.types.error());
                    self.record_outer_use(
                        n,
                        decl,
                        ty,
                        false,
                        false,
                        is_move,
                        closed_list,
                        explicit_items,
                        recorded_outer,
                        summary,
                        outer_state,
                    );
                }
            }
            K::Block => {
                // Nested shorthand closure block inside this closure
                if n.index() != hi
                    && (self.walk.shorthand_blocks.contains_key(&n) || self.walk.closure_ret.contains_key(&n))
                    && t.kind(n) == K::Block
                {
                    self.analyze_closure(n, outer_state, closures);
                    if let Some(child_sum) = closures.summaries.get(&n).cloned() {
                        for cap in child_sum.captures {
                            if cap.outer_decl.index() < lo || cap.outer_decl.index() > hi {
                                self.record_outer_use(
                                    cap.at,
                                    cap.outer_decl,
                                    cap.ty,
                                    cap.kind == CaptureKind::InoutBorrow,
                                    cap.kind == CaptureKind::ByValue && !is_copy(self.s, cap.ty),
                                    is_move,
                                    closed_list,
                                    explicit_items,
                                    recorded_outer,
                                    summary,
                                    outer_state,
                                );
                            }
                        }
                    }
                    return;
                }
                let children: SmallVec<[NodeId; 8]> = t.nodes(n).collect();
                for c in children {
                    self.scan_closure_body(
                        c,
                        lo,
                        hi,
                        is_move,
                        closed_list,
                        explicit_items,
                        recorded_outer,
                        summary,
                        outer_state,
                        closures,
                    );
                }
            }
            _ => {
                let children: SmallVec<[NodeId; 4]> = t.nodes(n).collect();
                for c in children {
                    self.scan_closure_body(
                        c,
                        lo,
                        hi,
                        is_move,
                        closed_list,
                        explicit_items,
                        recorded_outer,
                        summary,
                        outer_state,
                        closures,
                    );
                }
            }
        }
    }

    /// Resolves `n` to `(decl, is_whole, param_idx)` including `K::CaptureItem` bindings.
    fn resolve_decl_for_capture(&self, mut n: NodeId) -> Option<(NodeId, bool, Option<usize>)> {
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
        match self.side.res(n) {
            Resolution::Local(decl) => Some((decl, is_whole, None)),
            Resolution::Param(idx) => {
                let pnode = self.param_nodes.get(idx as usize).copied()?;
                Some((pnode, is_whole, Some(idx as usize)))
            }
            Resolution::None => {
                let at = t.token(n)?;
                if !self.tokens.get_kind(at).is_identifier() {
                    return None;
                }
                let id = self.tokens.get_identifier(at);
                let decl = t.local(id, n)?;
                if matches!(t.kind(decl), K::Var | K::Param | K::VariadicParam | K::PatBind | K::CaptureItem) {
                    let p_idx = self.param_nodes.iter().position(|&p| p == decl);
                    Some((decl, is_whole, p_idx))
                } else {
                    None
                }
            }
            Resolution::Entity(_) => None,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn record_place_mutation(
        &mut self,
        lhs: NodeId,
        lo: usize,
        hi: usize,
        is_move: bool,
        closed_list: bool,
        explicit_items: &FastMap<NodeId, (CaptureKind, NodeId, TypeId)>,
        recorded_outer: &mut FastMap<NodeId, usize>,
        summary: &mut ClosureSummary,
        outer_state: &mut ModeState,
        closures: &mut ClosureTracker,
    ) {
        let t = self.tree;
        if let Some((decl, _, _)) = self.resolve_decl_for_capture(lhs)
            && (explicit_items.contains_key(&decl) || decl.index() < lo || decl.index() > hi)
        {
            let ty = self.expr_type(lhs).unwrap_or_else(|| self.s.types.error());
            self.record_outer_use(
                lhs,
                decl,
                ty,
                true,
                false,
                is_move,
                closed_list,
                explicit_items,
                recorded_outer,
                summary,
                outer_state,
            );
        }
        // Also scan any index sub-expressions inside `a[idx] = ...`.
        let mut cur = lhs;
        loop {
            match t.kind(cur) {
                K::Paren | K::Member => cur = t.child(cur, 0),
                K::Index => {
                    let children: SmallVec<[NodeId; 4]> = t.nodes(cur).collect();
                    for &idx in children.iter().skip(1) {
                        self.scan_closure_body(
                            idx,
                            lo,
                            hi,
                            is_move,
                            closed_list,
                            explicit_items,
                            recorded_outer,
                            summary,
                            outer_state,
                            closures,
                        );
                    }
                    cur = children[0];
                }
                _ => break,
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn record_outer_use(
        &mut self,
        use_node: NodeId,
        decl: NodeId,
        ty: TypeId,
        mutated: bool,
        moved_non_copy: bool,
        is_move: bool,
        closed_list: bool,
        explicit_items: &FastMap<NodeId, (CaptureKind, NodeId, TypeId)>,
        recorded_outer: &mut FastMap<NodeId, usize>,
        summary: &mut ClosureSummary,
        outer_state: &mut ModeState,
    ) {
        // Explicit `K::CaptureItem` bound in this closure's own `[...]` list:
        if let Some(&(cap_kind, _, _)) = explicit_items.get(&decl) {
            if mutated {
                if cap_kind == CaptureKind::InBorrow {
                    let name = self.text(self.tree.child(decl, 1));
                    self.mode_error(
                        use_node,
                        Problem::ClosureModeViolation(format!(
                            "cannot mutate read-only captured variable `{name}`"
                        )),
                    );
                } else {
                    summary.bump_mode(ClosureReqMode::Inout, use_node);
                }
            }
            if moved_non_copy {
                if cap_kind != CaptureKind::ByValue {
                    let name = self.text(self.tree.child(decl, 1));
                    self.mode_error(
                        use_node,
                        Problem::ClosureModeViolation(format!(
                            "cannot move out of borrowed capture `{name}`"
                        ))
                        .help(format!("capture `{name}` as `move {name}` in `[...]`")),
                    );
                } else {
                    summary.bump_mode(ClosureReqMode::Move, use_node);
                }
            }
            return;
        }

        // Unlisted outer variable reference inside a closed `[...]` capture list -> `E328`!
        if closed_list {
            let name = self.decl_name(decl);
            self.mode_error(
                use_node,
                Problem::ClosureCaptureNotAllowed(format!(
                    "closure cannot capture `{name}` because it is not listed in `[...]`"
                ))
                .help(format!("add `{name}` (or `..`) to the closure's `[...]` capture list")),
            );
            return;
        }

        self.check_readable(use_node, decl, outer_state);
        summary.has_any_capture = true;

        let kind = if is_move {
            if !is_copy(self.s, ty) {
                if let Some(pi) = self.param_nodes.iter().position(|&p| p == decl)
                    && matches!(h_param_mode(self.header, pi), Mode::Default | Mode::In | Mode::Inout)
                {
                    let name = self.decl_name(decl);
                    self.mode_error(
                        use_node,
                        Problem::BadArgMode(format!(
                            "cannot move borrowed parameter `{name}` into `move` closure"
                        ))
                        .help(format!("change parameter `{name}` to `move`, or mark its type `@copy`")),
                    );
                } else {
                    outer_state
                        .vars
                        .insert(decl, VarState::Moved(self.tree.span(use_node).start_index()));
                }
            }
            if mutated {
                summary.bump_mode(ClosureReqMode::Inout, use_node);
            }
            if moved_non_copy {
                summary.bump_mode(ClosureReqMode::Move, use_node);
            }
            CaptureKind::ByValue
        } else if mutated {
            summary.bump_mode(ClosureReqMode::Inout, use_node);
            CaptureKind::InoutBorrow
        } else if moved_non_copy {
            summary.bump_mode(ClosureReqMode::Move, use_node);
            outer_state
                .vars
                .insert(decl, VarState::Moved(self.tree.span(use_node).start_index()));
            CaptureKind::ByValue
        } else {
            CaptureKind::InBorrow
        };

        if let Some(&slot) = recorded_outer.get(&decl) {
            let cur = &mut summary.captures[slot];
            // Escalate InBorrow -> InoutBorrow / ByValue if later uses need stronger mode.
            if cur.kind == CaptureKind::InBorrow && kind != CaptureKind::InBorrow {
                cur.kind = kind;
            }
        } else {
            let slot = summary.captures.len();
            recorded_outer.insert(decl, slot);
            summary.captures.push(CaptureFact { outer_decl: decl, at: use_node, ty, kind });
        }
    }

    fn check_closure_arg_mode(
        &mut self,
        arg_node: NodeId,
        inner: NodeId,
        param_mode: Mode,
        closures: &ClosureTracker,
    ) {
        let Some(cl) = self.resolve_closure_node(inner, closures) else {
            return;
        };
        let Some(sum) = closures.summaries.get(&cl) else {
            return;
        };
        match (param_mode, sum.req()) {
            (Mode::Default | Mode::In, ClosureReqMode::Inout) => {
                let err = Problem::ClosureModeViolation(
                    "closure mutates captured state and cannot be passed to a read-only `in` parameter".into(),
                )
                .help("accept the closure as `inout` (e.g. `f: inout fn(...)`), or avoid mutating captured variables");
                let err = if let Some(culprit) = sum.mut_culprit {
                    err.note(self.tree.span(culprit).start_index(), "captured variable is mutated here")
                } else {
                    err
                };
                self.mode_error(arg_node, err);
            }
            (Mode::Default | Mode::In | Mode::Inout, ClosureReqMode::Move) => {
                let err = Problem::ClosureModeViolation(
                    "closure consumes a captured value and requires a `move` function parameter".into(),
                )
                .help("accept the closure as `move` (e.g. `f: move fn(...)`)");
                let err = if let Some(culprit) = sum.move_culprit {
                    err.note(self.tree.span(culprit).start_index(), "captured value is moved here")
                } else {
                    err
                };
                self.mode_error(arg_node, err);
            }
            _ => {}
        }
    }

    /// Checks whether any closure inside escaping expression `val_node` borrows stack state or escapes as a
    /// 16-byte borrowed `fn(...)` view (`E330`). Auto-promotes `@copy` `in`-captures on escaping closures.
    fn check_closure_escape(&mut self, val_node: NodeId, is_return: bool, closures: &ClosureTracker) {
        let t = self.tree;
        let mut cur = val_node;
        while matches!(t.kind(cur), K::Paren | K::WithMode) {
            cur = t.child(cur, 0);
        }
        match t.kind(cur) {
            K::Tuple | K::Array => {
                let elems: SmallVec<[NodeId; 4]> = t.nodes(cur).collect();
                for e in elems {
                    self.check_closure_escape(e, is_return, closures);
                }
                return;
            }
            K::StructLit | K::ImplicitStruct => {
                let fields: SmallVec<[NodeId; 4]> = t.nodes(cur).collect();
                for f in fields {
                    if t.kind(f) == K::FieldInit {
                        self.check_closure_escape(t.child(f, 1), is_return, closures);
                    } else if t.kind(f) == K::StructBase {
                        self.check_closure_escape(t.child(f, 0), is_return, closures);
                    }
                }
                return;
            }
            _ => {}
        }
        let Some(cl) = self.resolve_closure_node(cur, closures) else {
            return;
        };
        let Some(sum) = closures.summaries.get(&cl) else {
            return;
        };
        if !sum.has_any_capture {
            return;
        }
        // 1. Check each capture for `inout` or non-`@copy` `in` borrow escape.
        let mut had_capture_err = false;
        let mut needs_escape_copy = false;
        for cap in &sum.captures {
            match cap.kind {
                CaptureKind::InoutBorrow => {
                    let name = self.decl_name(cap.outer_decl);
                    self.mode_error(
                        cur,
                        Problem::ClosureEscape(format!(
                            "closure capturing `{name}` by `inout` cannot escape its defining scope"
                        ))
                        .note(self.tree.span(cap.at).start_index(), format!("`{name}` is mutably borrowed here"))
                        .help(format!("capture `{name}` by `move` or compute a snapshot value `[n = ...]` instead")),
                    );
                    had_capture_err = true;
                }
                CaptureKind::InBorrow => {
                    if is_copy(self.s, cap.ty) && !is_pinned(self.s, cap.ty) {
                        needs_escape_copy = true;
                    } else {
                        let name = self.decl_name(cap.outer_decl);
                        self.mode_error(
                            cur,
                            Problem::ClosureEscape(format!(
                                "escaping closure borrows non-`@copy` variable `{name}`"
                            ))
                            .note(self.tree.span(cap.at).start_index(), format!("`{name}` is borrowed here"))
                            .help(format!("use `move {{ ... }}` or `[move {name}]` to transfer ownership")),
                        );
                        had_capture_err = true;
                    }
                }
                CaptureKind::ByValue => {}
            }
        }
        if needs_escape_copy {
            self.side.set_closure_flag(cl, CLOSURE_ESCAPE_COPY);
            let unwrapped = self.unwrap_closure(cl);
            if unwrapped != cl {
                self.side.set_closure_flag(unwrapped, CLOSURE_ESCAPE_COPY);
            }
        }
        // 2. A capturing closure cannot escape as a borrowed 16-byte `fn(...)` view (`{ fn_ptr, env_ptr }`),
        //    because `env_ptr` points to this function's stack frame. It MUST escape as `some fn(...)`!
        let escaping_ty = if is_return {
            Some(self.result())
        } else {
            self.expr_type(cur)
        };
        if !had_capture_err
            && escaping_ty.is_some_and(|ty| matches!(self.s.types.get(ty), Type::Fn { .. }))
        {
            self.mode_error(
                cur,
                Problem::ClosureEscape(
                    "capturing closure cannot escape as a borrowed `fn(...)` view".into(),
                )
                .help("return `some fn(...)` so the closure escapes by value with its captures inline, or make it captureless (`{ [] ... }`)"),
            );
        }
    }
}

#[inline]
fn h_param_mode(h: &crate::types::header::FnHeader, idx: usize) -> Mode {
    h.params.get(idx).map_or(Mode::Default, |p| p.mode)
}
