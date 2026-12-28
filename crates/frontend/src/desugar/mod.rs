//! Desugaring (frontend-arch.md section 10): a checked body to its core (`core::Body`), the stage between checking (`Body`)
//! and lowering (`Desugared`). It reads the tree and the checker's side table once; lowering then reads only the core.
//!
//! What it decides that lowering shouldn't: which function a call or an operator is (the checker's resolution, arguments in
//! the parameters' order), what a `for` iterates, what a pattern tests. A `for` over a range (`a..b`, `a..=b`, a
//! `Range`/`RangeInclusive` value) or a slice is a `Counted` loop with its bounds, which lowering makes `affine.for` or
//! `scf.for`; an iterator with `len` and `at` counts too; any other iterator goes through `next` (a loop that leaves when it
//! gives `.none`). A pattern is tests of tags, payloads and values with its bindings; `match` is a `Scope` its arms leave
//! with their value. Each loop says whether control leaves it other than by its condition (`exits`): only a loop that
//! doesn't can be a structured one. `defer`'s statements are written at each exit of their block.

mod borrow;
mod chain;
mod control;
pub mod core;
mod drops;
mod flow;
pub(crate) mod outline;
mod linear;
mod moves;
mod place;
pub use moves::{MovedRead, Why};
mod temporaries;
mod expr;
mod pattern;

use dark_lang_common::index::Index;
use dark_lang_common::value_store::IdentifierId;
use smallvec::SmallVec;

use self::core::{Arg, Body, ClosureBody, ClosureCapture, CoreId, CoreRange, DropTarget, Kind, Local, LocalId, LoopId, Node, Place, Root};
use crate::check::side::{CheckedQuote, ExpandedCode, Resolution, Side, SpliceValue};
use crate::comptime::expansion::{ExpansionLoc, ExpansionRange, SpliceSpanMap, node_byte_span};
use crate::comptime::value::CtValue;
use crate::ids::{EntityId, FileId, TypeId};
use crate::session::Session;
use crate::syntax::{NodeId, NodeKind as K, Tokens, Tree};
use crate::types::header::{FnHeader, Header, Mode};
use crate::types::ty::Type;

/// Why desugaring stopped: the headers it needs and that aren't made yet (the task waits on them and starts over), or
/// what isn't desugared yet, and where.
pub enum Stop {
    Need(Vec<crate::units::Key>),
    Fail(String),
}

/// The core of the function (or computed expression) `e`, whose body is checked, read through `side` and `h` (its own, or
/// an instance's).
pub fn desugar(s: &Session, stages: &crate::units::Stages, e: EntityId, side: &Side, h: &FnHeader) -> Result<Body, Stop> {
    let need = std::cell::RefCell::new(Vec::new());
    let out = run(s, stages, e, side, h, &need, false);
    let need = need.into_inner();
    match out {
        _ if !need.is_empty() => Err(Stop::Need(need)),
        Ok(b) => Ok(b),
        Err(e) => Err(Stop::Fail(e)),
    }
}

/// What `e`'s body, and each closure in it, reads after having moved it. Any checked body has an answer, a generic
/// one included: what only its instances can tell is taken as only reading the names written there.
pub fn moved_reads(
    s: &Session,
    stages: &crate::units::Stages,
    e: EntityId,
    side: &Side,
    h: &FnHeader,
) -> Result<Vec<(Option<IdentifierId>, MovedRead)>, Stop> {
    let need = std::cell::RefCell::new(Vec::new());
    let out = run(s, stages, e, side, h, &need, true);
    let need = need.into_inner();
    if !need.is_empty() {
        return Err(Stop::Need(need));
    }
    let mut body = out.map_err(Stop::Fail)?;
    // where a call hands back a view, whether it can point into an argument is read off the argument's type
    let mut missing = Vec::new();
    for node in &body.nodes {
        let Kind::Call { args, .. } = node.kind else { continue };
        if node.ty == TypeId::INVALID || !crate::types::header::is_view_type(s, node.ty) {
            continue;
        }
        for &arg in body.args(args) {
            let ty = match arg {
                core::Arg::Value(v) => body.node(v).ty,
                core::Arg::Place(p) => p.ty,
                _ => TypeId::INVALID,
            };
            if ty != TypeId::INVALID {
                crate::types::header::missing_members(s, stages, ty, &mut missing);
            }
        }
    }
    if !missing.is_empty() {
        return Err(Stop::Need(missing));
    }
    let mut found = Vec::new();
    // an `out` slice is given with its header: its elements are what is unwritten, which the syntax check follows
    let unset: Vec<u16> = h
        .params
        .iter()
        .enumerate()
        .filter(|(_, p)| p.mode == crate::types::header::Mode::Out && !crate::check::Checker::is_slice_ty(s, p.ty))
        .map(|(i, _)| i as u16)
        .collect();
    // (an instance's linear values are the syntax check's still)
    if s.entities.instance_of(e).is_some() {
        body.owned = Box::default();
    }
    let consumer = consumer_of(s, e, h).filter(|_| s.entities.instance_of(e).is_none());
    let ends = s.fn_result(e, h) == s.types.unit();
    let tree = s.sources.tree(s.entities.get(e).file);
    collect(s, stages, tree, &body, Some(h), &unset, consumer, ends, &mut found);
    Ok(found)
}

/// A call a generic body makes to another function, with what says the type arguments it is given.
pub struct GenericCall {
    pub at: NodeId,
    pub f: EntityId,
    /// Each parameter given a value here, with the value's type.
    pub args: Vec<(usize, TypeId)>,
    pub result: TypeId,
}

/// What an instance of a generic body leaves unconsumed, and the calls it makes; `concrete` gives a type of the body its
/// meaning in the instance.
pub fn instance_linear(
    s: &Session,
    stages: &crate::units::Stages,
    e: EntityId,
    side: &Side,
    h: &FnHeader,
    concrete: &dyn Fn(TypeId) -> TypeId,
) -> Result<(Vec<MovedRead>, Vec<GenericCall>), Stop> {
    let need = std::cell::RefCell::new(Vec::new());
    let out = run(s, stages, e, side, h, &need, true);
    let need = need.into_inner();
    if !need.is_empty() {
        return Err(Stop::Need(need));
    }
    let body = out.map_err(Stop::Fail)?;
    let linear = linear::linear_targets(s, stages, &body, concrete, consumer_of(s, e, h));
    let ends = concrete(s.fn_result(e, h)) == s.types.unit();
    let found = moves::read_after_move(s, &body, &[], &linear, ends, Some(&unlowered(s, &body, h, &linear)))
        .into_iter()
        .filter(|read| matches!(read.why, Why::Unconsumed(_) | Why::OneBranch | Why::SkippableLoop))
        .collect();
    let calls = body
        .nodes
        .iter()
        .filter_map(|node| {
            let Kind::Call { f, args } = node.kind else { return None };
            let args = body
                .args(args)
                .iter()
                .enumerate()
                .filter_map(|(i, arg)| match *arg {
                    Arg::Value(v) => Some((i, concrete(body.node(v).ty))),
                    Arg::Place(p) => Some((i, concrete(p.ty))),
                    _ => None,
                })
                .collect();
            Some(GenericCall { at: node.at, f, args, result: concrete(node.ty) })
        })
        .collect();
    Ok((found, calls))
}

/// Which of the linear values each part of `body` left to the instance names.
fn unlowered(s: &Session, body: &Body, h: &FnHeader, linear: &[linear::Linear]) -> moves::Instance {
    let mut named = Vec::new();
    for (i, node) in body.nodes.iter().enumerate() {
        let Kind::Fold { file, node } = node.kind else { continue };
        let tree = s.sources.tree(file);
        let tokens = s.sources.lexed(file);
        let mut names: dark_lang_adt::map::FastSet<IdentifierId> = Default::default();
        let mut stack = vec![node];
        while let Some(n) = stack.pop() {
            if tree.kind(n) == K::Name
                && let Some(tok) = tree.token(n)
            {
                names.insert(tokens.get_identifier(tok));
            }
            stack.extend(tree.nodes(n));
        }
        for target in linear.iter().map(|l| l.target) {
            let name = match target {
                DropTarget::Local(l) => body.local(l).name,
                DropTarget::Param(p) => h.params.get(p as usize).map(|p| p.name),
            };
            if name.is_some_and(|name| names.contains(&name)) {
                named.push((CoreId(i as u32), target));
            }
        }
    }
    moves::Instance { named }
}

/// The receiver `e` consumes, when it is a `@drop` or `@drop(.explicit)` method.
fn consumer_of(s: &Session, e: EntityId, h: &FnHeader) -> Option<(DropTarget, TypeId)> {
    let first = h.params.first().filter(|p| p.mode == Mode::Move)?;
    let entity = s.entities.get(e);
    let tree = s.sources.tree(entity.file);
    // (a `#run` body has no attributes to have it)
    let attributes = tree.nodes(entity.node).next()?;
    tree.attr(s.sources.lexed(entity.file), attributes, s.common.drop).map(|_| (DropTarget::Param(0), first.ty))
}

fn collect(
    s: &Session,
    stages: &crate::units::Stages,
    tree: &crate::syntax::Tree,
    body: &Body,
    h: Option<&FnHeader>,
    unset: &[u16],
    consumer: Option<(DropTarget, TypeId)>,
    ends: bool,
    found: &mut Vec<(Option<IdentifierId>, MovedRead)>,
) {
    let linear = linear::linear_targets(s, stages, body, &|ty| ty, consumer);
    let named = |target| match target {
        DropTarget::Local(l) => body.local(l).name,
        DropTarget::Param(p) => h.and_then(|h| h.params.get(p as usize)).map(|p| p.name),
    };
    for mut read in moves::read_after_move(s, body, unset, &linear, ends, None) {
        let name = named(read.target);
        read.owner_name = read.owner.and_then(named);
        found.push((name, read));
    }
    for closure in &body.closures {
        // its `out` parameters, after the environment in `Param(0)`
        let unset: SmallVec<[u16; 4]> = closure
            .param_modes
            .iter()
            .zip(closure.params.iter())
            .enumerate()
            .filter(|&(_, (&mode, &ty))| mode == crate::types::header::Mode::Out && !crate::check::Checker::is_slice_ty(s, ty))
            .map(|(i, _)| 1 + i as u16)
            .collect();
        let from = found.len();
        collect(s, stages, tree, &closure.body, None, &unset, None, closure.result == s.types.unit(), found);
        // (the closure's header is not at hand: what is said of one of them is said where it is written)
        for (_, read) in &mut found[from..] {
            let DropTarget::Param(p) = read.target else { continue };
            if unset.contains(&p)
                && let Some(param) = tree.nodes(tree.child(closure.at, 1)).nth(p as usize - 1)
            {
                read.declared = param;
            }
        }
    }
}

fn run(
    s: &Session,
    stages: &crate::units::Stages,
    e: EntityId,
    side: &Side,
    h: &FnHeader,
    need: &std::cell::RefCell<Vec<crate::units::Key>>,
    lenient: bool,
) -> Result<Body, String> {
    let entity = s.entities.get(e);
    let file = entity.file;
    let tree = s.sources.tree(file);
    let comptime = s.entities.is_computed(e);
    let body_node = if comptime { entity.node } else { tree.child(tree.child(entity.node, 3), 4) };
    let est_nodes = if comptime {
        16
    } else {
        (body_node.index().saturating_sub(crate::check::first(tree, body_node).index()) + 1).clamp(16, 1024)
    };
    let mut d = Desugarer {
        s,
        me: e,
        default_owner: None,
        file,
        tree,
        tokens: s.sources.lexed(file),
        side,
        h,
        nodes: Vec::with_capacity(est_nodes),
        locals: Vec::with_capacity((est_nodes / 16).clamp(8, 64)),
        args: Vec::with_capacity(est_nodes),
        items: Vec::with_capacity(est_nodes),
        fields: Vec::new(),
        exp_locs: Vec::new(),
        closures: Vec::new(),
        ct_quotes: Vec::new(),
        ct_token_quotes: Vec::new(),
        ct_interps: Vec::new(),
        const_args: Vec::new(),
        inst_consts: s.entities.instance_of(e).map_or_else(Vec::new, |of| of.const_binders.to_vec()),
        local_consts: Vec::new(),
        loop_hints: Vec::new(),
        call_tailcalls: Vec::new(),
        posts: Vec::new(),
        contract: Vec::new(),
        entry_olds: Vec::new(),
        measure: None,
        pending_checks: None,
        olds: Vec::new(),
        parallel_reduces: SmallVec::new(),
        in_reduce: false,
        closure_state: None,
        local_of: SmallVec::new(),
        ref_locals: SmallVec::new(),
        current_scope: 0,
        next_scope: 1,
        expansion_at: None,
        active_exp: None,
        splices: None,
        quote_frames: SmallVec::new(),
        errors: SmallVec::new(),
        inline_frames: SmallVec::new(),
        spliced_olds: SmallVec::new(),
        active_inline_params: SmallVec::new(),
        loops: SmallVec::new(),
        next_loop: 0,
        label: None,
        block_depth: 0,
        defers: SmallVec::new(),
        context_statement: [None; 2],
        spliced: Vec::new(),
        contextless: h.contextless || h.export.as_ref().is_some_and(|e| e.cc != "dark"),
        owned_targets: SmallVec::new(),
        drop_facts: Default::default(),
        views: SmallVec::new(),
        bool_ty: None,
        slice_u8_ty: None,
        expanding_curried: None,
        stages,
        need,
        lift: None,
        lenient,
    };
    let base_fn = s.entities.instance_of(e).map_or(e, |of| of.f);
    let is_mem_forget = s.well_known.mem_forget == Some(base_fn);
    let is_auto_drop_fn = !comptime && {
        let attrs = tree.child(entity.node, 0);
        tree.attr(s.sources.lexed(file), attrs, s.common.drop).is_some()
            && crate::types::header::parse_explicit_drop_attr(s, file, attrs).is_none()
    };
    if !comptime && !is_mem_forget {
        for (i, p) in h.params.iter().enumerate() {
            if !matches!(p.kind, crate::types::header::ParamKind::Run | crate::types::header::ParamKind::Pack) {
                continue;
            }
            // (for the check a destructor owns its receiver too: what a pattern takes of it is to be consumed)
            if is_auto_drop_fn && i == 0 && !lenient {
                continue;
            }
            if p.mode == Mode::Move || p.mode_binder.is_some() {
                d.register_owned(DropTarget::Param(i as u16), p.ty);
            }
        }
    }
    if !comptime && tree.kind(body_node) == K::Block {
        d.lift = d.liftable_asserts(body_node);
    }
    let root = if comptime {
        let v = d.expr(entity.node)?;
        d.node(Kind::Return(Some(v)), s.types.unit(), entity.node)
    } else {
        match tree.kind(body_node) {
            K::ExprBody => {
                let raw = d.expr(tree.child(body_node, 0))?;
                let v = if d.returns_by_value() {
                    d.consume_moved(raw, body_node)
                } else {
                    raw
                };
                d.node(Kind::Return(Some(v)), s.types.unit(), body_node)
            }
            K::Block => d.block(body_node)?,
            K::IrBody => d.node(Kind::Unit, s.types.unit(), body_node),
            _ => return Err(d.not_yet(body_node, "a function with no body")),
        }
    };
    // a unit function's last expression may have a value, which nothing takes
    let eff_result = s.fn_result(e, h);
    let root = if !comptime && eff_result == s.types.unit() && tree.kind(body_node) == K::Block {
        d.discard(root, body_node)
    } else {
        root
    };
    d.settle_views();
    let (owned_targets, drop_facts) = (d.owned_targets, d.drop_facts);
    let mut body = Body {
        file,
        nodes: d.nodes,
        locals: d.locals,
        args: d.args,
        items: d.items,
        fields: d.fields,
        exp_locs: d.exp_locs,
        closures: d.closures,
        ct_quotes: d.ct_quotes,
        ct_token_quotes: d.ct_token_quotes,
        ct_interps: d.ct_interps,
        const_args: d.const_args,
        local_consts: d.local_consts.into_boxed_slice(),
        loop_hints: d.loop_hints.into_boxed_slice(),
        call_tailcalls: d.call_tailcalls.into_boxed_slice(),
        posts: d.posts.into_boxed_slice(),
        contract: d.contract.into_boxed_slice(),
        olds: d.entry_olds.into_boxed_slice(),
        measure: d.measure,
        root,
        owned: Box::default(),
        copies: side.copies.as_slice().into(),
    };
    // (the checker only asks what is read after a move: nothing is dropped for it)
    if lenient {
        body.owned = owned_targets.into_iter().collect();
        return Ok(body);
    }
    mark_closure_escapes(s, &mut body);
    let (owned, facts) = temporaries::own_temporaries(s, stages, &mut body, &owned_targets, &drop_facts);
    drops::insert_last_use_drops(s, &mut body, &owned, &facts);
    Ok(body)
}

/// Determines which [`ClosureBody`]s in `body` may escape their defining function.
/// A closure that is only called locally or passed to `in`/`inout` parameters of direct calls
/// does not escape (`escapes = false`) and keeps its environment on the stack with zero heap allocation.
pub(super) fn mark_closure_escapes(s: &Session, body: &mut Body) {
    if body.closures.is_empty() {
        return;
    }
    let n_cl = body.closures.len();
    let mut escapes = vec![false; n_cl];
    let mut local_to_cl: dark_lang_adt::map::FastMap<LocalId, usize> = dark_lang_adt::map::FastMap::default();

    let unwrap_block = |mut id: CoreId| -> CoreId {
        while let Kind::Block { value: Some(v), .. } = body.nodes[id.0 as usize].kind {
            id = v;
        }
        id
    };

    // Pass 1: map non-reassigned locals initialized directly from a `MakeClosure`.
    for node in &body.nodes {
        if let Kind::Let { local, value } = node.kind {
            let v = unwrap_block(value);
            if let Kind::MakeClosure { closure, .. } = body.nodes[v.0 as usize].kind {
                let ci = closure as usize;
                if body.locals[local.0 as usize].assigned {
                    escapes[ci] = true;
                } else {
                    local_to_cl.insert(local, ci);
                }
            }
        }
    }

    let mark_core = |id: CoreId, escapes: &mut [bool]| {
        let v = unwrap_block(id);
        match body.nodes[v.0 as usize].kind {
            Kind::MakeClosure { closure, .. } => escapes[closure as usize] = true,
            Kind::Local(l) => {
                if let Some(&ci) = local_to_cl.get(&l) {
                    escapes[ci] = true;
                }
            }
            _ => {}
        }
    };
    let mark_arg = |a: &Arg, escapes: &mut [bool]| match *a {
        Arg::Value(v) => mark_core(v, escapes),
        Arg::Place(p) => {
            if let Root::Local(l) = p.root
                && let Some(&ci) = local_to_cl.get(&l)
            {
                escapes[ci] = true;
            }
        }
        _ => {}
    };

    // Pass 2: mark any closure used in an escaping position.
    mark_core(body.root, &mut escapes);
    for idx in 0..body.nodes.len() {
        match &body.nodes[idx].kind {
            Kind::Let { local, value } => {
                let v = unwrap_block(*value);
                if matches!(body.nodes[v.0 as usize].kind, Kind::Local(src) if src != *local) {
                    mark_core(v, &mut escapes);
                }
            }
            Kind::IndirectCall { args, .. } => {
                for a in body.args(*args) {
                    mark_arg(a, &mut escapes);
                }
            }
            Kind::Call { f, args, .. } => {
                let run_modes: Option<SmallVec<[(Mode, bool); 8]>> =
                    match s.entities.header(*f) {
                        Some(Header::Function(h)) => Some(
                            h.params
                                .iter()
                                .filter(|p| matches!(p.kind, crate::types::header::ParamKind::Run))
                                .map(|p| (p.mode, p.mode_binder.is_some() || p.variadic.is_some()))
                                .collect(),
                        ),
                        _ => None,
                    };
                let mut run_i = 0usize;
                for a in body.args(*args) {
                    if !matches!(a, Arg::Value(_) | Arg::Place(_)) {
                        continue;
                    }
                    let non_escaping_param = run_modes.as_ref().and_then(|ms| ms.get(run_i)).is_some_and(
                        |&(mode, dynamic)| {
                            !dynamic && matches!(mode, Mode::Default | Mode::In | Mode::Inout)
                        },
                    );
                    run_i += 1;
                    if !non_escaping_param {
                        mark_arg(a, &mut escapes);
                    }
                }
            }
            Kind::Block { .. }
            | Kind::Drop { .. }
            | Kind::MarkMoved(_) | Kind::Undefined(_)
            | Kind::IfAlive { .. }
            | Kind::Local(_)
            | Kind::Param(_)
            | Kind::Global(_)
            | Kind::Unit
            | Kind::Int(_)
            | Kind::BigInt(_)
            | Kind::Real(_)
            | Kind::Bool(_)
            | Kind::Const(_)
            | Kind::Bytes(_)
            | Kind::Unreachable
            | Kind::Continue(_) => {}
            Kind::Return(Some(v)) | Kind::Yield(Some(v)) | Kind::Break { value: Some(v), .. } => {
                mark_core(*v, &mut escapes);
            }
            Kind::Assign { value, .. } => mark_core(*value, &mut escapes),
            Kind::Struct(items)
            | Kind::Tuple(items)
            | Kind::Array(items)
            | Kind::Variant { payload: items, .. } => {
                for &it in body.items(*items) {
                    mark_core(it, &mut escapes);
                }
            }
            Kind::Union { value, .. }
            | Kind::Field { base: value, .. }
            | Kind::Element { base: value, .. }
            | Kind::ArrayElem { base: value, .. }
            | Kind::Payload { value, .. }
            | Kind::AddrOf(value)
            | Kind::Deref(value)
            | Kind::KeyPathSet { value, .. } => mark_core(*value, &mut escapes),
            Kind::If { then, otherwise, .. } => {
                mark_core(*then, &mut escapes);
                if let Some(els) = otherwise {
                    mark_core(*els, &mut escapes);
                }
            }
            Kind::Scope { body: inner, .. } => mark_core(*inner, &mut escapes),
            Kind::MakeClosure { captures, .. } | Kind::CallClosure { args: captures, .. } => {
                for a in body.args(*captures) {
                    mark_arg(a, &mut escapes);
                }
            }
            Kind::DynCall { receiver, args, .. } => {
                mark_core(*receiver, &mut escapes);
                for a in body.args(*args) {
                    mark_arg(a, &mut escapes);
                }
            }
            Kind::MakeDyn { source, .. } => match source {
                core::DynSource::Value(v) => mark_core(*v, &mut escapes),
                core::DynSource::Place(p) => {
                    if let Root::Local(l) = p.root
                        && let Some(&ci) = local_to_cl.get(&l)
                    {
                        escapes[ci] = true;
                    }
                }
            },
            Kind::Ir { values, .. } => {
                for &(_, v) in values.iter() {
                    mark_core(v, &mut escapes);
                }
            }
            _ => {}
        }
    }

    for (cl, esc) in body.closures.iter_mut().zip(escapes.iter().copied()) {
        cl.escapes = esc;
    }

    // Pass 2.5: optimize closure captures (dead-capture stripping, disjoint field capture,
    // and zero-copy move-by-ref for large non-escaping Copy captures).
    optimize_closure_captures(s, body);

    // Pass 3: if a non-escaping closure bound to a local is called unconditionally exactly once
    // on every path, drop its by-value captures at last use inside its own body so the closure
    // needs no `$drop` hook or `drop_glue` call.
    fn has_early_exit_or_branch(body: &Body, id: CoreId) -> bool {
        match &body.nodes[id.0 as usize].kind {
            Kind::Return(_)
            | Kind::Break { .. }
            | Kind::Continue(_)
            | Kind::Unreachable
            | Kind::If { .. }
            | Kind::While { .. }
            | Kind::Counted { .. }
            | Kind::Parallel(_)
            | Kind::Scope { .. }
            | Kind::IfAlive { .. }
            | Kind::Yield(_) => true,
            Kind::Block { stmts, value } => {
                body.items(*stmts).iter().any(|&s| has_early_exit_or_branch(body, s))
                    || value.is_some_and(|v| has_early_exit_or_branch(body, v))
            }
            Kind::Let { value, .. } | Kind::Assign { value, .. } => has_early_exit_or_branch(body, *value),
            Kind::Call { args, .. } | Kind::IndirectCall { args, .. } => body.args(*args).iter().any(|a| match a {
                Arg::Value(v) => has_early_exit_or_branch(body, *v),
                _ => false,
            }),
            _ => false,
        }
    }

    fn evaluates_unconditionally(body: &Body, id: CoreId, target: CoreId) -> bool {
        if id == target {
            return true;
        }
        match &body.nodes[id.0 as usize].kind {
            Kind::Let { value, .. }
            | Kind::Assign { value, .. }
            | Kind::Return(Some(value))
            | Kind::Union { value, .. }
            | Kind::Field { base: value, .. }
            | Kind::Element { base: value, .. }
            | Kind::ArrayElem { base: value, .. }
            | Kind::Payload { value, .. }
            | Kind::Deref(value)
            | Kind::AddrOf(value)
            | Kind::Not(value) => evaluates_unconditionally(body, *value, target),
            Kind::Struct(items) | Kind::Tuple(items) | Kind::Array(items) | Kind::Variant { payload: items, .. } => {
                body.items(*items).iter().any(|&it| evaluates_unconditionally(body, it, target))
            }
            Kind::Call { args, .. } | Kind::MakeClosure { captures: args, .. } => body.args(*args).iter().any(|a| match a {
                Arg::Value(v) => evaluates_unconditionally(body, *v, target),
                _ => false,
            }),
            Kind::IndirectCall { callee, args, .. } => {
                evaluates_unconditionally(body, *callee, target)
                    || body.args(*args).iter().any(|a| match a {
                        Arg::Value(v) => evaluates_unconditionally(body, *v, target),
                        _ => false,
                    })
            }
            Kind::Block { stmts, value } => {
                for &st in body.items(*stmts) {
                    if evaluates_unconditionally(body, st, target) {
                        return true;
                    }
                    if has_early_exit_or_branch(body, st) {
                        return false;
                    }
                }
                value.is_some_and(|v| evaluates_unconditionally(body, v, target))
            }
            _ => false,
        }
    }

    let mut called_once_cls: SmallVec<[usize; 4]> = SmallVec::new();
    for (&local, &ci) in &local_to_cl {
        if escapes[ci]
            || body.closures[ci].is_thin
            || !body.closures[ci].captures.iter().any(|c| !c.by_ref)
        {
            continue;
        }
        // Must have exactly one `Kind::Local(local)` reference in the entire body, used as `IndirectCall.callee`.
        let mut use_node: Option<CoreId> = None;
        let mut multiple = false;
        for (idx, node) in body.nodes.iter().enumerate() {
            if matches!(node.kind, Kind::Local(l) if l == local) {
                if use_node.is_some() {
                    multiple = true;
                    break;
                }
                use_node = Some(CoreId(idx as u32));
            }
        }
        if multiple {
            continue;
        }
        let Some(use_id) = use_node else { continue };
        let call_id = body.nodes.iter().enumerate().find_map(|(idx, node)| {
            matches!(node.kind, Kind::IndirectCall { callee, .. } if callee == use_id).then_some(CoreId(idx as u32))
        });
        let Some(call_id) = call_id else { continue };

        // Find the `Kind::Block` containing `Let { local, .. }` and check that `call_id` runs unconditionally after it.
        let guaranteed = body.nodes.iter().any(|node| {
            let Kind::Block { stmts, value } = node.kind else { return false };
            let list = body.items(stmts);
            let Some(pos) = list
                .iter()
                .position(|&st| matches!(body.nodes[st.0 as usize].kind, Kind::Let { local: l, .. } if l == local))
            else {
                return false;
            };
            for &st in &list[pos + 1..] {
                if evaluates_unconditionally(body, st, call_id) {
                    return true;
                }
                if has_early_exit_or_branch(body, st) {
                    return false;
                }
            }
            value.is_some_and(|v| evaluates_unconditionally(body, v, call_id))
        });
        if guaranteed {
            called_once_cls.push(ci);
        }
    }

    for ci in called_once_cls {
        let cl = &mut body.closures[ci];
        cl.called_once = true;
        if !cl.consumes_captures {
            let cap_targets: SmallVec<[(DropTarget, TypeId); 4]> = cl
                .captures
                .iter()
                .filter(|c| !c.by_ref)
                .map(|c| (DropTarget::Local(c.local), c.ty))
                .collect();
            drops::insert_last_use_drops(s, &mut cl.body, &cap_targets, &drops::DropFacts::default());
        }
    }
}

/// Approximate byte size of a closed type for closure-capture heuristics (returns a lower bound for structs).
fn approx_type_size(s: &Session, ty: TypeId, depth: u8) -> Option<u64> {
    if depth > 8 || s.types.is_open(ty) {
        return None;
    }
    match s.types.get(ty) {
        Type::Unit | Type::Never => Some(0),
        Type::Mask { lanes: 1, scalable: false } => Some(1),
        Type::Int { bits, lanes: 1, scalable: false, .. } => Some((u64::from(*bits) + 7) / 8),
        Type::Index { .. } | Type::Ptr { .. } => Some(8),
        Type::Float { format, lanes: 1, scalable: false } => Some(match format {
            crate::types::ty::FloatFormat::F16 | crate::types::ty::FloatFormat::BF16 => 2,
            crate::types::ty::FloatFormat::F32 => 4,
            crate::types::ty::FloatFormat::F64 => 8,
            crate::types::ty::FloatFormat::F128 => 16,
        }),
        Type::Fn { thin, .. } => Some(if *thin { 8 } else { 16 }),
        Type::Tuple { elems, .. } => {
            let mut sum = 0u64;
            for &e in elems.iter() {
                sum = sum.checked_add(approx_type_size(s, e, depth + 1)?)?;
            }
            Some(sum)
        }
        Type::Nominal { entity, args } if args.is_empty() => {
            let Header::Record(st) = s.entities.header(*entity)? else { return None };
            let mut sum = 0u64;
            for f in st.fields.iter() {
                sum = sum.checked_add(approx_type_size(s, f.ty, depth + 1)?)?;
            }
            Some(sum)
        }
        _ => None,
    }
}

/// True if `outer_l` may be mutated (or have its address taken outside `ignore_make_cl`) anywhere in `body`.
fn outer_local_mutated(body: &Body, outer_l: LocalId, ignore_make_cl: usize) -> bool {
    let place_uses = |p: &Place| matches!(p.root, Root::Local(l) if l == outer_l);
    for (idx, node) in body.nodes.iter().enumerate() {
        match &node.kind {
            Kind::Assign { place, .. } | Kind::KeyPathSet { place, .. } if place_uses(place) => return true,
            Kind::AddrOf(inner) if matches!(body.nodes[inner.0 as usize].kind, Kind::Local(l) if l == outer_l) => {
                return true;
            }
            Kind::MakeDyn { source: core::DynSource::Place(p), .. } if place_uses(p) => return true,
            Kind::Call { args, .. }
            | Kind::IndirectCall { args, .. }
            | Kind::DynCall { args, .. }
            | Kind::CallClosure { args, .. } => {
                if body.args(*args).iter().any(|a| matches!(a, Arg::Place(p) if place_uses(p))) {
                    return true;
                }
            }
            Kind::MakeClosure { captures, .. } if idx != ignore_make_cl => {
                if body.args(*captures).iter().any(|a| matches!(a, Arg::Place(p) if place_uses(p))) {
                    return true;
                }
            }
            _ => {}
        }
    }
    false
}

/// True if `local` is referenced anywhere in `cl_body` (nodes or args).
fn closure_body_uses_local(cl_body: &Body, local: LocalId) -> bool {
    if cl_body.args.iter().any(|a| matches!(a, Arg::Place(p) if matches!(p.root, Root::Local(l) if l == local))) {
        return true;
    }
    cl_body.nodes.iter().any(|node| match &node.kind {
        Kind::Local(l) => *l == local,
        Kind::Assign { place, .. } | Kind::KeyPathSet { place, .. } => {
            matches!(place.root, Root::Local(l) if l == local)
        }
        Kind::Drop { target, .. } | Kind::MarkMoved(target) | Kind::IfAlive { target, .. } => {
            *target == DropTarget::Local(local)
        }
        Kind::MakeDyn { source: core::DynSource::Place(p), .. } => {
            matches!(p.root, Root::Local(l) if l == local)
        }
        _ => false,
    })
}

/// True if `local` is used as a mutable/addressable place or drop/move target in `cl_body`.
fn closure_local_has_place_or_drop_use(cl_body: &Body, local: LocalId) -> bool {
    if cl_body.args.iter().any(|a| matches!(a, Arg::Place(p) if matches!(p.root, Root::Local(l) if l == local))) {
        return true;
    }
    cl_body.nodes.iter().any(|node| match &node.kind {
        Kind::Assign { place, .. } | Kind::KeyPathSet { place, .. } => {
            matches!(place.root, Root::Local(l) if l == local)
        }
        Kind::Drop { target, .. } | Kind::MarkMoved(target) | Kind::IfAlive { target, .. } => {
            *target == DropTarget::Local(local)
        }
        Kind::MakeDyn { source: core::DynSource::Place(p), .. } => {
            matches!(p.root, Root::Local(l) if l == local)
        }
        Kind::AddrOf(inner) if matches!(cl_body.nodes[inner.0 as usize].kind, Kind::Local(l) if l == local) => {
            true
        }
        _ => false,
    })
}

/// Counts direct parent references to each `CoreId` inside `cl_body` (used to verify every `Local` / `Deref`
/// flows exclusively into a single constant `Kind::Field`).
fn closure_single_field_projection(
    cl_body: &Body,
    local: LocalId,
    by_ref: bool,
) -> Option<(IdentifierId, TypeId, SmallVec<[usize; 4]>)> {
    if cl_body.locals[local.0 as usize].assigned || closure_local_has_place_or_drop_use(cl_body, local) {
        return None;
    }
    // Collect all `Kind::Local(local)` nodes.
    let mut local_nodes: SmallVec<[CoreId; 4]> = SmallVec::new();
    for (idx, node) in cl_body.nodes.iter().enumerate() {
        if matches!(node.kind, Kind::Local(l) if l == local) {
            local_nodes.push(CoreId(idx as u32));
        }
    }
    if local_nodes.is_empty() {
        return None;
    }
    // Count how many times each node in `cl_body` is referenced by another node (or `root` or `args`).
    let mut use_count = vec![0u32; cl_body.nodes.len()];
    use_count[cl_body.root.0 as usize] += 1;
    for a in &cl_body.args {
        if let Arg::Value(v) = *a {
            use_count[v.0 as usize] += 1;
        }
    }
    for &it in &cl_body.items {
        use_count[it.0 as usize] += 1;
    }
    let mut bump = |c: CoreId| use_count[c.0 as usize] += 1;
    for node in &cl_body.nodes {
        match &node.kind {
            Kind::Union { value, .. }
            | Kind::ArrayElem { base: value, .. }
            | Kind::Field { base: value, .. }
            | Kind::Element { base: value, .. }
            | Kind::Deref(value)
            | Kind::AddrOf(value)
            | Kind::Is { value, .. }
            | Kind::Payload { value, .. }
            | Kind::Not(value)
            | Kind::Let { value, .. }
            | Kind::Assign { value, .. }
            | Kind::Scope { body: value, .. }
            | Kind::IntAssume(value)
            | Kind::IntBase(value)
            | Kind::IntHolds { val: value, .. }
            | Kind::IfAlive { body: value, .. }
            | Kind::VTableMeta { vtable: value, .. }
            | Kind::DynUpcast { source: value, .. }
            | Kind::DynField { receiver: value, .. }
            | Kind::DynCall { receiver: value, .. }
            | Kind::IndirectCall { callee: value, .. }
            | Kind::KeyPathSet { value, .. } => bump(*value),
            Kind::ArrayIndex { base, index } | Kind::KeyPathGet { base, kp: index } => {
                bump(*base);
                bump(*index);
            }
            Kind::Compare { a, b, .. }
            | Kind::GenOp { lhs: a, rhs: b, .. }
            | Kind::TypeCmp { lhs: a, rhs: b, .. } => {
                bump(*a);
                bump(*b);
            }
            Kind::If { cond, then, otherwise } => {
                bump(*cond);
                bump(*then);
                if let Some(o) = otherwise {
                    bump(*o);
                }
            }
            Kind::While { cond, body, .. } => {
                if let Some(c) = cond {
                    bump(*c);
                }
                bump(*body);
            }
            Kind::Counted { start, end, body, .. } => {
                bump(*start);
                bump(*end);
                bump(*body);
            }
            Kind::Block { value: Some(v), .. }
            | Kind::Break { value: Some(v), .. }
            | Kind::Return(Some(v))
            | Kind::Yield(Some(v))
            | Kind::SliceFromArray { array: Some(v), .. }
            | Kind::TypeInfoField { ty_expr: Some(v), .. } => bump(*v),
            Kind::Assert { cond, msg, .. } => {
                bump(*cond);
                if let Some(m) = msg {
                    bump(*m);
                }
            }
            Kind::Panic { msg: Some(m) } => bump(*m),
            Kind::MakeDyn { source: core::DynSource::Value(v), .. } => bump(*v),
            Kind::Ir { values, .. } => {
                for &(_, v) in values.iter() {
                    bump(v);
                }
            }
            Kind::Parallel(p) => {
                for ax in p.axes.iter() {
                    bump(ax.start);
                    bump(ax.end);
                }
                bump(p.body);
            }
            _ => {}
        }
    }

    // For `by_ref`, every `Local(local)` must have use_count == 1 and be wrapped in `Deref`.
    let base_nodes: SmallVec<[CoreId; 4]> = if by_ref {
        let mut derefs = SmallVec::new();
        for &lid in &local_nodes {
            if use_count[lid.0 as usize] != 1 {
                return None;
            }
            let did = cl_body.nodes.iter().enumerate().find_map(|(i, n)| {
                matches!(n.kind, Kind::Deref(inner) if inner == lid).then_some(CoreId(i as u32))
            })?;
            derefs.push(did);
        }
        derefs
    } else {
        local_nodes
    };

    // Every `base_node` must have use_count == 1 and be the `base` of `Kind::Field` with the same `name`.
    let mut field_name: Option<IdentifierId> = None;
    let mut field_ty: Option<TypeId> = None;
    let mut field_node_idxs: SmallVec<[usize; 4]> = SmallVec::new();
    for &bid in &base_nodes {
        if use_count[bid.0 as usize] != 1 {
            return None;
        }
        let (fidx, name, ty) = cl_body.nodes.iter().enumerate().find_map(|(i, n)| match n.kind {
            Kind::Field { base, name } if base == bid => Some((i, name, n.ty)),
            _ => None,
        })?;
        match field_name {
            None => {
                field_name = Some(name);
                field_ty = Some(ty);
            }
            Some(prev) if prev != name => return None,
            _ => {}
        }
        field_node_idxs.push(fidx);
    }
    Some((field_name?, field_ty?, field_node_idxs))
}

/// Optimizes closure captures in `body`:
/// - **Dead-capture stripping**: removes captures never referenced inside the closure body.
/// - **Disjoint field capture**: when a struct capture is only read through one small `Copy` field, captures
///   that field by value instead of the whole struct / pointer.
/// - **Zero-copy move-by-ref**: converts large (`> 16 B`) non-escaping `Copy` by-value captures into `by_ref`
///   borrows when neither the closure nor the outer function mutates the source variable.
fn optimize_closure_captures(s: &Session, body: &mut Body) {
    let make_closures: SmallVec<[(usize, u32, CoreRange); 4]> = body
        .nodes
        .iter()
        .enumerate()
        .filter_map(|(idx, node)| match node.kind {
            Kind::MakeClosure { closure, captures } => Some((idx, closure, captures)),
            _ => None,
        })
        .collect();

    for (mc_idx, ci, range) in make_closures {
        let cl = &body.closures[ci as usize];
        if cl.is_thin || cl.contextless || cl.captures.is_empty() {
            continue;
        }
        let old_args: SmallVec<[Arg; 4]> = body.args(range).iter().copied().collect();
        if old_args.len() != cl.captures.len() {
            continue;
        }
        let old_caps: SmallVec<[core::ClosureCapture; 4]> = cl.captures.iter().copied().collect();
        let escapes = cl.escapes;
        let consumes_captures = cl.consumes_captures;

        let mut new_caps: SmallVec<[core::ClosureCapture; 4]> = SmallVec::with_capacity(old_caps.len());
        let mut new_args: SmallVec<[Arg; 4]> = SmallVec::with_capacity(old_args.len());
        let mut changed = false;

        for (mut cap, mut arg) in old_caps.into_iter().zip(old_args.into_iter()) {
            // 1. Dead-capture stripping (#7a).
            if !closure_body_uses_local(&body.closures[ci as usize].body, cap.local) {
                let pure_arg = match arg {
                    Arg::Place(p) => matches!(p.root, Root::Local(_) | Root::Param(_)) && p.fields.is_empty(),
                    Arg::Value(v) => {
                        matches!(body.nodes[v.0 as usize].kind, Kind::Local(_) | Kind::Param(_))
                            && crate::types::header::is_copy(s, cap.ty)
                    }
                    _ => false,
                };
                if pure_arg {
                    changed = true;
                    continue;
                }
            }

            // 2. Disjoint field capture (#7b).
            let outer_local_for_field = match (cap.by_ref, arg) {
                (true, Arg::Place(p)) if p.fields.is_empty() => match p.root {
                    Root::Local(l) => Some(l),
                    _ => None,
                },
                (false, Arg::Value(v)) => match body.nodes[v.0 as usize].kind {
                    Kind::Local(l) => Some(l),
                    _ => None,
                },
                _ => None,
            };
            if let Some(outer_l) = outer_local_for_field
                && crate::types::header::is_copy(s, cap.ty)
                && !outer_local_mutated(body, outer_l, mc_idx)
                && let Some((field_name, field_ty, field_idxs)) =
                    closure_single_field_projection(&body.closures[ci as usize].body, cap.local, cap.by_ref)
                && crate::types::header::is_copy(s, field_ty)
                && approx_type_size(s, field_ty, 0).is_some_and(|sz| sz <= 16)
            {
                let orig_ty = cap.ty;
                let mc_at = body.nodes[mc_idx].at;
                let cl_body = &mut body.closures[ci as usize].body;
                for fidx in field_idxs {
                    cl_body.nodes[fidx].kind = Kind::Local(cap.local);
                }
                cl_body.locals[cap.local.0 as usize].ty = field_ty;
                cap.by_ref = false;
                cap.ty = field_ty;
                let base_id = CoreId(body.nodes.len() as u32);
                body.nodes.push(Node { kind: Kind::Local(outer_l), ty: orig_ty, at: mc_at });
                let field_id = CoreId(body.nodes.len() as u32);
                body.nodes.push(Node { kind: Kind::Field { base: base_id, name: field_name }, ty: field_ty, at: mc_at });
                arg = Arg::Value(field_id);
                changed = true;
                new_caps.push(cap);
                new_args.push(arg);
                continue;
            }

            // 2b. Field-level `by_ref` capture for non-`Copy` structs: if a `by_ref` capture of a struct
            // is only accessed through one field (e.g. `p.a`), capture `&p.a` directly so sibling fields
            // (`p.b`) remain independently mutable while the closure is live.
            if cap.by_ref
                && let Some(outer_l) = outer_local_for_field
                && !crate::types::header::is_copy(s, cap.ty)
                && matches!(s.types.get(cap.ty), Type::Nominal { entity, .. } if matches!(s.entities.header(*entity), Some(Header::Record(_))))
                && let Some((field_name, field_ty, field_idxs)) =
                    closure_single_field_projection(&body.closures[ci as usize].body, cap.local, true)
            {
                let orig_ty = cap.ty;
                let ptr_field_ty = s.types.intern(Type::Ptr { pointee: field_ty });
                let cl_body = &mut body.closures[ci as usize].body;
                for fidx in field_idxs {
                    let at = cl_body.nodes[fidx].at;
                    let ptr_id = CoreId(cl_body.nodes.len() as u32);
                    cl_body.nodes.push(Node { kind: Kind::Local(cap.local), ty: ptr_field_ty, at });
                    cl_body.nodes[fidx].kind = Kind::Deref(ptr_id);
                }
                cl_body.locals[cap.local.0 as usize].ty = ptr_field_ty;
                cap.ty = field_ty;
                let fstart = body.fields.len() as u32;
                body.fields.push(field_name);
                let fields_range = CoreRange { start: fstart, len: 1 };
                arg = Arg::Place(Place { root: Root::Local(outer_l), fields: fields_range, ty: orig_ty });
                changed = true;
                new_caps.push(cap);
                new_args.push(arg);
                continue;
            }

            // 3. Zero-copy move-by-ref for large (> 16 B) non-escaping Copy captures (#5).
            if !escapes
                && !cap.by_ref
                && !consumes_captures
                && !body.closures[ci as usize].body.locals[cap.local.0 as usize].assigned
                && !closure_local_has_place_or_drop_use(&body.closures[ci as usize].body, cap.local)
                && crate::types::header::is_copy(s, cap.ty)
                && approx_type_size(s, cap.ty, 0).is_some_and(|sz| sz > 16)
                && let Arg::Value(v) = arg
                && let Kind::Local(outer_l) = body.nodes[v.0 as usize].kind
                && !outer_local_mutated(body, outer_l, mc_idx)
            {
                let ptr_ty = s.types.intern(Type::Ptr { pointee: cap.ty });
                let cl_body = &mut body.closures[ci as usize].body;
                cl_body.locals[cap.local.0 as usize].ty = ptr_ty;
                let old_len = cl_body.nodes.len();
                for ni in 0..old_len {
                    if matches!(cl_body.nodes[ni].kind, Kind::Local(l) if l == cap.local) {
                        let at = cl_body.nodes[ni].at;
                        let ptr_node = CoreId(cl_body.nodes.len() as u32);
                        cl_body.nodes.push(Node { kind: Kind::Local(cap.local), ty: ptr_ty, at });
                        cl_body.nodes[ni].kind = Kind::Deref(ptr_node);
                    }
                }
                body.locals[outer_l.0 as usize].assigned = true;
                cap.by_ref = true;
                arg = Arg::Place(Place { root: Root::Local(outer_l), fields: CoreRange::EMPTY, ty: cap.ty });
                changed = true;
            }

            new_caps.push(cap);
            new_args.push(arg);
        }

        if changed {
            body.closures[ci as usize].captures = new_caps.into_boxed_slice();
            let start = body.args.len() as u32;
            body.args.extend(new_args);
            let new_range = CoreRange { start, len: body.args.len() as u32 - start };
            body.nodes[mc_idx].kind = Kind::MakeClosure { closure: ci, captures: new_range };
        }
    }
}

/// A loop or a labeled block being desugared: what `break` and `continue` find.
pub(super) struct Frame {
    pub(super) id: LoopId,
    pub(super) label: Option<IdentifierId>,
    /// Implicit Kotlin-style keyword label (`while`, `for`, `if`, `match`) for control-flow frames.
    pub(super) keyword: Option<IdentifierId>,
    /// When a finite `while` / `for` / value-`if` yields `Option(T)` from `break v`, holds `Some(Option(T))` so
    /// `break v` wraps `v` in `Option.some(v)`.
    pub(super) option_ty: Option<TypeId>,
    /// True when this frame can be targeted by a value-carrying keyword `break@kw val` (false for statement-only `if` without `else`).
    pub(super) value_target: bool,
    pub(super) exits: bool,
    /// What an unlabeled `break` leaves: a loop, or the first of a `for`'s clauses (not a labeled block, not a later clause).
    pub(super) head: bool,
    /// What `continue` goes on: a loop (not a block).
    pub(super) looping: bool,
    /// Block nesting depth when this frame began (a `break` runs `defer`s with depth > this).
    pub(super) defers: usize,
    /// How many owned targets there were when this frame began.
    pub(super) owned: u32,
}

/// Active quote expansion metadata for mapping each synthesized `core::Node` to its exact
/// line/col range inside `Session::expansions`.
/// What a block does when it is left.
#[derive(Clone, Copy)]
enum Deferred {
    /// A `defer`'s statement.
    Stmt(NodeId),
    /// Make the context that `saved` points at the current one again (`at`: the assignment that replaced it).
    Context { saved: LocalId, at: NodeId },
}

#[derive(Clone, Copy)]
pub(super) struct ActiveExpansion<'a> {
    pub(super) loc: ExpansionLoc,
    pub(super) rendered_len: u32,
    pub(super) span_map: &'a SpliceSpanMap,
}

/// Saved caller/outer-quote state pushed while desugaring an expanded `#code { ... }` quote.
#[derive(Clone, Copy)]
pub(super) struct QuoteFrame<'a> {
    pub(super) file: FileId,
    pub(super) tree: &'a Tree,
    pub(super) tokens: &'a Tokens,
    pub(super) side: &'a Side,
    pub(super) scope: u32,
    pub(super) expansion_at: Option<NodeId>,
    pub(super) active_exp: Option<ActiveExpansion<'a>>,
    pub(super) splices: Option<&'a [(NodeId, SpliceValue)]>,
}

/// How an inlined `@caller` callee's parameter maps to caller storage.
#[derive(Clone, Copy)]
pub(super) enum InlineParam {
    Local(LocalId, TypeId),
    Place(Place),
}

/// Where `return@ret val` inside an inlined `@caller` callee jumps.
#[derive(Clone, Copy)]
pub(super) enum CallerReturnTarget {
    /// Returns directly from the real enclosing function / closure (`Kind::Return`).
    EnclosingFn,
    /// Returns from an enclosing inlined `@caller` callee (`Kind::Break` to its normal return scope).
    InlineScope {
        to: LoopId,
        block_depth_base: usize,
        loops_base: usize,
    },
}

/// Saved caller frame pushed while desugar-inlining a `@caller` function call.
pub(super) struct InlineFrame<'a> {
    pub(super) callee_entity: EntityId,
    pub(super) saved_me: EntityId,
    pub(super) saved_file: FileId,
    pub(super) saved_tree: &'a Tree,
    pub(super) saved_tokens: &'a Tokens,
    pub(super) saved_side: &'a Side,
    pub(super) saved_h: &'a FnHeader,
    pub(super) saved_scope: u32,
    pub(super) saved_expansion_at: Option<NodeId>,
    pub(super) saved_active_exp: Option<ActiveExpansion<'a>>,
    pub(super) saved_splices: Option<&'a [(NodeId, SpliceValue)]>,
    pub(super) saved_inline_params: SmallVec<[(u16, InlineParam); 4]>,
    pub(super) block_depth_base: usize,
    pub(super) loops_base: usize,
    pub(super) normal_return_loop: LoopId,
    pub(super) caller_param: u16,
    pub(super) caller_return_target: CallerReturnTarget,
}

/// Identifies an outer binding captured by a closure.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum OuterKey {
    Local(u32, NodeId),
    Param(u16),
}

/// Snapshot of an outer binding available for capture by a child closure.
#[derive(Clone, Copy)]
pub(super) struct OuterSource {
    pub(super) key: OuterKey,
    pub(super) ty: TypeId,
    /// True when the outer binding is addressable (`Local` or `inout`/`out` `Param`).
    pub(super) addressable: bool,
    /// True when the outer binding may be mutated inside the closure or after the closure is created.
    pub(super) written: bool,
}

/// Per-closure desugaring state active while desugaring a lambda-lifted [`ClosureBody`].
pub(super) struct ClosureState {
    pub(super) is_move: bool,
    /// True when escaping closure auto-copies `@copy` (non-`Pinned`) `in` captures by value.
    pub(super) escape_copy: bool,
    /// Closure's own explicit parameters: `(decl_node, param_index_with_env_offset, ty, is_mut)`.
    pub(super) param_decls: SmallVec<[(NodeId, u16, TypeId, bool); 4]>,
    /// Outer bindings visible from the enclosing function / outer closures.
    pub(super) available_outer: SmallVec<[OuterSource; 16]>,
    /// Outer bindings explicitly forced to by-ref via body shorthands (`in v` / `inout v`).
    pub(super) forced_by_ref: SmallVec<[OuterKey; 4]>,
    /// `K::Var` statements (`a := v.clone()`) bubbled up to owned init-captures.
    pub(super) bubbled_vars: SmallVec<[NodeId; 4]>,
    /// Standalone `v.clone()` call nodes bubbled up to owned init-captures: `(call_node, cap_local, ty)`.
    pub(super) bubbled_clones: SmallVec<[(NodeId, LocalId, TypeId); 4]>,
    /// Captured outer bindings accumulated on demand during closure body desugaring.
    pub(super) captures: Vec<(OuterKey, ClosureCapture)>,
}

/// The leading asserts of a body that count as its `pre`.
#[derive(Clone, Copy)]
struct Lift {
    body: NodeId,
    /// The statements `from..to` of the body: the asserts, after any `pre` and `post` clauses.
    from: usize,
    to: usize,
    unchecked: bool,
}

/// What a pattern binds out of a named value is a view of it, until the body takes one of the names: then the value
/// is moved where `mark` stands, and the names own their parts.
pub(super) struct View {
    pub(super) mark: CoreId,
    pub(super) from: DropTarget,
    pub(super) binds: SmallVec<[LocalId; 4]>,
}

pub(super) struct Desugarer<'a> {
    pub(super) s: &'a Session,
    /// The function (or computed expression) desugared.
    pub(super) me: EntityId,
    /// The function whose parameter default is being lowered, for a default only the compile-time VM can compute.
    pub(super) default_owner: Option<EntityId>,
    pub(super) file: FileId,
    pub(super) tree: &'a Tree,
    pub(super) tokens: &'a Tokens,
    pub(super) side: &'a Side,
    pub(super) h: &'a FnHeader,
    pub(super) nodes: Vec<Node>,
    pub(super) locals: Vec<Local>,
    pub(super) args: Vec<Arg>,
    pub(super) items: Vec<CoreId>,
    pub(super) fields: Vec<IdentifierId>,
    /// Sparse sorted expansion-file ranges recorded for core nodes produced inside `Code` expansions.
    pub(super) exp_locs: Vec<(CoreId, ExpansionRange)>,
    /// Lowering only to check: what isn't lowered yet (a generic body has much of it) reads its names and goes on.
    pub(super) lenient: bool,
    /// Lambda-lifted closures defined inside this body.
    pub(super) closures: Vec<ClosureBody>,
    /// Compile-time `#code { ... }` quotes defined inside this body.
    pub(super) ct_quotes: Vec<core::CtQuoteData>,
    pub(super) ct_token_quotes: Vec<core::CtTokenQuoteData>,
    /// Compile-time interpolated strings `f"..."` defined inside this body.
    pub(super) ct_interps: Vec<core::CtInterpData>,
    pub(super) const_args: Vec<CtValue>,
    /// This instance's `$` arguments by parameter index (`InstanceOf.const_binders`): what a read of one is.
    pub(super) inst_consts: Vec<(u16, CtValue)>,
    /// Local compile-time constants declared in this body: `(name, value_node, ty)`.
    pub(super) local_consts: Vec<(IdentifierId, NodeId, TypeId)>,
    /// Sparse loop optimization hints recorded for `for`/`while` nodes with `with .{ ... }`.
    pub(super) loop_hints: Vec<(CoreId, core::LoopHints)>,
    pub(super) call_tailcalls: Vec<(CoreId, crate::types::header::TailCallMode)>,
    pub(super) posts: Vec<(crate::desugar::core::LocalId, CoreId)>,
    /// The body's own `pre`, and the bindings of the `old`s of its `post`s (see `Body::contract`).
    pub(super) contract: Vec<CoreId>,
    pub(super) entry_olds: Vec<CoreId>,
    pub(super) measure: Option<(CoreId, Option<CoreId>, bool)>,
    /// The `invariant`s and the rest of the `for` being desugared, as written.
    pub(super) pending_checks: Option<NodeId>,
    /// The local each `old(e)` call was kept in on entry.
    pub(super) olds: Vec<(NodeId, crate::desugar::core::LocalId)>,
    /// Active `for.parallel` reduction targets: `(target_decl, target_local, contrib_local, op, ty)`.
    pub(super) parallel_reduces: SmallVec<[(NodeId, LocalId, LocalId, core::ReduceOp, TypeId); 4]>,
    /// True while desugaring statements directly inside a `for.reduce` block.
    pub(super) in_reduce: bool,
    /// Active closure capture & parameter context (present only while desugaring a closure body).
    pub(super) closure_state: Option<ClosureState>,
    /// Whether what is being desugared is given no context: a contextless function's body, or such a closure's.
    pub(super) contextless: bool,
    /// Each declaration `(scope, decl_node)` -> its local (hygienic across quote expansions; inline for zero map allocs).
    pub(super) local_of: SmallVec<[(u32, NodeId, LocalId); 16]>,
    /// Pointer-backed mutable loop bindings (`for inout x in xs`): `(scope, decl_node, ptr_local, elem_ty)`.
    pub(super) ref_locals: SmallVec<[(u32, NodeId, LocalId, TypeId); 4]>,
    /// Active lexical scope id (`0` for the caller function; incremented per expanded quote for hygiene).
    pub(super) current_scope: u32,
    pub(super) next_scope: u32,
    /// Call-site `NodeId` in the caller's tree while desugaring an expanded quote (keeps `Node.at` valid for `Lowerer`).
    pub(super) expansion_at: Option<NodeId>,
    /// Active expansion-file location & offset map while desugaring a `CheckedQuote`.
    pub(super) active_exp: Option<ActiveExpansion<'a>>,
    /// Active splice table while desugaring a `CheckedQuote`.
    pub(super) splices: Option<&'a [(NodeId, SpliceValue)]>,
    /// Stack of saved caller / enclosing quote frames (empty when not inside a quote expansion).
    pub(super) quote_frames: SmallVec<[QuoteFrame<'a>; 2]>,
    /// The local each enclosing `??` holds its error in, for `$err`.
    pub(super) errors: SmallVec<[LocalId; 2]>,
    /// Stack of saved caller frames pushed while desugar-inlining `@caller` functions.
    pub(super) inline_frames: SmallVec<[InlineFrame<'a>; 2]>,
    /// The `old` values of the `post`s of callees being spliced, until each is bound where its callee is entered.
    pub(super) spliced_olds: SmallVec<[CoreId; 2]>,
    /// Parameter bindings for the currently active inlined `@caller` callee (empty outside inline calls).
    pub(super) active_inline_params: SmallVec<[(u16, InlineParam); 4]>,
    pub(super) loops: SmallVec<[Frame; 4]>,
    /// When currently desugaring the inner body expression of a curried placeholder closure, holds that root node.
    pub(super) expanding_curried: Option<NodeId>,
    pub(super) next_loop: u32,
    /// The label of the loop or block desugared next (`for x in xs outer@{ ... }`, `outer@{ ... }`).
    pub(super) label: Option<IdentifierId>,
    /// Current open block nesting depth (0 outside blocks, 1 in the outermost block, ...).
    pub(super) block_depth: usize,
    /// Flat stack of `(block_depth, deferred_stmt, inline_depth)` in source order (zero allocations per block without `defer`).
    defers: SmallVec<[(usize, Deferred, usize); 4]>,
    /// The statement of the innermost block being desugared (and the assignment it discards, if it is one), for telling an
    /// assignment of `context` that is a statement from one that isn't.
    context_statement: [Option<NodeId>; 2],
    /// Statements a statement being lowered adds to its block: a guard binds names for the rest of it.
    spliced: Vec<CoreId>,
    /// Owned droppable targets (`move` params and owned locals) in creation order; consumed by `drops::insert_last_use_drops`.
    pub(super) owned_targets: SmallVec<[(DropTarget, TypeId); 8]>,
    pub(super) drop_facts: drops::DropFacts,
    /// Names bound to parts of a named value: see [`View`].
    pub(super) views: SmallVec<[View; 2]>,
    /// Cached `bool` `TypeId` for this function.
    bool_ty: Option<TypeId>,
    /// Cached `Slice(u8)` `TypeId` for string literals in this function.
    pub(super) slice_u8_ty: Option<TypeId>,
    stages: &'a crate::units::Stages,
    /// The headers read and not made yet.
    need: &'a std::cell::RefCell<Vec<crate::units::Key>>,
    lift: Option<Lift>,
}

/// A pattern's tests (all must hold, in order: a later one may read what an earlier one checked) and its bindings.
#[derive(Default)]
pub(super) struct Tests {
    pub(super) conds: SmallVec<[CoreId; 4]>,
    pub(super) binds: SmallVec<[(LocalId, CoreId); 4]>,
}

impl<'a> Desugarer<'a> {
    pub(super) fn not_yet(&self, n: NodeId, what: &str) -> String {
        let at = self.tree.span(n).start_index();
        format!("{what} isn't lowered yet ({})", crate::lower::place(self.s, self.file, at))
    }

    /// The header of `e`; when it isn't made yet, its key is noted (the task waits on it) and there is none.
    #[inline]
    pub(super) fn header(&self, e: EntityId) -> Option<&'a Header> {
        let s: &'a Session = self.s;
        let h = s.entities.header(e);
        if h.is_none()
            && let Err(Some(key)) = self.stages.check_stage(crate::units::UnitId::Entity(e), crate::units::EntityStage::Header)
        {
            self.need.borrow_mut().push(key);
        }
        h
    }

    #[inline]
    pub(super) fn node(&mut self, kind: Kind, ty: TypeId, at: NodeId) -> CoreId {
        let mapped_at = self.expansion_at.unwrap_or(at);
        self.nodes.push(Node { kind, ty, at: mapped_at });
        let id = CoreId(self.nodes.len() as u32 - 1);
        if let Some(active) = self.active_exp {
            let range = self.quote_node_exp_range(active, at);
            self.exp_locs.push((id, range));
        }
        id
    }

    #[inline]
    pub(super) fn quote_node_exp_range(&self, active: ActiveExpansion<'_>, quote_node: NodeId) -> ExpansionRange {
        let src_len = self.s.sources.get(self.file).text.as_str().len();
        let (os, oe) = node_byte_span(self.tree, self.tokens, quote_node, src_len);
        let (rs, re) = active.span_map.map_span(os, oe, active.rendered_len);
        self.s
            .expansions
            .range_of_bytes(active.loc.byte_start + rs, active.loc.byte_start + re)
    }

    #[inline]
    pub(super) fn push_args(&mut self, slice: &[Arg]) -> CoreRange {
        if slice.is_empty() {
            return CoreRange::EMPTY;
        }
        let start = self.args.len() as u32;
        self.args.extend_from_slice(slice);
        CoreRange { start, len: slice.len() as u32 }
    }

    #[inline]
    pub(super) fn push_items(&mut self, slice: &[CoreId]) -> CoreRange {
        if slice.is_empty() {
            return CoreRange::EMPTY;
        }
        let start = self.items.len() as u32;
        self.items.extend_from_slice(slice);
        CoreRange { start, len: slice.len() as u32 }
    }

    #[inline]
    pub(super) fn push_fields(&mut self, slice: &[IdentifierId]) -> CoreRange {
        if slice.is_empty() {
            return CoreRange::EMPTY;
        }
        let start = self.fields.len() as u32;
        self.fields.extend_from_slice(slice);
        CoreRange { start, len: slice.len() as u32 }
    }

    #[inline]
    pub(super) fn lookup_local(&self, decl: NodeId) -> Option<LocalId> {
        let scope = self.current_scope;
        self.local_of.iter().rev().find(|&&(sc, d, _)| sc == scope && d == decl).map(|&(_, _, id)| id)
    }

    /// Looks up a closure's own explicit parameter declaration (`|x|` or `fn(x)`) -> `(param_index, ty)`.
    #[inline]
    pub(super) fn lookup_closure_param(&self, decl: NodeId) -> Option<(u16, TypeId)> {
        self.closure_state
            .as_ref()?
            .param_decls
            .iter()
            .find(|&&(d, _, _, _)| d == decl)
            .map(|&(_, idx, ty, _)| (idx, ty))
    }

    /// Captures an outer variable (`OuterKey`) into the active closure's env on demand, returning
    /// `(cap_local, ty, by_ref)` if `key` is visible from an enclosing scope.
    pub(super) fn capture_outer(&mut self, key: OuterKey, at: NodeId) -> Option<(LocalId, TypeId, bool)> {
        let state = self.closure_state.as_mut()?;
        if let Some(&(_, cap)) = state.captures.iter().find(|&&(k, _)| k == key) {
            return Some((cap.local, cap.ty, cap.by_ref));
        }
        let src = state.available_outer.iter().find(|s| s.key == key).copied()?;
        let forced = state.forced_by_ref.contains(&key);
        let can_copy = crate::types::header::is_copy_with_bounds(self.s, src.ty, &self.side.copies)
            && !crate::types::header::is_pinned(self.s, src.ty);
        let small_copy = can_copy
            && !src.written
            && !crate::lower::types::type_pass_by_ptr_with(self.s, self.stages, src.ty, false);
        let copy_val = (state.escape_copy && can_copy) || small_copy;
        let by_ref = (forced || (!state.is_move && !copy_val)) && src.addressable;
        let slot_ty = if by_ref {
            self.s.types.intern(Type::Ptr { pointee: src.ty })
        } else {
            src.ty
        };
        let local = self.hidden(at, slot_ty, false);
        let cap = ClosureCapture { local, ty: src.ty, by_ref };
        self.closure_state.as_mut().unwrap().captures.push((key, cap));
        if by_ref && let OuterKey::Local(sc, decl) = key {
            self.ref_locals.push((sc, decl, local, src.ty));
        }
        Some((local, src.ty, by_ref))
    }

    /// Snapshots all bindings visible from `self` for capture by a nested child closure.
    pub(super) fn snapshot_outer(&self) -> SmallVec<[OuterSource; 16]> {
        let mut out = SmallVec::<[OuterSource; 16]>::new();
        let mut push_unique = |src: OuterSource| {
            if !out.iter().any(|existing| existing.key == src.key) {
                out.push(src);
            }
        };
        for &(sc, decl, _, elem_ty) in &self.ref_locals {
            push_unique(OuterSource { key: OuterKey::Local(sc, decl), ty: elem_ty, addressable: true, written: false });
        }
        for &(sc, decl, l) in &self.local_of {
            let ty = self.locals[l.0 as usize].ty;
            push_unique(OuterSource { key: OuterKey::Local(sc, decl), ty, addressable: true, written: false });
        }
        if let Some(cs) = &self.closure_state {
            for &(decl, _, ty, is_mut) in &cs.param_decls {
                let addressable = is_mut || crate::types::header::is_pinned(self.s, ty);
                push_unique(OuterSource {
                    key: OuterKey::Local(self.current_scope, decl),
                    ty,
                    addressable,
                    written: is_mut,
                });
                if let Some(caller) = self.quote_frames.first()
                    && caller.scope != self.current_scope
                {
                    push_unique(OuterSource {
                        key: OuterKey::Local(caller.scope, decl),
                        ty,
                        addressable,
                        written: is_mut,
                    });
                }
            }
            for &src in &cs.available_outer {
                push_unique(src);
            }
        } else {
            for (i, p) in self.h.params.iter().enumerate() {
                if !matches!(p.kind, crate::types::header::ParamKind::Run | crate::types::header::ParamKind::Pack) {
                    continue;
                }
                let addressable = matches!(p.mode, Mode::Inout | Mode::Out)
                    || p.mode_binder.is_some()
                    || crate::types::header::is_pinned(self.s, p.ty);
                push_unique(OuterSource { key: OuterKey::Param(i as u16), ty: p.ty, addressable, written: false });
            }
        }
        out
    }

    /// Materializes a capture requested by a child closure as a parent [`Arg`] (`Arg::Place` for by-ref, `Arg::Value` for by-value).
    pub(super) fn materialize_capture(&mut self, at: NodeId, key: OuterKey, ty: TypeId, by_ref: bool) -> Result<Arg, String> {
        let arg = self.capture_arg(at, key, ty, by_ref)?;
        // what goes into a closure by value is the closure's from here: it is not dropped where it was
        match arg {
            Arg::Value(v) if !by_ref && !self.is_copy(ty) => Ok(Arg::Value(self.consume_moved(v, at))),
            arg => Ok(arg),
        }
    }

    fn capture_arg(&mut self, at: NodeId, key: OuterKey, ty: TypeId, by_ref: bool) -> Result<Arg, String> {
        match key {
            OuterKey::Local(sc, decl) => {
                // Check ref_local in `self` first (already holds `Ptr(ty)`!)
                if let Some(&(_, _, ptr_local, elem_ty)) = self.ref_locals.iter().find(|&&(s, d, _, _)| s == sc && d == decl) {
                    let ptr_ty = self.s.types.intern(Type::Ptr { pointee: elem_ty });
                    let p = self.node(Kind::Local(ptr_local), ptr_ty, at);
                    if by_ref {
                        return Ok(Arg::Value(p));
                    }
                    let v = self.node(Kind::Deref(p), elem_ty, at);
                    return Ok(Arg::Value(v));
                }
                if let Some(&(_, _, l)) = self.local_of.iter().find(|&&(s, d, _)| s == sc && d == decl) {
                    if by_ref {
                        self.locals[l.0 as usize].assigned = true;
                        return Ok(Arg::Place(Place { root: Root::Local(l), fields: CoreRange::EMPTY, ty }));
                    }
                    let v = self.node(Kind::Local(l), ty, at);
                    return Ok(Arg::Value(v));
                }
                if let Some((p_idx, p_ty)) = self.lookup_closure_param(decl) {
                    if by_ref {
                        return Ok(Arg::Place(Place { root: Root::Param(p_idx), fields: CoreRange::EMPTY, ty: p_ty }));
                    }
                    let v = self.node(Kind::Param(p_idx), p_ty, at);
                    return Ok(Arg::Value(v));
                }
                // Grandparent capture: transitively capture into `self` first!
                if let Some((cap_l, cap_ty, cap_ref)) = self.capture_outer(key, at) {
                    if cap_ref {
                        let ptr_ty = self.s.types.intern(Type::Ptr { pointee: cap_ty });
                        let p = self.node(Kind::Local(cap_l), ptr_ty, at);
                        if by_ref {
                            return Ok(Arg::Value(p));
                        }
                        let v = self.node(Kind::Deref(p), cap_ty, at);
                        return Ok(Arg::Value(v));
                    }
                    let v = self.node(Kind::Local(cap_l), cap_ty, at);
                    return Ok(Arg::Value(v));
                }
                Err(self.not_yet(at, "captured local"))
            }
            OuterKey::Param(i) => {
                if self.closure_state.is_some() {
                    if let Some((cap_l, cap_ty, cap_ref)) = self.capture_outer(key, at) {
                        if cap_ref {
                            let ptr_ty = self.s.types.intern(Type::Ptr { pointee: cap_ty });
                            let p = self.node(Kind::Local(cap_l), ptr_ty, at);
                            if by_ref {
                                return Ok(Arg::Value(p));
                            }
                            let v = self.node(Kind::Deref(p), cap_ty, at);
                            return Ok(Arg::Value(v));
                        }
                        let v = self.node(Kind::Local(cap_l), cap_ty, at);
                        return Ok(Arg::Value(v));
                    }
                    return Err(self.not_yet(at, "captured outer parameter"));
                }
                if by_ref {
                    Ok(Arg::Place(Place { root: Root::Param(i), fields: CoreRange::EMPTY, ty }))
                } else {
                    let v = self.node(Kind::Param(i), ty, at);
                    Ok(Arg::Value(v))
                }
            }
        }
    }

    fn local_ident(&self, decl: NodeId) -> Option<IdentifierId> {
        let id = match self.tree.kind(decl) {
            K::Var | K::Const | K::PatBind => self.ident(self.tree.child(decl, 1)),
            K::PatField => self.ident(self.tree.child(decl, 0)),
            _ => self.ident(decl),
        };
        id.filter(|&i| i != self.s.common.wildcard)
    }

    pub(super) fn local(&mut self, decl: NodeId, ty: TypeId) -> LocalId {
        let at = self.expansion_at.unwrap_or(decl);
        let name = self.local_ident(decl);
        self.locals.push(Local { ty, assigned: false, at, name });
        let id = LocalId(self.locals.len() as u32 - 1);
        self.local_of.push((self.current_scope, decl, id));
        id
    }

    /// A local nothing names (a `match`'s subject, an iterator).
    /// Binds what each `old(e)` under `cond` had on entry: the `let`s to put where the `post` is written, at the top of the body.
    fn keep_olds(&mut self, cond: NodeId) -> Result<SmallVec<[CoreId; 2]>, String> {
        use dark_lang_common::index::Index as _;
        let t = self.tree;
        let mut lets = SmallVec::new();
        for i in crate::check::first(t, cond).index()..=cond.index() {
            let call = NodeId::new(i as i32);
            if t.kind(call) != K::Call {
                continue;
            }
            let callee = t.child(call, 0);
            if t.kind(callee) != K::Name || self.ident(callee) != Some(self.s.common.old) {
                continue;
            }
            let Some(arg) = t.nodes(call).nth(1) else { continue };
            let value = self.expr(arg)?;
            let ty = self.ty_of(value);
            let local = self.hidden(call, ty, false);
            lets.push(self.node(Kind::Let { local, value }, self.s.types.unit(), call));
            self.olds.push((call, local));
        }
        Ok(lets)
    }

    pub(super) fn hidden(&mut self, at: NodeId, ty: TypeId, assigned: bool) -> LocalId {
        let at = self.expansion_at.unwrap_or(at);
        self.locals.push(Local { ty, assigned, at, name: None });
        LocalId(self.locals.len() as u32 - 1)
    }

    /// Desugars a checked `Code` expansion attached to CST node `n`.
    pub(super) fn desugar_expansion(&mut self, n: NodeId, exp: &'a ExpandedCode) -> Result<CoreId, String> {
        match exp {
            ExpandedCode::Empty => Ok(self.node(Kind::Unit, self.unit(), n)),
            ExpandedCode::CallerNode(arg) => self.expr(*arg),
            ExpandedCode::CallerLocal(decl) => {
                let caller_scope = self.quote_frames.first().map(|f| f.scope).unwrap_or(self.current_scope);
                let ty = self.ty(n)?;
                if let Some((ptr_local, elem_ty)) = self
                    .ref_locals
                    .iter()
                    .rev()
                    .find(|&&(scope, d, _, _)| scope == caller_scope && d == *decl)
                    .map(|&(_, _, l, ty)| (l, ty))
                {
                    let ptr_ty = self.s.types.intern(Type::Ptr { pointee: elem_ty });
                    let p = self.node(Kind::Local(ptr_local), ptr_ty, n);
                    Ok(self.node(Kind::Deref(p), elem_ty, n))
                } else if let Some(l) = self
                    .local_of
                    .iter()
                    .rev()
                    .find(|&&(sc, d, _)| sc == caller_scope && d == *decl)
                    .map(|&(_, _, id)| id)
                {
                    Ok(self.node(Kind::Local(l), ty, n))
                } else if ty == self.unit() {
                    Ok(self.node(Kind::Unit, ty, n))
                } else {
                    Err(self.not_yet(n, "a caller local declared where this can't see it"))
                }
            }
            ExpandedCode::Const(v) => {
                let ty = match self.side.ty(n) {
                    Some(t) => t,
                    None => self.ty(n)?,
                };
                Ok(self.node(Kind::Const(v.clone()), ty, n))
            }
            ExpandedCode::Quote(q) => self.desugar_checked_quote(n, q),
            ExpandedCode::Unrolled(arms) => {
                let is_ct_match = self.tree.builtin_form(n) == Some(crate::syntax::forms::BuiltinForm::CtMatch);
                let saved_side = self.side;
                let mut stmts: SmallVec<[CoreId; 8]> = SmallVec::with_capacity(arms.len());
                let res: Result<CoreId, String> = (|| {
                    for arm in arms.iter() {
                        let local_mark = self.local_of.len();
                        let ref_mark = self.ref_locals.len();
                        let const_mark = self.local_consts.len();
                        self.side = &arm.side;
                        let part = if self.tree.kind(arm.body) == K::Block {
                            self.block(arm.body)
                        } else {
                            self.expr(arm.body)
                        };
                        self.side = saved_side;
                        self.local_of.truncate(local_mark);
                        self.ref_locals.truncate(ref_mark);
                        self.local_consts.truncate(const_mark);
                        let part = part?;
                        match self.nodes[part.0 as usize].kind {
                            Kind::Unit => {}
                            Kind::Block { stmts: arm_stmts, value: None } if arm_stmts.len == 0 => {}
                            Kind::Block { stmts: arm_stmts, value: None } if arm_stmts.len == 1 => {
                                stmts.push(self.items[arm_stmts.start as usize]);
                            }
                            _ => stmts.push(part),
                        }
                    }
                    if !is_ct_match && stmts.len() >= 3 {
                        self.try_outline_unrolled(n, &mut stmts);
                    }
                    if stmts.len() == 1 && (is_ct_match || self.ty_of(stmts[0]) == self.unit()) {
                        return Ok(stmts[0]);
                    }
                    let unit = self.unit();
                    if stmts.is_empty() {
                        return Ok(self.node(Kind::Unit, unit, n));
                    }
                    let range = self.push_items(&stmts);
                    Ok(self.node(Kind::Block { stmts: range, value: None }, unit, n))
                })();
                self.side = saved_side;
                res
            }
        }
    }

    /// Hygienically desugars a [`CheckedQuote`] directly into the caller's `core::Body` arenas.
    pub(super) fn desugar_checked_quote(&mut self, call_at: NodeId, q: &'a CheckedQuote) -> Result<CoreId, String> {
        let saved = QuoteFrame {
            file: self.file,
            tree: self.tree,
            tokens: self.tokens,
            side: self.side,
            scope: self.current_scope,
            expansion_at: self.expansion_at,
            active_exp: self.active_exp,
            splices: self.splices,
        };
        self.quote_frames.push(saved);
        let new_scope = self.next_scope;
        self.next_scope += 1;
        self.file = q.file;
        self.tree = self.s.sources.tree(q.file);
        self.tokens = self.s.sources.lexed(q.file);
        self.side = &q.side;
        self.current_scope = new_scope;
        self.expansion_at = Some(self.expansion_at.unwrap_or(call_at));
        self.active_exp = q.exp_loc.map(|loc| ActiveExpansion {
            loc,
            rendered_len: q.rendered.len() as u32,
            span_map: &q.span_map,
        });
        self.splices = Some(&q.splices);

        let res = if self.tree.kind(q.body) == K::Block {
            let stmts: SmallVec<[NodeId; 4]> = self.tree.nodes(q.body).collect();
            match stmts.as_slice() {
                [] => Ok(self.node(Kind::Unit, self.unit(), call_at)),
                [only] if !matches!(self.tree.kind(*only), K::Var | K::Const | K::Defer) => self.stmt(*only),
                _ => self.block(q.body),
            }
        } else {
            self.expr(q.body)
        };

        let frame = self.quote_frames.pop().expect("balanced quote frame");
        self.file = frame.file;
        self.tree = frame.tree;
        self.tokens = frame.tokens;
        self.side = frame.side;
        self.current_scope = frame.scope;
        self.expansion_at = frame.expansion_at;
        self.active_exp = frame.active_exp;
        self.splices = frame.splices;
        res
    }

    /// Desugars a `K::Insert` splice inside an active quote expansion.
    pub(super) fn desugar_splice(&mut self, n: NodeId) -> Result<CoreId, String> {
        let Some(splices) = self.splices else {
            return Err(self.not_yet(n, "`#insert` outside a quote"));
        };
        let Some(idx) = splices.binary_search_by_key(&n, |&(k, _)| k).ok() else {
            return Err(self.not_yet(n, "unresolved `#insert` splice"));
        };
        match &splices[idx].1 {
            SpliceValue::Empty => Ok(self.node(Kind::Unit, self.unit(), n)),
            SpliceValue::Const { value, ty } => Ok(self.node(Kind::Const(value.clone()), *ty, n)),
            SpliceValue::Nested(inner) => {
                let at = self.expansion_at.unwrap_or(n);
                self.desugar_checked_quote(at, inner)
            }
            SpliceValue::CallerNode { node, .. } => {
                let node = *node;
                self.in_caller(node, |this| this.expr(node))
            }
        }
    }

    /// The caller's node the `#insert` at `n` splices, if that is what it splices.
    fn spliced_node(&self, n: NodeId) -> Option<NodeId> {
        let splices = self.splices?;
        let at = splices.binary_search_by_key(&n, |&(k, _)| k).ok()?;
        match splices[at].1 {
            SpliceValue::CallerNode { node, .. } => Some(node),
            _ => None,
        }
    }

    /// Runs `f` where the caller's `node`, spliced by `#insert`, is written.
    fn in_caller<R>(&mut self, node: NodeId, f: impl FnOnce(&mut Self) -> R) -> R {
        // the node is written in one of the frames' trees: the innermost one that has it (a macro expanded from another
        // macro's output is called from that output, not from the file). The frames from it up are set aside while `f`
        // runs in that context, so a splice inside it finds the caller of the caller.
        let at = self.quote_frames.iter().rposition(|fr| fr.side.contains(node)).unwrap_or(0);
        let aside: SmallVec<[QuoteFrame<'a>; 2]> = self.quote_frames.drain(at..).collect();
        let caller = aside[0];
        let saved = QuoteFrame {
            file: self.file,
            tree: self.tree,
            tokens: self.tokens,
            side: self.side,
            scope: self.current_scope,
            expansion_at: self.expansion_at,
            active_exp: self.active_exp,
            splices: self.splices,
        };
        self.file = caller.file;
        self.tree = caller.tree;
        self.tokens = caller.tokens;
        self.side = caller.side;
        self.current_scope = caller.scope;
        self.expansion_at = caller.expansion_at;
        self.active_exp = caller.active_exp;
        self.splices = caller.splices;
        let res = f(self);
        self.quote_frames.extend(aside);
        self.file = saved.file;
        self.tree = saved.tree;
        self.tokens = saved.tokens;
        self.side = saved.side;
        self.current_scope = saved.scope;
        self.expansion_at = saved.expansion_at;
        self.active_exp = saved.active_exp;
        self.splices = saved.splices;
        res
    }

    #[inline(always)]
    pub(super) fn unit(&self) -> TypeId {
        self.s.types.unit()
    }

    pub(super) fn bool_ty(&mut self) -> TypeId {
        if let Some(t) = self.bool_ty {
            return t;
        }
        let t = match self.s.well_known.default_bool.and_then(|e| self.header(e)) {
            Some(Header::Constant(CtValue::Type(t))) => *t,
            _ => self.s.types.intern(Type::Mask { lanes: 1, scalable: false }),
        };
        self.bool_ty = Some(t);
        t
    }

    #[inline(always)]
    pub(super) fn ty_of(&self, id: CoreId) -> TypeId {
        self.nodes[id.0 as usize].ty
    }

    /// The type of the value `n` is: a name's is its declaration's.
    pub(super) fn ty(&self, n: NodeId) -> Result<TypeId, String> {
        if self.expanding_curried == Some(n)
            && let Some(body_ty) = self.side.curried_body(n)
        {
            return Ok(body_ty);
        }
        let t = match self.tree.kind(n) {
            K::Paren | K::WithMode => return self.ty(self.tree.child(n, 0)),
            K::Name => match self.side.res(n) {
                Resolution::Local(decl) => {
                    if self.tree.kind(decl) == K::Capture {
                        self.side.ty(n)
                    } else if self.side.contains(decl) {
                        self.side.ty(decl).or_else(|| self.side.ty(n))
                    } else if let Some(l) = self.local_of.iter().rev().find_map(|&(_, d, l)| (d == decl).then_some(l)) {
                        Some(self.locals[l.0 as usize].ty)
                    } else {
                        self.side.ty(n)
                    }
                }
                Resolution::Param(crate::check::side::CONTEXT_PARAM) => self.side.ty(n),
                Resolution::Param(i) => self.h.params.get(i as usize).map(|p| p.ty),
                _ => self.side.ty(n),
            },
            _ => self.side.ty(n),
        };
        match t {
            Some(t) => Ok(t),
            None if self.lenient => Ok(self.s.types.error()),
            None => Err(self.not_yet(n, "a value with no type")),
        }
    }

    /// The place of the declaration `decl` among the function's parameters, when it is one (`self`).
    pub(super) fn param_of(&self, decl: NodeId) -> Option<u16> {
        let entity = self.s.entities.get(self.me);
        if self.s.entities.is_computed(self.me) {
            return None;
        }
        let params = self.tree.child(self.tree.child(entity.node, 3), 1);
        self.tree.nodes(params).position(|p| p == decl).map(|i| i as u16)
    }

    #[inline]
    pub(super) fn ident(&self, n: NodeId) -> Option<IdentifierId> {
        if self.tree.kind(n) == K::Insert {
            if let Some(crate::check::side::ExpandedCode::Const(CtValue::Member(id) | CtValue::Ident(id))) =
                self.side.expansion(n)
            {
                return Some(*id);
            }
            if let Some(splices) = self.splices
                && let Some((_, crate::check::side::SpliceValue::Const { value: CtValue::Member(id) | CtValue::Ident(id), .. })) =
                    splices.iter().find(|(sn, _)| *sn == n)
            {
                return Some(*id);
            }
        }
        self.tree
            .token(n)
            .filter(|&at| dark_lang_common::lexer::token_buffer::TokenKind::is_identifier(&self.tokens.get_kind(at)))
            .map(|at| self.tokens.get_identifier(at))
    }

    /// `a && b` of two conditions (`b` read only when `a` holds).
    pub(super) fn and(&mut self, a: CoreId, b: CoreId, at: NodeId) -> CoreId {
        let ty = self.bool_ty();
        let no = self.node(Kind::Bool(false), ty, at);
        self.node(Kind::If { cond: a, then: b, otherwise: Some(no) }, ty, at)
    }

    pub(super) fn all(&mut self, conds: &[CoreId], at: NodeId) -> CoreId {
        let ty = self.bool_ty();
        let mut out: Option<CoreId> = None;
        for &c in conds.iter().rev() {
            out = Some(match out {
                None => c,
                Some(rest) => self.and(c, rest, at),
            });
        }
        out.unwrap_or_else(|| self.node(Kind::Bool(true), ty, at))
    }

    pub(super) fn enter(&mut self, head: bool, looping: bool) -> LoopId {
        self.enter_frame(head, looping, None, None, true)
    }

    pub(super) fn enter_loop(
        &mut self,
        head: bool,
        looping: bool,
        keyword: Option<IdentifierId>,
        option_ty: Option<TypeId>,
    ) -> LoopId {
        self.enter_frame(head, looping, keyword, option_ty, true)
    }

    pub(super) fn enter_frame(
        &mut self,
        head: bool,
        looping: bool,
        keyword: Option<IdentifierId>,
        option_ty: Option<TypeId>,
        value_target: bool,
    ) -> LoopId {
        let id = LoopId(self.next_loop);
        self.next_loop += 1;
        let label = self.label.take();
        let defers = self.block_depth;
        let owned = self.owned_targets.len() as u32;
        self.loops.push(Frame { id, label, keyword, option_ty, value_target, exits: false, head, looping, defers, owned });
        id
    }

    pub(super) fn leave(&mut self) -> bool {
        let Some(frame) = self.loops.pop() else { return false };
        let owned = self.owned_targets.len() as u32;
        if owned > frame.owned {
            self.drop_facts.in_loop.push((frame.id, frame.owned, owned));
        }
        frame.exits
    }

    // MARK: Automatic Drop Helpers

    #[inline]
    pub(super) fn is_primitive_no_drop(&self, ty: TypeId) -> bool {
        if self.s.types.has_param(ty) {
            return false;
        }
        match self.s.types.get(ty) {
            Type::Int { .. }
            | Type::Index { .. }
            | Type::Float { .. }
            | Type::Within { .. }
            | Type::Mask { .. }
            | Type::Ptr { .. }
            | Type::MemRef { .. }
            | Type::Fn { thin: true, .. }
            | Type::Fn { contextless: true, .. }
            | Type::Unit
            | Type::Never
            | Type::Error
            | Type::Type
            | Type::Deferred => true,
            Type::Nominal { entity, .. } => {
                let wk = &self.s.well_known;
                if Some(*entity) == wk.ptr
                    || Some(*entity) == wk.slice
                    || Some(*entity) == wk.default_string
                    || Some(*entity) == wk.default_bool
                    || Some(*entity) == wk.key_path
                    || Some(*entity) == wk.field_path
                    || Some(*entity) == wk.case_path
                {
                    return true;
                }
                if matches!(
                    self.s.entities.header(*entity),
                    Some(crate::types::header::Header::Record(h)) if !h.splices.is_empty()
                ) {
                    return false;
                }
                self.is_copy(ty)
            }
            Type::Tuple { .. } | Type::Array { .. } => self.is_copy(ty),
            _ => false,
        }
    }

    /// Whether `ty` is `Copy` here: by itself, or by the body's bounds.
    pub(super) fn is_copy(&self, ty: TypeId) -> bool {
        crate::types::header::is_copy_with_bounds(self.s, ty, &self.side.copies)
    }

    #[inline]
    pub(super) fn returns_by_value(&self) -> bool {
        !matches!(self.h.result_mode, Mode::In | Mode::Inout) && self.h.result_mode_binder.is_none()
    }

    #[inline]
    pub(super) fn register_owned(&mut self, target: DropTarget, ty: TypeId) {
        let bound_copy = matches!(*self.s.types.get(ty), Type::Param { .. }) && self.is_copy(ty);
        if !bound_copy && !self.is_primitive_no_drop(ty) {
            self.owned_targets.push((target, ty));
        }
    }

    /// If `val` is a whole `Kind::Local` / `Kind::Param` (or a field/element projection rooted at an owned
    /// `Local` / `Param`) of a potentially droppable type, reads it into a hidden temporary and emits
    /// `Kind::MarkMoved(target)` so it will not be dropped twice.
    pub(super) fn consume_moved(&mut self, val: CoreId, at: NodeId) -> CoreId {
        // taking a block's or a branch's value takes what it forwards
        match self.nodes[val.0 as usize].kind {
            Kind::Block { stmts, value: Some(v) } => {
                let v = self.consume_moved(v, at);
                self.nodes[val.0 as usize].kind = Kind::Block { stmts, value: Some(v) };
                return val;
            }
            Kind::If { cond, then, otherwise: Some(e) } => {
                let (then, e) = (self.consume_moved(then, at), self.consume_moved(e, at));
                self.nodes[val.0 as usize].kind = Kind::If { cond, then, otherwise: Some(e) };
                return val;
            }
            _ => {}
        }
        // and taking a scope's value takes what its `break`s give
        if let Kind::Scope { id, .. } = self.nodes[val.0 as usize].kind {
            for i in 0..self.nodes.len() {
                if let Kind::Break { to, value: Some(v) } = self.nodes[i].kind
                    && to == id
                {
                    let v = self.consume_moved(v, at);
                    self.nodes[i].kind = Kind::Break { to, value: Some(v) };
                }
            }
            return val;
        }
        let mut cur = val;
        let mut projected = false;
        let target = loop {
            match self.nodes[cur.0 as usize].kind {
                Kind::Local(l) => break DropTarget::Local(l),
                Kind::Param(p) => break DropTarget::Param(p),
                Kind::Field { base, .. } | Kind::Element { base, .. } => {
                    projected = true;
                    cur = base;
                }
                _ => return val,
            }
        };
        // (a value already moved out is in a local of its own that nothing frees: it is taken as it is)
        if let DropTarget::Local(l) = target
            && !projected
            && self.drop_facts.moved.iter().any(|&(into, _)| into == l)
            && !self.owned_targets.iter().any(|&(t, _)| t == target)
        {
            return val;
        }
        if projected && !self.owned_targets.iter().any(|&(t, _)| t == target) {
            return val;
        }
        let ty = self.ty_of(val);
        if self.is_primitive_no_drop(ty) {
            return val;
        }
        let unit = self.unit();
        let tmp = self.hidden(at, ty, false);
        let s1 = self.node(Kind::Let { local: tmp, value: val }, unit, at);
        let s2 = self.node(Kind::MarkMoved(target), unit, at);
        self.drop_facts.moved.push((tmp, target));
        let stmts = self.push_items(&[s1, s2]);
        let out = self.node(Kind::Local(tmp), ty, at);
        self.node(Kind::Block { stmts, value: Some(out) }, ty, at)
    }

    /// Once the whole body is lowered, every transfer is written: a value none of whose views is taken stays where it
    /// is, and its views own nothing.
    pub(super) fn settle_views(&mut self) {
        if self.views.is_empty() {
            return;
        }
        let views = std::mem::take(&mut self.views);
        let mut taken: dark_lang_adt::map::FastSet<LocalId> = (0..self.nodes.len())
            .filter(|&i| !views.iter().any(|v| v.mark.0 as usize == i))
            .filter_map(|i| match self.nodes[i].kind {
                Kind::MarkMoved(DropTarget::Local(l)) => Some(l),
                _ => None,
            })
            .collect();
        // taking a view of a view takes what that one views too
        let mut kept: SmallVec<[bool; 4]> = SmallVec::from_elem(false, views.len());
        let mut changed = true;
        while changed {
            changed = false;
            for (view, kept) in views.iter().zip(&mut kept) {
                if !*kept && view.binds.iter().any(|b| taken.contains(b)) {
                    *kept = true;
                    changed = true;
                    if let DropTarget::Local(l) = view.from {
                        taken.insert(l);
                    }
                }
            }
        }
        for (view, _) in views.iter().zip(kept).filter(|(_, kept)| !kept) {
            self.nodes[view.mark.0 as usize].kind = Kind::Unit;
            for &bind in &view.binds {
                self.owned_targets.retain(|&mut (t, _)| t != DropTarget::Local(bind));
                self.drop_facts.moved.retain(|&mut (into, from)| into != bind || from != view.from);
            }
        }
    }

    /// Whether `target` is written by name: a parameter, or a local the source declares.
    pub(super) fn is_named(&self, target: DropTarget) -> bool {
        match target {
            DropTarget::Local(l) => self.locals[l.0 as usize].name.is_some(),
            DropTarget::Param(_) => true,
        }
    }

    /// The value an arm of a `match` or a `??` gives: moved out only of a local of its own, made since there were
    /// `from`. A place from outside is forwarded, and moved by what takes the `match`'s value.
    pub(super) fn arm_value(&mut self, value: CoreId, from: usize, at: NodeId) -> CoreId {
        if self.declared_since(value, from) { self.consume_moved(value, at) } else { value }
    }

    /// Whether `value` is a place in a local made since there were `from` of them.
    fn declared_since(&self, mut value: CoreId, from: usize) -> bool {
        loop {
            match self.nodes[value.0 as usize].kind {
                Kind::Local(l) => return l.0 as usize >= from,
                Kind::Field { base, .. } | Kind::Element { base, .. } => value = base,
                _ => return false,
            }
        }
    }

    /// Binds an unused/discarded expression value to an owned hidden local so `drops::insert_last_use_drops`
    /// drops it immediately after evaluation.
    pub(super) fn bind_discarded_temp(&mut self, val: CoreId, at: NodeId) -> CoreId {
        let ty = self.ty_of(val);
        if self.is_primitive_no_drop(ty) {
            return val;
        }
        // Discarding a non-owned (borrowed `in`/`inout`) parameter (e.g. `_ = w`) is a no-op:
        // copying it into an owned temp would double-free the caller's value.
        if let Kind::Param(p) = self.nodes[val.0 as usize].kind
            && !self.owned_targets.iter().any(|&(t, _)| t == DropTarget::Param(p))
        {
            return self.node(Kind::Unit, self.unit(), at);
        }
        let val = self.consume_moved(val, at);
        let unit = self.unit();
        let tmp = self.hidden(at, ty, false);
        self.register_owned(DropTarget::Local(tmp), ty);
        self.node(Kind::Let { local: tmp, value: val }, unit, at)
    }

    /// `val` as a statement: a value it has is dropped right after.
    pub(super) fn discard(&mut self, val: CoreId, at: NodeId) -> CoreId {
        if self.is_primitive_no_drop(self.ty_of(val)) {
            return val;
        }
        let stmt = self.bind_discarded_temp(val, at);
        let stmts = self.push_items(&[stmt]);
        self.node(Kind::Block { stmts, value: None }, self.unit(), at)
    }

    // MARK: Statements

    /// Whether this function is to be proved.
    pub(super) fn proved(&self) -> bool {
        use crate::workspace::Verify;
        match self.s.build.verify {
            Verify::Contracts => self.h.has_contract,
            Verify::All => !self.h.is_test && self.h.is_plain,
            Verify::Off => false,
        }
    }

    /// The leading `assert`s of the body `block` that count as the function's `pre`: where it is to be proved, each one before
    /// any other statement whose condition only reads integer and `bool` parameters.
    fn liftable_asserts(&self, block: NodeId) -> Option<Lift> {
        if !self.proved() {
            return None;
        }
        let t = self.tree;
        let statements = t.nodes(block).count();
        let from = t.nodes(block).take_while(|&st| matches!(t.kind(st), K::Pre | K::Post | K::Decreases | K::Increases)).count();
        let to = from + t.nodes(block).skip(from).take_while(|&st| self.is_liftable_assert(st)).count();
        // a body of asserts only proves nothing by them, and has no statement to close the bracket at
        (to > from && to < statements).then(|| Lift { body: block, from, to, unchecked: !self.s.build.safety_checks })
    }

    fn is_liftable_assert(&self, st: NodeId) -> bool {
        let t = self.tree;
        let call = if t.kind(st) == K::Discard { t.child(st, 0) } else { st };
        if t.kind(call) != K::Call || t.kind(t.child(call, 0)) != K::Name || !self.is_core_assert(t.child(call, 0)) {
            return false;
        }
        let Some(cond) = t.nodes(call).nth(1) else { return false };
        let cond = if t.kind(cond) == K::NamedArg { t.child(cond, 1) } else { cond };
        self.reads_only_params(cond)
    }

    /// Whether `callee` names the library's own `assert`.
    fn is_core_assert(&self, callee: NodeId) -> bool {
        let Some(name) = self.ident(callee) else { return false };
        let crate::names::scope::Lookup::Found(ids) = crate::names::scope::lookup(&self.s.sources, &self.s.entities, self.file, name)
        else {
            return false;
        };
        ids.iter().any(|&f| {
            let package = self.s.sources.get(self.s.entities.get(f).file).package;
            (Some(package) == self.s.workspace.core || Some(package) == self.s.workspace.std)
                && matches!(self.s.entities.header(f), Some(Header::Function(h)) if h.semantics.check.as_deref() == Some("safety"))
        })
    }

    /// Whether `n` is built of literals, integer and `bool` parameters and operators alone: it can't call anything or fail to
    /// be asked at the start of the function.
    fn reads_only_params(&self, n: NodeId) -> bool {
        let t = self.tree;
        match t.kind(n) {
            K::Int | K::Bool => true,
            K::Paren | K::Prefix => t.nodes(n).all(|c| self.reads_only_params(c)),
            K::Binary => self.ident(n) != Some(self.s.common.coalesce) && t.nodes(n).all(|c| self.reads_only_params(c)),
            K::Name => self.ident(n).is_some_and(|name| {
                self.h.params.iter().any(|p| {
                    p.name == name && matches!(self.s.types.get(p.ty), Type::Int { lanes: 1, .. } | Type::Index { .. } | Type::Mask { lanes: 1, .. })
                })
            }),
            _ => false,
        }
    }

    /// A block: its statements, and its last expression as its value; its `defer`s and automatic `@drop`s run at its end.
    pub(super) fn block(&mut self, n: NodeId) -> Result<CoreId, String> {
        let t = self.tree;
        let mut stmts: SmallVec<[NodeId; 8]> = t.nodes(n).collect();
        if let Some(cut) = self.side.ct_block_cut(n) {
            stmts.truncate(cut + 1);
        }
        let mut out = Vec::with_capacity(stmts.len());
        let mut value = None;
        let first_local = self.locals.len();
        self.block_depth += 1;
        let depth = self.block_depth;
        let result = (|| {
            let mut lifted_at = 0;
            for (i, &st) in stmts.iter().enumerate() {
                let lift = self.lift.filter(|l| l.body == n);
                if let Some(lift) = lift
                    && i == lift.from
                {
                    let unit = self.unit();
                    lifted_at = out.len();
                    out.push(self.node(Kind::Lifting { begin: true, unchecked: lift.unchecked, owed: false }, unit, st));
                }
                if let Some(lift) = lift
                    && i == lift.to
                {
                    let unit = self.unit();
                    out.push(self.node(Kind::Lifting { begin: false, unchecked: false, owed: false }, unit, st));
                    self.contract.extend_from_slice(&out[lifted_at..]);
                }
                if t.kind(st) == K::Defer {
                    self.defers.push((depth, Deferred::Stmt(t.child(st, 0)), self.inline_frames.len()));
                    continue;
                }
                let mut whole = None;
                if self.assigns_context(st) && !self.has_own_context(depth) {
                    match self.first_context(st) {
                        Some(value) => whole = Some(self.give_context(st, value, depth, &mut out)?),
                        None => self.own_context(st, depth, &mut out)?,
                    }
                }
                // `x = v;` is the assignment inside the statement
                let inner = (t.kind(st) == K::Discard).then(|| t.child(st, 0));
                let outer_statement = std::mem::replace(&mut self.context_statement, [Some(st), inner]);
                let c = match whole {
                    Some(c) => c,
                    None => self.stmt(st)?,
                };
                self.context_statement = outer_statement;
                out.append(&mut self.spliced);
                let last = i + 1 == stmts.len();
                if last && is_expression(t.kind(st)) && self.ty(st).is_ok_and(|ty| ty != self.unit()) {
                    value = Some(c);
                } else if match self.nodes[c.0 as usize].kind {
                    Kind::Unit => true,
                    Kind::Block { stmts, value: None } => stmts.len == 0,
                    _ => false,
                } {
                    // Pure compile-time statement (`::`, `#continue`, `#break`, empty `#if`/`#for`):
                    // elide the no-op `Unit` / empty `Block` so Core and DIL stay tight.
                } else if is_expression(t.kind(st))
                    && !matches!(
                        t.kind(st),
                        K::Var | K::Assign | K::Return | K::Yield | K::Break | K::Continue | K::Defer | K::Discard | K::Const
                    )
                {
                    out.push(self.bind_discarded_temp(c, st));
                } else {
                    out.push(c);
                }
            }
            Ok::<(), String>(())
        })();
        // Pop this block's deferred statements in LIFO (reverse) order.
        let mut deferred: SmallVec<[Deferred; 4]> = SmallVec::new();
        while self.defers.last().is_some_and(|&(d, _, _)| d == depth) {
            deferred.push(self.defers.pop().expect("checked").1);
        }
        self.block_depth -= 1;
        result?;
        // a block's value is moved out of it only where it cannot stay: the function returns it, a `defer` runs before it
        // is read, or it is the block's own. Anything else is forwarded, and moved by what takes the block's value.
        let returned = depth == 1 && self.returns_by_value();
        let need_move_value = !(depth == 1 && !self.returns_by_value())
            && (returned || !deferred.is_empty() || value.is_some_and(|v| self.declared_since(v, first_local)));
        if !deferred.is_empty() {
            // Evaluate the trailing value first (moving out of any local before running defers).
            if let Some(v) = value.take() {
                let v = if need_move_value { self.consume_moved(v, n) } else { v };
                let ty = self.ty_of(v);
                let local = self.hidden(n, ty, false);
                out.push(self.node(Kind::Let { local, value: v }, self.unit(), n));
                value = Some(self.node(Kind::Local(local), ty, n));
            }
            for d in deferred {
                out.push(self.emit_deferred(d, n)?);
            }
        } else if let Some(v) = value
            && need_move_value
        {
            value = Some(self.consume_moved(v, n));
        }
        let ty = value.map_or(self.unit(), |v| self.ty_of(v));
        let stmts = self.push_items(&out);
        Ok(self.node(Kind::Block { stmts, value }, ty, n))
    }

    /// Whether any block opened strictly after `depth` has deferred statements.
    #[inline]
    fn has_defers_after(&self, depth: usize) -> bool {
        self.defers.last().is_some_and(|&(d, _, _)| d > depth)
    }

    /// If `d` is a direct single call to a `@drop(.explicit)` method on a local or `move` param
    /// (e.g. `defer a.deinit(inout alloc)` or `defer tx.rollback()`), returns its [`DropTarget`] so
    /// lowering wraps it in `Kind::IfAlive` (auto-disarming on paths where the value was already moved).
    fn detect_deferred_explicit_drop_target(&mut self, d: NodeId) -> Option<DropTarget> {
        let t = self.tree;
        let mut cur = d;
        while t.kind(cur) == K::Paren {
            cur = t.child(cur, 0);
        }
        if t.kind(cur) != K::Call {
            return None;
        }
        let callee = t.child(cur, 0);
        let res = match self.side.res(cur) {
            Resolution::None => self.side.res(callee),
            r => r,
        };
        let Resolution::Entity(f) = res else {
            return None;
        };
        let ent = self.s.entities.get(f);
        let ftree = self.s.sources.tree(ent.file);
        crate::types::header::parse_explicit_drop_attr(self.s, ent.file, ftree.child(ent.node, 0))?;

        let recv = if t.kind(callee) == K::Member {
            let base = t.child(callee, 0);
            let named_trait =
                t.kind(base) == K::Name && self.side.res(base) == Resolution::None && !self.is_const_value_binder(base);
            if self.side.contains(base)
                && self.side.ty(base) != Some(self.s.types.type_type())
                && !named_trait
            {
                base
            } else {
                t.nodes(cur).nth(1)?
            }
        } else {
            t.nodes(cur).nth(1)?
        };
        let mut r = recv;
        loop {
            match t.kind(r) {
                K::Paren | K::WithMode => r = t.child(r, 0),
                _ => break,
            }
        }
        if t.kind(r) != K::Name {
            return None;
        }
        match self.side.res(r) {
            Resolution::Local(decl) => self
                .local_of
                .iter()
                .rev()
                .find_map(|&(sc, d, id)| (sc == self.current_scope && d == decl).then_some(DropTarget::Local(id))),
            Resolution::Param(idx) => {
                if let Some(&(_, binding)) = self.active_inline_params.iter().find(|&&(k, _)| k == idx) {
                    match binding {
                        InlineParam::Local(l, _) => Some(DropTarget::Local(l)),
                        InlineParam::Place(p) => match p.root {
                            Root::Local(l) => Some(DropTarget::Local(l)),
                            Root::Param(pi) => Some(DropTarget::Param(pi)),
                            Root::Global(_) | Root::Expr(_) => None,
                        },
                    }
                } else {
                    Some(DropTarget::Param(idx))
                }
            }
            _ => None,
        }
    }

    /// True when `n` names a compile-time/extension value binder (`$Dims`, `$N`, inferred variadic count)
    /// that the checker leaves with `Resolution::None` and lowers via `Kind::Fold`.
    pub(super) fn is_const_value_binder(&self, n: NodeId) -> bool {
        let Some(id) = self.ident(n) else { return false };
        self.h.params.iter().any(|p| {
            (p.name == id && matches!(p.kind, crate::types::header::ParamKind::Const | crate::types::header::ParamKind::Bake))
                || matches!(
                    p.variadic,
                    Some(crate::types::header::Variadic::Inferred { count_name: Some(count_name), .. })
                        if count_name == id
                )
        }) || self.s.entities.get(self.me).owner.is_some_and(|ext| {
            matches!(self.header(ext), Some(Header::Extension { binders, .. }) if binders.contains(&id))
        })
    }

    fn emit_defer_stmt(&mut self, d: NodeId) -> Result<CoreId, String> {
        let target = self.detect_deferred_explicit_drop_target(d);
        let body = self.stmt(d)?;
        if let Some(target) = target {
            Ok(self.node(Kind::IfAlive { target, body }, self.unit(), d))
        } else {
            Ok(body)
        }
    }

    fn emit_deferred(&mut self, d: Deferred, _block: NodeId) -> Result<CoreId, String> {
        match d {
            Deferred::Stmt(d) => self.emit_defer_stmt(d),
            Deferred::Context { saved, at } => self.restore_context(saved, at),
        }
    }

    /// Whether the statement `st` writes `context` or a part of it.
    fn assigns_context(&self, st: NodeId) -> bool {
        let t = self.tree;
        // `x = v;` is the assignment, discarded
        let st = if t.kind(st) == K::Discard { t.child(st, 0) } else { st };
        if t.kind(st) != K::Assign {
            return false;
        }
        let mut n = t.child(st, 0);
        while matches!(t.kind(n), K::Paren | K::Member | K::Index) {
            n = t.child(n, 0);
        }
        self.is_context_name(n)
    }

    /// Whether `n` is the name `context`, standing for the current context.
    fn is_context_name(&self, n: NodeId) -> bool {
        self.tree.kind(n) == K::Name && self.side.res(n) == Resolution::Param(crate::check::side::CONTEXT_PARAM)
    }

    /// Whether the block at `depth` already has its own copy of the context.
    fn has_own_context(&self, depth: usize) -> bool {
        let inline = self.inline_frames.len();
        self.defers.iter().any(|&(d, deferred, i)| d == depth && i == inline && matches!(deferred, Deferred::Context { .. }))
    }

    /// `currentContext()`: a pointer to the current context.
    fn context_pointer(&mut self, at: NodeId) -> Result<CoreId, String> {
        let (Some(f), Some((_, ptr))) = (self.s.well_known.context_current, self.s.context_types()) else {
            return Err(self.not_yet(at, "`context` without `std.context`"));
        };
        // nothing in the source names it, so ask for its header here (waiting for it if need be)
        if self.header(f).is_none() {
            return Err(self.not_yet(at, "`context` before `std.context` is declared"));
        }
        let args = self.push_args(&[]);
        Ok(self.node(Kind::Call { f, args }, ptr, at))
    }

    fn set_context(&mut self, pointer: CoreId, at: NodeId) -> Result<CoreId, String> {
        let Some(f) = self.s.well_known.context_set else {
            return Err(self.not_yet(at, "assigning `context` without `std.context`"));
        };
        if self.header(f).is_none() {
            return Err(self.not_yet(at, "assigning `context` before `std.context` is declared"));
        }
        let args = self.push_args(&[Arg::Value(pointer)]);
        Ok(self.node(Kind::Call { f, args }, self.unit(), at))
    }

    /// Before the first assignment of `context` in a block: a copy of the context, made the current one until the block
    /// is left, however it is left.
    fn own_context(&mut self, at: NodeId, depth: usize, out: &mut Vec<CoreId>) -> Result<(), String> {
        let Some((context, ptr)) = self.s.context_types() else {
            return Err(self.not_yet(at, "assigning `context` without `std.context`"));
        };
        let unit = self.unit();
        let before = self.context_pointer(at)?;
        let saved = self.hidden(at, ptr, false);
        out.push(self.node(Kind::Let { local: saved, value: before }, unit, at));
        let read = self.node(Kind::Local(saved), ptr, at);
        let outer = self.node(Kind::Deref(read), context, at);
        // the library's `fork` says how a block's own is made from it
        let Some(fork) = self.s.well_known.context_fork else {
            return Err(self.not_yet(at, "assigning `context` without `std.context`"));
        };
        if self.header(fork).is_none() {
            return Err(self.not_yet(at, "assigning `context` before `std.context` is declared"));
        }
        let args = self.push_args(&[Arg::Value(outer)]);
        let value = self.node(Kind::Call { f: fork, args }, context, at);
        let copy = self.hidden(at, context, true);
        out.push(self.node(Kind::Let { local: copy, value }, unit, at));
        let place = self.node(Kind::Local(copy), context, at);
        let address = self.node(Kind::AddrOf(place), ptr, at);
        out.push(self.set_context(address, at)?);
        self.defers.push((depth, Deferred::Context { saved, at }, self.inline_frames.len()));
        Ok(())
    }

    /// The value of `context = value` where there is no context yet: in a contextless function, outside every block that
    /// gave it one.
    fn first_context(&self, st: NodeId) -> Option<NodeId> {
        let t = self.tree;
        if !(self.contextless && self.inline_frames.is_empty()) || self.defers.iter().any(|&(_, d, _)| matches!(d, Deferred::Context { .. })) {
            return None;
        }
        let st = if t.kind(st) == K::Discard { t.child(st, 0) } else { st };
        self.is_context_name(t.child(st, 0)).then(|| t.child(st, 1))
    }

    /// The first context of a block that had none: `value`, until the block is left.
    fn give_context(&mut self, at: NodeId, value: NodeId, depth: usize, out: &mut Vec<CoreId>) -> Result<CoreId, String> {
        let Some((context, ptr)) = self.s.context_types() else {
            return Err(self.not_yet(at, "assigning `context` without `std.context`"));
        };
        let unit = self.unit();
        // none: what is there to put back when the block is left
        let before = self.context_pointer(at)?;
        let saved = self.hidden(at, ptr, false);
        out.push(self.node(Kind::Let { local: saved, value: before }, unit, at));
        let value = self.expr(value)?;
        let copy = self.hidden(at, context, true);
        out.push(self.node(Kind::Let { local: copy, value }, unit, at));
        let place = self.node(Kind::Local(copy), context, at);
        let address = self.node(Kind::AddrOf(place), ptr, at);
        let set = self.set_context(address, at)?;
        self.defers.push((depth, Deferred::Context { saved, at }, self.inline_frames.len()));
        Ok(set)
    }

    /// In the library's `panic`, `panics` after the context's handler has been run with its message and place.
    pub(super) fn after_panic_handler(&mut self, panics: CoreId, ty: TypeId, at: NodeId) -> Result<CoreId, String> {
        let (Some(panic), Some(hook)) = (self.s.well_known.panic, self.s.well_known.context_on_panic) else {
            return Ok(panics);
        };
        if self.me != panic || self.h.params.len() < 2 {
            return Ok(panics);
        }
        if self.header(hook).is_none() {
            return Err(self.not_yet(at, "`panic` before `std.context` is declared"));
        }
        let message = self.node(Kind::Param(0), self.h.params[0].ty, at);
        let location = self.node(Kind::Param(1), self.h.params[1].ty, at);
        let args = self.push_args(&[Arg::Value(message), Arg::Value(location)]);
        let run = self.node(Kind::Call { f: hook, args }, self.unit(), at);
        let stmts = self.push_items(&[run]);
        Ok(self.node(Kind::Block { stmts, value: Some(panics) }, ty, at))
    }

    fn lone_context_assignment(&mut self, at: NodeId) -> Result<CoreId, String> {
        self.block_depth += 1;
        let depth = self.block_depth;
        let outer_statement = std::mem::replace(&mut self.context_statement, [Some(at), None]);
        let mut out = Vec::new();
        let result = (|| {
            let assigned = match self.first_context(at) {
                Some(value) => self.give_context(at, value, depth, &mut out)?,
                None => {
                    self.own_context(at, depth, &mut out)?;
                    self.stmt(at)?
                }
            };
            out.push(assigned);
            if let Some(&(d, Deferred::Context { saved, at }, _)) = self.defers.last()
                && d == depth
            {
                self.defers.pop();
                out.push(self.restore_context(saved, at)?);
            }
            Ok::<(), String>(())
        })();
        self.block_depth -= 1;
        self.context_statement = outer_statement;
        result?;
        let stmts = self.push_items(&out);
        Ok(self.node(Kind::Block { stmts, value: None }, self.unit(), at))
    }

    fn restore_context(&mut self, saved: LocalId, at: NodeId) -> Result<CoreId, String> {
        let Some((_, ptr)) = self.s.context_types() else {
            return Err(self.not_yet(at, "assigning `context` without `std.context`"));
        };
        let before = self.node(Kind::Local(saved), ptr, at);
        self.set_context(before, at)
    }

    /// The deferred statements of the blocks opened since `depth`, innermost first: what leaving them runs.
    /// Temporarily removes the running defers from `self.defers` so a `return`/`break` inside a `defer`
    /// body cannot recursively re-trigger the same `defer`s infinitely.
    fn run_defers(&mut self, depth: usize, out: &mut SmallVec<[CoreId; 8]>) -> Result<(), String> {
        let keep = self.defers.iter().take_while(|&&(d, _, _)| d <= depth).count();
        let saved: SmallVec<[(usize, Deferred, usize); 4]> = self.defers.drain(keep..).collect();
        let res = (|| {
            for &(_, deferred, idepth) in saved.iter().rev() {
                let d = match deferred {
                    Deferred::Stmt(d) => d,
                    Deferred::Context { saved, at } => {
                        out.push(self.restore_context(saved, at)?);
                        continue;
                    }
                };
                if idepth == self.inline_frames.len() {
                    out.push(self.emit_defer_stmt(d)?);
                } else {
                    let saved_me = self.me;
                    let saved_file = self.file;
                    let saved_tree = self.tree;
                    let saved_tokens = self.tokens;
                    let saved_side = self.side;
                    let saved_h = self.h;
                    let saved_scope = self.current_scope;
                    let saved_exp_at = self.expansion_at;
                    let saved_active_exp = self.active_exp;
                    let saved_splices = self.splices;
                    let saved_params = std::mem::take(&mut self.active_inline_params);
                    {
                        let f = &self.inline_frames[idepth];
                        self.me = f.saved_me;
                        self.file = f.saved_file;
                        self.tree = f.saved_tree;
                        self.tokens = f.saved_tokens;
                        self.side = f.saved_side;
                        self.h = f.saved_h;
                        self.current_scope = f.saved_scope;
                        self.expansion_at = f.saved_expansion_at;
                        self.active_exp = f.saved_active_exp;
                        self.splices = f.saved_splices;
                        self.active_inline_params = f.saved_inline_params.clone();
                    }
                    let stmt_res = self.emit_defer_stmt(d);
                    self.me = saved_me;
                    self.file = saved_file;
                    self.tree = saved_tree;
                    self.tokens = saved_tokens;
                    self.side = saved_side;
                    self.h = saved_h;
                    self.current_scope = saved_scope;
                    self.expansion_at = saved_exp_at;
                    self.active_exp = saved_active_exp;
                    self.splices = saved_splices;
                    self.active_inline_params = saved_params;
                    out.push(stmt_res?);
                }
            }
            Ok(())
        })();
        self.defers.extend(saved);
        res
    }

    pub(super) fn stmt(&mut self, n: NodeId) -> Result<CoreId, String> {
        match self.lowered_stmt(n) {
            Err(_) if self.lenient => Ok(self.opaque(n)),
            done => done,
        }
    }

    /// What can't be lowered yet, as far as a check needs it: the names written in it are read, and what is written
    /// `move` is moved.
    pub(super) fn opaque(&mut self, n: NodeId) -> CoreId {
        let t = self.tree;
        let mut stmts = SmallVec::<[CoreId; 4]>::new();
        for i in crate::check::first(t, n).index()..=n.index() {
            let at = NodeId::new(i as i32);
            if !self.side.contains(at) {
                continue;
            }
            match t.kind(at) {
                K::Name => {
                    if matches!(self.side.res(at), Resolution::Local(_) | Resolution::Param(_))
                        && let Ok(read) = self.lowered_expr(at)
                    {
                        stmts.push(read);
                    }
                }
                K::WithMode if t.token(at).is_some_and(|tok| self.tokens.get_identifier(tok) == self.s.common.move_) => {
                    if let Ok(value) = self.lowered_expr(t.child(at, 0)) {
                        stmts.push(self.consume_moved(value, at));
                    }
                }
                _ => {}
            }
        }
        let stmts = self.push_items(&stmts);
        let ty = self.s.types.error();
        self.node(Kind::Block { stmts, value: None }, ty, n)
    }

    fn lowered_stmt(&mut self, n: NodeId) -> Result<CoreId, String> {
        let t = self.tree;
        let unit = self.unit();
        // an assignment that is no statement of a block (a `match` arm) is a block of its own
        if self.assigns_context(n) && !self.context_statement.contains(&Some(n)) {
            return self.lone_context_assignment(n);
        }
        match t.kind(n) {
            K::Var => {
                if self.closure_state.as_ref().is_some_and(|cs| cs.bubbled_vars.contains(&n)) {
                    return Ok(self.node(Kind::Unit, unit, n));
                }
                if self.side.static_local(n).is_some() {
                    // Function-local `@static` / `@threadLocal`: initialized in static `.data`/`.tbss`, no stack local.
                    return Ok(self.node(Kind::Unit, unit, n));
                }
                let name = t.child(n, 1);
                let value = t.child(n, 3);
                if t.kind(name) == K::Name && self.ident(name) == Some(self.s.common.wildcard) {
                    return if t.kind(value) == K::None {
                        Ok(self.node(Kind::Unit, unit, n))
                    } else {
                        let v = self.expr(value)?;
                        Ok(self.bind_discarded_temp(v, n))
                    };
                }
                let is_uninit_val = t.kind(value) == K::None
                    || t.kind(value) == K::Hole
                    || (t.kind(value) == K::Name && self.ident(value) == Some(self.s.common.wildcard));
                if is_uninit_val {
                    let ty = self.side.ty(n).ok_or_else(|| self.not_yet(n, "a local of no type"))?;
                    let local = self.local(n, ty);
                    // Uninitialized locals (`x: T`) live in a stack slot so `out` calls and later assignments write in place.
                    self.locals[local.0 as usize].assigned = true;
                    self.register_owned(DropTarget::Local(local), ty);
                    let declared = if self.lenient { Kind::Undefined(local) } else { Kind::Unit };
                    return Ok(self.node(declared, unit, n));
                }
                let raw = self.expr(value)?;
                let v = self.consume_moved(raw, n);
                let ty = self.side.ty(n).ok_or_else(|| self.not_yet(n, "a local of no type"))?;
                let local = self.local(n, ty);
                self.register_owned(DropTarget::Local(local), ty);
                Ok(self.node(Kind::Let { local, value: v }, unit, n))
            }
            K::Const => {
                if let Some(exp) = self.side.expansion(n) {
                    if matches!(exp, crate::check::side::ExpandedCode::Empty) {
                        let name = t.child(n, 1);
                        let value = t.child(n, 3);
                        if t.kind(name) == K::Name
                            && let Some(id) = self.ident(name)
                            && id != self.s.common.wildcard
                            && let Some(ty) = self.side.ty(n)
                        {
                            self.local_consts.push((id, value, ty));
                        }
                    }
                    return self.desugar_expansion(n, exp);
                }
                let name = t.child(n, 1);
                if t.kind(name) == K::Name && self.ident(name) == Some(self.s.common.wildcard) {
                    return Ok(self.node(Kind::Unit, unit, n));
                }
                let value = t.child(n, 3);
                let is_uninit_val = t.kind(value) == K::None
                    || t.kind(value) == K::Hole
                    || (t.kind(value) == K::Name && self.ident(value) == Some(self.s.common.wildcard));
                if is_uninit_val {
                    return Ok(self.node(Kind::Unit, unit, n));
                }
                let ty = self.side.ty(n).ok_or_else(|| self.not_yet(n, "a local constant of no type"))?;
                if t.kind(name) == K::Name
                    && let Some(id) = self.ident(name)
                {
                    self.local_consts.push((id, value, ty));
                }
                if ty == self.s.types.type_type() {
                    return Ok(self.node(Kind::Unit, unit, n));
                }
                let v = self.expr(value)?;
                let local = self.local(n, ty);
                Ok(self.node(Kind::Let { local, value: v }, unit, n))
            }
            K::LetElse => self.let_else(n),
            K::ConstElse => {
                if let Some(exp) = self.side.expansion(n) {
                    self.desugar_expansion(n, exp)
                } else {
                    Ok(self.node(Kind::Unit, unit, n))
                }
            }
            K::Discard => {
                let v = self.expr(t.child(n, 0))?;
                Ok(self.bind_discarded_temp(v, n))
            }
            K::Yield => {
                let value = t.yield_value(n);
                let v = if t.kind(value) == K::None {
                    None
                } else {
                    let raw = self.expr(value)?;
                    Some(self.consume_moved(raw, n))
                };
                for f in &mut self.loops {
                    f.exits = true;
                }
                Ok(self.node(Kind::Yield(v), self.s.types.unit(), n))
            }
            // `pre c`: checked on entry, unless the build leaves contracts out or a checker has proved it
            K::Pre => {
                let cond = self.expr(t.child(n, 0))?;
                let check = self.node(Kind::Assert { cond, msg: None, loc: None, labels: Box::default(), clause: Some("contract.requires"), stripped: !self.s.build.contracts }, unit, n);
                // the function's own `pre` is its caller's promise; one spliced in is this function's to keep
                if self.inline_frames.is_empty() {
                    self.contract.push(check);
                    return Ok(check);
                }
                if self.s.build.verify == crate::workspace::Verify::Off {
                    return Ok(check);
                }
                let begin = self.node(Kind::Lifting { begin: true, unchecked: false, owed: true }, unit, n);
                let end = self.node(Kind::Lifting { begin: false, unchecked: false, owed: true }, unit, n);
                let stmts = self.push_items(&[begin, check, end]);
                Ok(self.node(Kind::Block { stmts, value: None }, unit, n))
            }
            K::Decreases | K::Increases => {
                if self.inline_frames.is_empty() {
                    let value = self.expr(t.child(n, 0))?;
                    let up = t.kind(n) == K::Increases;
                    let bound = match t.nodes(n).nth(1) {
                        Some(bound) if up && t.kind(bound) != K::None => Some(self.expr(bound)?),
                        _ => None,
                    };
                    self.measure = Some((value, bound, up));
                }
                Ok(self.node(Kind::Unit, unit, n))
            }
            // `post c`: lowered at every return, with `result` bound to what is returned
            K::Post => {
                let binder = t.child(n, 0);
                let ty = self.side.ty(binder).unwrap_or(unit);
                let local = self.local(binder, ty);
                let entry = self.keep_olds(t.child(n, 1))?;
                let cond = self.expr(t.child(n, 1))?;
                let kind = Kind::Assert { cond, msg: None, loc: None, labels: Box::default(), clause: Some("contract.ensures"), stripped: !self.s.build.contracts };
                let check = self.node(kind, unit, n);
                self.posts.push((local, check));
                // a spliced callee's `old`s are read where it is entered, outside its body, so that its `post` sees them
                if !self.inline_frames.is_empty() {
                    self.spliced_olds.extend(entry);
                    return Ok(self.node(Kind::Unit, unit, n));
                }
                self.entry_olds.extend(entry.iter().copied());
                if entry.is_empty() {
                    return Ok(self.node(Kind::Unit, unit, n));
                }
                let stmts = self.push_items(&entry);
                Ok(self.node(Kind::Block { stmts, value: None }, unit, n))
            }
            K::Return => {
                let (_, value) = t.return_parts(n);
                let is_caller_ret = self.side.caller_return(n);
                let v = if t.kind(value) == K::None {
                    None
                } else {
                    let raw = self.expr(value)?;
                    Some(if is_caller_ret.is_some() || self.returns_by_value() {
                        self.consume_moved(raw, n)
                    } else {
                        raw
                    })
                };
                if let Some(frame) = self.inline_frames.last() {
                    if is_caller_ret == Some(frame.caller_param) {
                        match frame.caller_return_target {
                            CallerReturnTarget::EnclosingFn => {
                                for f in &mut self.loops {
                                    f.exits = true;
                                }
                                if !self.defers.is_empty() {
                                    let mut stmts = SmallVec::<[CoreId; 8]>::new();
                                    let v = match v {
                                        Some(v) => {
                                            let ty = self.ty_of(v);
                                            let local = self.hidden(n, ty, false);
                                            stmts.push(self.node(Kind::Let { local, value: v }, unit, n));
                                            Some(self.node(Kind::Local(local), ty, n))
                                        }
                                        None => None,
                                    };
                                    self.run_defers(0, &mut stmts)?;
                                    stmts.push(self.node(Kind::Return(v), unit, n));
                                    let stmts = self.push_items(&stmts);
                                    return Ok(self.node(Kind::Block { stmts, value: None }, unit, n));
                                }
                                return Ok(self.node(Kind::Return(v), unit, n));
                            }
                            CallerReturnTarget::InlineScope { to, block_depth_base, loops_base } => {
                                for f in &mut self.loops[loops_base..] {
                                    f.exits = true;
                                }
                                if self.has_defers_after(block_depth_base) {
                                    let mut stmts = SmallVec::<[CoreId; 8]>::new();
                                    let v = match v {
                                        Some(v) => {
                                            let ty = self.ty_of(v);
                                            let local = self.hidden(n, ty, false);
                                            stmts.push(self.node(Kind::Let { local, value: v }, unit, n));
                                            Some(self.node(Kind::Local(local), ty, n))
                                        }
                                        None => None,
                                    };
                                    self.run_defers(block_depth_base, &mut stmts)?;
                                    stmts.push(self.node(Kind::Break { to, value: v }, unit, n));
                                    let stmts = self.push_items(&stmts);
                                    return Ok(self.node(Kind::Block { stmts, value: None }, unit, n));
                                }
                                return Ok(self.node(Kind::Break { to, value: v }, unit, n));
                            }
                        }
                    } else {
                        let to = frame.normal_return_loop;
                        let depth_base = frame.block_depth_base;
                        let loops_base = frame.loops_base;
                        for f in &mut self.loops[loops_base..] {
                            f.exits = true;
                        }
                        if self.has_defers_after(depth_base) {
                            let mut stmts = SmallVec::<[CoreId; 8]>::new();
                            let v = match v {
                                Some(v) => {
                                    let ty = self.ty_of(v);
                                    let local = self.hidden(n, ty, false);
                                    stmts.push(self.node(Kind::Let { local, value: v }, unit, n));
                                    Some(self.node(Kind::Local(local), ty, n))
                                }
                                None => None,
                            };
                            self.run_defers(depth_base, &mut stmts)?;
                            stmts.push(self.node(Kind::Break { to, value: v }, unit, n));
                            let stmts = self.push_items(&stmts);
                            return Ok(self.node(Kind::Block { stmts, value: None }, unit, n));
                        }
                        return Ok(self.node(Kind::Break { to, value: v }, unit, n));
                    }
                }
                // a `return` leaves every loop it is in
                for f in &mut self.loops {
                    f.exits = true;
                }
                if !self.defers.is_empty() {
                    // Evaluate the return value first, then every open block's `defer`s (LIFO).
                    let mut stmts = SmallVec::<[CoreId; 8]>::new();
                    let v = match v {
                        Some(v) => {
                            let ty = self.ty_of(v);
                            let local = self.hidden(n, ty, false);
                            stmts.push(self.node(Kind::Let { local, value: v }, unit, n));
                            Some(self.node(Kind::Local(local), ty, n))
                        }
                        None => None,
                    };
                    self.run_defers(0, &mut stmts)?;
                    stmts.push(self.node(Kind::Return(v), unit, n));
                    let stmts = self.push_items(&stmts);
                    return Ok(self.node(Kind::Block { stmts, value: None }, unit, n));
                }
                Ok(self.node(Kind::Return(v), unit, n))
            }
            K::Break | K::Continue => {
                let is_break = t.kind(n) == K::Break;
                let label = t.child(n, 0);
                let label = (t.kind(label) != K::None).then(|| self.ident(label)).flatten();
                let has_val = is_break && t.kind(t.child(n, 1)) != K::None;
                let at = match (label, is_break) {
                    (Some(l), _) => self.loops.iter().rposition(|f| {
                        f.label == Some(l) || (f.keyword == Some(l) && (!has_val || f.value_target))
                    }),
                    (None, true) => self.loops.iter().rposition(|f| f.head),
                    (None, false) => self.loops.iter().rposition(|f| f.looping),
                };
                let at = at.ok_or_else(|| self.not_yet(n, "a `break` or `continue` with nothing to leave"))?;
                // it leaves its loop, and every loop inside that one
                for f in &mut self.loops[at..] {
                    f.exits = true;
                }
                let (id, depth, opt_ty) = (self.loops[at].id, self.loops[at].defers, self.loops[at].option_ty);
                let mut value = if is_break && t.kind(t.child(n, 1)) != K::None {
                    let raw = self.expr(t.child(n, 1))?;
                    Some(self.consume_moved(raw, n))
                } else {
                    None
                };
                if let (Some(opt_ty), Some(v)) = (opt_ty, value) {
                    let some_idx = self.variant_index(opt_ty, self.s.common.some).unwrap_or(0);
                    let payload = self.push_items(&[v]);
                    value = Some(self.node(Kind::Variant { index: some_idx, payload }, opt_ty, n));
                }
                if self.has_defers_after(depth) {
                    let mut stmts = SmallVec::<[CoreId; 8]>::new();
                    let final_val = match value {
                        Some(v) => {
                            let ty = self.ty_of(v);
                            let local = self.hidden(n, ty, false);
                            stmts.push(self.node(Kind::Let { local, value: v }, unit, n));
                            Some(self.node(Kind::Local(local), ty, n))
                        }
                        None => None,
                    };
                    self.run_defers(depth, &mut stmts)?;
                    let kind = if is_break { Kind::Break { to: id, value: final_val } } else { Kind::Continue(id) };
                    stmts.push(self.node(kind, unit, n));
                    let stmts = self.push_items(&stmts);
                    return Ok(self.node(Kind::Block { stmts, value: None }, unit, n));
                }
                let kind = if is_break { Kind::Break { to: id, value } } else { Kind::Continue(id) };
                Ok(self.node(kind, unit, n))
            }
            K::Labeled => {
                let inner = t.child(n, 1);
                if matches!(t.kind(inner), K::Closure | K::MoveClosure | K::Fn) {
                    return self.expr(inner);
                }
                self.label = self.ident(t.child(n, 0));
                // a labeled block: a scope `break@l v` leaves with `v` (not an unlabeled `break` target)
                let ty = self.side.ty(n).or_else(|| self.side.ty(inner)).unwrap_or(unit);
                let id = self.enter(false, false);
                let body = self.block(inner);
                self.leave();
                let body = body?;
                Ok(self.node(Kind::Scope { id, body }, ty, n))
            }
            K::Assign => {
                let (lhs, rhs) = (t.child(n, 0), t.child(n, 1));
                if t.kind(lhs) == K::Name && self.ident(lhs) == Some(self.s.common.wildcard) {
                    let v = self.expr(rhs)?;
                    return Ok(self.bind_discarded_temp(v, n));
                }
                if t.kind(lhs) == K::Index {
                    let base = t.child(lhs, 0);
                    let idx = t.child(lhs, 1);
                    if let Some(kp_set) = self.desugar_keypath_assign(n, base, idx, rhs)? {
                        return Ok(kp_set);
                    }
                }
                if t.kind(lhs) == K::Member
                    && let Resolution::Entity(f) = self.side.res(n)
                    && self.s.entities.get(f).name == Some(self.s.common.set_member)
                {
                    let base = t.child(lhs, 0);
                    let field = t.child(lhs, 1);
                    if let Some(fname) = self.ident(field) {
                        let base_place = self.place(base)?;
                        let raw = self.expr(rhs)?;
                        let rhs_val = self.consume_moved(raw, n);
                        let name_bytes = self.s.stores.identifiers().get(fname).as_bytes().to_vec();
                        let pre_idx = self.const_args.len() as u32;
                        self.const_args.push(CtValue::Bytes(std::sync::Arc::from(name_bytes.into_boxed_slice())));
                        let str_ty = self
                            .s
                            .well_known
                            .default_string
                            .and_then(|e| match self.s.entities.header(e) {
                                Some(Header::Constant(CtValue::Type(t))) => Some(*t),
                                _ => Some(self.s.entities.nominal_type(e, &self.s.types)),
                            })
                            .unwrap_or(self.s.types.error());
                        let args = self.push_args(&[
                            Arg::Place(base_place),
                            Arg::Const { file: self.file, node: field, ty: str_ty, pre: Some(pre_idx) },
                            Arg::Value(rhs_val),
                        ]);
                        return Ok(self.node(Kind::Call { f, args }, unit, n));
                    }
                }
                let place = self.place(lhs)?;
                let raw = self.expr(rhs)?;
                let v = self.consume_moved(raw, n);
                Ok(self.node(Kind::Assign { place, value: v }, unit, n))
            }
            _ => self.expr(n),
        }
    }

    #[inline]
    pub(super) fn lookup_ref_local(&self, decl: NodeId) -> Option<(LocalId, TypeId)> {
        self.ref_locals
            .iter()
            .rev()
            .find(|&&(scope, d, _, _)| scope == self.current_scope && d == decl)
            .map(|&(_, _, l, ty)| (l, ty))
    }

    /// The place `n` names: a local, an `inout`/`out` parameter, an `-> inout T` projection call/index, or `p.*`, then fields.
    /// Whether `n` is one element of a fixed array (`a[i]`).
    fn indexes_array(&self, n: NodeId) -> bool {
        let t = self.tree;
        t.nodes(n).count() == 2
            && self.ty(t.child(n, 0)).is_ok_and(|ty| crate::check::Checker::is_array_ty(self.s, ty))
            && self.ty(t.child(n, 1)).is_ok_and(|ty| matches!(self.s.types.get(ty), Type::Int { .. } | Type::Index { .. }))
    }

    /// Which parameter `$0`, `$1`, ... at `n` names.
    pub(super) fn positional_index(&self, n: NodeId) -> u16 {
        self.tree
            .tokens(n)
            .nth(1)
            .and_then(|tok| self.tokens.value_store.get_int(&self.tokens.get_int_literal(tok)).to_i128())
            .and_then(|v| u16::try_from(v).ok())
            .unwrap_or(0)
    }

    pub(super) fn place(&mut self, n: NodeId) -> Result<Place, String> {
        let mut fields = SmallVec::<[IdentifierId; 4]>::new();
        let mut cur = n;
        let mut deref_root: Option<(CoreId, TypeId)> = None;
        loop {
            match self.tree.kind(cur) {
                K::Paren | K::WithMode => cur = self.tree.child(cur, 0),
                K::Insert if let Some(node) = self.spliced_node(cur) => {
                    // the caller's place, with the fields taken of it here
                    let mut place = self.in_caller(node, |this| this.place(node))?;
                    if !fields.is_empty() {
                        fields.reverse();
                        let mut all = SmallVec::<[IdentifierId; 8]>::from_slice(&self.fields[place.fields.as_usize_range()]);
                        all.extend(self.expand_place_fields(place.ty, &fields));
                        place.fields = self.push_fields(&all);
                    }
                    return Ok(place);
                }
                K::Call
                    if self
                        .closure_state
                        .as_ref()
                        .is_some_and(|cs| cs.bubbled_clones.iter().any(|&(c, _, _)| c == cur)) =>
                {
                    let &(_, l, ty) = self
                        .closure_state
                        .as_ref()
                        .unwrap()
                        .bubbled_clones
                        .iter()
                        .find(|&&(c, _, _)| c == cur)
                        .unwrap();
                    let range = self.push_fields(&fields);
                    return Ok(Place { root: Root::Local(l), fields: range, ty });
                }
                K::Member => {
                    // `DynamicMember` read (`v.xxxx` -> `v.getMember("xxxx")`) is a computed value,
                    // not an addressable memory place; callers like `f"{v.xxxx}"` materialize a temp local.
                    if let Resolution::Entity(f) = self.side.res(cur)
                        && self.s.entities.get(f).name == Some(self.s.common.get_member)
                    {
                        return Err(self.not_yet(cur, "dynamic member is not a place"));
                    }
                    let name = self
                        .ident(self.tree.child(cur, 1))
                        .ok_or_else(|| self.not_yet(cur, "a member with no name"))?;
                    fields.push(name);
                    if let Some(plan) = self.side.deref_plan(cur).cloned()
                        && !plan.steps.is_empty()
                    {
                        let base_node = self.tree.child(cur, 0);
                        let derefed = self.apply_deref_steps_expr(base_node, &plan.steps, cur, false)?;
                        let dty = self.ty_of(derefed);
                        deref_root = Some((derefed, dty));
                        break;
                    }
                    cur = self.tree.child(cur, 0);
                }
                _ => break,
            }
        }
        let (root, ty) = if let Some((derefed, dty)) = deref_root {
            (Root::Expr(derefed), dty)
        } else if let Some(idx) = self.side.hole_index(cur) {
            (Root::Param(1 + idx), self.ty(cur)?)
        } else if self.tree.kind(cur) == K::PositionalParam {
            (Root::Param(1 + self.positional_index(cur)), self.ty(cur)?)
        } else {
            match self.tree.kind(cur) {
            // for the check an element of a fixed array is itself, not what `indexMut` gives: writing it reads no array
            K::Index if self.lenient && self.indexes_array(cur) => {
                let base = self.expr(self.tree.child(cur, 0))?;
                let index = self.expr(self.tree.child(cur, 1))?;
                let ty = self.ty(cur)?;
                (Root::Expr(self.node(Kind::ArrayIndex { base, index }, ty, cur)), ty)
            }
            K::Name => match self.side.res(cur) {
                Resolution::Local(decl) => {
                    if let Some(sl) = self.side.static_local(decl) {
                        (Root::Global(crate::desugar::core::GlobalRef::Local { file: self.file, node: decl }), sl.ty)
                    } else if self.tree.kind(decl) == K::ParamSplice
                        && !fields.is_empty()
                        && let Some(pack) = self.h.packs.iter().find(|pk| pk.decl == decl)
                    {
                        let pack_field = fields.pop().expect("non-empty");
                        let start = pack.start as usize;
                        let end = (start + pack.len as usize).min(self.h.params.len());
                        if let Some((off, p)) = self.h.params[start..end]
                            .iter()
                            .enumerate()
                            .find(|(_, p)| p.name == pack_field)
                            && matches!(p.mode, Mode::Inout | Mode::Out)
                        {
                            (Root::Param((start + off) as u16), p.ty)
                        } else {
                            return Err(self.not_yet(cur, "an assignment to a read-only spliced parameter"));
                        }
                    } else if let Some((ptr_local, elem_ty)) = self.lookup_ref_local(decl) {
                        let ptr_ty = self.s.types.intern(Type::Ptr { pointee: elem_ty });
                        let p = self.node(Kind::Local(ptr_local), ptr_ty, cur);
                        let deref = self.node(Kind::Deref(p), elem_ty, cur);
                        (Root::Expr(deref), elem_ty)
                    } else if let Some(local) = self.lookup_local(decl) {
                        self.locals[local.0 as usize].assigned = true;
                        (Root::Local(local), self.locals[local.0 as usize].ty)
                    } else if let Some((cap_local, cap_ty, true)) =
                        self.capture_outer(OuterKey::Local(self.current_scope, decl), cur)
                    {
                        let ptr_ty = self.s.types.intern(Type::Ptr { pointee: cap_ty });
                        let p = self.node(Kind::Local(cap_local), ptr_ty, cur);
                        let deref = self.node(Kind::Deref(p), cap_ty, cur);
                        (Root::Expr(deref), cap_ty)
                    } else if let Some(cs) = &self.closure_state
                        && let Some(&(_, pidx, pty, _)) = cs.param_decls.iter().find(|&&(d, _, _, _)| d == decl)
                    {
                        (Root::Param(pidx), pty)
                    } else if self.closure_state.is_none()
                        && let Some(i) = self.param_of(decl)
                        && (matches!(self.h.params[i as usize].mode, Mode::Inout | Mode::Out)
                            || self.h.params[i as usize].mode_binder.is_some())
                    {
                        (Root::Param(i), self.h.params[i as usize].ty)
                    } else {
                        return Err(self.not_yet(cur, "an assignment to a place that is no local or `inout`/`out` parameter"));
                    }
                }
                Resolution::Param(_) if self.is_context_name(cur) => {
                    let pointer = self.context_pointer(cur)?;
                    let Some((context, _)) = self.s.context_types() else {
                        return Err(self.not_yet(cur, "`context` without `std.context`"));
                    };
                    (Root::Expr(self.node(Kind::Deref(pointer), context, cur)), context)
                }
                Resolution::Param(i) => {
                    if let Some(&(_, binding)) = self.active_inline_params.iter().find(|&&(k, _)| k == i) {
                        match binding {
                            InlineParam::Local(l, lty) => {
                                self.locals[l.0 as usize].assigned = true;
                                (Root::Local(l), lty)
                            }
                            InlineParam::Place(p) => {
                                let pfields = self.fields[p.fields.as_usize_range()].to_vec();
                                for f in pfields.into_iter().rev() {
                                    fields.push(f);
                                }
                                (p.root, p.ty)
                            }
                        }
                    } else if self.closure_state.is_some() {
                        if let Some((cap_local, cap_ty, true)) = self.capture_outer(OuterKey::Param(i), cur) {
                            let ptr_ty = self.s.types.intern(Type::Ptr { pointee: cap_ty });
                            let p = self.node(Kind::Local(cap_local), ptr_ty, cur);
                            let deref = self.node(Kind::Deref(p), cap_ty, cur);
                            (Root::Expr(deref), cap_ty)
                        } else {
                            return Err(self.not_yet(cur, "an assignment to a non-`inout` captured parameter"));
                        }
                    } else if self
                        .h
                        .params
                        .get(i as usize)
                        .is_some_and(|p| matches!(p.mode, Mode::Inout | Mode::Out) || p.mode_binder.is_some())
                    {
                        (Root::Param(i), self.h.params[i as usize].ty)
                    } else {
                        return Err(self.not_yet(cur, "an assignment to a place that is no local or `inout`/`out` parameter"));
                    }
                }
                Resolution::Entity(e) if matches!(self.header(e), Some(Header::Variable(_))) => {
                    let Some(Header::Variable(vh)) = self.header(e) else { unreachable!() };
                    (Root::Global(crate::desugar::core::GlobalRef::Entity(e)), vh.ty)
                }
                _ => return Err(self.not_yet(cur, "an assignment to a place that is no local or `inout`/`out` parameter")),
            },
            K::Index | K::Call | K::Postfix => {
                if self.tree.kind(cur) == K::Call
                    && let Resolution::Entity(f) = self.side.res(cur)
                    && let Some(Header::Function(h)) = self.s.entities.header(f)
                    && h.result_mode == Mode::Default
                    && h.result_mode_binder.is_none()
                {
                    return Err(self.not_yet(cur, "a value-returning call is not a place"));
                }
                let expr = if cur == n
                    && (self.side.view_coerce(cur).is_some()
                        || matches!(
                            self.side.dyn_op(cur),
                            Some(crate::check::side::DynInfo::Coerce { .. } | crate::check::side::DynInfo::Upcast { .. })
                        ))
                {
                    self.expr_raw(cur)?
                } else {
                    self.expr(cur)?
                };
                let ty = self.ty_of(expr);
                (Root::Expr(expr), ty)
            }
            _ => return Err(self.not_yet(cur, "an assignment to a place that is no local, parameter, projection, or field of one")),
            }
        };
        fields.reverse();
        let expanded = self.expand_place_fields(ty, &fields);
        let fields = self.push_fields(&expanded);
        Ok(Place { root, fields, ty })
    }

    /// Resolves `n` to a memory [`Place`] suitable for `View` / `FixedArray.asPtr` (marking locals addressable).
    /// Returns `None` for rvalue calls (`makeArr()`) so callers materialize them into a temporary stack slot.
    pub(super) fn place_for_view(&mut self, n: NodeId) -> Option<Place> {
        let mut root = n;
        loop {
            match self.tree.kind(root) {
                K::Paren | K::Member => root = self.tree.child(root, 0),
                _ => break,
            }
        }
        if !matches!(self.tree.kind(root), K::Name | K::Index | K::Postfix) {
            return None;
        }
        // Range-slicing subscripts (`xs[a..b]`, `xs[..]`) and postfix range ops (`5..`) return a fresh
        // value by value rather than a borrowed place; materialize them in a hidden local instead.
        if matches!(self.tree.kind(root), K::Index | K::Postfix)
            && let Resolution::Entity(f) = self.side.res(root)
            && let Some(Header::Function(h)) = self.s.entities.header(f)
            && h.result_mode == Mode::Default
            && h.result_mode_binder.is_none()
        {
            return None;
        }
        let p = self.place_for_pinned(n)?;
        if let Root::Local(local) = p.root {
            self.locals[local.0 as usize].assigned = true;
        }
        Some(p)
    }

    /// A memory place for a `Pinned` `in` / `inout` argument (local, any non-`move` parameter, or field chain of one).
    /// Returns `None` for non-place expressions (fresh temporaries like `RelPtr.{ off = 4 }`), which callers materialize
    /// into a hidden local slot.
    pub(super) fn place_for_pinned(&mut self, n: NodeId) -> Option<Place> {
        let mut cur = n;
        let mut fields = SmallVec::<[IdentifierId; 4]>::new();
        let mut deref_root: Option<(CoreId, TypeId)> = None;
        loop {
            match self.tree.kind(cur) {
                K::Paren | K::WithMode => cur = self.tree.child(cur, 0),
                K::Insert if let Some(node) = self.spliced_node(cur) => {
                    let mut place = self.in_caller(node, |this| this.place_for_view(node))?;
                    if !fields.is_empty() {
                        fields.reverse();
                        let mut all = SmallVec::<[IdentifierId; 8]>::from_slice(&self.fields[place.fields.as_usize_range()]);
                        all.extend(self.expand_place_fields(place.ty, &fields));
                        place.fields = self.push_fields(&all);
                    }
                    return Some(place);
                }
                K::Call
                    if self
                        .closure_state
                        .as_ref()
                        .is_some_and(|cs| cs.bubbled_clones.iter().any(|&(c, _, _)| c == cur)) =>
                {
                    let &(_, l, ty) = self
                        .closure_state
                        .as_ref()
                        .unwrap()
                        .bubbled_clones
                        .iter()
                        .find(|&&(c, _, _)| c == cur)
                        .unwrap();
                    let range = self.push_fields(&fields);
                    return Some(Place { root: Root::Local(l), fields: range, ty });
                }
                K::Member => {
                    // `DynamicMember` read (`v.xxxx` -> `v.getMember("xxxx")`): not a struct field place;
                    // lower as an expression root (`Root::Expr`) so `f"{v.xxxx}"` and `v.xxxx.data` work.
                    if let Resolution::Entity(f) = self.side.res(cur)
                        && self.s.entities.get(f).name == Some(self.s.common.get_member)
                    {
                        return None;
                    }
                    let name = self.ident(self.tree.child(cur, 1))?;
                    fields.push(name);
                    if let Some(plan) = self.side.deref_plan(cur).cloned()
                        && !plan.steps.is_empty()
                    {
                        let base_node = self.tree.child(cur, 0);
                        let derefed = self.apply_deref_steps_expr(base_node, &plan.steps, cur, false).ok()?;
                        let dty = self.ty_of(derefed);
                        deref_root = Some((derefed, dty));
                        break;
                    }
                    cur = self.tree.child(cur, 0);
                }
                _ => break,
            }
        }
        let (root, ty) = if let Some((derefed, dty)) = deref_root {
            (Root::Expr(derefed), dty)
        } else if let Some(idx) = self.side.hole_index(cur) {
            (Root::Param(1 + idx), self.ty(cur).ok()?)
        } else {
            match self.tree.kind(cur) {
            K::Name => match self.side.res(cur) {
                Resolution::Local(decl) => {
                    if let Some(sl) = self.side.static_local(decl) {
                        (Root::Global(crate::desugar::core::GlobalRef::Local { file: self.file, node: decl }), sl.ty)
                    } else if self.tree.kind(decl) == K::ParamSplice
                        && !fields.is_empty()
                        && let Some(pack) = self.h.packs.iter().find(|pk| pk.decl == decl)
                    {
                        let pack_field = fields.pop().expect("non-empty");
                        let start = pack.start as usize;
                        let end = (start + pack.len as usize).min(self.h.params.len());
                        if let Some((off, p)) = self.h.params[start..end]
                            .iter()
                            .enumerate()
                            .find(|(_, p)| p.name == pack_field)
                        {
                            (Root::Param((start + off) as u16), p.ty)
                        } else {
                            return None;
                        }
                    } else if let Some((ptr_local, elem_ty)) = self.lookup_ref_local(decl) {
                        let ptr_ty = self.s.types.intern(Type::Ptr { pointee: elem_ty });
                        let p = self.node(Kind::Local(ptr_local), ptr_ty, cur);
                        let deref = self.node(Kind::Deref(p), elem_ty, cur);
                        (Root::Expr(deref), elem_ty)
                    } else if let Some(local) = self.lookup_local(decl) {
                        (Root::Local(local), self.locals[local.0 as usize].ty)
                    } else if let Some((p_idx, p_ty)) = self.lookup_closure_param(decl) {
                        (Root::Param(p_idx), p_ty)
                    } else if let Some((cap_local, cap_ty, by_ref)) =
                        self.capture_outer(OuterKey::Local(self.current_scope, decl), cur)
                    {
                        if by_ref {
                            let ptr_ty = self.s.types.intern(Type::Ptr { pointee: cap_ty });
                            let p = self.node(Kind::Local(cap_local), ptr_ty, cur);
                            let deref = self.node(Kind::Deref(p), cap_ty, cur);
                            (Root::Expr(deref), cap_ty)
                        } else {
                            (Root::Local(cap_local), cap_ty)
                        }
                    } else if let Some(cs) = &self.closure_state
                        && let Some(&(_, pidx, pty, _)) = cs.param_decls.iter().find(|&&(d, _, _, _)| d == decl)
                    {
                        (Root::Param(pidx), pty)
                    } else if self.closure_state.is_none()
                        && let Some(i) = self.param_of(decl)
                        && matches!(self.h.params[i as usize].mode, Mode::Default | Mode::In | Mode::Inout | Mode::Out)
                    {
                        (Root::Param(i), self.h.params[i as usize].ty)
                    } else {
                        return None;
                    }
                }
                Resolution::Param(i) => {
                    if let Some(&(_, binding)) = self.active_inline_params.iter().find(|&&(k, _)| k == i) {
                        match binding {
                            InlineParam::Local(l, lty) => (Root::Local(l), lty),
                            InlineParam::Place(p) => {
                                let pfields = self.fields[p.fields.as_usize_range()].to_vec();
                                for f in pfields.into_iter().rev() {
                                    fields.push(f);
                                }
                                (p.root, p.ty)
                            }
                        }
                    } else if self.closure_state.is_some() {
                        let (cap_local, cap_ty, by_ref) = self.capture_outer(OuterKey::Param(i), cur)?;
                        if by_ref {
                            let ptr_ty = self.s.types.intern(Type::Ptr { pointee: cap_ty });
                            let p = self.node(Kind::Local(cap_local), ptr_ty, cur);
                            let deref = self.node(Kind::Deref(p), cap_ty, cur);
                            (Root::Expr(deref), cap_ty)
                        } else {
                            (Root::Local(cap_local), cap_ty)
                        }
                    } else if self
                        .h
                        .params
                        .get(i as usize)
                        .is_some_and(|p| matches!(p.mode, Mode::Default | Mode::In | Mode::Inout | Mode::Out))
                    {
                        (Root::Param(i), self.h.params[i as usize].ty)
                    } else {
                        return None;
                    }
                }
                Resolution::Entity(e) if matches!(self.header(e), Some(Header::Variable(_))) => {
                    let Some(Header::Variable(vh)) = self.header(e) else { unreachable!() };
                    (Root::Global(crate::desugar::core::GlobalRef::Entity(e)), vh.ty)
                }
                _ => return None,
            },
            K::Index | K::Call | K::Postfix => {
                if self.tree.kind(cur) == K::Call
                    && let Resolution::Entity(f) = self.side.res(cur)
                    && let Some(Header::Function(h)) = self.s.entities.header(f)
                    && h.result_mode == Mode::Default
                    && h.result_mode_binder.is_none()
                {
                    return None;
                }
                let expr = if cur == n
                    && (self.side.view_coerce(cur).is_some()
                        || matches!(
                            self.side.dyn_op(cur),
                            Some(crate::check::side::DynInfo::Coerce { .. } | crate::check::side::DynInfo::Upcast { .. })
                        ))
                {
                    self.expr_raw(cur).ok()?
                } else {
                    self.expr(cur).ok()?
                };
                let ty = self.ty_of(expr);
                (Root::Expr(expr), ty)
            }
            _ => return None,
            }
        };
        fields.reverse();
        let expanded = self.expand_place_fields(ty, &fields);
        let fields = self.push_fields(&expanded);
        Some(Place { root, fields, ty })
    }

    /// The value at `place` (a read).
    pub(super) fn read_place(&mut self, place: &Place, at: NodeId) -> CoreId {
        let mut v = match place.root {
            Root::Local(l) => self.node(Kind::Local(l), place.ty, at),
            Root::Param(i) => self.node(Kind::Param(i), place.ty, at),
            Root::Global(g) => self.node(Kind::Global(g), place.ty, at),
            Root::Expr(e) => e,
        };
        let mut ty = place.ty;
        let range = place.fields.as_usize_range();
        for idx in range {
            let name = self.fields[idx];
            ty = self.field_type(ty, name).unwrap_or(ty);
            v = self.node(Kind::Field { base: v, name }, ty, at);
        }
        v
    }
}

/// Whether a statement of this kind is an expression (its value may be its block's).
#[inline]
fn is_expression(kind: K) -> bool {
    !matches!(kind, K::Var | K::Const | K::Discard | K::Return | K::Yield | K::Break | K::Continue | K::Assign | K::Labeled | K::Defer)
}

#[inline]
pub(super) fn strip_parens(t: &Tree, mut n: NodeId) -> NodeId {
    while t.kind(n) == K::Paren {
        n = t.child(n, 0);
    }
    n
}

/// Strips a call-site mode marker (`&x`, `inout x`, `out x`, `in x`, `move x`) to its inner expression `x`.
#[inline]
pub(super) fn strip_ref(t: &Tree, tokens: &Tokens, amp: IdentifierId, n: NodeId) -> NodeId {
    let n = strip_parens(t, n);
    if t.kind(n) == K::WithMode
        || (t.kind(n) == K::Prefix && t.token(n).is_some_and(|at| tokens.get_identifier(at) == amp))
    {
        return t.child(n, 0);
    }
    n
}
