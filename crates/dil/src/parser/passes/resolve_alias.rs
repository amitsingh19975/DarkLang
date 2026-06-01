use ahash::{AHashMap, AHashSet};
use dark_lang_common::{index::Index, lexer::token_buffer::TokenIndex, value_store::IdentifierId};
use dark_lang_diagnostics::{
    basic::Fix, emitter::Emitter, errors::diganostic_error::InfiniteType, span::Span,
};

use crate::parser::{
    ir::{
        context::Context,
        ids::{AggregateId, TypeId},
        loc::TokenSpanIndex,
        module::{IrAliasValue, IrModule},
        types::{IrType, IrTypeArg},
    },
    pass::{
        AnalysisPreservation, OpAnchor, OpRefMut, Pass, PassContext, PassResult,
        analysis::AnalysisManager,
    },
};

pub struct ResolveAliasPass;

impl Pass for ResolveAliasPass {
    fn name(&self) -> &'static str {
        "resolve-alias"
    }

    fn anchor(&self) -> OpAnchor {
        OpAnchor::Module
    }

    fn run(
        &mut self,
        mut op: OpRefMut<'_>,
        _am: &mut AnalysisManager,
        ctx: &mut PassContext,
        emitter: &Emitter<'_, TokenIndex>,
    ) -> PassResult {
        let ctx_ref = ctx.ir_ctx.clone();

        // Phase A: classify aliases (immutable). Builds the inline `table`, the
        // parameterized-alias table `palias`, the set of `recursive` aliases
        // (kept nominal, NOT inlined - references stay `Named`), and a list of
        // infinitely-sized types. Recursion is legal only across a pointer; an
        // unguarded (by-value) self-cycle is infinitely sized → error.
        let Analysis {
            table,
            palias,
            recursive,
            infinite,
        } = classify(&ctx_ref, op.module());

        for (name_tok, name, wrappable) in &infinite {
            let span = op.module().get_token_span(*name_tok);
            let tok = span.start_index();

            let mut b = emitter
                .error(span.start_index(), InfiniteType::message(name))
                .code(InfiniteType::CODE)
                .set_primary_marker_len(span.len());

            // Fixit: replace the recursive field type `T` with `!ptr(T)`. Only
            // when the culprit span is a field *type*.
            if *wrappable {
                let start = op.module().buf.get_token_info(tok).offset() as usize;
                let len = span.len();
                let replacement = {
                    let src = op.module().buf.source().source();
                    format!("!ptr({})", &src[start..start + len])
                };
                b = b.fixit(Fix::replace(
                    Span::from_size(start, len),
                    replacement,
                    Some("store the recursive field behind a pointer"),
                ));
            }

            b.note(
                "a type that (transitively) contains itself by value has no \
                 finite size, so it cannot be laid out in memory",
            )
            .help(
                "break the cycle with indirection — wrap the recursive field in \
                 `!ptr(...)`, or use a dynamically-sized type (`!array(T, ?)`)",
            )
            .emit()
            .ok();
        }

        if table.is_empty() && palias.is_empty() && recursive.is_empty() {
            return PassResult::Success;
        }

        let env = AliasEnv {
            table: &table,
            palias: &palias,
        };

        let mut memo: AHashMap<TypeId, TypeId> = AHashMap::new();
        let module = op.module_mut();

        // Phase B: rewrite every type slot. Recursive-alias names aren't in
        // `table`, so `Named(rec)` stays `Named` (nominal), terminating.

        // Replace all the value types.
        for v in module.values.as_mut_slice() {
            v.ty = resolve(&ctx_ref, &env, &mut memo, v.ty);
        }

        // Replace ops' type signature
        for o in module.ops.as_mut_slice() {
            if let Some(sig) = o.type_sig.as_mut() {
                for t in sig.inputs.iter_mut().chain(sig.outputs.iter_mut()) {
                    *t = resolve(&ctx_ref, &env, &mut memo, *t);
                }
            }
        }

        // Replace all the param and return types
        for func in module.funcs.as_mut_slice() {
            for p in func.params.iter_mut() {
                p.ty = resolve(&ctx_ref, &env, &mut memo, p.ty);
            }

            for t in func.ret_ty.iter_mut() {
                *t = resolve(&ctx_ref, &env, &mut memo, *t);
            }
        }

        // Replace region param types
        for r in module.regions.as_mut_slice() {
            for p in r.params.iter_mut() {
                p.ty = resolve(&ctx_ref, &env, &mut memo, p.ty);
            }
        }

        // Replace all the aggregate field types
        for s in module.aggregates.as_mut_slice() {
            for f in s.fields.iter_mut() {
                f.ty = resolve(&ctx_ref, &env, &mut memo, f.ty);
            }
        }

        // Recursive aliases stay nominal, but their stored *body* still inlines
        // non-recursive aliases inside it (self-references remain `Named`, since
        // they're not in `table`).
        for a in module.aliases.iter_mut() {
            if recursive.contains(&a.name) {
                if let IrAliasValue::Type(tid, span) = a.value {
                    a.value = IrAliasValue::Type(resolve(&ctx_ref, &env, &mut memo, tid), span);
                }
            }
        }

        // Keep aggregate aliases (nominal type defs) and recursive plain
        // aliases (nominal named types). Drop fully-inlined transparent aliases.
        module.aliases.retain(|a| {
            recursive.contains(&a.name)
                || matches!(a.value, IrAliasValue::Type(tid, _)
                    if matches!(ctx_ref.get_type(tid), Some(IrType::Aggregate(_))))
        });

        PassResult::Success
    }

    fn preserved_analyses(&self) -> AnalysisPreservation {
        AnalysisPreservation::none()
    }
}

type IdentMap<V> = AHashMap<IdentifierId, V>;

struct AliasEnv<'a> {
    /// plain aliases
    table: &'a IdentMap<TypeId>,
    /// Parameterized aliases
    palias: &'a IdentMap<(Vec<IdentifierId>, TypeId)>,
}

fn resolve(
    ctx: &Context,
    env: &AliasEnv<'_>,
    memo: &mut AHashMap<TypeId, TypeId>,
    tid: TypeId,
) -> TypeId {
    if !tid.is_valid() {
        return tid;
    }

    if let Some(&done) = memo.get(&tid) {
        return done;
    }

    // Pre-seed memo with identity to break alias cycles (`!a = !b; !b = !a`).
    memo.insert(tid, tid);

    let Some(ty) = ctx.get_type(tid).cloned() else {
        return tid;
    };

    let resolved = match ty {
        IrType::Named(name) => env
            .table
            .get(&name)
            .and_then(|&target| Some(resolve(ctx, env, memo, target)))
            .unwrap_or(tid),
        IrType::Ptr(inner) => {
            let r = resolve(ctx, env, memo, inner);

            if r == inner {
                return tid;
            } else {
                ctx.intern_type(IrType::Ptr(r))
            }
        }
        IrType::Array(inner, dim) => {
            let r = resolve(ctx, env, memo, inner);
            if r == inner {
                tid
            } else {
                ctx.intern_type(IrType::Array(r, dim))
            }
        }
        IrType::Vec(inner, dim) => {
            let r = resolve(ctx, env, memo, inner);
            if r == inner {
                tid
            } else {
                ctx.intern_type(IrType::Vec(r, dim))
            }
        }
        IrType::Complex(inner) => {
            let r = resolve(ctx, env, memo, inner);
            if r == inner {
                tid
            } else {
                ctx.intern_type(IrType::Complex(r))
            }
        }
        IrType::Memref(inner, dims, attrs) => {
            let r = resolve(ctx, env, memo, inner);
            if r == inner {
                tid
            } else {
                ctx.intern_type(IrType::Memref(r, dims, attrs))
            }
        }
        IrType::Tensor(inner, dims) => {
            let r = resolve(ctx, env, memo, inner);
            if r == inner {
                tid
            } else {
                ctx.intern_type(IrType::Tensor(r, dims))
            }
        }
        IrType::Tuple(elems) => {
            let mut changed = false;
            let new: Vec<TypeId> = elems
                .iter()
                .map(|&e| {
                    let r = resolve(ctx, env, memo, e);
                    changed |= r != e;
                    r
                })
                .collect();
            if changed {
                ctx.intern_type(IrType::Tuple(new))
            } else {
                tid
            }
        }
        IrType::FuncType { inputs, outputs } => {
            let mut changed = false;
            let mut ins = Vec::with_capacity(inputs.len());
            for &t in &inputs {
                let r = resolve(ctx, env, memo, t);
                changed |= r != t;
                ins.push(r);
            }
            let mut outs = Vec::with_capacity(outputs.len());
            for &t in &outputs {
                let r = resolve(ctx, env, memo, t);
                changed |= r != t;
                outs.push(r);
            }
            if changed {
                ctx.intern_type(IrType::FuncType {
                    inputs: ins,
                    outputs: outs,
                })
            } else {
                tid
            }
        }
        IrType::Generic(name, args) => {
            let mut changed = false;
            let new: Vec<IrTypeArg> = args
                .iter()
                .map(|a| match a {
                    IrTypeArg::Type(t) => {
                        let r = resolve(ctx, env, memo, *t);
                        changed |= r != *t;
                        IrTypeArg::Type(r)
                    }
                    other => other.clone(),
                })
                .collect();

            if let Some((params, body)) = env.palias.get(&name) {
                let type_args: Vec<TypeId> = new
                    .iter()
                    .filter_map(|a| match a {
                        IrTypeArg::Type(t) => Some(*t),
                        _ => None,
                    })
                    .collect();
                if type_args.len() == params.len() {
                    let subst: IdentMap<TypeId> = params.iter().copied().zip(type_args).collect();
                    let mut smemo: AHashMap<TypeId, TypeId> = AHashMap::new();
                    let applied = substitute(ctx, &subst, &mut smemo, *body);
                    resolve(ctx, env, memo, applied)
                } else {
                    ctx.intern_type(IrType::Generic(name, new))
                }
            } else if changed {
                ctx.intern_type(IrType::Generic(name, new))
            } else {
                tid
            }
        }
        _ => tid,
    };

    memo.insert(tid, resolved);
    resolved
}

fn substitute(
    ctx: &Context,
    subst: &IdentMap<TypeId>,
    memo: &mut AHashMap<TypeId, TypeId>,
    tid: TypeId,
) -> TypeId {
    if !tid.is_valid() {
        return tid;
    }
    if let Some(&done) = memo.get(&tid) {
        return done;
    }
    let Some(ty) = ctx.get_type(tid).cloned() else {
        return tid;
    };

    let out = match ty {
        IrType::TypeParam(name) => subst.get(&name).copied().unwrap_or(tid),
        IrType::Ptr(i) => rebuild1(ctx, subst, memo, tid, i, IrType::Ptr),
        IrType::Complex(i) => rebuild1(ctx, subst, memo, tid, i, IrType::Complex),
        IrType::Array(i, d) => {
            let r = substitute(ctx, subst, memo, i);
            if r == i {
                tid
            } else {
                ctx.intern_type(IrType::Array(r, d))
            }
        }
        IrType::Vec(i, d) => {
            let r = substitute(ctx, subst, memo, i);
            if r == i {
                tid
            } else {
                ctx.intern_type(IrType::Vec(r, d))
            }
        }
        IrType::Memref(i, d, a) => {
            let r = substitute(ctx, subst, memo, i);
            if r == i {
                tid
            } else {
                ctx.intern_type(IrType::Memref(r, d, a))
            }
        }
        IrType::Tensor(i, d) => {
            let r = substitute(ctx, subst, memo, i);
            if r == i {
                tid
            } else {
                ctx.intern_type(IrType::Tensor(r, d))
            }
        }
        IrType::Tuple(elems) => {
            let mut changed = false;
            let new: Vec<TypeId> = elems
                .iter()
                .map(|&e| {
                    let r = substitute(ctx, subst, memo, e);
                    changed |= r != e;
                    r
                })
                .collect();
            if changed {
                ctx.intern_type(IrType::Tuple(new))
            } else {
                tid
            }
        }
        IrType::FuncType { inputs, outputs } => {
            let mut changed = false;
            let ins: Vec<TypeId> = inputs
                .iter()
                .map(|&t| {
                    let r = substitute(ctx, subst, memo, t);
                    changed |= r != t;
                    r
                })
                .collect();
            let outs: Vec<TypeId> = outputs
                .iter()
                .map(|&t| {
                    let r = substitute(ctx, subst, memo, t);
                    changed |= r != t;
                    r
                })
                .collect();
            if changed {
                ctx.intern_type(IrType::FuncType {
                    inputs: ins,
                    outputs: outs,
                })
            } else {
                tid
            }
        }
        IrType::Generic(name, args) => {
            let mut changed = false;
            let new: Vec<IrTypeArg> = args
                .iter()
                .map(|a| match a {
                    IrTypeArg::Type(t) => {
                        let r = substitute(ctx, subst, memo, *t);
                        changed |= r != *t;
                        IrTypeArg::Type(r)
                    }
                    other => other.clone(),
                })
                .collect();
            if changed {
                ctx.intern_type(IrType::Generic(name, new))
            } else {
                tid
            }
        }
        _ => tid,
    };

    memo.insert(tid, out);
    out
}

fn rebuild1(
    ctx: &Context,
    subst: &IdentMap<TypeId>,
    memo: &mut AHashMap<TypeId, TypeId>,
    tid: TypeId,
    inner: TypeId,
    ctor: impl FnOnce(TypeId) -> IrType,
) -> TypeId {
    let r = substitute(ctx, subst, memo, inner);
    if r == inner {
        tid
    } else {
        ctx.intern_type(ctor(r))
    }
}

/// Result of classifying every alias + aggregate for inlining vs nominalization.
struct Analysis {
    /// Names that inline to a target type: aggregate-name aliases (`Named -> AggregateId`)
    /// and acyclic transparent aliases (`Named -> body`).
    table: IdentMap<TypeId>,
    /// Parameterized (transparent) aliases: `name -> (param names, body)`.
    palias: IdentMap<(Vec<IdentifierId>, TypeId)>,
    /// Transparent aliases that (transitively) reference themselves — kept
    /// nominal, NOT inlined. References stay `Named(name)`.
    recursive: AHashSet<IdentifierId>,
    /// Infinitely-sized types (alias or struct) — an unguarded self-cycle (one
    /// not passing through a pointer). `(culprit span, name, wrappable)` where
    /// `wrappable` = the span is a field *type* (so a `!ptr(...)` fixit applies);
    /// false for an alias-name span.
    infinite: Vec<(TokenSpanIndex, String, bool)>,
}

/// A node in the type-recursion graph: a transparent alias or a nominal aggregate.
#[derive(Clone, Copy)]
enum Node {
    Alias(usize),           // index into `plain_*` vecs
    Aggregate(AggregateId), // struct / union
}

/// Classify aliases + structs for the resolve pass. See `Analysis`.
fn classify(ctx: &Context, module: &IrModule) -> Analysis {
    let mut table: IdentMap<TypeId> = AHashMap::new();
    let mut palias: IdentMap<(Vec<IdentifierId>, TypeId)> = AHashMap::new();

    let mut plain_names = Vec::new();
    let mut plain_bodies = Vec::new();
    let mut plain_tokens = Vec::new();
    let mut name_idx: IdentMap<usize> = Default::default();

    let mut agg_names: IdentMap<AggregateId> = Default::default();

    for a in &module.aliases {
        let IrAliasValue::Type(tid, _) = a.value else {
            continue;
        };

        let is_agg = matches!(ctx.get_type(tid), Some(IrType::Aggregate(_)));
        if !a.params.is_empty() {
            if !is_agg {
                let names: Vec<_> = a.params.iter().map(|p| p.name).collect();
                palias.insert(a.name, (names, tid));
            }
        } else if is_agg {
            if let Some(IrType::Aggregate(sid)) = ctx.get_type(tid) {
                agg_names.insert(a.name, *sid);
            }
            table.insert(a.name, tid);
        } else {
            name_idx.insert(a.name, plain_names.len());
            plain_names.push(a.name);
            plain_bodies.push(tid);
            plain_tokens.push(a.name_token);
        }
    }

    let n_plain = plain_names.len();
    let n_aggs = module.aggregates.len();
    let n = n_plain + n_aggs;
    let mut adj: Vec<Vec<(usize, bool)>> = vec![Vec::new(); n];

    for i in 0..n_plain {
        collect_refs(
            ctx,
            plain_bodies[i],
            false,
            &name_idx,
            &agg_names,
            n_plain,
            &mut adj[i],
        );
    }

    for si in 0..n_aggs {
        let sid = AggregateId::new(si as i32);
        let field_tys: Vec<_> = module
            .aggregate_info(sid)
            .fields
            .iter()
            .map(|f| f.ty)
            .collect();

        let node = n_plain + si;

        for ty in field_tys {
            collect_refs(
                ctx,
                ty,
                false,
                &name_idx,
                &agg_names,
                n_plain,
                &mut adj[node],
            );
        }
    }

    let recursive_mask = cycle_nodes(&adj, false);
    let infinite_mask = cycle_nodes(&adj, true);

    let mut recursive: AHashSet<IdentifierId> = AHashSet::new();
    for i in 0..n_plain {
        if recursive_mask[i] {
            recursive.insert(plain_names[i]);
        }
    }

    // Diagnostics: for each infinitely-sized node, point at the *culprit* — the
    // aggregate field (or alias body) that forms the unguarded back-edge — not
    // the def name.
    let mut infinite = Vec::new();
    for node in 0..n {
        if !infinite_mask[node] {
            continue;
        }
        if node < n_plain {
            // Plain alias: mark the alias name (the body is one type expr) — not
            // a field type, so no `!ptr` fixit.
            infinite.push((
                plain_tokens[node],
                module.get_ident(plain_names[node]).to_string(),
                false,
            ));
        } else {
            let sid = AggregateId::new((node - n_plain) as i32);
            let agg = module.aggregate_info(sid);
            let name = module.get_ident(agg.name).to_string();
            // First field whose type makes an unguarded edge into a cyclic node:
            // its type span is the wrappable culprit.
            let mut span = agg.name_token;
            let mut wrappable = false;
            for f in &agg.fields {
                let mut edges = Vec::new();
                collect_refs(ctx, f.ty, false, &name_idx, &agg_names, n_plain, &mut edges);
                if edges
                    .iter()
                    .any(|&(t, guarded)| !guarded && infinite_mask[t])
                {
                    span = f.ty_token;
                    wrappable = true;
                    break;
                }
            }
            infinite.push((span, name, wrappable));
        }
    }

    for i in 0..n_plain {
        if !recursive.contains(&plain_names[i]) {
            table.insert(plain_names[i], plain_bodies[i]);
        }
    }

    Analysis {
        table,
        palias,
        recursive,
        infinite,
    }
}

/// Collect the type-recursion edges from `tid` into `out`. `crossed_ptr` tracks
/// whether the current path passed through a pointer (or function value) — such
/// edges are size-guarded and don't form an infinite type.
fn collect_refs(
    ctx: &Context,
    tid: TypeId,
    crossed_ptr: bool,
    name_to_idx: &IdentMap<usize>,
    agg_names: &IdentMap<AggregateId>,
    n_plain: usize,
    out: &mut Vec<(usize, bool)>,
) {
    if !tid.is_valid() {
        return;
    }

    let Some(ty) = ctx.get_type(tid).cloned() else {
        return;
    };

    let edge = |name: IdentifierId, out: &mut Vec<(usize, bool)>| {
        if let Some(i) = name_to_idx.get(&name).copied() {
            out.push((i, crossed_ptr));
        } else if let Some(tid) = agg_names.get(&name).copied() {
            out.push((n_plain + tid.index(), crossed_ptr))
        }
    };

    let go = |t: TypeId, crossed: bool, out: &mut Vec<(usize, bool)>| {
        collect_refs(ctx, t, crossed, name_to_idx, agg_names, n_plain, out)
    };

    if let IrType::Dialect { dialect, .. } = &ty {
        if let Some(d) = ctx.dialects.read().find_dialect(dialect) {
            let g = crossed_ptr || d.type_is_indirection(&ty);
            for inner in d.type_inner_types(&ty) {
                collect_refs(ctx, inner, g, name_to_idx, agg_names, n_plain, out);
            }
        }
        return;
    }

    let guard = crossed_ptr || ty.is_indirection();

    match ty {
        IrType::Named(n) => edge(n, out),
        IrType::Aggregate(sid) => out.push((n_plain + sid.index(), crossed_ptr)),
        IrType::Ptr(i)
        | IrType::Complex(i)
        | IrType::Vec(i, _)
        | IrType::Array(i, _)
        | IrType::Memref(i, _, _)
        | IrType::Tensor(i, _) => go(i, guard, out),
        IrType::FuncType { inputs, outputs } => {
            for t in inputs.iter().chain(outputs.iter()) {
                go(*t, guard, out);
            }
        }
        IrType::Tuple(elems) => {
            for e in elems {
                go(e, guard, out);
            }
        }
        IrType::Generic(n, args) => {
            edge(n, out);
            for a in args {
                if let IrTypeArg::Type(t) = a {
                    go(t, guard, out);
                }
            }
        }
        _ => {}
    }
}

fn cycle_nodes(adj: &[Vec<(usize, bool)>], unguarded_only: bool) -> Vec<bool> {
    struct Tarjan<'a> {
        adj: &'a [Vec<(usize, bool)>],
        unguarded_only: bool,
        time: usize,
        times: Vec<Option<usize>>,
        low: Vec<usize>,
        on_stack: Vec<bool>,
        stack: Vec<usize>,
        in_cycle: Vec<bool>,
    }

    impl Tarjan<'_> {
        fn connect(&mut self, v: usize) {
            self.times[v] = Some(self.time);
            self.low[v] = self.time;
            self.time += 1;
            self.stack.push(v);
            self.on_stack[v] = true;

            for k in 0..self.adj[v].len() {
                let (w, guarded) = self.adj[v][k];
                if self.unguarded_only && guarded {
                    continue;
                }

                if w == v {
                    self.in_cycle[v] = true;
                }

                match self.times[w] {
                    None => {
                        self.connect(w);
                        self.low[v] = self.low[v].min(self.low[w]);
                    }
                    Some(wt) => {
                        if self.on_stack[w] {
                            self.low[v] = self.low[v].min(wt);
                        }
                    }
                }
            }

            if self.low[v] == self.times[v].unwrap() {
                let mut members = Vec::new();

                loop {
                    let w = self.stack.pop().unwrap();
                    self.on_stack[w] = false;
                    members.push(w);
                    if w == v {
                        break;
                    }
                }

                if members.len() > 1 {
                    for m in members {
                        self.in_cycle[m] = true;
                    }
                }
            }
        }
    }

    let n = adj.len();
    let mut t = Tarjan {
        adj,
        unguarded_only,
        time: 0,
        times: vec![None; n],
        low: vec![0; n],
        on_stack: vec![false; n],
        stack: Vec::new(),
        in_cycle: vec![false; n],
    };
    for v in 0..n {
        if t.times[v].is_none() {
            t.connect(v);
        }
    }
    t.in_cycle
}
