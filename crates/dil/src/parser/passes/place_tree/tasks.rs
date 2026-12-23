//! Task and thread region ordering and scratch-escape checks (`E369`, `E370`), built on `place_infer`
//! and the context handle facts from `region_tree`.

use std::cell::OnceCell;

use ahash::{AHashMap, AHashSet};

use crate::parser::{
    ir::{
        attr::AttrValue,
        context::Context,
        ids::{OpId, TypeId, ValueId},
        module::Module,
        types::Type,
    },
    passes::{
        place_infer,
        region_tree::{ELSEWHERE, Finding, HANDLES, OFFSETS, Region, Tree, Why},
        threads::Threads,
    },
};

/// What the place tree needs to follow scratch memory out of functions.
#[derive(Default)]
pub(crate) struct Scratch {
    /// The functions that could hand out scratch memory: they read the scratch allocator and return something that can point.
    pub candidates: Vec<OpId>,
    /// For each call, the candidates it can reach, directly or through a function value or a `Dyn`.
    pub calls: AHashMap<OpId, Vec<OpId>>,
}

/// Discovers functions that may hand out scratch memory, and every call that can reach them.
pub(crate) fn scratch(module: &Module, ctx: &Context) -> Scratch {
    let threads = Threads::new(module, ctx);
    // (split coroutines were judged before they were split, as the tree's own checks were)
    if threads.functions().any(|f| threads.attr(f, "coro.resume").is_some()) {
        return Scratch::default();
    }
    let tree = Tree::new(module, ctx, &threads);
    let candidates: Vec<OpId> = threads
        .functions()
        .filter(|&f| returns_a_pointer(&tree, f) && !threads.says(f, "scratch_scope") && reads_scratch(&tree, f))
        .collect();
    let mut calls = AHashMap::new();
    if !candidates.is_empty() {
        let set: AHashSet<OpId> = candidates.iter().copied().collect();
        for function in tree.funcs.values() {
            for &op in &function.objects.ops {
                let reached: Vec<OpId> = tree.targets(op).0.into_iter().filter(|t| set.contains(t)).collect();
                if !reached.is_empty() {
                    calls.insert(op, reached);
                }
            }
        }
    }
    Scratch { candidates, calls }
}

/// Checks task/thread invalidation ordering (`E369`) and scratch-memory results (`E370`):
/// - a task or thread must not return a value pointing into its scratch memory,
/// - a task or thread resets/divides only allocators it made itself,
/// - nobody resets an allocator handed to a running task or thread before a dominating `join` / `await`.
pub(in crate::parser::passes) fn check_order(
    tree: &Tree<'_, '_>,
    in_scratch: &AHashSet<OpId>,
    inferred: &OnceCell<place_infer::Inferred>,
) -> Vec<Finding> {
    let mut found = Vec::new();
    let running = leaving_running(tree);
    let named = || inferred.get_or_init(|| place_infer::summarize(tree.module, tree.ctx, tree.threads));
    for func in tree.threads.functions() {
        let Some(function) = tree.funcs.get(&func) else { continue };
        if tree.region_of(func).is_some() {
            continue;
        }
        for &call in &function.objects.ops {
            if !matches!(tree.name(call), "func.call" | "func.call_indirect" | "dyn.call") {
                continue;
            }
            let targets = tree.targets(call).0;
            // what it returns must not be in the scratch memory that ends with it
            let escapes = targets.iter().any(|&t| {
                let ran: Vec<OpId> = match tree.region_of(t) {
                    Some(Region::Unordered | Region::Detached) => tree.threads.handed(call),
                    // a thread's closure is built into the library's entry, which calls it
                    Some(Region::Parallel) => {
                        tree.threads.thread_entries(t).into_iter().flat_map(|e| called_by(tree, e)).collect()
                    }
                    None => Vec::new(),
                };
                ran.into_iter().any(|e| in_scratch.contains(&e))
            });
            if escapes {
                found.push(Finding { func, call, field: "", why: Why::ScratchResult, given: call });
            }
            // inside the task: what it resets or divides must be its own
            for &spawn in targets.iter().filter(|&&t| tree.region_of(t).is_some()) {
                let task = matches!(tree.region_of(spawn), Some(Region::Unordered | Region::Detached));
                let mut entries = tree.threads.handed(call);
                if entries.is_empty() {
                    entries = tree.threads.entries(call, spawn);
                }
                let inside: AHashSet<OpId> = entries.iter().flat_map(|&e| tree.reached(e)).collect();
                // whether what the task's context holds there was made within it (the default one is each one's own)
                let own = |entry: OpId, which: usize, resets: bool| {
                    let Some(node) = tree.incoming.get(&entry).map(|n| &n[which]) else { return true };
                    // (a task may run at once, on its starter's scratch memory: it does not reset even the default)
                    node.unknown.is_none()
                        && !(task && resets && node.objects.is_empty())
                        && node.objects.iter().all(|&o| o != ELSEWHERE && tree.owner(o).is_some_and(|f| inside.contains(&f)))
                };
                let named = named();
                let foreign = entries.iter().find_map(|&e| {
                    named.functions.get(&e).into_iter().flatten().find(|(name, (effect, _))| {
                        effect & (place_infer::END | place_infer::DIVIDE) != 0
                            && match name.root {
                                place_infer::Root::Made(_) => false,
                                place_infer::Root::Context(which) => !own(e, which, effect & place_infer::END != 0),
                                _ => true,
                            }
                    })
                });
                if let Some((_, &(_, op))) = foreign {
                    found.push(Finding { func, call, field: "", why: Why::ResetInTask, given: op });
                }
            }
            // after it: what the task was handed must not be reset while it may run
            if !targets.iter().any(|t| running.contains(t)) {
                continue;
            }
            let handed: Vec<OpId> = tree.given(func, call).map_or_else(Vec::new, |g| {
                g.iter().take(HANDLES.len()).flat_map(|f| f.objects.iter().copied()).collect()
            });
            if handed.is_empty() {
                continue;
            }
            let named = named();
            let joins = joins_of(tree, func, call, &running);
            for &later in &function.objects.ops {
                // (after it was joined, on every path here, it no longer runs)
                if joins.iter().any(|&join| function.objects.dom.properly_dominates(tree.module, join, later)) {
                    continue;
                }
                if later == call
                    || !function.objects.may_come_before(call, later)
                    || tree.targets(later).0.into_iter().any(|t| tree.region_of(t).is_some())
                {
                    continue;
                }
                let shared = named.at.get(&later).into_iter().flatten().find(|(name, _)| {
                    allocators(tree, func, name).is_none_or(|all| all.iter().any(|o| handed.contains(o)))
                });
                if let Some(&(_, op)) = shared {
                    found.push(Finding { func, call: later, field: "", why: Why::ResetWhileShared, given: op });
                    break;
                }
            }
        }
    }
    found
}

/// The allocators a name of `f` may be; `None` when it cannot be told.
fn allocators(tree: &Tree<'_, '_>, f: OpId, name: &place_infer::Name) -> Option<Vec<OpId>> {
    let mut all = named_allocators(tree, f, name)?;
    all.retain(|&o| o == ELSEWHERE || !tree.owner(o).is_some_and(|g| tree.threads.says(g, "rewinds_scratch")));
    Some(all)
}

fn named_allocators(tree: &Tree<'_, '_>, f: OpId, name: &place_infer::Name) -> Option<Vec<OpId>> {
    use place_infer::{Root, Step};
    let whole = name.path.iter().all(|&s| s == Step::Handle);
    match name.root {
        Root::Made(op) if tree.name(op) == "llvm.alloca" => {
            let empty = matches!(tree.attr(op, "elem_type"), Some(AttrValue::Type(t, _)) if tree.empty(*t, 0));
            Some(if empty { Vec::new() } else { vec![op] })
        }
        Root::Made(_) => Some(Vec::new()),
        Root::Context(which) if whole => match tree.incoming.get(&f) {
            Some(node) => node[which].unknown.is_none().then(|| node[which].objects.clone()),
            None => Some(Vec::new()),
        },
        Root::Param(i) if whole => {
            let facts = tree.arguments.get(&(f, i))?;
            facts.unknown.is_none().then(|| facts.objects.clone())
        }
        _ => None,
    }
}

/// Whether the value `v` of `f` is the handle the call `spawn` handed back, however it was kept.
fn handle_of(tree: &Tree<'_, '_>, f: OpId, v: ValueId, spawn: OpId, depth: u32) -> bool {
    if depth > 8 {
        return false;
    }
    let Some(op) = tree.def_op(v) else { return false };
    if op == spawn {
        return true;
    }
    match tree.name(op) {
        "llvm.load" | "struct.extract" | "llvm.extractvalue" => {
            tree.module.op(op).operands.first().is_some_and(|u| handle_of(tree, f, u.value, spawn, depth + 1))
        }
        "llvm.alloca" => {
            let mut written = false;
            for &write in &tree.funcs[&f].objects.ops {
                let d = tree.module.op(write);
                if write == spawn && d.operands.iter().any(|u| u.value == v) {
                    written = true;
                } else if tree.name(write) == "llvm.store" && d.operands.get(1).is_some_and(|u| u.value == v) {
                    if !handle_of(tree, f, d.operands[0].value, spawn, depth + 1) {
                        return false;
                    }
                    written = true;
                }
            }
            written
        }
        _ => false,
    }
}

/// The calls in `f` that return only when what the call `spawn` started has finished.
fn joins_of(tree: &Tree<'_, '_>, f: OpId, spawn: OpId, running: &AHashSet<OpId>) -> Vec<OpId> {
    if tree.targets(spawn).0.into_iter().any(|t| tree.region_of(t) == Some(Region::Detached)) {
        return Vec::new();
    }
    let function = &tree.funcs[&f];
    let more = tree.threads.handed(spawn).into_iter().any(|e| running.contains(&e));
    if more || function.objects.may_come_before(spawn, spawn) {
        return Vec::new();
    }
    let joins = |op: &OpId| {
        tree.name(*op) == "func.call"
            && tree.callee(*op).is_some_and(|c| tree.threads.says(c, "joins"))
            && tree.module.op(*op).operands.first().is_some_and(|u| handle_of(tree, f, u.value, spawn, 0))
    };
    function.objects.ops.iter().copied().filter(joins).collect()
}

/// The functions that may return with a region they started still running: each starts one, or calls one that does, and
/// is not a scope. Worked out for all of them at once, so that no call site walks the call graph again.
fn leaving_running(tree: &Tree<'_, '_>) -> AHashSet<OpId> {
    let mut running = AHashSet::new();
    let mut callers: AHashMap<OpId, Vec<OpId>> = AHashMap::new();
    let mut work = Vec::new();
    // (every function: what starts a region is often a declaration with no body)
    for f in tree.threads.functions() {
        if let Some(region) = tree.region_of(f) {
            if matches!(region, Region::Unordered | Region::Detached)
                || tree.threads.says(f, "joins_thread")
                || !tree.threads.says(f, "joins_tasks")
            {
                work.push(f);
            }
        } else if !tree.threads.says(f, "joins_tasks")
            && let Some(function) = tree.funcs.get(&f)
        {
            for &op in &function.objects.ops {
                for t in tree.targets(op).0 {
                    callers.entry(t).or_default().push(f);
                }
            }
        }
    }
    // (a region says it of itself, whatever it calls)
    while let Some(f) = work.pop() {
        if running.insert(f) {
            work.extend(callers.get(&f).into_iter().flatten().copied());
        }
    }
    running
}

fn points(ctx: &Context, ty: TypeId, depth: u32) -> bool {
    match ctx.get_type(ty.base()) {
        Some(Type::Ptr | Type::Memref { .. } | Type::Unranked { .. }) => true,
        Some(Type::Struct { fields, .. }) => depth > 16 || fields.iter().any(|f| points(ctx, f.ty, depth + 1)),
        Some(Type::Array { elem, .. }) => depth > 16 || points(ctx, *elem, depth + 1),
        _ => false,
    }
}

fn returns_a_pointer(tree: &Tree<'_, '_>, f: OpId) -> bool {
    let Some(AttrValue::Type(t, _)) = tree.attr(f, "function_type") else { return false };
    let Some(Type::Func(sig)) = tree.ctx.get_type(t.base()) else { return false };
    sig.outputs.iter().any(|&t| points(tree.ctx, t, 0))
}

/// Whether `f`, or what it calls, reads the scratch allocator out of a context where what it hands out could leave.
fn reads_scratch(tree: &Tree<'_, '_>, f: OpId) -> bool {
    let mut todo = vec![f];
    let mut seen = AHashSet::from_iter([f]);
    while let Some(g) = todo.pop() {
        if tree.threads.says(g, "scratch_scope") {
            continue;
        }
        let Some(function) = tree.funcs.get(&g) else { continue };
        for &op in &function.objects.ops {
            if tree.name(op) == "llvm.load"
                && let Some(source) = tree.module.op(op).operands.first()
                && function.objects.places.get(&source.value).is_some_and(|p| p.1 == OFFSETS[1])
                && tree
                    .module
                    .op(op)
                    .results
                    .first()
                    .is_some_and(|r| tree.threads.is_handle_ty(tree.module.value(r.0).ty))
            {
                return true;
            }
            for t in tree.targets(op).0 {
                if tree.region_of(t).is_none() && seen.insert(t) {
                    todo.push(t);
                }
            }
        }
    }
    false
}

fn called_by(tree: &Tree<'_, '_>, f: OpId) -> Vec<OpId> {
    let Some(function) = tree.funcs.get(&f) else { return Vec::new() };
    function
        .objects
        .ops
        .iter()
        .filter(|&&op| tree.name(op) == "func.call")
        .filter_map(|&op| tree.callee(op))
        .collect()
}
