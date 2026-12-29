//! `pure` functions: calls to them can be dropped, shared, moved and need not end what is known.
//!
//! ```text
//! func.func @norm(%a: i32, %b: i32) -> i32 attributes {pure} { … }
//! func.func @get(%m: memref<4xi32> {borrow}, %i: index) -> i32 attributes {pure} { … load … }
//! ```
//!
//! `pure` is a promise about the body: it writes nothing but local buffers of its own, calls only
//! pure functions, does nothing else with an effect, and ends. It may read what it is given.
//!
//! Simple, provably-terminating defined functions (no side effects, no traps, no mutable globals,
//! acyclic CFG / bounded `affine.for` or positive-constant-step `scf.for`, non-recursive) are
//! automatically inferred pure via a bottom-up fixed point in [`pure_functions`], so callers and
//! optimizers (`purity`, `licm`, `gvn`, `hl-egraph`, `export-facts`) get purity without noise on
//! trivial helpers. Explicit `pure` is required for declarations (`@import`), complex functions
//! (loops, recursion), and enforced API contracts checked by [`PurityVerifyPass`] (`verify-purity`).
//! [`PurityPass`] (`purity`) then uses the pure set to:
//!
//! - mark calls to pure functions taking no memref or pointer as pure ops (`OpFlags::PURE`), so
//!   every pass that moves, shares or drops pure ops applies to them;
//! - erase any call to a pure function whose results are unused, whatever it is given.
//!
//! `licm` and `gvn` use the rest: a pure call that reads a buffer moves out of a loop that does
//! not write it, two equal pure calls with no write between are one, and a pure call does not end
//! what is known about memory.

use ahash::{AHashMap, AHashSet};
use dark_lang_common::{index::Index, value_store::IdentifierId};
use dark_lang_diagnostics::errors::diganostic_error::PureFunctionEffect;

use crate::parser::{
    ir::{
        attr::AttrValue,
        context::Context,
        flags::OpFlags,
        ids::{OpId, ValueId},
        loc::TokenSpanIndex,
        module::Module,
        types::Type,
        value::ValueDef,
        walk::ops_under,
    },
    pass::{Effect, Pass, PassCx, PassFailure, PassResult},
};

/// The names of the functions explicitly marked `pure`, declarations included.
pub(super) fn declared_pure_functions(
    module: &Module,
    ctx: &Context,
    root: OpId,
) -> AHashSet<IdentifierId> {
    let func = module.intern_string("func.func");
    let key = module.attr_key("pure");
    ops_under(module, root)
        .into_iter()
        .filter(|&o| module.op(o).name == func && module.op(o).sym_name.is_valid())
        .filter(|&o| {
            matches!(ctx.get_attr(module.op(o).attrs), Some(AttrValue::Dict(items, _)) if items.iter().any(|(k, _)| *k == key))
                // `@semantics(pure)` and `@semantics(pure_read)` say the same, and `verify-purity` holds the body to it
                || has_semantics(module, ctx, o, "pure") || has_semantics(module, ctx, o, "pure_read")
        })
        .map(|o| module.op(o).sym_name)
        .collect()
}

/// The word of a function's `semantics` attribute (`@semantics(...)`), if it has one.
pub(super) fn semantics_of(module: &Module, ctx: &Context, func: OpId) -> Option<String> {
    let key = module.attr_key("semantics");
    match ctx.get_attr(module.op(func).attrs)? {
        AttrValue::Dict(items, _) => {
            let (_, v) = items.iter().find(|(k, _)| *k == key)?;
            match ctx.get_attr(*v)? {
                AttrValue::Str(s, _) => Some(module.get_string(*s).to_owned()),
                _ => None,
            }
        }
        _ => None,
    }
}

/// Whether the function's `semantics` attribute (a comma list) has `word`.
pub(super) fn has_semantics(module: &Module, ctx: &Context, func: OpId, word: &str) -> bool {
    semantics_of(module, ctx, func).is_some_and(|s| s.split(',').any(|w| w == word))
}

/// Names of the functions written `@semantics(check)`: a call traps unless a condition on its arguments holds, and does nothing else.
/// An identical call that another one dominates is redundant (`gvn`), but a check is not pure: nobody may drop one whose result is unused.
pub(super) fn declared_check_functions(module: &Module, ctx: &Context, root: OpId) -> AHashSet<IdentifierId> {
    let func = module.intern_string("func.func");
    ops_under(module, root)
        .into_iter()
        .filter(|&o| module.op(o).name == func && module.op(o).sym_name.is_valid())
        .filter(|&o| has_semantics(module, ctx, o, "check"))
        .map(|o| module.op(o).sym_name)
        .collect()
}

/// Names of non-constant globals (`llvm.mlir.global` / `memref.global` without `constant`).
fn mutable_globals(module: &Module, ctx: &Context, root: OpId) -> AHashSet<IdentifierId> {
    let const_key = module.attr_key("constant");
    let mut out = AHashSet::new();
    for o in ops_under(module, root) {
        let data = module.op(o);
        if !data.sym_name.is_valid() {
            continue;
        }
        let name = module.get_string(data.name);
        if name != "llvm.mlir.global" && name != "memref.global" {
            continue;
        }
        let is_const = matches!(
            ctx.get_attr(data.attrs),
            Some(AttrValue::Dict(items, _)) if items.iter().any(|(k, _)| *k == const_key)
        );
        if !is_const {
            out.insert(data.sym_name);
        }
    }
    out
}

/// Symbol referenced by attribute `attr_name` (e.g. `global_name` or `name`).
fn symbol_attr(module: &Module, ctx: &Context, op: OpId, attr_name: &str) -> Option<IdentifierId> {
    let key = module.attr_key(attr_name);
    match ctx.get_attr(module.op(op).attrs)? {
        AttrValue::Dict(items, _) => {
            let (_, v) = items.iter().find(|(k, _)| *k == key)?;
            match ctx.get_attr(*v)? {
                AttrValue::SymbolRef(path, _) => path.last().copied(),
                _ => None,
            }
        }
        _ => None,
    }
}

/// Whether `v` is defined by an `arith.constant` with a strictly positive integer value.
fn is_positive_int_const(module: &Module, ctx: &Context, v: ValueId) -> bool {
    let ValueDef::OpResult { op } = module.value(v).def else {
        return false;
    };
    let data = module.op(op);
    if module.get_string(data.name) != "arith.constant" {
        return false;
    }
    let val_key = module.attr_key("value");
    let Some(AttrValue::Dict(items, _)) = ctx.get_attr(data.attrs) else {
        return false;
    };
    let Some((_, attr_id)) = items.iter().find(|(k, _)| *k == val_key) else {
        return false;
    };
    let mut attr = ctx.get_attr(*attr_id);
    if let Some(AttrValue::Typed { value, .. }) = attr {
        attr = ctx.get_attr(*value);
    }
    match attr {
        Some(AttrValue::Int(id, _)) => module
            .get_int(*id)
            .and_then(|n| i64::try_from(n).ok())
            .is_some_and(|n| n > 0),
        _ => false,
    }
}

/// True when a region's basic-block CFG has no cycle (backedge).
fn region_is_acyclic(module: &Module, region: crate::parser::ir::ids::RegionId) -> bool {
    let blocks = &module.region(region).blocks;
    if blocks.len() <= 1 {
        if let Some(&b) = blocks.first() {
            // Even a single block can branch back to itself.
            let term = module.block(b).tail;
            if term.is_valid() && module.op(term).successors.iter().any(|s| s.block == b) {
                return false;
            }
        }
        return true;
    }
    // 0 = unvisited, 1 = visiting (on stack), 2 = done
    let mut state: ahash::AHashMap<crate::parser::ir::ids::BlockId, u8> =
        ahash::AHashMap::with_capacity(blocks.len());
    for &start in blocks {
        if state.get(&start).copied().unwrap_or(0) != 0 {
            continue;
        }
        let mut stack: Vec<(crate::parser::ir::ids::BlockId, usize)> = vec![(start, 0)];
        state.insert(start, 1);
        while let Some((b, idx)) = stack.last_mut() {
            let block_id = *b;
            let term = module.block(block_id).tail;
            let succs = if term.is_valid() {
                module.op(term).successors.as_slice()
            } else {
                &[]
            };
            if *idx < succs.len() {
                let next = succs[*idx].block;
                *idx += 1;
                match state.get(&next).copied().unwrap_or(0) {
                    1 => return false,
                    0 => {
                        state.insert(next, 1);
                        stack.push((next, 0));
                    }
                    _ => {}
                }
            } else {
                state.insert(block_id, 2);
                stack.pop();
            }
        }
    }
    true
}

/// True when a defined function's body is provably terminating without relying on an explicit `@pure`
/// promise: no `scf.while`, no dynamic/non-positive `scf.for` step, and every CFG region is acyclic.
/// (Recursion cycles are excluded by the bottom-up fixed point in [`pure_functions`].)
fn is_provably_terminating(module: &Module, ctx: &Context, func_op: OpId) -> bool {
    for &r in &module.op(func_op).regions {
        if !region_is_acyclic(module, r) {
            return false;
        }
    }
    for op in ops_under(module, func_op) {
        let data = module.op(op);
        if op != func_op {
            match module.get_string(data.name) {
                "scf.while" => return false,
                "scf.for" => {
                    // `scf.for %iv = %lb to %ub step %step ...`
                    if !data
                        .operands
                        .get(2)
                        .is_some_and(|u| is_positive_int_const(module, ctx, u.value))
                    {
                        return false;
                    }
                }
                _ => {}
            }
            for &r in &data.regions {
                if !region_is_acyclic(module, r) {
                    return false;
                }
            }
        }
    }
    true
}

/// Fine-grained interprocedural effect summary inferred bottom-up across the call graph.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct FnEffects {
    /// Reads through pointer/memref arguments (never reads mutable globals).
    pub reads_argmem: bool,
    /// Writes through pointer/memref arguments (never writes mutable globals).
    pub writes_argmem: bool,
    /// Accesses memory outside function arguments and local stack slots (globals, escaped ptrs).
    pub touches_other_mem: bool,
    /// Allocates or frees heap memory (`memref.alloc`, `memref.dealloc`).
    pub allocates: bool,
    /// Performs I/O, traps, atomics, opaque inline asm, or calls unknown externs.
    pub io_or_traps: bool,
    /// Takes a `Context` / `swiftself` parameter.
    pub uses_context: bool,
}

impl FnEffects {
    /// True when the function's only observable memory effects are through its pointer/memref
    /// arguments (no globals, no heap allocation, no I/O, no traps).
    pub fn is_argmem_only(&self) -> bool {
        !self.touches_other_mem && !self.allocates && !self.io_or_traps
    }

    fn join(&mut self, other: Self) {
        self.reads_argmem |= other.reads_argmem;
        self.writes_argmem |= other.writes_argmem;
        self.touches_other_mem |= other.touches_other_mem;
        self.allocates |= other.allocates;
        self.io_or_traps |= other.io_or_traps;
        self.uses_context |= other.uses_context;
    }

    fn top() -> Self {
        Self {
            reads_argmem: true,
            writes_argmem: true,
            touches_other_mem: true,
            allocates: true,
            io_or_traps: true,
            uses_context: false,
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum MemOrigin {
    LocalStack,
    Arg,
    Other,
}

fn mem_origin(
    module: &Module,
    entry_blk: crate::parser::ir::ids::BlockId,
    mut v: ValueId,
) -> MemOrigin {
    // LLVM's argument memory is what the pointer *arguments* point at: a pointer inside a struct that is passed by
    // value (a `Dyn`'s data) is not one, and calling it so lets the caller drop the stores the callee reads
    let mut in_aggregate = false;
    for _ in 0..16 {
        match module.value(v).def {
            ValueDef::BlockArg { block, .. } => {
                return if block == entry_blk && !in_aggregate {
                    MemOrigin::Arg
                } else {
                    MemOrigin::Other
                };
            }
            ValueDef::FuncParam { .. } if !in_aggregate => return MemOrigin::Arg,
            ValueDef::FuncParam { .. } => return MemOrigin::Other,
            ValueDef::Undefined => return MemOrigin::Other,
            ValueDef::OpResult { op } => {
                let d = module.op(op);
                match (module.get_string(d.name), d.operands.first()) {
                    ("llvm.alloca" | "memref.alloca", _) => return MemOrigin::LocalStack,
                    (
                        "llvm.getelementptr" | "memref.cast" | "memref.subview" | "memref.view"
                        | "memref.leak" | "memref.as_ptr" | "memref.from_ptr",
                        Some(src),
                    ) => v = src.value,
                    ("struct.extract", Some(src)) => {
                        in_aggregate = true;
                        v = src.value;
                    }
                    _ => return MemOrigin::Other,
                }
            }
        }
    }
    MemOrigin::Other
}

pub(super) fn func_uses_context(module: &Module, ctx: &Context, func: OpId) -> bool {
    let arg_attrs_key = module.attr_key("arg_attrs");
    let swiftself_key = module.attr_key("swiftself");
    let Some(AttrValue::Dict(items, _)) = ctx.get_attr(module.op(func).attrs) else {
        return false;
    };
    let Some((_, av)) = items.iter().find(|(k, _)| *k == arg_attrs_key) else {
        return false;
    };
    let Some(AttrValue::List(list, _)) = ctx.get_attr(*av) else {
        return false;
    };
    list.iter().any(|entry| {
        matches!(entry, AttrValue::Dict(d, _) if d.iter().any(|(k, _)| *k == swiftself_key))
    })
}

/// Infers fine-grained [`FnEffects`] (`argMemOnly`, `reads_argmem`, `writes_argmem`, `allocates`,
/// `io_or_traps`, `uses_context`) across all defined functions in `root` via a monotone fixed point.
pub fn infer_effects(
    module: &Module,
    ctx: &Context,
    root: OpId,
) -> AHashMap<IdentifierId, FnEffects> {
    let declared_pure = declared_pure_functions(module, ctx, root);
    let mut_globals = mutable_globals(module, ctx, root);
    let func_str = module.intern_string("func.func");

    let mut defs: Vec<(OpId, IdentifierId, crate::parser::ir::ids::BlockId)> = Vec::new();
    let mut map: AHashMap<IdentifierId, FnEffects> = AHashMap::new();

    for o in ops_under(module, root) {
        let d = module.op(o);
        if d.name != func_str || !d.sym_name.is_valid() {
            continue;
        }
        let Some(&reg) = d.regions.first() else {
            continue;
        };
        let Some(&entry_blk) = module.region(reg).blocks.first() else {
            continue;
        };
        defs.push((o, d.sym_name, entry_blk));
        map.insert(
            d.sym_name,
            FnEffects {
                uses_context: func_uses_context(module, ctx, o),
                ..FnEffects::default()
            },
        );
    }

    for _round in 0..8 {
        let mut changed = false;
        for &(fop, sym, entry_blk) in &defs {
            let mut eff = FnEffects {
                uses_context: func_uses_context(module, ctx, fop),
                ..FnEffects::default()
            };
            for op in ops_under(module, fop) {
                if op == fop {
                    continue;
                }
                let d = module.op(op);
                let name = module.get_string(d.name);
                match name {
                    "llvm.load" => {
                        if is_volatile(module, ctx, op) {
                            eff.io_or_traps = true;
                            eff.touches_other_mem = true;
                        } else if let Some(u) = d.operands.first() {
                            match mem_origin(module, entry_blk, u.value) {
                                MemOrigin::LocalStack => {}
                                MemOrigin::Arg => eff.reads_argmem = true,
                                MemOrigin::Other => eff.touches_other_mem = true,
                            }
                        } else {
                            eff.touches_other_mem = true;
                        }
                    }
                    "memref.load" | "affine.load" | "vector.load" | "vector.maskedload"
                    | "vector.transfer_read" | "vector.gather" | "vector.expandload" => {
                        if let Some(u) = d.operands.first() {
                            match mem_origin(module, entry_blk, u.value) {
                                MemOrigin::LocalStack => {}
                                MemOrigin::Arg => eff.reads_argmem = true,
                                MemOrigin::Other => eff.touches_other_mem = true,
                            }
                        } else {
                            eff.touches_other_mem = true;
                        }
                    }
                    "llvm.store" => {
                        if is_volatile(module, ctx, op) {
                            eff.io_or_traps = true;
                            eff.touches_other_mem = true;
                        } else if let Some(u) = d.operands.get(1) {
                            match mem_origin(module, entry_blk, u.value) {
                                MemOrigin::LocalStack => {}
                                MemOrigin::Arg => eff.writes_argmem = true,
                                MemOrigin::Other => eff.touches_other_mem = true,
                            }
                        } else {
                            eff.touches_other_mem = true;
                        }
                    }
                    "memref.store" | "affine.store" => {
                        if let Some(u) = d.operands.get(1) {
                            match mem_origin(module, entry_blk, u.value) {
                                MemOrigin::LocalStack => {}
                                MemOrigin::Arg => eff.writes_argmem = true,
                                MemOrigin::Other => eff.touches_other_mem = true,
                            }
                        } else {
                            eff.touches_other_mem = true;
                        }
                    }
                    "memref.alloc" | "memref.dealloc" => {
                        eff.allocates = true;
                    }
                    "llvm.alloca" | "memref.alloca" | "memref.dim" | "memref.cast"
                    | "memref.subview" | "memref.view" | "memref.leak" | "memref.from_ptr"
                    | "memref.as_ptr" | "llvm.getelementptr" => {}
                    "llvm.mlir.addressof" => {
                        if symbol_attr(module, ctx, op, "global_name")
                            .is_some_and(|s| mut_globals.contains(&s))
                        {
                            eff.touches_other_mem = true;
                        }
                    }
                    "memref.get_global" => {
                        if symbol_attr(module, ctx, op, "name")
                            .is_some_and(|s| mut_globals.contains(&s))
                        {
                            eff.touches_other_mem = true;
                        }
                    }
                    "func.call" => {
                        if let Some(callee) = callee_name(module, ctx, op) {
                            if let Some(&ceff) = map.get(&callee) {
                                eff.join(ceff);
                                if ceff.reads_argmem || ceff.writes_argmem {
                                    for u in &d.operands {
                                        if points_at_memory(module, ctx, u.value)
                                            && mem_origin(module, entry_blk, u.value)
                                                == MemOrigin::Other
                                        {
                                            eff.touches_other_mem = true;
                                        }
                                    }
                                }
                            } else if declared_pure.contains(&callee) {
                                let has_mem = d
                                    .operands
                                    .iter()
                                    .any(|u| points_at_memory(module, ctx, u.value));
                                if has_mem {
                                    for u in &d.operands {
                                        if points_at_memory(module, ctx, u.value) {
                                            match mem_origin(module, entry_blk, u.value) {
                                                MemOrigin::LocalStack => {}
                                                MemOrigin::Arg => eff.reads_argmem = true,
                                                MemOrigin::Other => eff.touches_other_mem = true,
                                            }
                                        }
                                    }
                                }
                            } else {
                                eff.join(FnEffects::top());
                            }
                        } else {
                            eff.join(FnEffects::top());
                        }
                    }
                    _ => {
                        let flags = d.flags;
                        if flags.contains(OpFlags::MAY_TRAP) {
                            eff.io_or_traps = true;
                        } else if flags.intersects(
                            OpFlags::PURE | OpFlags::IS_CONST | OpFlags::TERMINATOR | OpFlags::BRANCH,
                        ) || !d.regions.is_empty()
                        {
                            // Pure / control / structured region ops: children are visited by ops_under.
                        } else {
                            eff.io_or_traps = true;
                            eff.touches_other_mem = true;
                        }
                    }
                }
            }
            if map.get(&sym).copied() != Some(eff) {
                map.insert(sym, eff);
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
    map
}

/// The names of the functions of `module` that are pure, marked or inferred: what a host that later only declares one
/// of them (it holds the body already) needs to say of the declaration, which has no body to infer from.
pub fn pure_function_names(module: &Module, ctx: &Context) -> Vec<String> {
    pure_functions(module, ctx, module.root).into_iter().map(|name| module.get_ident(name).to_owned()).collect()
}

/// The names of all pure functions in `root`: both explicitly marked `pure` (including declarations)
/// and defined functions whose bodies are automatically inferred pure via a bottom-up fixed point
/// (no side effects, no traps, no mutable globals, provably terminating, and calling only pure functions).
pub(super) fn pure_functions(module: &Module, ctx: &Context, root: OpId) -> AHashSet<IdentifierId> {
    let mut pure = declared_pure_functions(module, ctx, root);
    let mut_globals = mutable_globals(module, ctx, root);
    let func = module.intern_string("func.func");

    // Collect defined candidate functions not already explicitly marked `pure`.
    // Declarations (no regions / empty blocks) are never inferred pure.
    let mut candidates: Vec<(OpId, IdentifierId)> = Vec::new();
    for o in ops_under(module, root) {
        let data = module.op(o);
        if data.name != func || !data.sym_name.is_valid() || pure.contains(&data.sym_name) {
            continue;
        }
        let has_body = data
            .regions
            .iter()
            .any(|&r| !module.region(r).blocks.is_empty());
        if has_body && is_provably_terminating(module, ctx, o) {
            candidates.push((o, data.sym_name));
        }
    }

    // Bottom up: a candidate is pure once every function it waits for is. Each body is looked at once. One that calls
    // itself, directly or round a cycle, waits for good.
    let mut waits = vec![0usize; candidates.len()];
    let mut waiting: AHashMap<IdentifierId, Vec<usize>> = AHashMap::new();
    let mut ready = Vec::new();
    'candidates: for (i, &(f, _)) in candidates.iter().enumerate() {
        let mut callees = AHashSet::new();
        for op in ops_under(module, f) {
            match judge(module, ctx, &mut_globals, op) {
                Verdict::Allowed => {}
                Verdict::Refused if op != f => continue 'candidates,
                Verdict::IfPure(callee) if op != f && !pure.contains(&callee) => {
                    callees.insert(callee);
                }
                Verdict::Refused | Verdict::IfPure(_) => {}
            }
        }
        waits[i] = callees.len();
        for &callee in &callees {
            waiting.entry(callee).or_default().push(i);
        }
        if callees.is_empty() {
            ready.push(i);
        }
    }
    while let Some(i) = ready.pop() {
        let sym = candidates[i].1;
        if pure.insert(sym) {
            for &caller in waiting.get(&sym).into_iter().flatten() {
                waits[caller] -= 1;
                if waits[caller] == 0 {
                    ready.push(caller);
                }
            }
        }
    }
    pure
}

/// The function a call names.
pub(super) fn callee_name(module: &Module, ctx: &Context, call: OpId) -> Option<IdentifierId> {
    let key = module.attr_key("callee");
    match ctx.get_attr(module.op(call).attrs)? {
        AttrValue::Dict(items, _) => {
            let (_, v) = items.iter().find(|(k, _)| *k == key)?;
            match ctx.get_attr(*v)? {
                AttrValue::SymbolRef(path, _) => path.last().copied(),
                _ => None,
            }
        }
        _ => None,
    }
}

/// Whether a value is a memref or a pointer: something that points at memory.
pub(super) fn points_at_memory(module: &Module, ctx: &Context, v: ValueId) -> bool {
    matches!(
        ctx.get_type(module.value(v).ty.base()),
        Some(Type::Memref { .. } | Type::Unranked { .. } | Type::Ptr)
    )
}

#[derive(Clone, Copy, Default)]
pub struct PurityVerifyPass;

impl Pass for PurityVerifyPass {
    fn name(&self) -> &'static str {
        "verify-purity"
    }

    fn effect(&self) -> Effect {
        Effect::ReadOnly
    }

    fn fork(&self) -> Option<Box<dyn Pass>> {
        Some(Box::new(*self))
    }

    fn run(&mut self, cx: &mut PassCx<'_>, target: OpId) -> PassResult {
        let ctx = cx.ctx();
        let module = cx.module();
        let key = module.attr_key("pure");
        // most programs have no explicit pure function: one look at the arena
        let any = module.ops.iter().any(|(id, op)| {
            !op.regions.is_empty()
                && matches!(ctx.get_attr(op.attrs), Some(AttrValue::Dict(items, _)) if items.iter().any(|(k, _)| *k == key))
                && module.get_string(op.name) == "func.func"
                && module.op(id).sym_name.is_valid()
        });
        if !any {
            return Ok(());
        }
        let declared = declared_pure_functions(module, ctx, module.root);
        let pure = pure_functions(module, ctx, module.root);
        let mut_globals = mutable_globals(module, ctx, module.root);
        let mut found: Vec<(OpId, String, String)> = Vec::new();
        for f in ops_under(module, target) {
            if module.get_string(module.op(f).name) != "func.func"
                || !declared.contains(&module.op(f).sym_name)
                || module.op(f).regions.is_empty()
            {
                continue;
            }
            // the name as written: lowering sets a symbol apart with a `$` suffix
            let written = |name: &str| name.split('$').next().unwrap_or(name).to_owned();
            let fname = written(module.get_ident(module.op(f).sym_name));
            for op in ops_under(module, f) {
                if op != f && !allowed(module, ctx, &pure, &mut_globals, op) {
                    let op_name = module.get_string(module.op(op).name);
                    let label = match op_name {
                        "asm.block" => {
                            super::asm_to_llvm::asm_block_header_impure_label(module, ctx, op)
                                .to_owned()
                        }
                        "asm.inst" => match super::asm_to_llvm::asm_inst_mnemonic(module, ctx, op) {
                            Some(m) => format!("asm.inst({m})"),
                            None => op_name.to_owned(),
                        },
                        "func.call" => match callee_name(module, ctx, op) {
                            Some(c) => format!("func.call @{}", written(module.get_ident(c))),
                            None => op_name.to_owned(),
                        },
                        _ => op_name.to_owned(),
                    };
                    found.push((op, fname.clone(), label));
                }
            }
        }
        let failed = !found.is_empty();
        for (op, f, name) in found {
            cx.diagnostics()
                .error_at(op, PureFunctionEffect::diag(&format!("@{f}"), &name));
        }
        if failed { Err(PassFailure) } else { Ok(()) }
    }
}

/// The memref an op acts on, through views, if it is made in the function.
fn is_local_buffer(module: &Module, mut v: ValueId) -> bool {
    loop {
        let ValueDef::OpResult { op } = module.value(v).def else {
            return false;
        };
        let data = module.op(op);
        match (module.get_string(data.name), data.operands.first()) {
            ("memref.alloc" | "memref.alloca", _) => return true,
            ("memref.cast" | "memref.subview", Some(src)) => v = src.value,
            _ => return false,
        }
    }
}

/// True when `v` is an `!llvm.ptr` pointing into a function-local `llvm.alloca` (directly or via `llvm.getelementptr`).
fn is_local_llvm_ptr(module: &Module, mut v: ValueId) -> bool {
    loop {
        let ValueDef::OpResult { op } = module.value(v).def else {
            return false;
        };
        let data = module.op(op);
        match (module.get_string(data.name), data.operands.first()) {
            ("llvm.alloca", _) => return true,
            ("llvm.getelementptr", Some(src)) => v = src.value,
            _ => return false,
        }
    }
}

fn is_volatile(module: &Module, ctx: &Context, op: OpId) -> bool {
    let vk = module.attr_key("volatile");
    matches!(
        ctx.get_attr(module.op(op).attrs),
        Some(AttrValue::Dict(items, _)) if items.iter().any(|(k, _)| *k == vk)
    )
}

/// What a pure function may do with an op.
enum Verdict {
    Allowed,
    Refused,
    /// A call, allowed if the function it names is pure.
    IfPure(IdentifierId),
}

fn judge(module: &Module, ctx: &Context, mut_globals: &AHashSet<IdentifierId>, op: OpId) -> Verdict {
    if allowed_alone(module, ctx, mut_globals, op) {
        return Verdict::Allowed;
    }
    let data = module.op(op);
    match callee_name(module, ctx, op) {
        Some(callee) if !data.flags.contains(OpFlags::MAY_TRAP) && module.get_string(data.name) == "func.call" => {
            Verdict::IfPure(callee)
        }
        _ => Verdict::Refused,
    }
}

/// Whether a pure function may contain `op`.
fn allowed(
    module: &Module,
    ctx: &Context,
    pure: &AHashSet<IdentifierId>,
    mut_globals: &AHashSet<IdentifierId>,
    op: OpId,
) -> bool {
    match judge(module, ctx, mut_globals, op) {
        Verdict::Allowed => true,
        Verdict::Refused => false,
        Verdict::IfPure(callee) => pure.contains(&callee),
    }
}

/// Whether `op` is one a pure function may contain whatever is known of other functions.
fn allowed_alone(
    module: &Module,
    ctx: &Context,
    mut_globals: &AHashSet<IdentifierId>,
    op: OpId,
) -> bool {
    let data = module.op(op);
    let name = module.get_string(data.name);
    match name {
        // Raw LLVM inline asm strings are opaque and cannot be ISA-verified.
        "llvm.inline_asm" => return false,
        // Taking the address of a mutable global exposes mutable global state.
        "llvm.mlir.addressof" => {
            return !symbol_attr(module, ctx, op, "global_name")
                .is_some_and(|s| mut_globals.contains(&s));
        }
        "memref.get_global" => {
            return !symbol_attr(module, ctx, op, "name")
                .is_some_and(|s| mut_globals.contains(&s));
        }
        // `asm.block` carries ISA-derived `OpFlags` stamped at IR construction (or by `PurityPass`).
        // If `PURE` is set, the whole block is verified pure in O(1). Otherwise, report the block
        // header if `volatile` / `clobbers(memory)` failed, or let the offending child op report
        // itself via its own `OpFlags::PURE`.
        "asm.block" => {
            if data.flags.contains(OpFlags::PURE) {
                return true;
            }
            return !super::asm_to_llvm::asm_block_header_flags(module, ctx, op)
                .intersects(super::asm_to_llvm::ASM_IMPURE_FLAGS);
        }
        "asm.label" | "asm.inst" | "asm.raw" | "asm.directive" => {
            return data.flags.contains(OpFlags::PURE);
        }
        // Non-volatile loads and stores to function-local allocas carry `MAY_TRAP` in the llvm
        // dialect spec, so handle them before the general `MAY_TRAP` rejection below.
        "llvm.load" => return !is_volatile(module, ctx, op),
        "llvm.store" => {
            return !is_volatile(module, ctx, op)
                && data
                    .operands
                    .get(1)
                    .is_some_and(|u| is_local_llvm_ptr(module, u.value));
        }
        _ => {}
    }
    let flags = data.flags;
    if flags.contains(OpFlags::MAY_TRAP) {
        return false;
    }
    if flags.intersects(OpFlags::PURE | OpFlags::IS_CONST | OpFlags::TERMINATOR | OpFlags::BRANCH)
        || !data.regions.is_empty()
    {
        return true;
    }
    let first = data.operands.first().map(|u| u.value);
    match name {
        "memref.load" | "affine.load" | "vector.load" | "vector.maskedload"
        | "vector.transfer_read" | "vector.gather" | "vector.expandload" | "memref.dim" | "memref.cast" | "memref.subview"
        | "memref.view" | "memref.leak" | "memref.alloc" | "memref.alloca" | "memref.from_ptr"
        | "memref.as_ptr" | "llvm.alloca" | "llvm.getelementptr" => true,
        // what it writes must be its own
        "memref.dealloc" => first.is_some_and(|v| is_local_buffer(module, v)),
        "memref.store" => data
            .operands
            .get(1)
            .is_some_and(|u| is_local_buffer(module, u.value)),
        "memref.copy" => data
            .operands
            .get(1)
            .is_some_and(|u| is_local_buffer(module, u.value)),
        _ => false,
    }
}

#[derive(Clone, Copy, Default)]
pub struct PurityPass;

/// Adds a unit attribute (`pure` or `readonly`) to `op`'s attribute dictionary if not already present.
fn add_unit_attr(module: &mut Module, ctx: &Context, op: OpId, key_name: &str) -> bool {
    let key = module.attr_key(key_name);
    let unit = ctx.intern_attr(AttrValue::Unit(TokenSpanIndex::INVALID));
    let mut entries = match ctx.get_attr(module.op(op).attrs) {
        Some(AttrValue::Dict(items, _)) => {
            if items.iter().any(|(k, _)| *k == key) {
                return false;
            }
            items.clone()
        }
        _ => Vec::new(),
    };
    entries.push((key, unit));
    let dict = ctx.intern_attr(AttrValue::Dict(entries, TokenSpanIndex::INVALID));
    module.op_mut(op).attrs = dict;
    true
}

impl Pass for PurityPass {
    fn name(&self) -> &'static str {
        "purity"
    }

    fn effect(&self) -> Effect {
        Effect::Mutates
    }

    fn run(&mut self, cx: &mut PassCx<'_>, target: OpId) -> PassResult {
        let ctx = cx.ctx_shared();
        let call = cx.module().intern_string("func.call");
        let asm_block = cx.module().intern_string("asm.block");
        let func_sym = cx.module().intern_string("func.func");
        let has_calls = cx.module().ops.iter().any(|(_, op)| op.name == call);
        let has_asm = cx.module().ops.iter().any(|(_, op)| op.name == asm_block);
        let has_funcs = cx.module().ops.iter().any(|(_, op)| op.name == func_sym);
        if !has_calls && !has_asm && !has_funcs {
            return Ok(());
        }
        let (calls, asm_blocks, defined_funcs, pure) = {
            let module = cx.module();
            let pure = pure_functions(module, ctx, module.root);
            let calls: Vec<OpId> = if has_calls && !pure.is_empty() {
                ops_under(module, target)
                    .into_iter()
                    .filter(|&o| {
                        module.op(o).name == call
                            && callee_name(module, ctx, o).is_some_and(|c| pure.contains(&c))
                    })
                    .collect()
            } else {
                Vec::new()
            };
            let asm_blocks: Vec<OpId> = if has_asm {
                ops_under(module, target)
                    .into_iter()
                    .filter(|&o| module.op(o).name == asm_block)
                    .collect()
            } else {
                Vec::new()
            };
            let defined_funcs: Vec<OpId> = ops_under(module, target)
                .into_iter()
                .filter(|&o| {
                    module.op(o).name == func_sym
                        && module.op(o).sym_name.is_valid()
                        && !module.op(o).regions.is_empty()
                })
                .collect();
            (calls, asm_blocks, defined_funcs, pure)
        };
        if calls.is_empty() && asm_blocks.is_empty() && defined_funcs.is_empty() {
            return Ok(());
        }
        let mut ed = cx.edit()?;
        let (mut marked, mut erased) = (0u64, 0u64);
        // Stamp fine-grained effect attributes (`readonly`, `writeonly`, `nocapture`) on pointer
        // parameters and `readonly` on defined pure memory-reading functions so LLVM's alias
        // analysis and DSE/GVN see exact per-argument memory effects.
        for &fop in &defined_funcs {
            if !ed.module().ops.contains(fop) {
                continue;
            }
            marked += infer_fine_grained_func_effects(&mut ed, ctx, fop, &pure);
        }
        // Mark verified pure `asm.block` ops with `pure` (register-only) or `readonly` (loads only)
        // and refresh their ISA-derived `OpFlags` once so downstream passes (`asm_to_llvm`, `isolate`,
        // `verify-purity`, DCE) reuse them without re-checking the ISA tables.
        let pure_key = ed.module().attr_key("pure");
        let readonly_key = ed.module().attr_key("readonly");
        for &b in &asm_blocks {
            if !ed.module().ops.contains(b) {
                continue;
            }
            let (module, _, _) = ed.parts();
            let flags = super::asm_to_llvm::stamp_asm_block_flags(ctx, module, b);
            if flags.contains(OpFlags::PURE) {
                let already_tagged = matches!(
                    ctx.get_attr(module.op(b).attrs),
                    Some(AttrValue::Dict(items, _))
                        if items.iter().any(|(k, _)| *k == pure_key || *k == readonly_key)
                );
                if !already_tagged {
                    let attr = if flags.contains(OpFlags::MAY_LOAD) {
                        "readonly"
                    } else {
                        "pure"
                    };
                    if add_unit_attr(module, ctx, b, attr) {
                        marked += 1;
                    }
                }
            }
        }
        // a call whose result nothing uses; erasing one may free another, so from the last
        for &c in calls.iter().rev() {
            if !ed.module().ops.contains(c) {
                continue;
            }
            let unused = ed
                .module()
                .op(c)
                .results
                .iter()
                .all(|(r, _)| !ed.uses().has_uses(*r));
            if unused {
                ed.erase_op(c);
                erased += 1;
                continue;
            }
            let reads_memory = ed
                .module()
                .op(c)
                .operands
                .iter()
                .any(|u| points_at_memory(ed.module(), ctx, u.value));
            if !reads_memory && !ed.module().op(c).flags.contains(OpFlags::PURE) {
                let (module, _, _) = ed.parts();
                // a call is an observable effect; a call to a pure function is not
                let flags = &mut module.op_mut(c).flags;
                flags.remove(OpFlags::CALL);
                flags.insert(OpFlags::PURE);
                marked += 1;
            }
        }
        cx.stat("marked", marked);
        cx.stat("erased", erased);
        Ok(())
    }
}

/// Infers fine-grained per-parameter pointer effects (`nocapture`, `readonly`, `writeonly`) on a
/// defined `func.func` directly from its SSA use graph.
fn infer_fine_grained_func_effects(
    ed: &mut crate::parser::pass::Editor<'_>,
    ctx: &Context,
    fop: OpId,
    pure: &AHashSet<IdentifierId>,
) -> u64 {
    let (entry_args, arg_effects): (usize, Vec<(bool, bool, bool)>) = {
        let m = ed.module();
        let Some(&reg) = m.op(fop).regions.first() else {
            return 0;
        };
        let Some(&entry) = m.region(reg).blocks.first() else {
            return 0;
        };
        let args = &m.block(entry).args;
        if args.is_empty() {
            return 0;
        }
        let mut effects = Vec::with_capacity(args.len());
        let mut any_ptr = false;
        for &arg in args {
            let is_ptr = matches!(ctx.get_type(m.value(arg).ty.base()), Some(Type::Ptr));
            if !is_ptr {
                effects.push((false, false, false));
                continue;
            }
            any_ptr = true;
            // Trace all derived pointers (`llvm.getelementptr`) of `arg`.
            let mut seen = AHashSet::new();
            let mut work = vec![arg];
            let mut escaped = false;
            let mut read = false;
            let mut written = false;
            while let Some(v) = work.pop() {
                if !seen.insert(v) {
                    continue;
                }
                for site in ed.uses().uses_of(v) {
                    let crate::parser::pass::UseSlot::Operand(slot) = site.slot else {
                        escaped = true;
                        break;
                    };
                    let d = m.op(site.op);
                    match (m.get_string(d.name), slot) {
                        ("llvm.load", 0) => read = true,
                        ("llvm.store", 1) => written = true,
                        ("llvm.getelementptr", 0) => {
                            if let Some(&(res, _)) = d.results.first() {
                                work.push(res);
                            } else {
                                escaped = true;
                                break;
                            }
                        }
                        ("func.call", _) => {
                            if callee_name(m, ctx, site.op).is_some_and(|c| pure.contains(&c)) {
                                // Pure callees only read memory; still conservatively assume capture unless known.
                                read = true;
                                escaped = true;
                            } else {
                                read = true;
                                written = true;
                                escaped = true;
                            }
                        }
                        _ => {
                            read = true;
                            written = true;
                            escaped = true;
                            break;
                        }
                    }
                }
                if escaped && read && written {
                    break;
                }
            }
            let nocapture = !escaped;
            let readonly = !written && read && !escaped;
            let writeonly = !read && written && !escaped;
            effects.push((nocapture, readonly, writeonly));
        }
        if !any_ptr {
            return 0;
        }
        (args.len(), effects)
    };

    if !arg_effects.iter().any(|&(nc, ro, wo)| nc || ro || wo) {
        return 0;
    }

    let arg_attrs_key = ed.module().attr_key("arg_attrs");
    let mut list: Vec<AttrValue> = match ctx.get_attr(ed.module().op(fop).attrs) {
        Some(AttrValue::Dict(items, _)) => items
            .iter()
            .find(|(k, _)| *k == arg_attrs_key)
            .and_then(|(_, v)| match ctx.get_attr(*v)? {
                AttrValue::List(l, _) if l.len() == entry_args => Some(l.clone()),
                _ => None,
            })
            .unwrap_or_else(|| vec![AttrValue::Dict(Vec::new(), TokenSpanIndex::INVALID); entry_args]),
        _ => vec![AttrValue::Dict(Vec::new(), TokenSpanIndex::INVALID); entry_args],
    };

    let nc_k = ed.module().attr_key("nocapture");
    let ro_k = ed.module().attr_key("readonly");
    let wo_k = ed.module().attr_key("writeonly");
    let unit = ctx.intern_attr(AttrValue::Unit(TokenSpanIndex::INVALID));

    let mut added = 0u64;
    for (i, &(nc, ro, wo)) in arg_effects.iter().enumerate() {
        let AttrValue::Dict(ref mut dict, _) = list[i] else {
            continue;
        };
        if nc && !dict.iter().any(|(k, _)| *k == nc_k) {
            dict.push((nc_k, unit));
            added += 1;
        }
        if ro && !dict.iter().any(|(k, _)| *k == ro_k || *k == wo_k) {
            dict.push((ro_k, unit));
            added += 1;
        } else if wo && !dict.iter().any(|(k, _)| *k == wo_k || *k == ro_k) {
            dict.push((wo_k, unit));
            added += 1;
        }
    }
    if added > 0 {
        let new_attr = ctx.intern_attr(AttrValue::List(list, TokenSpanIndex::INVALID));
        ed.set_attr(ctx, fop, "arg_attrs", new_attr);
    }
    added
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use dark_lang_diagnostics::consumer::{Consumer, StringConsumer};

    use crate::{
        parser::{
            pass::{PassManager, PassRegistry, Pipeline},
            passes::register_standard,
        },
        testing::convert::run,
    };

    fn go(src: &str, passes: &str) -> (String, String, bool) {
        let mut c = run(src);
        assert!(
            !c.has_error,
            "the source itself converts: {}",
            c.diagnostics
        );
        let capture = StringConsumer::new();
        let consumer: Arc<dyn Consumer> = capture.clone();
        let codes = dark_lang_diagnostics::code_registry();
        let mut registry = PassRegistry::new();
        register_standard(&mut registry);
        let pipeline = Pipeline::parse(passes, &registry).expect("a known pipeline");
        let mut manager = PassManager::new();
        manager.set_pipeline(pipeline).keep_going(true);
        let ok = manager
            .run(&c.ctx, &mut c.module, &consumer, &codes)
            .is_ok();
        let mut text = String::new();
        crate::parser::ir::dumper::Writer::new(&mut text)
            .write_module(&c.ctx, &c.module)
            .expect("prints");
        (text, capture.take(), ok)
    }

    const NORM: &str = "func.func @norm(%a: i32, %b: i32) -> i32 attributes {pure} {\n %s = arith.addi %a, %b : i32\n func.return %s : i32\n}\n";

    #[test]
    fn a_function_with_an_effect_is_not_pure() {
        let src = "func.func @bad(%m: memref<4xi32>, %x: i32, %i: index) attributes {pure} {\n memref.store %x, %m[%i] : memref<4xi32>\n func.return\n}\n\
            func.func private @io(i32)\nfunc.func @bad2(%x: i32) attributes {pure} {\n func.call @io(%x) : (i32) -> ()\n func.return\n}";
        let (_, report, ok) = go(src, "verify-purity");
        assert!(
            !ok && report.contains("E174") && report.matches("E174").count() == 2,
            "{report}"
        );
        // its own buffer and a call to a pure function are fine
        let src = format!(
            "{NORM}func.func @ok(%a: i32, %i: index) -> i32 attributes {{pure}} {{\n %t = memref.alloca() : memref<4xi32>\n memref.store %a, %t[%i] : memref<4xi32>\n \
            %v = memref.load %t[%i] : memref<4xi32>\n %n = func.call @norm(%v, %a) : (i32, i32) -> i32\n func.return %n : i32\n}}"
        );
        let (_, report, ok) = go(&src, "verify-purity");
        assert!(ok, "{report}");
    }

    #[test]
    fn purity_is_inferred_up_a_chain_of_calls_and_not_round_a_cycle() {
        let calls = |name: &str, callees: &[&str]| {
            let body: String = callees.iter().enumerate().map(|(i, c)| format!(" %r{i} = func.call @{c}(%x) : (i32) -> i32\n")).collect();
            format!("func.func @{name}(%x: i32) -> i32 {{\n{body} func.return %x : i32\n}}\n")
        };
        // each caller before what it calls; `two` waits for both its callees and calls one of them twice
        let src = [
            calls("top", &["two"]),
            calls("two", &["left", "right", "left"]),
            calls("left", &[]),
            calls("right", &["left"]),
            calls("own", &["own"]),
            calls("ring", &["back"]),
            calls("back", &["ring", "left"]),
            calls("over", &["left", "ring"]),
        ]
        .concat();
        let c = run(&src);
        assert!(!c.has_error, "{}", c.diagnostics);
        let mut names = super::pure_function_names(&c.module, &c.ctx);
        names.sort();
        assert_eq!(names, ["left", "right", "top", "two"]);
    }

    #[test]
    fn an_unused_pure_call_goes_and_a_used_one_is_a_pure_op() {
        let src = format!(
            "{NORM}func.func @f(%a: i32, %b: i32) -> i32 {{\n %dead = func.call @norm(%a, %b) : (i32, i32) -> i32\n %live = func.call @norm(%b, %a) : (i32, i32) -> i32\n func.return %live : i32\n}}"
        );
        let (text, report, ok) = go(&src, "purity, verify-structure, verify-types");
        assert!(ok, "{report}");
        assert_eq!(text.matches("func.call @norm").count(), 1, "{text}");
    }

    #[test]
    fn a_pure_call_is_dropped_with_the_rest_by_simplify_and_shared_by_nothing_else_yet() {
        // marked pure, a call whose result is only used by a dead op goes with it
        let src = format!(
            "{NORM}func.func @f(%a: i32, %b: i32) -> i32 {{\n %x = func.call @norm(%a, %b) : (i32, i32) -> i32\n %y = arith.addi %x, %x : i32\n func.return %a : i32\n}}"
        );
        let (text, report, ok) = go(&src, "purity, simplify, verify-structure, verify-types");
        assert!(ok, "{report}");
        assert!(
            !text.contains("func.call @norm") && !text.contains("arith.addi %x"),
            "{text}"
        );
    }

    #[test]
    fn pure_asm_instructions_are_allowed_in_pure_functions() {
        let src = "\
func.func @aarch64_alu(%a: i64, %b: i64) -> i64 attributes {pure} {
  %r = asm.block aarch64 ins(x0 = %a, x1 = %b) outs(x0 : i64) {
    adds x0, x0, x1
    mov x2, x0
    cmp x2, #0
    b.eq done
    add x0, x0, #1
  done:
    nop
  }
  func.return %r : i64
}
func.func @aarch64_load(%p: i64) -> i64 attributes {pure} {
  %r = asm.block aarch64 ins(x1 = %p) outs(x0 : i64) {
    ldr x0, [x1]
  }
  func.return %r : i64
}
func.func @x86_alu(%a: i64, %b: i64) -> i64 attributes {pure} {
  %r = asm.block x86_64 ins(gp64 $a = %a, gp64 $b = %b) outs(gp64 $a : i64) {
    add $a, $b
    mov rax, $a
    mov $a, rax
  }
  func.return %r : i64
}
func.func @x86_load(%p: i64) -> i64 attributes {pure} {
  %r = asm.block x86_64 ins(rdi = %p) outs(rax : i64) {
    mov rax, [rdi]
  }
  func.return %r : i64
}";
        let (_, report, ok) = go(src, "verify-purity");
        assert!(ok, "pure asm should verify cleanly:\n{report}");
    }

    #[test]
    fn mutating_or_effectful_asm_is_rejected_in_pure_functions() {
        let cases: &[(&str, &str)] = &[
            (
                "func.func @a_store(%v: i64, %p: i64) attributes {pure} {\n asm.block aarch64 ins(x0 = %v, x1 = %p) { str x0, [x1] }\n func.return\n}",
                "asm.inst(str)",
            ),
            (
                "func.func @x_store(%v: i64, %p: i64) attributes {pure} {\n asm.block x86_64 ins(rax = %v, rdi = %p) { mov [rdi], rax }\n func.return\n}",
                "asm.inst(mov)",
            ),
            (
                "func.func @x_add_store(%v: i64, %p: i64) attributes {pure} {\n asm.block x86_64 ins(rax = %v, rdi = %p) { add [rdi], rax }\n func.return\n}",
                "asm.inst(add)",
            ),
            (
                "func.func @a_svc() attributes {pure} {\n asm.block aarch64 { svc #0 }\n func.return\n}",
                "asm.inst(svc)",
            ),
            (
                "func.func @x_syscall() attributes {pure} {\n asm.block x86_64 { syscall }\n func.return\n}",
                "asm.inst(syscall)",
            ),
            (
                "func.func @a_ret() attributes {pure} {\n asm.block aarch64 pure { ret }\n func.return\n}",
                "asm.inst(ret)",
            ),
            (
                "func.func @a_trap() attributes {pure} {\n asm.block aarch64 { brk #0 }\n func.return\n}",
                "asm.inst(brk)",
            ),
            (
                "func.func @x_trap() attributes {pure} {\n asm.block x86_64 { ud2 }\n func.return\n}",
                "asm.inst(ud2)",
            ),
            (
                "func.func @a_ext_br() attributes {pure} {\n asm.block aarch64 { b outside }\n func.return\n}",
                "asm.inst(b)",
            ),
            (
                "func.func @a_sp(%a: i64) attributes {pure} {\n asm.block aarch64 ins(x0 = %a) { mov sp, x0 }\n func.return\n}",
                "asm.inst(mov)",
            ),
            (
                "func.func @a_volatile(%a: i64) -> i64 attributes {pure} {\n %r = asm.block aarch64 ins(x0 = %a) outs(x0 : i64) volatile { add x0, x0, #1 }\n func.return %r : i64\n}",
                "asm.block(volatile)",
            ),
            (
                "func.func @a_clobber_mem(%a: i64) -> i64 attributes {pure} {\n %r = asm.block aarch64 ins(x0 = %a) outs(x0 : i64) clobbers(memory) { add x0, x0, #1 }\n func.return %r : i64\n}",
                "asm.block(clobbers:memory)",
            ),
            (
                "func.func @a_raw() attributes {pure} {\n asm.block aarch64 { .inst 0xd503201f }\n func.return\n}",
                "asm.raw",
            ),
            (
                "func.func @a_barrier() attributes {pure} {\n asm.block aarch64 { dmb sy }\n func.return\n}",
                "asm.inst(dmb)",
            ),
        ];

        for &(src, expected) in cases {
            let (_, report, ok) = go(src, "verify-purity");
            assert!(
                !ok && report.contains("E174") && report.contains(expected),
                "expected E174 mentioning `{expected}` for:\n{src}\ngot:\n{report}"
            );
        }
    }

    #[test]
    fn asm_op_flags_are_stamped_once_and_purity_pass_marks_asm_blocks() {
        use crate::parser::ir::flags::OpFlags;

        let src = "\
func.func @alu(%a: i64, %b: i64) -> i64 {
  %r = asm.block aarch64 ins(x0 = %a, x1 = %b) outs(x0 : i64) { adds x0, x0, x1 }
  func.return %r : i64
}
func.func @load(%p: i64) -> i64 {
  %r = asm.block aarch64 ins(x1 = %p) outs(x0 : i64) { ldr x0, [x1] }
  func.return %r : i64
}
func.func @store(%v: i64, %p: i64) {
  asm.block aarch64 ins(x0 = %v, x1 = %p) { str x0, [x1] }
  func.return
}
func.func @term() {
  asm.block aarch64 { ret }
  func.return
}
func.func @trap() {
  asm.block aarch64 { svc #0 }
  func.return
}";
        // 1. Immediately after parsing (no passes run yet), every `asm.block` and `asm.inst`
        //    already carries its ISA-derived `OpFlags`.
        let c = run(src);
        assert!(!c.has_error, "{}", c.diagnostics);
        let block_flags = |func_name: &str| -> OpFlags {
            let f = c
                .module
                .ops
                .keys()
                .find(|&o| {
                    c.module.get_string(c.module.op(o).name) == "func.func"
                        && c.module.get_ident(c.module.op(o).sym_name) == func_name
                })
                .expect("func");
            let b = crate::parser::ir::walk::ops_under(&c.module, f)
                .into_iter()
                .find(|&o| c.module.get_string(c.module.op(o).name) == "asm.block")
                .expect("asm.block");
            c.module.op(b).flags
        };

        let f_alu = block_flags("alu");
        assert!(f_alu.contains(OpFlags::PURE) && !f_alu.may_access_memory(), "{f_alu}");

        let f_load = block_flags("load");
        assert!(
            f_load.contains(OpFlags::PURE | OpFlags::MAY_LOAD) && !f_load.contains(OpFlags::MAY_STORE),
            "{f_load}"
        );

        let f_store = block_flags("store");
        assert!(
            !f_store.contains(OpFlags::PURE) && f_store.contains(OpFlags::MAY_STORE),
            "{f_store}"
        );

        let f_term = block_flags("term");
        assert!(
            !f_term.contains(OpFlags::PURE)
                && f_term.contains(OpFlags::RETURN | OpFlags::NORETURN),
            "{f_term}"
        );

        let f_trap = block_flags("trap");
        assert!(
            !f_trap.contains(OpFlags::PURE) && f_trap.contains(OpFlags::MAY_TRAP),
            "{f_trap}"
        );

        // 2. Running `purity` once marks register-pure `asm.block` with `pure` and read-only
        //    `asm.block` with `readonly` while leaving mutating/terminating blocks untagged.
        let (text, report, ok) = go(src, "purity, verify-structure, verify-types");
        assert!(ok, "{report}");
        assert!(text.contains("outs(x0 : i64) pure {"), "expected `pure` on alu block:\n{text}");
        assert!(text.contains("outs(x0 : i64) readonly {"), "expected `readonly` on load block:\n{text}");
        assert!(!text.contains("str x0, [x1]\n  } pure") && text.contains("ins(x0 = %v, x1 = %p) {\n"), "{text}");
    }

    #[test]
    fn simple_defined_functions_are_inferred_pure_and_complex_or_impure_ones_are_not() {
        // 1. Transitive simple unannotated helpers are inferred pure: `PurityPass` drops dead calls
        //    and `verify-purity` allows an explicit `pure` function to call them.
        let inferred = "\
func.func @leaf(%x: i32) -> i32 {
  %r = arith.addi %x, %x : i32
  func.return %r : i32
}
func.func @mid(%a: i32, %b: i32) -> i32 {
  %t = func.call @leaf(%a) : (i32) -> i32
  %r = arith.addi %t, %b : i32
  func.return %r : i32
}
func.func @caller(%a: i32, %b: i32) -> i32 attributes {pure} {
  %dead = func.call @mid(%a, %b) : (i32, i32) -> i32
  %live = func.call @mid(%b, %a) : (i32, i32) -> i32
  func.return %live : i32
}";
        let (text, report, ok) = go(inferred, "verify-purity, purity, verify-structure, verify-types");
        assert!(ok, "{report}");
        assert_eq!(text.matches("func.call @mid").count(), 1, "{text}");

        // 2. Unannotated recursive function is NOT inferred pure (termination not proven).
        let recursive = "\
func.func @rec(%x: i32) -> i32 {
  %r = func.call @rec(%x) : (i32) -> i32
  func.return %r : i32
}
func.func @bad_rec(%x: i32) -> i32 attributes {pure} {
  %r = func.call @rec(%x) : (i32) -> i32
  func.return %r : i32
}";
        let (_, report, ok) = go(recursive, "verify-purity");
        assert!(!ok && report.contains("E174"), "expected E174 for unannotated recursion:\n{report}");

        // 3. Unannotated function with a CFG backedge loop is NOT inferred pure.
        let cfg_loop = "\
func.func @spin(%x: i32) -> i32 {
  cf.br ^loop(%x : i32)
^loop(%v: i32):
  cf.br ^loop(%v : i32)
}
func.func @bad_loop(%x: i32) -> i32 attributes {pure} {
  %r = func.call @spin(%x) : (i32) -> i32
  func.return %r : i32
}";
        let (_, report, ok) = go(cfg_loop, "verify-purity");
        assert!(!ok && report.contains("E174"), "expected E174 for unannotated loop:\n{report}");

        // 4. `cf.panic` is rejected inside explicit `pure` and never inferred pure.
        let panicking = "\
func.func @boom() {
  cf.panic \"boom\"
}
func.func @bad_panic() attributes {pure} {
  func.call @boom() : () -> ()
  func.return
}";
        let (_, report, ok) = go(panicking, "verify-purity");
        assert!(!ok && report.contains("E174"), "expected E174 for panicking callee:\n{report}");

        // 5. Mutable global access is rejected, whereas constant global access is allowed.
        let mut_global = "\
llvm.mlir.global internal @counter(0 : i64) : i64
func.func @read_mut() -> i64 {
  %p = llvm.mlir.addressof @counter : !llvm.ptr
  %v = llvm.load %p : !llvm.ptr -> i64
  func.return %v : i64
}
func.func @bad_glob() -> i64 attributes {pure} {
  %v = func.call @read_mut() : () -> i64
  func.return %v : i64
}";
        let (_, report, ok) = go(mut_global, "verify-purity");
        assert!(!ok && report.contains("E174"), "expected E174 for mutable global:\n{report}");

        let const_global = "\
llvm.mlir.global internal constant @k(42 : i64) : i64
func.func @read_const() -> i64 {
  %p = llvm.mlir.addressof @k : !llvm.ptr
  %v = llvm.load %p : !llvm.ptr -> i64
  func.return %v : i64
}
func.func @ok_glob() -> i64 attributes {pure} {
  %v = func.call @read_const() : () -> i64
  func.return %v : i64
}";
        let (_, report, ok) = go(const_global, "verify-purity");
        assert!(ok, "constant global read should be pure:\n{report}");
    }
}


/// The parameters a function writes or frees, from its `effects` attribute (`@semantics(writes(a), frees(b))`): `Some` when it
/// declares an effect summary, which says it writes nothing else. An empty list is a function that only reads.
pub(super) fn declared_writes(module: &Module, ctx: &Context, func: OpId) -> Option<Vec<usize>> {
    let key = module.attr_key("effects");
    let text = match ctx.get_attr(module.op(func).attrs)? {
        AttrValue::Dict(items, _) => match ctx.get_attr(items.iter().find(|(k, _)| *k == key)?.1)? {
            AttrValue::Str(s, _) => module.get_string(*s).to_owned(),
            _ => return None,
        },
        _ => return None,
    };
    let mut out = Vec::new();
    for part in text.split(';') {
        if let Some((kind, list)) = part.split_once(':') {
            if kind == "w" || kind == "f" {
                out.extend(list.split(',').filter_map(|n| n.parse::<usize>().ok()));
            }
        }
    }
    Some(out)
}
