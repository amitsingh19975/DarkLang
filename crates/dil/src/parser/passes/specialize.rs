//! `specialize`: a generic function called with real types becomes a function of its own.
//!
//! ```text
//! func.func @mix(%a: !gen.t<0: number>, %b: !gen.t<0: number>) -> !gen.t<0: number> { %s = gen.add %a, %b : !gen.t<0: number> … }
//! %p = func.call @mix(%x, %x) : (i32, i32) -> i32        becomes   func.call @mix$i32
//! ```
//!
//! Each call of a generic function whose parameters are all given types that mention no
//! parameter is answered by an *instance*: a copy of the function with the parameters replaced by
//! those types, named `mix$i32`. The copy has no parameters, and its `gen` ops are rewritten to the ops they mean for those types
//! (`generic::lower`), so what the instance holds is plain code that the passes after this one (target selection, constant folding, the
//! dialect checks) treat as any other function.
//!
//! One instance serves every call with the same types: instances are found by function and
//! types, so a hundred calls with `i32` make one copy. Calls inside an instance are specialized in
//! turn. The generic function itself stays, for other modules and for calls this pass cannot
//! answer yet (a call made from another generic function that is not instantiated).
//!
//! `specialize-for-mlir` is the native path's: MLIR specializes too (`gen-specialize`, after its own passes have optimized the
//! generic body once), so this makes instances only of the generic functions MLIR cannot hold generically ([`kept_for_mlir`]) and
//! leaves the calls of the others to it.

use ahash::AHashSet;

use ahash::AHashMap;
use dark_lang_common::{index::Index as _, value_store::IdentifierId};

use crate::parser::{
    dialects::func::bindings::bindings_for_call,
    dialects::generic::{DROP_FN, DROPS},
    ir::{
        attr::AttrValue,
        context::Context,
        ids::{AttrId, BlockId, OpId, RegionId, TypeId, ValueId},
        loc::TokenSpanIndex,
        module::Module,
        op::{Block, Op, Region, Use},
        symbols::SymbolUse,
        types::{Binding, Bindings, is_generic, subst},
        value::{Value, ValueDef},
    },
    pass::{ChangeSet, Effect, MutationEvent, Pass, PassCx, PassResult},
};

/// Specializes the generic functions the module calls with real types.
#[derive(Clone, Copy, Default)]
pub struct SpecializePass {
    /// Leaves the generic functions MLIR can hold generically to MLIR (`specialize-for-mlir`).
    for_mlir: bool,
}

impl SpecializePass {
    /// The native path's specialization: only what MLIR cannot specialize itself.
    pub fn for_mlir() -> Self {
        Self { for_mlir: true }
    }
}

impl Pass for SpecializePass {
    fn name(&self) -> &'static str {
        if self.for_mlir { "specialize-for-mlir" } else { "specialize" }
    }

    fn effect(&self) -> Effect {
        Effect::Mutates
    }

    fn run(&mut self, cx: &mut PassCx<'_>, target: OpId) -> PassResult {
        let ctx = cx.ctx_shared();

        // a generic function is defined at the top of the module or in a nested one, not inside a
        // body: look there first, and only if there is one look at every call
        let generics = cx.module().keys.generics;
        let call_name = cx.module().intern_string("func.call");
        let func_name = cx.module().intern_string("func.func");
        let any_generic = {
            let module = cx.module();
            let mut tables = vec![target];
            let mut any = false;
            while let Some(table) = tables.pop() {
                for region in module.op(table).regions.iter() {
                    for &block in &module.region(*region).blocks {
                        for op in module.block_ops(block) {
                            let o = module.op(op);
                            if o.name == func_name {
                                any |= has_attr(module, ctx, op, generics);
                            } else if o
                                .flags
                                .contains(crate::parser::ir::flags::OpFlags::SYMBOL_TABLE)
                            {
                                tables.push(op);
                            }
                        }
                    }
                }
                if any {
                    break;
                }
            }
            any
        };
        if !any_generic {
            return Ok(());
        }
        let found: Vec<(OpId, bool)> = {
            let module = cx.module();
            crate::parser::ir::walk::collect(module, target, false, |op, out| {
                let name = module.op(op).name;
                if name == call_name {
                    out.push((op, false));
                } else if name == func_name && has_attr(module, ctx, op, generics) {
                    out.push((op, true));
                }
            })
        };

        // the generic functions MLIR specializes itself: their calls are left as they are
        let left: AHashSet<OpId> = if self.for_mlir {
            let functions: Vec<OpId> = found.iter().filter(|&&(_, g)| g).map(|&(op, _)| op).collect();
            kept_for_mlir(cx.module(), ctx, &functions)
        } else {
            AHashSet::new()
        };
        cx.stat("left-to-mlir", left.len() as u64);

        let (mut made, mut calls) = (0u64, 0u64);
        let mut instances: Vec<OpId> = Vec::new();
        {
            let mut ed = cx.edit()?;
            // a call from a generic function names the function's own parameters, which no instance
            // answers: only the ones that give real types are looked at. Instances add their own.
            let mut work: Vec<OpId> = found
                .iter()
                .filter(|&&(_, generic)| !generic)
                .map(|&(op, _)| op)
                .collect();
            let mut cache: AHashMap<(OpId, Bindings, Drops), OpId> = AHashMap::new();
            let mut names: AHashMap<String, u32> = AHashMap::new();
            // what each instance holds, as a list of numbers that does not depend on how its values
            // were named or numbered: two instances with the same list are one function
            let mut by_content: AHashMap<Vec<u64>, OpId> = AHashMap::new();

            while let Some(call) = work.pop() {
                let Some((callee, bindings)) = answerable(ed.module(), ctx, call, generics) else {
                    continue;
                };
                if left.contains(&callee) {
                    continue;
                }
                let drops = drops_of(ed.module(), ctx, call);
                let instance = match cache.get(&(callee, bindings.clone(), drops.clone())) {
                    Some(&known) => known,
                    None => {
                        let name = instance_name(ed.module(), ctx, callee, &bindings, &mut names);
                        let Some(new) = clone_instance(&mut ed, ctx, callee, &bindings, &name)
                        else {
                            continue;
                        };
                        // let any frontend specialization hook patch or annotate the instance before lowering `gen.*` ops
                        crate::parser::dialects::generic::run_specialize_hooks(&mut ed, ctx, callee, new, &bindings);
                        bind_drops(&mut ed, ctx, callee, new, &drops);
                        // what the body does to its parameters becomes the ops it means for these types, before the content is
                        // compared, so two types whose code comes out the same share one function
                        crate::parser::dialects::generic::lower(&mut ed, ctx, new);
                        size_allocations(&mut ed, ctx, callee, new, &bindings);
                        let content = fingerprint(ed.module(), ctx, new);
                        let kept = match by_content.get(&content) {
                            // the same function under another set of types (a parameter the body does not use)
                            Some(&same) => {
                                ed.erase_op(new);
                                same
                            }
                            None => {
                                by_content.insert(content, new);
                                // its calls are answered in turn
                                let module = ed.module();
                                work.extend(
                                    crate::parser::ir::walk::ops_under(module, new)
                                        .into_iter()
                                        .filter(|&op| module.op(op).name == call_name),
                                );
                                made += 1;
                                instances.push(new);
                                new
                            }
                        };
                        cache.insert((callee, bindings.clone(), drops), kept);
                        kept
                    }
                };
                point_call_at(&mut ed, ctx, call, instance);
                calls += 1;
            }
        }
        // the instances that were kept (a copy that came out identical was erased), for round two
        if made > 0 {
            let mut ed = cx.edit()?;
            let module = ed.parts().0;
            let kept: Vec<OpId> = instances
                .iter()
                .copied()
                .filter(|&op| module.ops.contains(op))
                .collect();
            module.instances.extend(kept);
        }
        cx.stat("instances", made);
        cx.stat("calls", calls);
        Ok(())
    }
}

fn is_function(module: &Module, op: OpId) -> bool {
    module.get_string(module.op(op).name) == "func.func"
}

fn has_attr(
    module: &Module,
    ctx: &Context,
    op: OpId,
    key: dark_lang_common::value_store::StringLiteralId,
) -> bool {
    matches!(ctx.get_attr(module.op(op).attrs), Some(AttrValue::Dict(items, _)) if items.iter().any(|(k, _)| *k == key))
}

/// The generic function `call` calls and the types it gives its parameters, when every parameter
/// has one and none of them mentions a parameter.
fn answerable(
    module: &Module,
    ctx: &Context,
    call: OpId,
    generics: dark_lang_common::value_store::StringLiteralId,
) -> Option<(OpId, Bindings)> {
    let callee = callee_of(module, ctx, call)?;
    let AttrValue::Dict(items, _) = ctx.get_attr(module.op(callee).attrs)? else {
        return None;
    };
    let (_, list) = items.iter().find(|(k, _)| *k == generics)?;
    let AttrValue::List(params, _) = ctx.get_attr(*list)? else {
        return None;
    };
    let bindings = bindings_for_call(module, ctx, call, callee)?;
    for i in 0..params.len() {
        match bindings.at(i as u32)? {
            Binding::Type(ty) if !is_generic(ctx, ty) => {}
            Binding::Extent(_) | Binding::Dynamic => {}
            _ => return None,
        }
    }
    Some((callee, bindings))
}

/// What drops each type parameter's values, by position (`None`: nothing to do).
type Drops = Vec<Option<AttrId>>;

/// The `drops` a call says: each the symbol of a function, or [`EXPLICIT`](crate::parser::dialects::generic::EXPLICIT).
fn drops_of(module: &Module, ctx: &Context, call: OpId) -> Drops {
    let key = module.attr_key(DROPS);
    let Some(AttrValue::Dict(items, _)) = ctx.get_attr(module.op(call).attrs) else {
        return Drops::new();
    };
    let list = items.iter().find(|(k, _)| *k == key).and_then(|(_, v)| ctx.get_attr(*v));
    let Some(AttrValue::List(list, _)) = list else {
        return Drops::new();
    };
    let mut drops: Drops = list
        .iter()
        .map(|v| matches!(v, AttrValue::SymbolRef(..) | AttrValue::Str(..)).then(|| ctx.intern_attr(v.clone())))
        .collect();
    while drops.last() == Some(&None) {
        drops.pop();
    }
    drops
}

/// Gives `instance` what its parameters' values are dropped with: each `gen.drop` of a parameter gets its function, and
/// each call of another generic function that passes a parameter on passes the function on with it. `generic` and
/// `instance` have the same ops in the same order (one is a copy of the other).
fn bind_drops(ed: &mut crate::parser::pass::Editor<'_>, ctx: &Context, generic: OpId, instance: OpId, drops: &Drops) {
    use crate::parser::ir::types::Type;
    if drops.is_empty() {
        return;
    }
    let drop_of = |ty: TypeId| match ctx.get_type(ty.base()) {
        Some(Type::Generic(var)) => drops.get(var.index as usize).copied().flatten(),
        _ => None,
    };
    let (mut functions, mut passed) = (Vec::new(), Vec::new());
    {
        let module = ed.module();
        let (generic_ops, instance_ops) =
            (crate::parser::ir::walk::ops_under(module, generic), crate::parser::ir::walk::ops_under(module, instance));
        if generic_ops.len() != instance_ops.len() {
            return;
        }
        for (&g, &i) in generic_ops.iter().zip(&instance_ops) {
            match module.get_string(module.op(g).name) {
                "gen.drop" => {
                    let value = module.op(g).operands.first().map(|u| u.value);
                    if let Some(function) = value.and_then(|v| drop_of(module.value(v).ty)) {
                        functions.push((i, function));
                    }
                }
                "func.call" => {
                    let Some(callee) = callee_of(module, ctx, g) else { continue };
                    let Some(bindings) = bindings_for_call(module, ctx, g, callee) else { continue };
                    let mut list: Drops = (0..drops_len(module, ctx, callee))
                        .map(|j| match bindings.at(j as u32) {
                            Some(Binding::Type(ty)) => drop_of(ty),
                            _ => None,
                        })
                        .collect();
                    // (what the call itself says stands)
                    for (j, own) in drops_of(module, ctx, g).into_iter().enumerate() {
                        if let Some(slot) = list.get_mut(j)
                            && own.is_some()
                        {
                            *slot = own;
                        }
                    }
                    if list.iter().any(Option::is_some) {
                        passed.push((i, list));
                    }
                }
                _ => {}
            }
        }
    }
    for (op, function) in functions {
        ed.set_attr(ctx, op, DROP_FN, function);
    }
    for (call, list) in passed {
        let list = list
            .into_iter()
            .map(|f| f.and_then(|f| ctx.get_attr(f).cloned()).unwrap_or(AttrValue::Unit(TokenSpanIndex::INVALID)))
            .collect();
        let attr = ctx.intern_attr(AttrValue::List(list, TokenSpanIndex::INVALID));
        ed.set_attr(ctx, call, DROPS, attr);
    }
}

/// The number of parameters `func` is generic over.
fn drops_len(module: &Module, ctx: &Context, func: OpId) -> usize {
    let Some(AttrValue::Dict(items, _)) = ctx.get_attr(module.op(func).attrs) else { return 0 };
    let key = module.keys.generics;
    match items.iter().find(|(k, _)| *k == key).and_then(|(_, v)| ctx.get_attr(*v)) {
        Some(AttrValue::List(params, _)) => params.len(),
        _ => 0,
    }
}

/// An allocation whose size is a value parameter bound to `?` (the call's size is not known) has that size as no operand in the instance: it
/// is the size of the argument the parameter came from (`memref.dim`), as MLIR's `gen.value` gives it. `generic` and `instance` have the same
/// ops in the same order (one is a copy of the other).
fn size_allocations(ed: &mut crate::parser::pass::Editor<'_>, ctx: &Context, generic: OpId, instance: OpId, bindings: &Bindings) {
    use crate::parser::ir::types::{Dim, Type};
    let (allocations, sites, args) = {
        let module = ed.module();
        let (generic_ops, instance_ops) =
            (crate::parser::ir::walk::ops_under(module, generic), crate::parser::ir::walk::ops_under(module, instance));
        if generic_ops.len() != instance_ops.len() {
            return;
        }
        let unknown = |var: crate::parser::ir::types::GenericVar| matches!(bindings.get(var), Some(Binding::Dynamic));
        let allocations: Vec<(OpId, Vec<Dim>)> = generic_ops
            .iter()
            .zip(&instance_ops)
            .filter(|&(&g, _)| matches!(module.get_string(module.op(g).name), "memref.alloc" | "memref.alloca"))
            .filter_map(|(&g, &i)| {
                let (v, _) = *module.op(g).results.first()?;
                match ctx.get_type(module.value(v).ty.base()) {
                    Some(Type::Memref { dims, .. }) if dims.iter().any(|d| matches!(d, Dim::Param(var) if unknown(*var))) => {
                        Some((i, dims.to_vec()))
                    }
                    _ => None,
                }
            })
            .collect();
        if allocations.is_empty() {
            return;
        }
        // where each value parameter is a dimension of an input
        let mut sites: AHashMap<u32, (usize, usize)> = AHashMap::new();
        let function_type = module.attr_key("function_type");
        if let Some(AttrValue::Dict(items, _)) = ctx.get_attr(module.op(generic).attrs) {
            if let Some(AttrValue::Type(t, _)) = items.iter().find(|(k, _)| *k == function_type).and_then(|(_, v)| ctx.get_attr(*v)) {
                if let Some(Type::Func(sig)) = ctx.get_type(t.base()) {
                    for (position, input) in sig.inputs.iter().enumerate() {
                        if let Some(Type::Tensor { dims, .. } | Type::Memref { dims, .. }) = ctx.get_type(input.base()) {
                            for (d, dim) in dims.iter().enumerate() {
                                if let Dim::Param(var) = dim {
                                    sites.entry(var.index).or_insert((position, d));
                                }
                            }
                        }
                    }
                }
            }
        }
        let entry = module.op(instance).regions.first().and_then(|&r| module.region(r).blocks.first().copied());
        let args: Vec<ValueId> = entry.map(|b| module.block(b).args.to_vec()).unwrap_or_default();
        (allocations, sites, args)
    };
    let index = ctx.intern_type(Type::Index);
    for (op, dims) in allocations {
        let (name, given, result, result_ty, attrs) = {
            let module = ed.module();
            let data = module.op(op);
            let attrs: Vec<(String, AttrId)> = match ctx.get_attr(data.attrs) {
                Some(AttrValue::Dict(items, _)) => items.iter().map(|(k, v)| (module.get_string(*k).to_owned(), *v)).collect(),
                _ => Vec::new(),
            };
            let (result, _) = data.results[0];
            (
                module.get_string(data.name).to_owned(),
                data.operands.iter().map(|u| u.value).collect::<Vec<_>>(),
                result,
                module.value(result).ty,
                attrs,
            )
        };
        let mut given = given.into_iter();
        let mut sizes = Vec::new();
        for dim in &dims {
            match dim {
                Dim::Dynamic => sizes.extend(given.next()),
                Dim::Param(var) if matches!(bindings.get(*var), Some(Binding::Dynamic)) => {
                    let Some(&(position, d)) = sites.get(&var.index) else { return };
                    let Some(&arg) = args.get(position) else { return };
                    let value = {
                        let store = &ed.module().buf.value_store;
                        let n = ctx.intern_attr(AttrValue::Int(store.intern_int(rug::Integer::from(d)), TokenSpanIndex::INVALID));
                        ctx.intern_attr(AttrValue::Typed { value: n, ty: index, span: TokenSpanIndex::INVALID })
                    };
                    let c = ed.create_op_before(ctx, op, "arith.constant", &[], &[index], &[("value", value)]);
                    let c = ed.module().op(c).results[0].0;
                    let size = ed.create_op_before(ctx, op, "memref.dim", &[arg, c], &[index], &[]);
                    sizes.push(ed.module().op(size).results[0].0);
                }
                _ => {}
            }
        }
        let attrs: Vec<(&str, AttrId)> = attrs.iter().map(|(k, v)| (k.as_str(), *v)).collect();
        let new = ed.create_op_before(ctx, op, &name, &sizes, &[result_ty], &attrs);
        let made = ed.module().op(new).results[0].0;
        ed.replace_all_uses(result, made);
        ed.erase_op(op);
    }
}

/// The function `call` names, when it names one.
fn callee_of(module: &Module, ctx: &Context, call: OpId) -> Option<OpId> {
    let key = module.keys.callee;
    let AttrValue::Dict(items, _) = ctx.get_attr(module.op(call).attrs)? else {
        return None;
    };
    let (_, value) = items.iter().find(|(k, _)| *k == key)?;
    let AttrValue::SymbolRef(path, _) = ctx.get_attr(*value)? else {
        return None;
    };
    let use_ = SymbolUse {
        block: module.op(call).parent,
        op: call,
        path: path.iter().copied().collect(),
        at: dark_lang_common::lexer::token_buffer::TokenIndex::INVALID,
        ends: Default::default(),
    };
    let callee = module.symbols.resolve(module, &use_).ok()?;
    is_function(module, callee).then_some(callee)
}

// MARK: What MLIR specializes

/// The generic functions among `functions` that MLIR can hold generically, so `gen-specialize` makes their instances:
/// - every type it is written with is one MLIR can write ([`mlir_type`]);
/// - every op is one MLIR takes as it is, or one deferred until it is specialized ([`defer_for_mlir`]) that does not branch;
/// - a value of a tensor or memref type with a value parameter as a size that an op makes has that size in an instance: an allocation's is
///   known (a vector's or an array's, or an input's), a deferred op's is a number (a vector's or an array's);
/// - every generic function it calls is kept too.
pub fn kept_for_mlir(module: &Module, ctx: &Context, functions: &[OpId]) -> AHashSet<OpId> {
    let generics = module.keys.generics;
    let call_name = module.intern_string("func.call");
    let mut kept: AHashSet<OpId> = functions
        .iter()
        .copied()
        .filter(|&f| holds_generically(module, ctx, f))
        .collect();
    // a kept function's generic callees must be kept: drop the ones that call one that is not, until none does
    loop {
        let dropped: Vec<OpId> = kept
            .iter()
            .copied()
            .filter(|&f| {
                crate::parser::ir::walk::ops_under(module, f).into_iter().any(|op| {
                    module.op(op).name == call_name
                        && callee_of(module, ctx, op)
                            .is_some_and(|c| has_attr(module, ctx, c, generics) && !kept.contains(&c))
                })
            })
            .collect();
        if dropped.is_empty() {
            return kept;
        }
        for f in dropped {
            kept.remove(&f);
        }
    }
}

/// Whether `op` (in a generic function MLIR holds) is built as `gen.op`, its real op deferred until it is specialized: its types mention a
/// parameter and MLIR does not take it as it is. MLIR takes the ops that take any type (`gen`, `func`, `cf`, `scf`, `affine`, `ub`,
/// `arith.select`, `memref` and `vector` on a type parameter's elements), the ones the `struct` dialect writes as `gen` ops (a struct's,
/// an array's), an allocation of a parameter's size (`gen.value`), a cast, and any op whose types have no type parameter and no
/// size the op would need as an operand. Anything else waits: `gen-specialize` builds it by its name once the types are concrete, so it is
/// checked as MLIR checks it then. The one rule both `kept_for_mlir` and the bridge (`crates/mlir`'s `build`) ask.
pub fn defer_for_mlir(module: &Module, ctx: &Context, op: OpId) -> bool {
    let data = module.op(op);
    let types: Vec<TypeId> = data
        .results
        .iter()
        .map(|(v, _)| module.value(*v).ty)
        .chain(data.operands.iter().map(|u| module.value(u.value).ty))
        .collect();
    if !types.iter().any(|&t| is_generic(ctx, t)) {
        return false;
    }
    let name = module.get_string(data.name);
    if ["gen.", "func.", "cf.", "scf.", "affine.", "ub."].iter().any(|p| name.starts_with(p)) || name == "arith.select" {
        return false;
    }
    if matches!(
        name,
        "struct.make" | "struct.extract" | "struct.insert" | "struct.unpack" | "array.make" | "array.extract" | "array.insert" | "memref.alloc" | "memref.alloca" | "memref.cast"
    ) {
        return false;
    }
    // a struct or array of the `gen` dialect, or a type parameter where MLIR wants an LLVM or builtin type
    let aggregate = types.iter().any(|&t| generic_aggregate(ctx, t));
    let element_only = ["memref.", "vector."].iter().any(|p| name.starts_with(p));
    let param = types.iter().any(|&t| has_type_param(ctx, t));
    // an op that makes a tensor or memref of a parameter's size from nothing but its attributes would need the size as an operand
    let sized_result = data.results.iter().any(|(v, _)| has_value_dim(ctx, module.value(*v).ty));
    aggregate || (param && !element_only) || sized_result
}

/// Whether `f`, a generic function, is one MLIR can hold as it is (see [`kept_for_mlir`]), leaving out what it calls.
fn holds_generically(module: &Module, ctx: &Context, f: OpId) -> bool {
    use crate::parser::ir::types::Type;
    if !crate::parser::dialects::generic::hooks_keep_for_mlir(module, ctx, f) {
        return false;
    }
    let Some(AttrValue::Dict(items, _)) = ctx.get_attr(module.op(f).attrs) else {
        return false;
    };
    // the signature
    let function_type = module.attr_key("function_type");
    let signature = items.iter().find(|(k, _)| *k == function_type).and_then(|(_, v)| match ctx.get_attr(*v) {
        Some(AttrValue::Type(ty, _)) => Some(*ty),
        _ => None,
    });
    let sig = match signature.and_then(|t| ctx.get_type(t.base())) {
        Some(Type::Func(sig)) if sig.inputs.iter().chain(&sig.outputs).all(|&t| mlir_type(ctx, t)) => sig.clone(),
        _ => return false,
    };
    // the value parameters whose size is sure to be known in an instance: a vector's or an array's is a number at every call, and an input's
    // tensor or memref gives its own when the call's is `?` (`gen.value` reads it there)
    let mut sized = std::collections::HashSet::new();
    let mut statically = std::collections::HashSet::new();
    for (i, &t) in sig.inputs.iter().chain(&sig.outputs).enumerate() {
        let input = i < sig.inputs.len();
        match ctx.get_type(t.base()) {
            Some(Type::Vector { dims, .. }) => {
                for d in dims.iter() {
                    if let crate::parser::ir::types::VecDim::Param(v) = d {
                        sized.insert(v.index);
                        statically.insert(v.index);
                    }
                }
            }
            Some(Type::Array { len: crate::parser::ir::types::Dim::Param(v), .. }) => {
                sized.insert(v.index);
                statically.insert(v.index);
            }
            Some(Type::Tensor { dims, .. } | Type::Memref { dims, .. }) if input => sized.extend(dims.iter().filter_map(|d| match d {
                crate::parser::ir::types::Dim::Param(v) => Some(v.index),
                _ => None,
            })),
            _ => {}
        }
    }
    let params_in = |ty: TypeId, set: &std::collections::HashSet<u32>| match ctx.get_type(ty.base()) {
        Some(Type::Memref { dims, .. } | Type::Tensor { dims, .. }) => dims.iter().all(|d| match d {
            crate::parser::ir::types::Dim::Param(var) => set.contains(&var.index),
            _ => true,
        }),
        _ => true,
    };
    for op in crate::parser::ir::walk::ops_under(module, f) {
        let data = module.op(op);
        let types: Vec<TypeId> = data
            .results
            .iter()
            .map(|(v, _)| module.value(*v).ty)
            .chain(data.operands.iter().map(|u| module.value(u.value).ty))
            .collect();
        if !types.iter().all(|&t| mlir_type(ctx, t)) {
            return false;
        }
        if let Some(target_ty) = crate::parser::dialects::generic::target_type_of(module, ctx, op)
            && !mlir_type(ctx, target_ty)
        {
            return false;
        }
        let name = module.get_string(data.name);
        let deferred = defer_for_mlir(module, ctx, op);
        // (a deferred op is rebuilt by its name, operands, attributes and regions: one that branches is not)
        if deferred && !data.successors.is_empty() {
            return false;
        }
        // a value of a type with a value parameter in it that an op makes: an allocation's size comes from `gen.value`, so it must be known
        // in an instance; a deferred op's is in its type, so it must be a number there
        for (v, _) in data.results.iter() {
            let ty = module.value(*v).ty;
            if !has_value_dim(ctx, ty) || name == "func.call" || name == "memref.cast" || name.starts_with("scf.") {
                continue;
            }
            let known = if matches!(name, "memref.alloc" | "memref.alloca") {
                params_in(ty, &sized)
            } else {
                deferred && params_in(ty, &statically)
            };
            if !known {
                return false;
            }
        }
        for region in data.regions.iter() {
            for &block in &module.region(*region).blocks {
                if !module.block(block).args.iter().all(|&a| mlir_type(ctx, module.value(a).ty)) {
                    return false;
                }
            }
        }
    }
    true
}

/// Whether MLIR can write `ty` with a parameter in it: a type parameter is `!gen.param<i>`; a vector's size that is a value parameter a
/// placeholder number; a tensor's or memref's dimension that is one `?`; a struct (a tuple is one) or an array with a parameter in it
/// `!gen.struct`/`!gen.array` (a packed struct too): each takes the form DIL gives it for the instance's types, asked when it is specialized
/// (a struct in DIL's order, a packed struct its integer). A type with no parameter always can.
fn mlir_type(ctx: &Context, ty: TypeId) -> bool {
    use crate::parser::ir::types::{Dim, Type};
    if !is_generic(ctx, ty) {
        return true;
    }
    // what may be the element of a vector, tensor or memref: a value (MLIR's shaped types take no `gen` struct or array), with no
    // parameter as a size; and what may be a field: any of those, or a struct or array of the `gen` dialect itself
    let element = |t: TypeId| mlir_type(ctx, t) && !generic_aggregate(ctx, t) && !has_value_dim(ctx, t);
    let field = |t: TypeId| mlir_type(ctx, t) && !has_value_dim(ctx, t);
    match ctx.get_type(ty.base()) {
        Some(Type::Generic(var)) => !var.is_value(),
        Some(Type::Vector { elem, .. }) => element(*elem),
        Some(Type::Tensor { elem, .. } | Type::Memref { elem, .. } | Type::Unranked { elem, .. }) => element(*elem),
        Some(Type::Struct { fields, .. }) => fields.iter().all(|f| field(f.ty)),
        Some(Type::Array { elem, len }) => matches!(len, Dim::Fixed(_) | Dim::Param(_)) && field(*elem),
        _ => false,
    }
}

/// Whether `ty` is a struct or array with a parameter in it (`!gen.struct`/`!gen.array` in MLIR).
fn generic_aggregate(ctx: &Context, ty: TypeId) -> bool {
    use crate::parser::ir::types::Type;
    is_generic(ctx, ty) && matches!(ctx.get_type(ty.base()), Some(Type::Struct { .. } | Type::Array { .. }))
}

/// Whether `ty` mentions a type parameter (not only a value parameter as a size).
fn has_type_param(ctx: &Context, ty: TypeId) -> bool {
    let mut found = false;
    crate::parser::ir::types::params_of(ctx, ty, &mut std::collections::HashSet::new(), &mut |v| found |= !v.is_value());
    found
}

/// Whether `ty` is a tensor or memref with a value parameter as one of its dimensions.
fn has_value_dim(ctx: &Context, ty: TypeId) -> bool {
    use crate::parser::ir::types::{Dim, Type};
    matches!(ctx.get_type(ty.base()), Some(Type::Tensor { dims, .. } | Type::Memref { dims, .. }) if dims.iter().any(|d| matches!(d, Dim::Param(_))))
}

/// `mix$i32`: the function's name and the types, in characters a name may hold; a second instance
/// that would get the same name is numbered.
fn instance_name(
    module: &Module,
    ctx: &Context,
    callee: OpId,
    bindings: &Bindings,
    used: &mut AHashMap<String, u32>,
) -> String {
    let mut name = format!("{}", module.get_ident(module.op(callee).sym_name));
    let params = match ctx.get_attr(module.op(callee).attrs) {
        Some(AttrValue::Dict(items, _)) => {
            let key = module.keys.generics;
            items
                .iter()
                .find(|(k, _)| *k == key)
                .and_then(|(_, v)| ctx.get_attr(*v))
                .and_then(|v| match v {
                    AttrValue::List(p, _) => Some(p.len()),
                    _ => None,
                })
        }
        _ => None,
    }
    .unwrap_or(0);
    for i in 0..params {
        name.push('$');
        match bindings.at(i as u32) {
            Some(Binding::Type(ty)) => {
                let mut text = String::new();
                let _ =
                    crate::parser::ir::dumper::Writer::new(&mut text).write_type(ctx, module, ty);
                name.extend(
                    text.chars()
                        .map(|c| if c.is_ascii_alphanumeric() { c } else { '_' }),
                );
            }
            Some(Binding::Extent(n)) => name.push_str(&n.to_string()),
            _ => name.push('_'),
        }
    }
    let count = used.entry(name.clone()).or_insert(0);
    *count += 1;
    if *count > 1 {
        name.push_str(&format!("${count}"));
    }
    name
}

// MARK: Copying a function

/// What copying one function needs to remember.
struct Copy<'a> {
    ctx: &'a Context,
    bindings: &'a Bindings,
    values: AHashMap<ValueId, ValueId>,
    blocks: AHashMap<BlockId, BlockId>,
    /// The copies of the ops that have operands or successors to fill in once every value exists.
    fill: Vec<(OpId, OpId)>,
}

/// Makes the instance of `callee` for `bindings` named `name`, next to it, and defines the symbol.
/// A copy of the function `callee` for `bindings`, not yet in the module: its values, blocks and
/// regions are made and its ops read the copies. The caller links it in (`insert_op_after`) or takes
/// its blocks (inlining), and tells the use index (`add_tree`).
pub(super) fn copy_detached(
    module: &mut Module,
    ctx: &Context,
    callee: OpId,
    bindings: &Bindings,
) -> Option<OpId> {
    let mut cp = Copy {
        ctx,
        bindings,
        values: AHashMap::new(),
        blocks: AHashMap::new(),
        fill: Vec::new(),
    };

    let new = copy_op(module, &mut cp, callee, BlockId::INVALID, None)?;
    // operands and branch arguments, now that every value has a copy
    for (old, copy) in std::mem::take(&mut cp.fill) {
        let operands: Vec<Use> = module
            .op(old)
            .operands
            .iter()
            .map(|u| Use {
                value: resolve(&cp, u.value),
                span: u.span,
            })
            .collect();
        let successors: Vec<_> = module
            .op(old)
            .successors
            .iter()
            .map(|s| crate::parser::ir::op::Successor {
                block: cp.blocks.get(&s.block).copied().unwrap_or(s.block),
                args: s
                    .args
                    .iter()
                    .map(|u| Use {
                        value: resolve(&cp, u.value),
                        span: u.span,
                    })
                    .collect(),
                span: s.span,
            })
            .collect();
        let o = module.op_mut(copy);
        o.operands = operands.into();
        o.successors = successors.into();
    }
    Some(new)
}

pub(super) fn clone_instance(
    ed: &mut crate::parser::pass::Editor<'_>,
    ctx: &Context,
    callee: OpId,
    bindings: &Bindings,
    name: &str,
) -> Option<OpId> {
    let (module, uses, log) = ed.parts();
    let new = copy_detached(module, ctx, callee, bindings)?;
    // the copy is not generic and has its own name
    let ident = module.intern_ident(name);
    {
        let sym = module.keys.sym_name;
        let gen_key = module.keys.generics;
        let text = module.intern_string(name);
        let name_attr = ctx.intern_attr(AttrValue::Str(text, TokenSpanIndex::INVALID));
        let items = match ctx.get_attr(module.op(new).attrs) {
            Some(AttrValue::Dict(items, _)) => items
                .iter()
                .filter(|(k, _)| *k != gen_key && *k != sym)
                .cloned()
                .chain(std::iter::once((sym, name_attr)))
                .collect(),
            _ => vec![(sym, name_attr)],
        };
        module.op_mut(new).attrs = ctx.intern_attr(AttrValue::Dict(items, TokenSpanIndex::INVALID));
        module.op_mut(new).sym_name = ident;
    }

    module.insert_op_after(callee, new);
    uses.add_tree(module, new);
    let table = module.enclosing_table(module.op(new).parent);
    if let Some(table) = table {
        module.symbols.define(
            table,
            ident,
            new,
            dark_lang_common::lexer::token_buffer::TokenIndex::INVALID,
        );
    }
    log.push(MutationEvent {
        changes: ChangeSet::STRUCTURE
            | ChangeSet::SSA
            | ChangeSet::CFG
            | ChangeSet::TYPES
            | ChangeSet::SYMBOLS
            | ChangeSet::EFFECTS,
        op: module.root,
    });
    Some(new)
}

/// The copy of `value` (a value from outside the function is itself).
fn resolve(cp: &Copy<'_>, value: ValueId) -> ValueId {
    cp.values.get(&value).copied().unwrap_or(value)
}

fn subst_attr(ctx: &Context, id: AttrId, bindings: &Bindings) -> AttrId {
    let Some(value) = ctx.get_attr(id) else {
        return id;
    };
    let changed = match value {
        AttrValue::Type(ty, span) => {
            let new = subst(ctx, *ty, bindings);
            if new == *ty {
                return id;
            }
            AttrValue::Type(new, *span)
        }
        AttrValue::List(items, span) => {
            let items: Vec<_> = items
                .iter()
                .map(|v| subst_value(ctx, v, bindings))
                .collect();
            AttrValue::List(items, *span)
        }
        AttrValue::Dict(items, span) => {
            let items: Vec<_> = items
                .iter()
                .map(|(k, v)| (*k, subst_attr(ctx, *v, bindings)))
                .collect();
            AttrValue::Dict(items, *span)
        }
        AttrValue::Typed { value, ty, span } => AttrValue::Typed {
            value: subst_attr(ctx, *value, bindings),
            ty: subst(ctx, *ty, bindings),
            span: *span,
        },
        _ => return id,
    };
    ctx.intern_attr(changed)
}

fn subst_value(ctx: &Context, value: &AttrValue, bindings: &Bindings) -> AttrValue {
    match value {
        AttrValue::Type(ty, span) => AttrValue::Type(subst(ctx, *ty, bindings), *span),
        AttrValue::List(items, span) => AttrValue::List(
            items
                .iter()
                .map(|v| subst_value(ctx, v, bindings))
                .collect(),
            *span,
        ),
        AttrValue::Dict(items, span) => AttrValue::Dict(
            items
                .iter()
                .map(|(k, v)| (*k, subst_attr(ctx, *v, bindings)))
                .collect(),
            *span,
        ),
        other => other.clone(),
    }
}

fn copy_value(module: &mut Module, cp: &mut Copy<'_>, old: ValueId, def: ValueDef) -> ValueId {
    let v = module.value(old).clone();
    let new = module.add_value(Value {
        ty: subst(cp.ctx, v.ty, cp.bindings),
        def,
        ..v
    });
    cp.values.insert(old, new);
    new
}

/// Copies `op` and what is nested in it. Returns the copy, which is not yet linked into a block.
fn copy_op(
    module: &mut Module,
    cp: &mut Copy<'_>,
    op: OpId,
    parent: BlockId,
    _at: Option<()>,
) -> Option<OpId> {
    let old = module.op(op).clone();
    let mut new = Op {
        operands: Default::default(),
        results: Default::default(),
        successors: Default::default(),
        regions: Default::default(),
        parent: BlockId::INVALID,
        prev: OpId::INVALID,
        next: OpId::INVALID,
        ..old.clone()
    };
    new.attrs = if old.attrs.is_valid() {
        subst_attr(cp.ctx, old.attrs, cp.bindings)
    } else {
        old.attrs
    };
    let id = module.add_op(new);
    for &(result, span) in &old.results {
        let value = copy_value(module, cp, result, ValueDef::OpResult { op: id });
        module.op_mut(id).results.push((value, span));
    }
    for &region in &old.regions {
        let r = copy_region(module, cp, region, id)?;
        module.op_mut(id).regions.push(r);
    }
    cp.fill.push((op, id));
    let _ = parent;
    Some(id)
}

fn copy_region(
    module: &mut Module,
    cp: &mut Copy<'_>,
    region: RegionId,
    owner: OpId,
) -> Option<RegionId> {
    let old = module.region(region).clone();
    let new = module.add_region(Region {
        blocks: Default::default(),
        kind: old.kind,
        parent: owner,
        params: Vec::new(),
        ret_span: old.ret_span,
    });
    // every block first, so a branch can name one that comes later
    for &block in &old.blocks {
        let b = module.block(block).clone();
        let nb = module.add_block(Block {
            label: b.label,
            label_span: b.label_span,
            args: Default::default(),
            head: OpId::INVALID,
            tail: OpId::INVALID,
            preds: Vec::new(),
            attrs: b.attrs,
            parent: new,
        });
        for (i, &arg) in b.args.iter().enumerate() {
            let value = copy_value(
                module,
                cp,
                arg,
                ValueDef::BlockArg {
                    block: nb,
                    index: i as u32,
                },
            );
            module.block_mut(nb).args.push(value);
        }
        cp.blocks.insert(block, nb);
        module.region_mut(new).blocks.push(nb);
    }
    for p in &old.params {
        let mut param = p.clone();
        param.ty = subst(cp.ctx, p.ty, cp.bindings);
        param.value = cp.values.get(&p.value).copied().unwrap_or(p.value);
        module.region_mut(new).params.push(param);
    }
    for &block in &old.blocks {
        let nb = cp.blocks[&block];
        copy_block_ops(module, cp, block, nb)?;
    }
    // predecessors, for the analyses that read them
    for &block in &old.blocks {
        let nb = cp.blocks[&block];
        let preds: Vec<BlockId> = module
            .block(block)
            .preds
            .iter()
            .filter_map(|p| cp.blocks.get(p).copied())
            .collect();
        module.block_mut(nb).preds = preds;
    }
    Some(new)
}

/// The ops of `from`, copied to the end of `to`.
fn copy_block_ops(
    module: &mut Module,
    cp: &mut Copy<'_>,
    from: BlockId,
    to: BlockId,
) -> Option<()> {
    let ops: Vec<OpId> = module.block_ops(from).collect();
    for op in ops {
        let new = copy_op(module, cp, op, to, None)?;
        module.append_op(to, new);
    }
    Some(())
}

/// What `func` holds, as numbers: the ops in order, their names and attributes, the types of what
/// they define, and what they read as a position among the values defined so far, so two functions
/// that differ only in names and in the ids their values happen to have give the same list. The
/// function's own name is not in it.
fn fingerprint(module: &Module, ctx: &Context, func: OpId) -> Vec<u64> {
    let mut out: Vec<u64> = Vec::new();
    let mut values: AHashMap<ValueId, u64> = AHashMap::new();
    let mut blocks: AHashMap<BlockId, u64> = AHashMap::new();
    let sym = module.keys.sym_name;
    let function_type = module.keys.function_type;
    // the function's own signature
    if let Some(AttrValue::Dict(items, _)) = ctx.get_attr(module.op(func).attrs) {
        for (k, v) in items.iter().filter(|(k, _)| *k != sym) {
            out.push(k.value() as u64);
            if *k == function_type {
                out.push(v.value() as u64);
            }
        }
    }
    let mut stack: Vec<RegionId> = module.op(func).regions.to_vec();
    let mut order: Vec<RegionId> = Vec::new();
    while let Some(r) = stack.pop() {
        order.push(r);
        for &block in module.region(r).blocks.iter() {
            for op in module.block_ops(block) {
                stack.extend(module.op(op).regions.iter().copied());
            }
        }
    }
    // blocks and values get their positions first, in order, so a use before a definition still has one
    for &r in &order {
        for &block in &module.region(r).blocks {
            let n = blocks.len() as u64;
            blocks.insert(block, n);
            for &arg in &module.block(block).args {
                let n = values.len() as u64;
                values.insert(arg, n);
                out.push(module.value(arg).ty.value() as u64);
            }
            for op in module.block_ops(block) {
                for &(r, _) in module.op(op).results.iter() {
                    let n = values.len() as u64;
                    values.insert(r, n);
                }
            }
        }
    }
    for &r in &order {
        out.push(u64::MAX);
        for &block in &module.region(r).blocks {
            out.push(u64::MAX - 1);
            for op in module.block_ops(block) {
                let o = module.op(op);
                out.push(o.name.value() as u64);
                out.push(o.attrs.value() as u64);
                for u in &o.operands {
                    out.push(values.get(&u.value).copied().unwrap_or(u64::MAX - 2));
                }
                out.push(u64::MAX - 3);
                for (v, _) in o.results.iter() {
                    out.push(module.value(*v).ty.value() as u64);
                }
                for s in &o.successors {
                    out.push(blocks.get(&s.block).copied().unwrap_or(u64::MAX - 4));
                    for u in &s.args {
                        out.push(values.get(&u.value).copied().unwrap_or(u64::MAX - 2));
                    }
                }
            }
        }
    }
    out
}

/// Makes `call` call `instance`: the symbol it names, and no generic arguments.
fn point_call_at(
    ed: &mut crate::parser::pass::Editor<'_>,
    ctx: &Context,
    call: OpId,
    instance: OpId,
) {
    let module = ed.module();
    let key = module.keys.callee;
    let instance_name: IdentifierId = module.op(instance).sym_name;
    let new = match ctx.get_attr(module.op(call).attrs) {
        Some(AttrValue::Dict(items, _)) => items
            .iter()
            .find(|(k, _)| *k == key)
            .and_then(|(_, v)| ctx.get_attr(*v))
            .and_then(|v| match v {
                AttrValue::SymbolRef(path, span) => {
                    let mut path = path.clone();
                    if let Some(last) = path.last_mut() {
                        *last = instance_name;
                    }
                    Some(AttrValue::SymbolRef(path, *span))
                }
                _ => None,
            }),
        _ => None,
    };
    if let Some(new) = new {
        let attr = ctx.intern_attr(new);
        ed.set_attr(ctx, call, "callee", attr);
        ed.remove_attr(ctx, call, "bindings");
        ed.remove_attr(ctx, call, DROPS);
    }
}

fn _types(_: TypeId, _: TokenSpanIndex) {}
