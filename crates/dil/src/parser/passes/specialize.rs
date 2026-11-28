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
            let mut cache: AHashMap<(OpId, Bindings), OpId> = AHashMap::new();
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
                let instance = match cache.get(&(callee, bindings.clone())) {
                    Some(&known) => known,
                    None => {
                        let name = instance_name(ed.module(), ctx, callee, &bindings, &mut names);
                        let Some(new) = clone_instance(&mut ed, ctx, callee, &bindings, &name)
                        else {
                            continue;
                        };
                        // what the body does to its parameters becomes the ops it means for these types, before the content is
                        // compared, so two types whose code comes out the same share one function
                        crate::parser::dialects::generic::lower(&mut ed, ctx, new);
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
                        cache.insert((callee, bindings.clone()), kept);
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
/// - a type parameter appears only as a value or the element of a vector, tensor or memref (MLIR's `!gen.param` is no field of a struct,
///   union or array, and `lower-unions` needs a layout);
/// - a value parameter appears only as a dimension of a tensor or memref, which MLIR writes `?` (a vector's sizes are numbers), and no op
///   but a call or a structured op makes a value of such a type (`memref.alloc()` would need the size as an operand in MLIR);
/// - every op on a value of a parameter's type is one MLIR takes on `!gen.param` (`gen`, `func`, `cf`, `scf`, `memref`, `affine`, `ub`,
///   `arith.select`);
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

/// Whether `f`, a generic function, is one MLIR can hold as it is (see [`kept_for_mlir`]), leaving out what it calls.
fn holds_generically(module: &Module, ctx: &Context, f: OpId) -> bool {
    use crate::parser::ir::types::Type;
    let Some(AttrValue::Dict(items, _)) = ctx.get_attr(module.op(f).attrs) else {
        return false;
    };
    // the signature
    let function_type = module.attr_key("function_type");
    let signature = items.iter().find(|(k, _)| *k == function_type).and_then(|(_, v)| match ctx.get_attr(*v) {
        Some(AttrValue::Type(ty, _)) => Some(*ty),
        _ => None,
    });
    match signature.and_then(|t| ctx.get_type(t.base())) {
        Some(Type::Func(sig)) if sig.inputs.iter().chain(&sig.outputs).all(|&t| mlir_type(ctx, t)) => {}
        _ => return false,
    }
    // the body: what each op makes and reads, and the arguments of its blocks
    let allowed = |name: &str| {
        ["gen.", "func.", "cf.", "scf.", "memref.", "affine.", "ub."].iter().any(|p| name.starts_with(p)) || name == "arith.select"
    };
    for op in crate::parser::ir::walk::ops_under(module, f) {
        let data = module.op(op);
        let types = data
            .results
            .iter()
            .map(|(v, _)| module.value(*v).ty)
            .chain(data.operands.iter().map(|u| module.value(u.value).ty));
        let mut touches = false;
        for ty in types {
            if is_generic(ctx, ty) {
                if !mlir_type(ctx, ty) {
                    return false;
                }
                touches = true;
            }
        }
        let name = module.get_string(data.name);
        if touches && !allowed(name) {
            return false;
        }
        // a value of a type with a value parameter in it comes from the arguments, a call or a structured op's results: an op that makes one
        // (`memref.alloc() : memref<#gen.v<1>xf32>`) would need its size as an operand in MLIR
        if !(name == "func.call" || name.starts_with("scf."))
            && data.results.iter().any(|(v, _)| has_value_dim(ctx, module.value(*v).ty))
        {
            return false;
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

/// Whether MLIR can write `ty` with `!gen.param` in it: a type parameter as a value, or the element of a vector, tensor or memref, whose
/// sizes are numbers, `?`, or (a tensor's or a memref's) a value parameter, which is `?` there too. A type with no parameter always can.
fn mlir_type(ctx: &Context, ty: TypeId) -> bool {
    use crate::parser::ir::types::{Type, VecDim};
    if !is_generic(ctx, ty) {
        return true;
    }
    match ctx.get_type(ty.base()) {
        Some(Type::Generic(var)) => !var.is_value(),
        Some(Type::Vector { elem, dims }) => dims.iter().all(|d| !matches!(d, VecDim::Param(_))) && mlir_type(ctx, *elem),
        // a value parameter as a dimension is `?` in MLIR (`gen.dims` says which parameter it is)
        Some(Type::Tensor { elem, .. } | Type::Memref { elem, .. }) => mlir_type(ctx, *elem) && !has_value_dim(ctx, *elem),
        Some(Type::Unranked { elem, .. }) => mlir_type(ctx, *elem),
        _ => false,
    }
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

fn clone_instance(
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
    }
}

fn _types(_: TypeId, _: TokenSpanIndex) {}
