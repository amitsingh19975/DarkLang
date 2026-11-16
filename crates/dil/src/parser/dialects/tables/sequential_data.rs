//! The data-sharing clauses of `omp` and `acc` on one thread: what a variable of a clause is, and what it takes to make it so.
//!
//! * `private(@p %x -> %a : T)` (and `lastprivate`, `firstprivate`) hands the body a *fresh copy* of `%x` (an alloca of the same type, or of the type the
//!   privatizer is declared of when the variable is a pointer), not `%x` itself. The `init` region of the declared `omp.private` runs on `(%x, copy)`; with `type =
//!   firstprivate` the `copy` region runs on `(%x, copy)` (without one the value of `%x` is copied); the `dealloc` region runs on `(copy)` when the construct is
//!   over. `lastprivate` copies the private value back into `%x` there: with one thread the copy holds what the last iteration (or the last section) left in it.
//!   The copy lives as long as the construct: made when it is entered, once, however many iterations the loop inside has.
//! * `reduction(@r %x -> %a : T)` gives the body a copy that starts as the `init` region of the declared `omp.declare_reduction @r` says (it takes the value `%x` holds,
//!   and yields the identity), and when the construct is over `%x` becomes what the `combiner` region says of `(value of %x, value of the copy)`. A name that is not
//!   declared (the clause only names a well-known reducer) leaves the body working in `%x` itself, which for one thread is the same as combining one private copy
//!   that started as the identity.
//! * `acc.private`, `acc.firstprivate` and `acc.reduction` (the data clause ops a compute construct or `acc.loop` lists in `private(…)`, `firstprivate(…)`,
//!   `reduction(…)`) do the same with the recipe they name (`recipe(@r)`): the `init` region of the recipe is run on the variable (and the bounds of the clause) and
//!   yields the copy, the `copy` region of a `firstprivate.recipe` fills it, the `combiner` of a `reduction.recipe` is run on `(variable, copy)` when the construct is
//!   over and what it yields goes into the variable, the `destroy` region runs last. Without a recipe, a private copy is an alloca of the type of the variable.
//!
//! Regions of a declaration are copied where they are used (a declaration may be used many times): a region of more than one op that has regions of its own is not
//! copied, and the construct is left as it is (it is reported when it reaches the VM).

use std::collections::HashMap;

use crate::parser::{
    ir::{
        attr::AttrValue,
        ids::{OpId, RegionId, TypeId, ValueId},
        loc::TokenSpanIndex,
        types::{Dim, Type},
    },
    rewrite::{OpSpec, Rewriter},
};

use super::sequential::ITEMS;

/// One operand a clause gave: the clause, the symbol it names (a privatizer, a reducer, a recipe), and whether the body takes it as an argument.
pub(super) struct Item {
    pub clause: String,
    pub sym: String,
    pub arg: bool,
}

/// What the clauses of `op` gave it, one for each of its first operands.
pub(super) fn items(rw: &Rewriter<'_, '_>, op: OpId) -> Vec<Item> {
    let Some(AttrValue::List(list, _)) = rw.m().attr(op, ITEMS) else { return Vec::new() };
    list.iter()
        .filter_map(|a| match a {
            AttrValue::Str(id, _) => {
                let mut parts = rw.module().get_string(*id).split('|');
                Some(Item { clause: parts.next()?.to_owned(), sym: parts.next()?.to_owned(), arg: parts.next()? == "1" })
            }
            _ => None,
        })
        .collect()
}

/// The operands of `op` the clause `name` gave.
pub(super) fn operands_of_clause(rw: &Rewriter<'_, '_>, op: OpId, name: &str) -> Vec<ValueId> {
    let operands: Vec<ValueId> = rw.module().op(op).operands.iter().map(|u| u.value).collect();
    items(rw, op).iter().zip(operands).filter(|(i, _)| i.clause == name).map(|(_, v)| v).collect()
}

pub(super) fn text_attr(rw: &Rewriter<'_, '_>, op: OpId, key: &str) -> Option<String> {
    match rw.m().attr(op, key)? {
        AttrValue::Str(id, _) => Some(rw.module().get_string(*id).to_owned()),
        AttrValue::Id(id, _) => Some(rw.module().get_ident(*id).to_owned()),
        _ => None,
    }
}

/// The op of `kinds` that defines the symbol `name` in a table around `op`.
pub(super) fn declaration(rw: &Rewriter<'_, '_>, op: OpId, name: &str, kinds: &[&str]) -> Option<OpId> {
    if name.is_empty() {
        return None;
    }
    let ident = rw.module().intern_ident(name);
    let module = rw.module();
    let mut block = module.op(op).parent;
    for _ in 0..64 {
        if !crate::parser::ir::ids::BlockId::is_valid(block) {
            return None;
        }
        for o in module.block_ops(block) {
            if module.op(o).sym_name == ident && kinds.contains(&module.get_string(module.op(o).name)) {
                return Some(o);
            }
        }
        let owner = module.region(module.block(block).parent).parent;
        if !OpId::is_valid(owner) {
            return None;
        }
        block = module.op(owner).parent;
    }
    None
}

/// The region of a declaration that its text called `name` (`init`, `copy`, `combiner`, …).
pub(super) fn region_named(rw: &Rewriter<'_, '_>, decl: OpId, name: &str) -> Option<RegionId> {
    let AttrValue::List(names, _) = rw.m().attr(decl, "regions")? else { return None };
    let at = names.iter().position(|a| matches!(a, AttrValue::Str(id, _) if rw.module().get_string(*id) == name))?;
    rw.module().op(decl).regions.get(at).copied()
}

/// The declared type of a declaration (`omp.private @p : i32`).
fn declared_type(rw: &Rewriter<'_, '_>, decl: OpId) -> Option<TypeId> {
    match rw.m().attr(decl, "decl_type")? {
        AttrValue::Type(t, _) => Some(*t),
        _ => None,
    }
}

// MARK: Copying a region

/// The first block of `region` copied before `anchor`, its arguments being `args`; the values its terminator gives. `None` when it is more than ops without
/// regions, or takes more arguments than it was given.
pub(super) fn inline_copy(rw: &mut Rewriter<'_, '_>, region: RegionId, anchor: OpId, args: &[ValueId]) -> Option<Vec<ValueId>> {
    let blocks = rw.blocks_of(region);
    if blocks.len() != 1 {
        return None;
    }
    let block = blocks[0];
    let params = rw.block_args(block);
    if params.len() > args.len() {
        return None;
    }
    let mut renamed: HashMap<ValueId, ValueId> = params.iter().copied().zip(args.iter().copied()).collect();
    let ops: Vec<OpId> = rw.module().block_ops(block).collect();
    let (&last, inner) = ops.split_last()?;
    for &o in inner {
        if !rw.module().op(o).regions.is_empty() || !rw.module().op(o).successors.is_empty() {
            return None;
        }
        let operands: Vec<ValueId> = rw.module().op(o).operands.iter().map(|u| renamed.get(&u.value).copied().unwrap_or(u.value)).collect();
        let types: Vec<TypeId> = rw.results(o).iter().map(|&r| rw.module().value(r).ty).collect();
        let attrs: Vec<(String, crate::parser::ir::ids::AttrId)> = match rw.ctx().get_attr(rw.module().op(o).attrs) {
            Some(AttrValue::Dict(items, _)) => items.iter().map(|(key, v)| (rw.module().get_string(*key).to_owned(), *v)).collect(),
            _ => Vec::new(),
        };
        let name = rw.module().get_string(rw.module().op(o).name);
        let mut spec = OpSpec::new(name).operands(&operands);
        for ty in &types {
            spec = spec.result(*ty);
        }
        for (key, v) in &attrs {
            let key: &'static str = rw.module().get_string(rw.module().intern_string(key));
            spec = spec.attr(key, *v);
        }
        let made = rw.create_before(anchor, spec);
        let (old, new) = (rw.results(o), rw.results(made));
        for (a, b) in old.iter().zip(new.iter()) {
            renamed.insert(*a, *b);
        }
    }
    Some(rw.module().op(last).operands.iter().map(|u| renamed.get(&u.value).copied().unwrap_or(u.value)).collect())
}

// MARK: Storage

pub(super) fn int_constant(rw: &mut Rewriter<'_, '_>, anchor: OpId, ty: TypeId, n: i128) -> ValueId {
    let id = rw.module().intern_int(n);
    let inner = rw.ctx().intern_attr(AttrValue::Int(id, TokenSpanIndex::INVALID));
    let typed = rw.ctx().intern_attr(AttrValue::Typed { value: inner, ty, span: TokenSpanIndex::INVALID });
    rw.constant(anchor, typed, ty)
}

fn is_memref(rw: &Rewriter<'_, '_>, v: ValueId) -> bool {
    matches!(rw.ctx().get_type(rw.module().value(v).ty.base()), Some(Type::Memref { .. }))
}

pub(super) fn load_value(rw: &mut Rewriter<'_, '_>, anchor: OpId, ptr: ValueId, elem: TypeId) -> ValueId {
    let name = if is_memref(rw, ptr) { "memref.load" } else { "llvm.load" };
    let made = rw.create_before(anchor, OpSpec::new(name).operand(ptr).result(elem));
    rw.results(made)[0]
}

pub(super) fn store_value(rw: &mut Rewriter<'_, '_>, anchor: OpId, value: ValueId, ptr: ValueId) {
    let name = if is_memref(rw, ptr) { "memref.store" } else { "llvm.store" };
    rw.create_before(anchor, OpSpec::new(name).operands(&[value, ptr]));
}

/// The type a pointer-like value holds: a memref's element, else what the declaration says.
fn pointee(rw: &Rewriter<'_, '_>, ptr: ValueId, declared: Option<TypeId>) -> Option<TypeId> {
    match rw.ctx().get_type(rw.module().value(ptr).ty.base())? {
        Type::Memref { elem, .. } => Some(*elem),
        _ => declared,
    }
}

/// New storage of the kind of `var` (an alloca of its memref type, or of the declared type for a pointer).
fn fresh_like(rw: &mut Rewriter<'_, '_>, anchor: OpId, var: ValueId, declared: Option<TypeId>) -> Option<ValueId> {
    let ty = rw.module().value(var).ty.base();
    match rw.ctx().get_type(ty)?.clone() {
        Type::Memref { dims, .. } => {
            let index = rw.ctx().intern_type(Type::Index);
            let mut sizes = Vec::new();
            for (i, d) in dims.iter().enumerate() {
                match d {
                    Dim::Fixed(_) => {}
                    Dim::Dynamic => {
                        let at = int_constant(rw, anchor, index, i as i128);
                        let dim = rw.create_before(anchor, OpSpec::new("memref.dim").operands(&[var, at]).result(index));
                        sizes.push(rw.results(dim)[0]);
                    }
                    Dim::Param(_) => return None,
                }
            }
            let made = rw.create_before(anchor, OpSpec::new("memref.alloca").operands(&sizes).result(ty));
            Some(rw.results(made)[0])
        }
        Type::Ptr => {
            let elem = declared?;
            let i64t = rw.ctx().intern_type(Type::Integer(64));
            let one = int_constant(rw, anchor, i64t, 1);
            let attr = rw.ctx().intern_attr(AttrValue::Type(elem, TokenSpanIndex::INVALID));
            let made = rw.create_before(anchor, OpSpec::new("llvm.alloca").operand(one).result(ty).attr("elem_type", attr));
            Some(rw.results(made)[0])
        }
        _ => None,
    }
}

/// `dst` takes what `src` holds.
fn copy_value(rw: &mut Rewriter<'_, '_>, anchor: OpId, src: ValueId, dst: ValueId, declared: Option<TypeId>) -> Option<()> {
    let ty = rw.module().value(src).ty.base();
    if let Some(Type::Memref { dims, .. }) = rw.ctx().get_type(ty) {
        if !dims.is_empty() {
            rw.create_before(anchor, OpSpec::new("memref.copy").operands(&[src, dst]));
            return Some(());
        }
    }
    let elem = pointee(rw, src, declared)?;
    let v = load_value(rw, anchor, src, elem);
    store_value(rw, anchor, v, dst);
    Some(())
}

// MARK: Beginning and ending a construct

enum Post {
    /// `lastprivate`: the private value goes back into the variable.
    CopyBack { private: ValueId, var: ValueId, declared: Option<TypeId> },
    /// A reduction of `omp`: `var` becomes the combiner of `(var, copy)`.
    Combine { combiner: RegionId, var: ValueId, private: ValueId, elem: TypeId },
    /// A reduction of `acc`: the combiner is run on `(var, copy)` and what it yields goes into `var`.
    CombineRecipe { combiner: RegionId, var: ValueId, private: ValueId, bounds: Vec<ValueId> },
    /// A `dealloc` or `destroy` region, run on these.
    Run { region: RegionId, args: Vec<ValueId> },
}

/// What is left to do when the construct has run.
pub(super) struct Sharing {
    post: Vec<Post>,
}

/// Makes what the clauses of `op` ask for before it: the private copies and the reduction copies, which stand for the variables in the body (the block arguments
/// of the body, or the uses of the clause op that made the variable). `None` when a region of a declaration cannot be copied.
pub(super) fn begin(rw: &mut Rewriter<'_, '_>, op: OpId, params: &[ValueId]) -> Option<Sharing> {
    let list = items(rw, op);
    let operands: Vec<ValueId> = rw.module().op(op).operands.iter().map(|u| u.value).collect();
    let wants = list.iter().filter(|i| i.arg).count();
    if params.len() != wants && !list.is_empty() {
        return None;
    }
    let is_acc = rw.m().name(op).starts_with("acc.");
    let mut sharing = Sharing { post: Vec::new() };
    let mut next = 0;
    for (item, &var) in list.iter().zip(&operands) {
        let param = if item.arg {
            next += 1;
            params.get(next - 1).copied()
        } else {
            None
        };
        let fresh = if is_acc { acc_item(rw, op, item, var, &mut sharing)? } else { omp_item(rw, op, item, var, &mut sharing)? };
        match (param, fresh) {
            (Some(p), Some(v)) => rw.replace_all_uses(p, v),
            (Some(p), None) => rw.replace_all_uses(p, var),
            (None, Some(v)) => {
                rw.replace_all_uses(var, v);
                if let Some(def) = rw.m().defining_op(var) {
                    if rw.results(def).iter().all(|&r| rw.user_ops(r).is_empty()) {
                        rw.erase(def)?;
                    }
                }
            }
            (None, None) => {}
        }
    }
    // a clause-less op hands its operands to its body in order
    if list.is_empty() {
        for (p, v) in params.iter().zip(&operands) {
            rw.replace_all_uses(*p, *v);
        }
    }
    Some(sharing)
}

/// `Some(None)`: the body works in the variable. `Some(Some(v))`: in `v`. `None`: a region of a declaration was too much to copy.
fn omp_item(rw: &mut Rewriter<'_, '_>, op: OpId, item: &Item, var: ValueId, sharing: &mut Sharing) -> Option<Option<ValueId>> {
    match item.clause.as_str() {
        "private" | "firstprivate" | "lastprivate" => {
            let decl = declaration(rw, op, &item.sym, &["omp.private"]);
            let shared = decl.and_then(|d| text_attr(rw, d, "type")).unwrap_or_default();
            let first = item.clause == "firstprivate" || shared == "firstprivate";
            let declared = decl.and_then(|d| declared_type(rw, d));
            let Some(fresh) = fresh_like(rw, op, var, declared) else { return Some(None) };
            if let Some(init) = decl.and_then(|d| region_named(rw, d, "init")) {
                inline_copy(rw, init, op, &[var, fresh])?;
            }
            if first {
                match decl.and_then(|d| region_named(rw, d, "copy")) {
                    Some(copy) => {
                        inline_copy(rw, copy, op, &[var, fresh])?;
                    }
                    None => copy_value(rw, op, var, fresh, declared)?,
                }
            }
            if item.clause == "lastprivate" {
                sharing.post.push(Post::CopyBack { private: fresh, var, declared });
            }
            if let Some(dealloc) = decl.and_then(|d| region_named(rw, d, "dealloc")) {
                sharing.post.push(Post::Run { region: dealloc, args: vec![fresh] });
            }
            Some(Some(fresh))
        }
        "reduction" | "in_reduction" | "task_reduction" => {
            let Some(decl) = declaration(rw, op, &item.sym, &["omp.declare_reduction"]) else { return Some(None) };
            let Some(elem) = declared_type(rw, decl).or_else(|| pointee(rw, var, None)) else { return Some(None) };
            let (Some(init), Some(combiner)) = (region_named(rw, decl, "init"), region_named(rw, decl, "combiner")) else { return Some(None) };
            let Some(local) = fresh_like(rw, op, var, Some(elem)) else { return Some(None) };
            let current = load_value(rw, op, var, elem);
            let identity = *inline_copy(rw, init, op, &[current])?.first()?;
            store_value(rw, op, identity, local);
            sharing.post.push(Post::Combine { combiner, var, private: local, elem });
            if let Some(cleanup) = region_named(rw, decl, "cleanup") {
                sharing.post.push(Post::Run { region: cleanup, args: vec![local] });
            }
            Some(Some(local))
        }
        _ => Some(None),
    }
}

/// The variable and the bounds of a data clause op of `acc` (`acc.private varPtr(%x : T) bounds(%b) recipe(@r)`).
fn data_operands(rw: &Rewriter<'_, '_>, def: OpId) -> Option<(ValueId, Vec<ValueId>)> {
    let var = rw.module().op(def).operands.first()?.value;
    Some((var, operands_of_clause(rw, def, "bounds")))
}

fn acc_item(rw: &mut Rewriter<'_, '_>, op: OpId, item: &Item, var: ValueId, sharing: &mut Sharing) -> Option<Option<ValueId>> {
    if !matches!(item.clause.as_str(), "private" | "firstprivate" | "reduction") {
        return Some(None);
    }
    let Some(def) = rw.m().defining_op(var) else { return Some(None) };
    let kind = rw.m().name(def);
    let (recipe_kind, recipe_of) = match kind {
        "acc.private" => ("acc.private.recipe", "private"),
        "acc.firstprivate" => ("acc.firstprivate.recipe", "firstprivate"),
        "acc.reduction" => ("acc.reduction.recipe", "reduction"),
        _ => return Some(None),
    };
    let (orig, bounds) = data_operands(rw, def)?;
    let recipe = text_attr(rw, def, "recipe").and_then(|name| declaration(rw, op, &name, &[recipe_kind]));
    let mut args = vec![orig];
    args.extend(bounds.iter().copied());
    let params_of = |rw: &Rewriter<'_, '_>, r: RegionId| rw.blocks_of(r).first().map_or(0, |&b| rw.block_args(b).len());
    let init_args = |rw: &Rewriter<'_, '_>, r: RegionId, args: &[ValueId]| args[..params_of(rw, r).min(args.len())].to_vec();
    let fresh = match (recipe_of, recipe.and_then(|r| region_named(rw, r, "init").map(|i| (r, i)))) {
        (_, Some((decl, init))) => {
            let a = init_args(rw, init, &args);
            let out = inline_copy(rw, init, op, &a)?;
            let fresh = *out.first()?;
            if recipe_of == "firstprivate" {
                if let Some(copy) = region_named(rw, decl, "copy") {
                    let mut both = vec![orig, fresh];
                    both.extend(bounds.iter().copied());
                    let a = both[..params_of(rw, copy).min(both.len())].to_vec();
                    inline_copy(rw, copy, op, &a)?;
                }
            }
            if recipe_of == "reduction" {
                let Some(combiner) = region_named(rw, decl, "combiner") else { return Some(None) };
                sharing.post.push(Post::CombineRecipe { combiner, var: orig, private: fresh, bounds: bounds.clone() });
            }
            if let Some(destroy) = region_named(rw, decl, "destroy") {
                let mut all = vec![orig, fresh];
                all.extend(out.iter().skip(1).copied());
                all.extend(bounds.iter().copied());
                let a = all[..params_of(rw, destroy).min(all.len())].to_vec();
                sharing.post.push(Post::Run { region: destroy, args: a });
            }
            fresh
        }
        // no recipe: a private copy is storage of the type of the variable (a reduction without one works in the variable)
        ("private", None) | ("firstprivate", None) => {
            let Some(fresh) = fresh_like(rw, op, orig, None) else { return Some(None) };
            if recipe_of == "firstprivate" {
                copy_value(rw, op, orig, fresh, None)?;
            }
            fresh
        }
        _ => return Some(None),
    };
    Some(Some(fresh))
}

/// Runs what is left to do after the construct, before `op` (which is about to go).
pub(super) fn finish(rw: &mut Rewriter<'_, '_>, op: OpId, sharing: Sharing) -> Option<()> {
    for post in sharing.post.into_iter().rev() {
        match post {
            Post::CopyBack { private, var, declared } => copy_value(rw, op, private, var, declared)?,
            Post::Combine { combiner, var, private, elem } => {
                let a = load_value(rw, op, var, elem);
                let b = load_value(rw, op, private, elem);
                let combined = *inline_copy(rw, combiner, op, &[a, b])?.first()?;
                store_value(rw, op, combined, var);
            }
            Post::CombineRecipe { combiner, var, private, bounds } => {
                let mut args = vec![var, private];
                args.extend(bounds);
                let n = rw.blocks_of(combiner).first().map_or(0, |&b| rw.block_args(b).len());
                let combined = *inline_copy(rw, combiner, op, &args[..n.min(args.len())])?.first()?;
                if combined != var {
                    copy_value(rw, op, combined, var, None)?;
                }
            }
            Post::Run { region, args } => {
                inline_copy(rw, region, op, &args)?;
            }
        }
    }
    Some(())
}

/// A data clause op of `acc` that a construct is still to take its recipe from: it stays until that construct is lowered.
pub(super) fn awaits_construct(rw: &Rewriter<'_, '_>, op: OpId) -> bool {
    if !matches!(rw.m().name(op), "acc.private" | "acc.firstprivate" | "acc.reduction") {
        return false;
    }
    let Some(&result) = rw.results(op).first() else { return false };
    rw.user_ops(result).into_iter().any(|user| {
        let operands: Vec<ValueId> = rw.module().op(user).operands.iter().map(|u| u.value).collect();
        items(rw, user).iter().zip(operands).any(|(i, v)| v == result && matches!(i.clause.as_str(), "private" | "firstprivate" | "reduction"))
    })
}
