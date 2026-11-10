//! `sroa`: a struct that is only taken apart becomes its fields.
//!
//! ```text
//! %s = struct.make %a, %b          %x = struct.extract %s, x     =>  %x is %a
//! %t = struct.insert %v into %s, y %x = struct.extract %t, x     =>  %x = struct.extract %s, x
//!
//! ^head(%s: struct<x: i32, y: i32>):              ^head(%x: i32):
//!   %x = struct.extract %s, x               =>      …
//!   cf.br ^head(%next)                              %nx = struct.extract %next, x
//!                                                   cf.br ^head(%nx)
//! ```
//!
//! The patterns (`add_patterns`) run in `simplify`: they forward a field through `make` and
//! `insert`. The pass splits a block argument of struct type whose every use is a `struct.extract`
//! into one argument for each field used, and each branch into the block passes the fields
//! (extracted from what it passed, which the patterns then forward). That is what makes a
//! descriptor carried around a loop disappear. Unions are never split: their fields share
//! storage. A function's own parameters stay: they are its signature.

use crate::parser::{
    ir::{
        attr::AttrValue,
        context::Context,
        ids::{AttrId, BlockId, OpId, RegionId, TypeId, ValueId},
        loc::TokenSpanIndex,
        module::Module,
        op::RegionKind,
        types::{AggKind, Type},
        walk::ops_under,
    },
    pass::{Effect, Pass, PassCx, PassResult, ShardFactory, UseIndex, UseSlot},
    rewrite::{OpSpec, PatternSet, Rewriter},
};

/// Forwards a field through the `struct.make` and `struct.insert` that made the struct.
pub fn add_patterns(patterns: &mut PatternSet) {
    // a struct's fields, and an array's elements (named by position)
    for (extract, make, insert) in [
        ("struct.extract", "struct.make", "struct.insert"),
        ("array.extract", "array.make", "array.insert"),
    ] {
        patterns
            .on(extract)
            .named("extract-of-make")
            .run(move |rw, op| {
                let [s] = rw.operands::<1>(op)?;
                let made = rw.m().defined_by(s, make)?;
                let name = field_of(rw, op)?;
                let at = rw
                    .ctx()
                    .get_type(rw.module().value(s).ty)?
                    .field_index(rw.module(), &name)?;
                let value = rw.m().operand(made, at)?;
                rw.replace(op, &[value])
            });
        patterns
            .on(extract)
            .named("extract-of-insert")
            .run(move |rw, op| {
                let [t] = rw.operands::<1>(op)?;
                let inserted = rw.m().defined_by(t, insert)?;
                let [value, s] = rw.operands::<2>(inserted)?;
                if field_of(rw, inserted)? == field_of(rw, op)? {
                    return rw.replace(op, &[value]);
                }
                // another field: read it from before the insert
                let attr = rw.m().attr(op, "field")?.clone();
                let attr = rw.ctx().intern_attr(attr);
                let ty = rw.module().value(rw.results(op)[0]).ty;
                let made = rw.create_before(
                    op,
                    OpSpec::new(extract)
                        .operand(s)
                        .result(ty)
                        .attr("field", attr),
                );
                let read = rw.results(made)[0];
                rw.replace(op, &[read])
            });
    }
    // every field of what was just made
    patterns
        .on("struct.unpack")
        .named("unpack-of-make")
        .run(|rw, op| {
            let [s] = rw.operands::<1>(op)?;
            let made = rw.m().defined_by(s, "struct.make")?;
            let values: Vec<ValueId> = rw
                .module()
                .op(made)
                .operands
                .iter()
                .map(|u| u.value)
                .collect();
            if values.len() != rw.results(op).len() {
                return None;
            }
            rw.replace(op, &values)
        });
}

/// The op that reads a part of a value of this type: a struct's field or an array's element.
fn extract_name(ty: &Type) -> Option<&'static str> {
    match ty {
        Type::Aggregate {
            kind: AggKind::Struct,
            ..
        } => Some("struct.extract"),
        Type::Array { .. } => Some("array.extract"),
        _ => None,
    }
}

/// The type of the part of `ty` called `name`.
fn field_type(module: &Module, ty: &Type, name: &str) -> Option<TypeId> {
    match ty {
        Type::Array { elem, len } => name
            .parse::<u64>()
            .ok()
            .filter(|i| len.value().is_none_or(|n| *i < n))
            .map(|_| *elem),
        Type::Aggregate { fields, .. } => fields
            .iter()
            .find(|f| module.get_string(f.name) == name)
            .map(|f| f.ty),
        _ => None,
    }
}

/// The field a `struct.extract` or `struct.insert` names.
fn field_of(rw: &Rewriter<'_, '_>, op: OpId) -> Option<String> {
    match rw.m().attr(op, "field")? {
        AttrValue::Str(id, _) => Some(rw.module().get_string(*id).to_owned()),
        _ => None,
    }
}

#[derive(Clone, Copy, Default)]
pub struct SroaPass;

impl Pass for SroaPass {
    fn name(&self) -> &'static str {
        "sroa"
    }

    fn effect(&self) -> Effect {
        Effect::Mutates
    }

    fn shard_factory(&mut self, _module: &Module) -> Option<ShardFactory> {
        Some(std::sync::Arc::new(|| Box::new(SroaPass)))
    }

    fn run(&mut self, cx: &mut PassCx<'_>, target: OpId) -> PassResult {
        // most programs pass no struct between blocks: look before making an editor
        let (module, ctx) = (cx.module(), cx.ctx());
        let regions = regions_under(module, target);
        if !regions
            .iter()
            .any(|&r| !candidates(module, ctx, r).is_empty())
        {
            return Ok(());
        }
        let ctx = cx.ctx_shared();
        let mut editor = cx.edit()?;
        let mut split = 0u64;
        for region in regions {
            // each split changes the arguments, so look again until none is left
            loop {
                let found = candidates(editor.module(), ctx, region)
                    .into_iter()
                    .find_map(|(block, index)| {
                        plan(editor.module(), ctx, editor.uses(), block, index)
                    });
                let Some(plan) = found else { break };
                apply(&mut editor, ctx, plan);
                split += 1;
            }
        }
        cx.stat("split", split);
        Ok(())
    }
}

fn regions_under(module: &Module, target: OpId) -> Vec<RegionId> {
    ops_under(module, target)
        .into_iter()
        .flat_map(|op| module.op(op).regions.iter().copied().collect::<Vec<_>>())
        .filter(|&r| {
            matches!(
                module.region(r).kind,
                RegionKind::SsaCfg | RegionKind::Callable
            )
        })
        .collect()
}

/// The arguments of struct type of the blocks of `region` that are not the first.
fn candidates(module: &Module, ctx: &Context, region: RegionId) -> Vec<(BlockId, usize)> {
    let mut out = Vec::new();
    for &block in module.region(region).blocks.iter().skip(1) {
        for (i, &arg) in module.block(block).args.iter().enumerate() {
            if matches!(
                ctx.get_type(module.value(arg).ty),
                Some(Type::Aggregate {
                    kind: AggKind::Struct,
                    ..
                } | Type::Array { .. })
            ) {
                out.push((block, i));
            }
        }
    }
    out
}

struct Plan {
    block: BlockId,
    index: usize,
    arg: ValueId,
    /// The `struct.extract`s (or `array.extract`s) that read it.
    extracts: Vec<OpId>,
    /// Which of the two they are.
    extract_op: &'static str,
    /// Each field read: its name and type, in order of first use.
    fields: Vec<(String, TypeId)>,
    /// The branches into the block: the op and which of its successors.
    branches: Vec<(OpId, usize)>,
}

/// How to split argument `index` of `block`, when every use is an extract (or the argument handed
/// to the block again, by a branch that loops).
fn plan(
    module: &Module,
    ctx: &Context,
    uses: &UseIndex,
    block: BlockId,
    index: usize,
) -> Option<Plan> {
    let arg = module.block(block).args[index];
    let arg_ty = ctx.get_type(module.value(arg).ty)?;
    let extract_op = extract_name(arg_ty)?;
    let mut extracts = Vec::new();
    let mut fields: Vec<(String, TypeId)> = Vec::new();
    for site in uses.uses_of(arg) {
        match site.slot {
            UseSlot::Operand(0) if module.get_string(module.op(site.op).name) == extract_op =>
            {
                let AttrValue::Str(name, _) =
                    ctx.get_attr(module.op(site.op).attrs)
                        .and_then(|a| match a {
                            AttrValue::Dict(items, _) => {
                                let key = module.attr_key("field");
                                items
                                    .iter()
                                    .find(|(k, _)| *k == key)
                                    .and_then(|(_, v)| ctx.get_attr(*v))
                            }
                            _ => None,
                        })?
                else {
                    return None;
                };
                let name = module.get_string(*name).to_owned();
                if !fields.iter().any(|(n, _)| *n == name) {
                    fields.push((name.clone(), field_type(module, arg_ty, &name)?));
                }
                extracts.push(site.op);
            }
            // handed back to this block by a branch that loops: it passes the fields instead
            UseSlot::Successor { succ, arg: at }
                if module.op(site.op).successors[succ as usize].block == block
                    && at as usize == index => {}
            _ => return None,
        }
    }
    let region = module.block(block).parent;
    let mut branches = Vec::new();
    for &b in &module.region(region).blocks {
        let tail = module.block_tail(b);
        if !tail.is_valid() {
            continue;
        }
        for (i, succ) in module.op(tail).successors.iter().enumerate() {
            if succ.block == block {
                branches.push((tail, i));
            }
        }
    }
    // an unreachable block has nothing to take the fields from
    if branches.is_empty() {
        return None;
    }
    Some(Plan {
        block,
        index,
        arg,
        extracts,
        extract_op,
        fields,
        branches,
    })
}

fn apply(editor: &mut crate::parser::pass::Editor<'_>, ctx: &Context, plan: Plan) {
    let Plan {
        block,
        index,
        arg,
        extracts,
        extract_op,
        fields,
        branches,
    } = plan;
    let attrs: Vec<AttrId> = fields
        .iter()
        .map(|(name, _)| {
            let id = editor.module().intern_string(name);
            ctx.intern_attr(AttrValue::Str(id, TokenSpanIndex::INVALID))
        })
        .collect();
    let new_args: Vec<ValueId> = fields
        .iter()
        .map(|(_, ty)| editor.add_block_arg(block, *ty))
        .collect();
    for &(branch, succ) in &branches {
        let incoming = editor.module().op(branch).successors[succ].args[index].value;
        for (k, (_, ty)) in fields.iter().enumerate() {
            let value = if incoming == arg {
                new_args[k]
            } else {
                let made = editor.create_op_before(
                    ctx,
                    branch,
                    extract_op,
                    &[incoming],
                    &[*ty],
                    &[("field", attrs[k])],
                );
                editor.module().op(made).results[0].0
            };
            editor.append_successor_arg(branch, succ, value);
        }
    }
    for extract in extracts {
        let result = editor.module().op(extract).results[0].0;
        let name = match ctx.get_attr(editor.module().op(extract).attrs) {
            Some(AttrValue::Dict(items, _)) => {
                let key = editor.module().attr_key("field");
                items
                    .iter()
                    .find(|(k, _)| *k == key)
                    .and_then(|(_, v)| ctx.get_attr(*v))
                    .and_then(|a| match a {
                        AttrValue::Str(id, _) => Some(editor.module().get_string(*id).to_owned()),
                        _ => None,
                    })
            }
            _ => None,
        };
        let k = fields
            .iter()
            .position(|(n, _)| Some(n) == name.as_ref())
            .expect("planned from this extract");
        editor.replace_all_uses(result, new_args[k]);
        editor.erase_op(extract);
    }
    editor.remove_block_arg(block, index, &branches);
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

    const S: &str = "struct<a: i32, b: i32>";

    fn after(src: &str, passes: &str) -> String {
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
        assert!(ok, "{}\n{text}", capture.take());
        text
    }

    #[test]
    fn a_field_is_forwarded_through_make_and_insert() {
        let src = format!(
            "func.func @f(%x: i32, %y: i32, %z: i32) -> i32 {{\n %s = struct.make %x, %y : {S}\n \
            %t = struct.insert %z into %s, a : {S}\n %a = struct.extract %t, a : {S}\n %b = struct.extract %t, b : {S}\n \
            %r = arith.addi %a, %b : i32\n func.return %r : i32\n}}"
        );
        let text = after(&src, "simplify, verify-structure, verify-types");
        assert!(!text.contains("struct."), "{text}");
        assert!(text.contains("arith.addi %z, %y"), "{text}");
    }

    const LOOP: &str = "func.func @f(%n: i32) -> i32 {\n %z = arith.constant 0 : i32\n %s0 = struct.make %z, %z : struct<a: i32, b: i32>\n \
        cf.br ^head(%s0 : struct<a: i32, b: i32>)\n^head(%s: struct<a: i32, b: i32>):\n %a = struct.extract %s, a : struct<a: i32, b: i32>\n \
        %go = arith.cmpi slt, %a, %n : i32\n cf.cond_br %go, ^body, ^done\n^body:\n %one = arith.constant 1 : i32\n \
        %a2 = arith.addi %a, %one : i32\n %s1 = struct.make %a2, %z : struct<a: i32, b: i32>\n cf.br ^head(%s1 : struct<a: i32, b: i32>)\n\
        ^done:\n func.return %a : i32\n}";

    #[test]
    fn a_struct_carried_around_a_loop_becomes_its_used_fields() {
        let text = after(LOOP, "sroa, simplify, verify-structure, verify-types");
        assert!(!text.contains("struct."), "{text}");
        // one argument of i32 for the field that is read; `b` is never carried
        assert!(text.contains("^head(%a"), "{text}");
    }

    #[test]
    fn an_element_is_forwarded_through_array_make_and_insert() {
        let src = "func.func @f(%x: i32, %y: i32, %z: i32) -> i32 {\n %s = array.make %x, %y : array<2xi32>\n \
            %t = array.insert %z into %s, 0 : array<2xi32>\n %a = array.extract %t, 0 : array<2xi32>\n %b = array.extract %t, 1 : array<2xi32>\n \
            %r = arith.addi %a, %b : i32\n func.return %r : i32\n}";
        let text = after(src, "simplify, verify-structure, verify-types");
        assert!(!text.contains("array."), "{text}");
        assert!(text.contains("arith.addi %z, %y"), "{text}");
    }

    #[test]
    fn an_array_carried_around_a_loop_becomes_its_used_elements() {
        let src = "func.func @f(%n: i32) -> i32 {\n %z = arith.constant 0 : i32\n %s0 = array.make %z, %z : array<2xi32>\n \
            cf.br ^head(%s0 : array<2xi32>)\n^head(%s: array<2xi32>):\n %a = array.extract %s, 1 : array<2xi32>\n \
            %go = arith.cmpi slt, %a, %n : i32\n cf.cond_br %go, ^body, ^done\n^body:\n %one = arith.constant 1 : i32\n \
            %a2 = arith.addi %a, %one : i32\n %s1 = array.make %z, %a2 : array<2xi32>\n cf.br ^head(%s1 : array<2xi32>)\n\
            ^done:\n func.return %a : i32\n}";
        let text = after(src, "sroa, simplify, verify-structure, verify-types");
        assert!(!text.contains("array."), "{text}");
    }

    #[test]
    fn a_struct_that_is_passed_on_whole_stays() {
        let src = "func.func private @take(struct<a: i32, b: i32>)\n\
            func.func @f(%x: i32, %c: i1) {\n %s0 = struct.make %x, %x : struct<a: i32, b: i32>\n cf.br ^next(%s0 : struct<a: i32, b: i32>)\n\
            ^next(%s: struct<a: i32, b: i32>):\n func.call @take(%s) : (struct<a: i32, b: i32>) -> ()\n func.return\n}";
        let text = after(src, "sroa, simplify, verify-structure, verify-types");
        assert!(
            text.contains("^next(%s: struct<a: i32, b: i32>)") || text.contains("struct.make"),
            "{text}"
        );
    }

    #[test]
    fn a_union_is_never_split() {
        let src = "func.func @f(%x: i32) -> i32 {\n %u0 = union.make %x, i : union<i: i32, f: f32>\n cf.br ^next(%u0 : union<i: i32, f: f32>)\n\
            ^next(%u: union<i: i32, f: f32>):\n %v = union.extract %u, i : union<i: i32, f: f32>\n func.return %v : i32\n}";
        let text = after(src, "sroa, simplify, verify-structure, verify-types");
        assert!(text.contains("union."), "{text}");
    }
}
