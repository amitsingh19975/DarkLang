//! The guard of a speculation: a function `f` that checks the arguments the runtime saw never change and calls `f$spec` (built with them as constants) when
//! they are what was seen, and `f$gen` (the function as written) when not.
//!
//! ```text
//! func.func @f(%a: i64, %b: i64) -> i64 {
//!   %c = arith.constant 8 : i64      %ok = arith.cmpi eq, %a, %c : i64
//!   cf.cond_br %ok, ^spec, ^gen
//! ^spec: %r = func.call @f$spec(%a, %b)   func.return %r
//! ^gen:  %r = func.call @f$gen(%a, %b)    func.return %r
//! }
//! ```

use melior::{
    Context,
    dialect::llvm::r#type as llvm_type,
    ir::{
        Attribute, Block, BlockLike, BlockRef, Identifier, Location, Region, RegionLike, Type,
        Value,
        attribute::{DenseI32ArrayAttribute, FlatSymbolRefAttribute, IntegerAttribute},
        operation::OperationBuilder,
        r#type::{FunctionType, IntegerType},
    },
};

/// Adds the guard `name` to the module body.
pub(crate) fn add_guard<'c>(
    ctx: &'c Context,
    module_body: &BlockRef<'c, '_>,
    name: &str,
    generic: &str,
    specialized: &str,
    line: usize,
    inputs: &[Type<'c>],
    outputs: &[Type<'c>],
    checks: &[(usize, i64)],
    dims: &[(usize, usize, i64)],
    counters: usize,
) -> Result<(), String> {
    let location = Location::new(ctx, &crate::build::source_name(), line.max(1), 1);
    let typed: Vec<(Type<'c>, Location<'c>)> = inputs.iter().map(|t| (*t, location)).collect();
    let region = Region::new();
    let entry = region.append_block(Block::new(&typed));
    let spec_block = region.append_block(Block::new(&[]));
    let gen_block = region.append_block(Block::new(&[]));

    let args: Vec<Value<'c, '_>> = (0..inputs.len())
        .map(|i| entry.argument(i).map(Value::from).map_err(|e| e.to_string()))
        .collect::<Result<_, _>>()?;
    let bool_type: Type<'c> = IntegerType::new(ctx, 1).into();
    let mut ok: Option<Value<'c, '_>> = None;
    for &(at, value) in checks {
        let ty = *inputs.get(at).ok_or("a speculated parameter that is not there")?;
        let constant = op(
            ctx,
            location,
            &entry,
            "arith.constant",
            &[],
            &[ty],
            vec![("value", IntegerAttribute::new(ty, value).into())],
        )?
        .ok_or("no constant")?;
        let same = op(
            ctx,
            location,
            &entry,
            "arith.cmpi",
            &[args[at], constant],
            &[bool_type],
            // (`eq`)
            vec![(
                "predicate",
                IntegerAttribute::new(IntegerType::new(ctx, 64).into(), 0).into(),
            )],
        )?
        .ok_or("no comparison")?;
        ok = Some(match ok {
            None => same,
            Some(before) => op(ctx, location, &entry, "arith.andi", &[before, same], &[bool_type], vec![])?
                .ok_or("no and")?,
        });
    }
    // the size of a memref parameter: `memref.dim %m, k`
    let index: Type<'c> = Type::index(ctx);
    for &(at, k, value) in dims {
        let position = constant(ctx, location, &entry, index, k as i64)?;
        let size = op(
            ctx,
            location,
            &entry,
            "memref.dim",
            &[args[at], position],
            &[index],
            vec![],
        )?
        .ok_or("no size")?;
        let wanted = constant(ctx, location, &entry, index, value)?;
        let same = op(
            ctx,
            location,
            &entry,
            "arith.cmpi",
            &[size, wanted],
            &[bool_type],
            vec![(
                "predicate",
                IntegerAttribute::new(IntegerType::new(ctx, 64).into(), 0).into(),
            )],
        )?
        .ok_or("no comparison")?;
        ok = Some(match ok {
            None => same,
            Some(before) => op(ctx, location, &entry, "arith.andi", &[before, same], &[bool_type], vec![])?
                .ok_or("no and")?,
        });
    }
    let ok = ok.ok_or("a speculation about nothing")?;
    let built = OperationBuilder::new("cf.cond_br", location)
        .add_operands(&[ok])
        .add_successors(&[&*spec_block, &*gen_block])
        .add_attributes(&[(
            Identifier::new(ctx, "operandSegmentSizes"),
            DenseI32ArrayAttribute::new(ctx, &[1, 0, 0]).into(),
        )])
        .build()
        .map_err(|e| format!("cf.cond_br: {e}"))?;
    entry.append_operation(built);

    for (slot, (block, callee)) in [(&spec_block, specialized), (&gen_block, generic)]
        .into_iter()
        .enumerate()
    {
        if counters != 0 {
            bump(ctx, location, block, counters + 8 * slot)?;
        }
        let call = OperationBuilder::new("func.call", location)
            .add_attributes(&[(
                Identifier::new(ctx, "callee"),
                FlatSymbolRefAttribute::new(ctx, callee).into(),
            )])
            .add_operands(&args)
            .add_results(outputs)
            .build()
            .map_err(|e| format!("func.call: {e}"))?;
        let call = block.append_operation(call);
        let results: Vec<Value<'c, '_>> = (0..outputs.len())
            .map(|i| call.result(i).map(Value::from).map_err(|e| e.to_string()))
            .collect::<Result<_, _>>()?;
        let ret = OperationBuilder::new("func.return", location)
            .add_operands(&results)
            .build()
            .map_err(|e| format!("func.return: {e}"))?;
        block.append_operation(ret);
    }

    let function = crate::boxed::function(
        ctx,
        location,
        name,
        FunctionType::new(ctx, inputs, outputs),
        region,
    )?;
    module_body.append_operation(function);
    Ok(())
}

/// Appends an op to `block`; returns its first result (if it has one).
fn op<'c, 'b>(
    ctx: &'c Context,
    location: Location<'c>,
    block: &BlockRef<'c, 'b>,
    name: &str,
    operands: &[Value<'c, 'b>],
    results: &[Type<'c>],
    attrs: Vec<(&str, Attribute<'c>)>,
) -> Result<Option<Value<'c, 'b>>, String> {
    let attrs: Vec<(Identifier<'c>, Attribute<'c>)> = attrs
        .into_iter()
        .map(|(n, a)| (Identifier::new(ctx, n), a))
        .collect();
    let built = OperationBuilder::new(name, location)
        .add_attributes(&attrs)
        .add_operands(operands)
        .add_results(results)
        .build()
        .map_err(|e| format!("{name}: {e}"))?;
    let appended = block.append_operation(built);
    Ok(if results.is_empty() {
        None
    } else {
        Some(appended.result(0).map_err(|e| e.to_string())?.into())
    })
}

/// Appends `arith.constant value : ty` to `block`.
pub(crate) fn constant<'c, 'b>(
    ctx: &'c Context,
    location: Location<'c>,
    block: &BlockRef<'c, 'b>,
    ty: Type<'c>,
    value: i64,
) -> Result<Value<'c, 'b>, String> {
    op(
        ctx,
        location,
        block,
        "arith.constant",
        &[],
        &[ty],
        vec![("value", IntegerAttribute::new(ty, value).into())],
    )?
    .ok_or_else(|| "no constant".to_owned())
}

/// The results of the `memref.dim`s of the function `func` that read a size the runtime saw as one value: `(parameter, dimension, size)` of its entry
/// block's arguments, with the dimension a constant.
pub(crate) fn known_sizes(
    ctx: &dark_lang_dil::parser::ir::context::Context,
    module: &dark_lang_dil::parser::ir::module::Module,
    func: dark_lang_dil::parser::ir::ids::OpId,
    dims: &[(usize, usize, i64)],
) -> Vec<(dark_lang_dil::parser::ir::ids::ValueId, i64)> {
    use dark_lang_dil::parser::ir::{mlir::ir_attr, value::ValueDef};
    let mut found = Vec::new();
    if dims.is_empty() {
        return found;
    }
    let Some(&region) = module.op(func).regions.first() else {
        return found;
    };
    let Some(&entry) = module.region(region).blocks.first() else {
        return found;
    };
    let params = module.block(entry).args.to_vec();
    // (every block of the function: the size is the same wherever it is read)
    for &block in &module.region(region).blocks {
        for op in module.block_ops(block) {
            if module.get_string(module.op(op).name) != "memref.dim" {
                continue;
            }
            let operands = &module.op(op).operands;
            let (Some(base), Some(position)) = (operands.first(), operands.get(1)) else {
                continue;
            };
            let Some(param) = params.iter().position(|p| *p == base.value) else {
                continue;
            };
            // the dimension is a constant
            let ValueDef::OpResult { op: def } = module.value(position.value).def else {
                continue;
            };
            if module.get_string(module.op(def).name) != "arith.constant" {
                continue;
            }
            let Some(k) = ir_attr(ctx, module, def, "value").and_then(|a| a.as_int(ctx, module))
            else {
                continue;
            };
            if let Some(&(_, _, size)) = dims
                .iter()
                .find(|(p, d, _)| *p == param && *d as i64 == k)
            {
                if let Some((result, _)) = module.op(op).results.first() {
                    found.push((*result, size));
                }
            }
        }
    }
    found
}

/// Adds one to the 64 bit counter at `address` (not atomically: the counts say how a bet is doing, they need not be exact).
fn bump<'c>(
    ctx: &'c Context,
    location: Location<'c>,
    block: &BlockRef<'c, '_>,
    address: usize,
) -> Result<(), String> {
    let i64t: Type<'c> = IntegerType::new(ctx, 64).into();
    let at = constant(ctx, location, block, i64t, address as i64)?;
    let ptr = op(
        ctx,
        location,
        block,
        "llvm.inttoptr",
        &[at],
        &[llvm_type::pointer(ctx, 0)],
        vec![],
    )?
    .ok_or("no pointer")?;
    let alignment = || -> Attribute<'c> { IntegerAttribute::new(i64t, 8).into() };
    let before = op(ctx, location, block, "llvm.load", &[ptr], &[i64t], vec![("alignment", alignment())])?
        .ok_or("no load")?;
    let one = constant(ctx, location, block, i64t, 1)?;
    let after = op(ctx, location, block, "arith.addi", &[before, one], &[i64t], vec![])?
        .ok_or("no sum")?;
    op(ctx, location, block, "llvm.store", &[after, ptr], &[], vec![("alignment", alignment())])?;
    Ok(())
}
