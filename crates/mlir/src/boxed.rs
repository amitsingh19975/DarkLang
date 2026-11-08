//! The JIT's side of the boxed entry (see `dark_lang_dil::vm::boxed`): for each function `f` it compiles, a wrapper
//!
//! ```text
//! func.func @f$boxed(%args: !llvm.ptr, %ret: !llvm.ptr) {
//!   %a0 = load i128 %args[0] ; convert to the type of the first parameter
//!   ...
//!   %r = func.call @f(%a0, ...)
//!   store (convert %r to i128) -> %ret
//! }
//! ```
//!
//! which is what the function's entry cell is patched to. Every slot is read and written as a whole `i128`, so a slot never has stale high bits:
//! an integer or float narrower than 128 bits is truncated out of it and zero extended back, a float goes through a bitcast, a pointer through
//! `inttoptr`/`ptrtoint`. The function itself keeps whatever convention MLIR gives it; only this wrapper is the shared one.

use dark_lang_dil::vm::ffi::Kind;
use melior::{
    Context,
    dialect::llvm::r#type as llvm_type,
    ir::{
        Attribute, Block, BlockLike, BlockRef, Identifier, Location, Region, RegionLike, Type, TypeLike, Value,
        attribute::{DenseI32ArrayAttribute, FlatSymbolRefAttribute, IntegerAttribute, StringAttribute, TypeAttribute},
        operation::OperationBuilder,
        r#type::{FunctionType, IntegerType},
    },
};

struct Emitter<'c, 'b> {
    ctx: &'c Context,
    block: &'b Block<'c>,
    location: Location<'c>,
}

impl<'c, 'b> Emitter<'c, 'b> {
    fn int(&self, bits: u32) -> Type<'c> {
        IntegerType::new(self.ctx, bits).into()
    }

    fn i64_attr(&self, n: i64) -> Attribute<'c> {
        IntegerAttribute::new(self.int(64), n).into()
    }

    /// Appends an op; returns its first result (if it has one).
    fn op(&self, name: &str, operands: &[Value<'c, 'b>], results: &[Type<'c>], attrs: Vec<(&str, Attribute<'c>)>) -> Result<Option<Value<'c, 'b>>, String> {
        let attrs: Vec<(Identifier<'c>, Attribute<'c>)> = attrs.into_iter().map(|(n, a)| (Identifier::new(self.ctx, n), a)).collect();
        let op = OperationBuilder::new(name, self.location).add_attributes(&attrs).add_operands(operands).add_results(results).build().map_err(|e| format!("{name}: {e}"))?;
        let appended = self.block.append_operation(op);
        Ok(if results.is_empty() { None } else { Some(appended.result(0).map_err(|e| format!("{name}: {e}"))?.into()) })
    }

    /// The address of slot `i` of the array at `base` (slots are 16 bytes: the stride of an `i128`).
    fn slot(&self, base: Value<'c, 'b>, i: i64) -> Result<Value<'c, 'b>, String> {
        let ptr: Type = llvm_type::pointer(self.ctx, 0);
        self.value("llvm.getelementptr", &[base], ptr, vec![("elem_type", TypeAttribute::new(self.int(128)).into()), ("rawConstantIndices", DenseI32ArrayAttribute::new(self.ctx, &[i as i32]).into())])
    }

    fn value(&self, name: &str, operands: &[Value<'c, 'b>], result: Type<'c>, attrs: Vec<(&str, Attribute<'c>)>) -> Result<Value<'c, 'b>, String> {
        self.op(name, operands, &[result], attrs)?.ok_or_else(|| format!("{name} has no result"))
    }
}

fn float_type<'c>(ctx: &'c Context, kind: Kind) -> Type<'c> {
    match kind {
        Kind::F16 => Type::float16(ctx),
        Kind::BF16 => Type::bfloat16(ctx),
        Kind::F32 => Type::float32(ctx),
        _ => Type::float64(ctx),
    }
}

/// The bits of a float or integer kind (`ptr` is 64).
fn bits(kind: Kind) -> u32 {
    match kind {
        Kind::Int { bits, .. } => bits,
        Kind::F16 | Kind::BF16 => 16,
        Kind::F32 => 32,
        Kind::F64 | Kind::Ptr => 64,
        Kind::Void => 0,
    }
}

/// Adds `@{name}$boxed` for the function `name` with these parameter and result kinds, and the MLIR types the function itself has.
pub(crate) fn add_wrapper<'c>(ctx: &'c Context, module_body: &BlockRef<'c, '_>, name: &str, params: &[(Kind, Type<'c>)], ret: Option<(Kind, Type<'c>)>) -> Result<(), String> {
    let location = Location::unknown(ctx);
    let ptr: Type = llvm_type::pointer(ctx, 0);
    let body = Block::new(&[(ptr, location), (ptr, location)]);
    {
        let e = Emitter { ctx, block: &body, location };
        let args: Value = body.argument(0).map_err(|e| e.to_string())?.into();
        let out: Value = body.argument(1).map_err(|e| e.to_string())?.into();
        let i128t = e.int(128);
        let mut values = Vec::new();
        for (i, (kind, ty)) in params.iter().enumerate() {
            let address = e.slot(args, i as i64)?;
            let raw = e.value("llvm.load", &[address], i128t, vec![("alignment", e.i64_attr(16))])?;
            let n = bits(*kind);
            let value = match kind {
                Kind::Int { bits: 128, .. } => raw,
                Kind::Int { .. } => {
                    let narrow = e.value("llvm.trunc", &[raw], e.int(n), vec![])?;
                    if ty.is_index() { e.value("arith.index_cast", &[narrow], *ty, vec![])? } else { narrow }
                }
                Kind::F16 | Kind::BF16 | Kind::F32 | Kind::F64 => {
                    let narrow = e.value("llvm.trunc", &[raw], e.int(n), vec![])?;
                    e.value("llvm.bitcast", &[narrow], float_type(ctx, *kind), vec![])?
                }
                Kind::Ptr => {
                    let narrow = e.value("llvm.trunc", &[raw], e.int(64), vec![])?;
                    e.value("llvm.inttoptr", &[narrow], ptr, vec![])?
                }
                Kind::Void => return Err("a void parameter".into()),
            };
            values.push(value);
        }
        let results: Vec<Type> = ret.iter().map(|(_, t)| *t).collect();
        let call = e.op("func.call", &values, &results, vec![("callee", FlatSymbolRefAttribute::new(ctx, name).into())])?;
        if let (Some((kind, ty)), Some(result)) = (ret, call) {
            let bits_value = match kind {
                Kind::Int { bits: 128, .. } => result,
                Kind::Int { .. } => {
                    let int = if ty.is_index() { e.value("arith.index_cast", &[result], e.int(64), vec![])? } else { result };
                    e.value("llvm.zext", &[int], i128t, vec![])?
                }
                Kind::F16 | Kind::BF16 | Kind::F32 | Kind::F64 => {
                    let int = e.value("llvm.bitcast", &[result], e.int(bits(kind)), vec![])?;
                    e.value("llvm.zext", &[int], i128t, vec![])?
                }
                Kind::Ptr => {
                    let int = e.value("llvm.ptrtoint", &[result], e.int(64), vec![])?;
                    e.value("llvm.zext", &[int], i128t, vec![])?
                }
                Kind::Void => return Err("a void result".into()),
            };
            let target = e.slot(out, 0)?;
            e.op("llvm.store", &[bits_value, target], &[], vec![("alignment", e.i64_attr(16))])?;
        }
        e.op("func.return", &[], &[], vec![])?;
    }
    let region = Region::new();
    region.append_block(body);
    let function_type = FunctionType::new(ctx, &[ptr, ptr], &[]);
    let function = OperationBuilder::new("func.func", location)
        .add_attributes(&[
            (Identifier::new(ctx, "sym_name"), StringAttribute::new(ctx, &format!("{name}$boxed")).into()),
            (Identifier::new(ctx, "function_type"), TypeAttribute::new(function_type.into()).into()),
        ])
        .add_regions([region])
        .build()
        .map_err(|e| format!("{name}$boxed: {e}"))?;
    module_body.append_operation(function);
    Ok(())
}
