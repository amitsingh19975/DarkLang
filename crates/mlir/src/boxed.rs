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
        Attribute, Block, BlockLike, BlockRef, Identifier, Location, Region, RegionLike, Type,
        TypeLike, Value,
        attribute::{
            ArrayAttribute, DenseI32ArrayAttribute, FlatSymbolRefAttribute, IntegerAttribute,
            StringAttribute, TypeAttribute,
        },
        operation::OperationBuilder,
        r#type::{FunctionType, IntegerType},
    },
};

use melior::ir::ValueLike as _;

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
    fn op(
        &self,
        name: &str,
        operands: &[Value<'c, 'b>],
        results: &[Type<'c>],
        attrs: Vec<(&str, Attribute<'c>)>,
    ) -> Result<Option<Value<'c, 'b>>, String> {
        let attrs: Vec<(Identifier<'c>, Attribute<'c>)> = attrs
            .into_iter()
            .map(|(n, a)| (Identifier::new(self.ctx, n), a))
            .collect();
        let op = OperationBuilder::new(name, self.location)
            .add_attributes(&attrs)
            .add_operands(operands)
            .add_results(results)
            .build()
            .map_err(|e| format!("{name}: {e}"))?;
        let appended = self.block.append_operation(op);
        Ok(if results.is_empty() {
            None
        } else {
            Some(
                appended
                    .result(0)
                    .map_err(|e| format!("{name}: {e}"))?
                    .into(),
            )
        })
    }

    /// The address of slot `i` of the array at `base` (slots are 16 bytes: the stride of an `i128`).
    fn slot(&self, base: Value<'c, 'b>, i: i64) -> Result<Value<'c, 'b>, String> {
        let ptr: Type = llvm_type::pointer(self.ctx, 0);
        self.value(
            "llvm.getelementptr",
            &[base],
            ptr,
            vec![
                ("elem_type", TypeAttribute::new(self.int(128)).into()),
                (
                    "rawConstantIndices",
                    DenseI32ArrayAttribute::new(self.ctx, &[i as i32]).into(),
                ),
            ],
        )
    }

    fn value(
        &self,
        name: &str,
        operands: &[Value<'c, 'b>],
        result: Type<'c>,
        attrs: Vec<(&str, Attribute<'c>)>,
    ) -> Result<Value<'c, 'b>, String> {
        self.op(name, operands, &[result], attrs)?
            .ok_or_else(|| format!("{name} has no result"))
    }
}

fn float_type<'c>(ctx: &'c Context, kind: Kind) -> Type<'c> {
    match kind {
        Kind::F80 => crate::build::float80(ctx),
        Kind::F128 => crate::build::float128(ctx),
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
        Kind::Narrow(k) => k.width(),
        // (a struct by value has no slot: the signatures of boxed entries are made with `Kind::of_scalar`)
        Kind::Memref { .. } | Kind::Vector { .. } | Kind::Struct(_) => 64,
        Kind::F32 => 32,
        Kind::F80 => 80,
        Kind::F128 | Kind::PpcF128 => 128,
        Kind::F64 | Kind::Ptr => 64,
        Kind::Void => 0,
    }
}

/// The element type and rank of a vector type.
fn vector_parts<'c>(ty: Type<'c>) -> (Type<'c>, i64) {
    // SAFETY: `ty` is a vector type (the signature said so)
    unsafe {
        (
            Type::from_raw(mlir_sys::mlirShapedTypeGetElementType(ty.to_raw())),
            mlir_sys::mlirShapedTypeGetRank(ty.to_raw()),
        )
    }
}

/// The one-dimensional vector of `lanes` lanes of `elem`; when `scalable`, `lanes` is what the machine's `vscale` makes of `lanes / vscale`.
fn flat_vector<'c>(elem: Type<'c>, lanes: u32, scalable: bool) -> Type<'c> {
    if scalable {
        let shape = [(lanes as usize / dark_lang_dil::vm::memory::vscale()) as i64];
        let flags = [true];
        // SAFETY: a plain constructor over a valid element type
        return unsafe {
            Type::from_raw(mlir_sys::mlirVectorTypeGetScalable(
                1,
                shape.as_ptr(),
                flags.as_ptr(),
                elem.to_raw(),
            ))
        };
    }
    let shape = [lanes as i64];
    // SAFETY: a plain constructor over a valid element type
    unsafe {
        Type::from_raw(mlir_sys::mlirVectorTypeGet(
            1,
            shape.as_ptr(),
            elem.to_raw(),
        ))
    }
}

/// Whether a vector type is scalable.
fn is_scalable(ty: Type<'_>) -> bool {
    // SAFETY: `ty` is a vector type
    unsafe { mlir_sys::mlirVectorTypeIsScalable(ty.to_raw()) }
}

/// Declares a helper of `dark_lang_dil::vm::emu` (`func.func private @__dark_f80_add(i128, i128) -> i128`): the module calls it, the JIT defines it
/// (`OrcJit::add_builtins`).
pub(crate) fn declare_helper<'c>(
    ctx: &'c Context,
    module_body: &BlockRef<'c, '_>,
    name: &str,
) -> Result<(), String> {
    use dark_lang_dil::vm::emu::{HelperType, signature};
    let (parameters, result) =
        signature(name).ok_or_else(|| format!("`{name}` is not a helper"))?;
    let location = Location::unknown(ctx);
    let of = |t: HelperType| -> Type<'c> {
        match t {
            HelperType::I128 => IntegerType::new(ctx, 128).into(),
            HelperType::I64 => IntegerType::new(ctx, 64).into(),
            HelperType::I32 => IntegerType::new(ctx, 32).into(),
            HelperType::F64 => Type::float64(ctx),
            HelperType::Ptr => llvm_type::pointer(ctx, 0),
            HelperType::Void => unreachable!("no value is void"),
        }
    };
    let inputs: Vec<Type> = parameters.iter().map(|t| of(*t)).collect();
    let results: Vec<Type> = if result == HelperType::Void {
        Vec::new()
    } else {
        vec![of(result)]
    };
    let function_type = FunctionType::new(ctx, &inputs, &results);
    let mut attributes = vec![
        (
            Identifier::new(ctx, "sym_name"),
            StringAttribute::new(ctx, name).into(),
        ),
        (
            Identifier::new(ctx, "function_type"),
            TypeAttribute::new(function_type.into()).into(),
        ),
        (
            Identifier::new(ctx, "sym_visibility"),
            StringAttribute::new(ctx, "private").into(),
        ),
    ];
    // what LLVM is told of the calls that end the program: they never come back, and are the rare path (so the code that leads to them is placed away from
    // the hot one, and nothing is kept in registers for after them)
    if dark_lang_dil::vm::emu::never_returns(name) {
        let hints: Vec<Attribute> = ["noreturn", "cold", "nounwind"]
            .iter()
            .map(|h| StringAttribute::new(ctx, h).into())
            .collect();
        attributes.push((
            Identifier::new(ctx, "passthrough"),
            ArrayAttribute::new(ctx, &hints).into(),
        ));
    }
    let function = OperationBuilder::new("func.func", location)
        .add_attributes(&attributes)
        .add_regions([Region::new()])
        .build()
        .map_err(|e| format!("{name}: {e}"))?;
    module_body.append_operation(function);
    Ok(())
}

/// Adds `@{name}$boxed` for the function `name` with these parameter and result kinds, and the MLIR types the function itself has.
pub(crate) fn add_wrapper<'c>(
    ctx: &'c Context,
    module_body: &BlockRef<'c, '_>,
    name: &str,
    line: usize,
    params: &[(Kind, Type<'c>)],
    ret: Option<(Kind, Type<'c>)>,
) -> Result<(), String> {
    // the wrapper is where the function is (debug info wants every op of a function to have a place)
    let location = Location::new(ctx, &crate::build::source_name(), line.max(1), 1);
    let ptr: Type = llvm_type::pointer(ctx, 0);
    let body = Block::new(&[(ptr, location), (ptr, location)]);
    {
        let e = Emitter {
            ctx,
            block: &body,
            location,
        };
        let args: Value = body.argument(0).map_err(|e| e.to_string())?.into();
        let out: Value = body.argument(1).map_err(|e| e.to_string())?.into();
        let i128t = e.int(128);
        let mut values = Vec::new();
        for (i, (kind, ty)) in params.iter().enumerate() {
            let address = e.slot(args, i as i64)?;
            let raw = e.value(
                "llvm.load",
                &[address],
                i128t,
                vec![("alignment", e.i64_attr(16))],
            )?;
            let n = bits(*kind);
            let value = match kind {
                Kind::Int { bits: 128, .. } => raw,
                Kind::Int { bits, .. } if *bits > 128 => {
                    // too wide for a slot: the slot points at the words
                    let address = e.value("llvm.trunc", &[raw], e.int(64), vec![])?;
                    let buffer = e.value("llvm.inttoptr", &[address], ptr, vec![])?;
                    e.value(
                        "llvm.load",
                        &[buffer],
                        e.int(*bits),
                        vec![("alignment", e.i64_attr(8))],
                    )?
                }
                Kind::Int { bits, .. } if *bits > 64 => {
                    e.value("llvm.trunc", &[raw], e.int(*bits), vec![])?
                }
                Kind::Int { .. } => {
                    let narrow = e.value("llvm.trunc", &[raw], e.int(n), vec![])?;
                    if ty.is_index() {
                        e.value("arith.index_cast", &[narrow], *ty, vec![])?
                    } else {
                        narrow
                    }
                }
                Kind::Vector { elem, lanes } => {
                    // the slot points at the lanes, laid out as in memory; they are read in the integer type of their storage and turned back
                    let address = e.value("llvm.trunc", &[raw], e.int(64), vec![])?;
                    let buffer = e.value("llvm.inttoptr", &[address], ptr, vec![])?;
                    let (element, rank) = vector_parts(*ty);
                    let storage_elem = if element.is_index() {
                        e.int(64)
                    } else if let dark_lang_dil::vm::ffi::Scalar::Int { .. } = elem {
                        e.int((elem.bytes() * 8) as u32)
                    } else {
                        element
                    };
                    let scalable = is_scalable(*ty);
                    let stored = flat_vector(storage_elem, *lanes, scalable);
                    let mut current = e.value(
                        "llvm.load",
                        &[buffer],
                        stored,
                        vec![("alignment", e.i64_attr(1))],
                    )?;
                    let flat = flat_vector(element, *lanes, scalable);
                    if element.is_index() {
                        current = e.value("arith.index_cast", &[current], flat, vec![])?;
                    } else if storage_elem != element {
                        current = e.value("arith.trunci", &[current], flat, vec![])?;
                    }
                    if rank > 1 {
                        e.value("vector.shape_cast", &[current], *ty, vec![])?
                    } else {
                        current
                    }
                }
                Kind::Memref { rank } => {
                    // the slot points at the descriptor; MLIR's own descriptor struct is loaded from it and cast to the memref it stands for
                    // (the conversion to `llvm` casts it back, and the pair cancels)
                    let address = e.value("llvm.trunc", &[raw], e.int(64), vec![])?;
                    let buffer = e.value("llvm.inttoptr", &[address], ptr, vec![])?;
                    let (word, array) = (e.int(64), |n| llvm_type::array(e.int(64), n));
                    let mut fields = vec![ptr, ptr, word];
                    if *rank > 0 {
                        fields.push(array(*rank as u32));
                        fields.push(array(*rank as u32));
                    }
                    let descriptor = llvm_type::r#struct(ctx, &fields, false);
                    let loaded = e.value(
                        "llvm.load",
                        &[buffer],
                        descriptor,
                        vec![("alignment", e.i64_attr(8))],
                    )?;
                    e.value("builtin.unrealized_conversion_cast", &[loaded], *ty, vec![])?
                }
                // an emulated f80 is the i128 of its bits
                Kind::F80 | Kind::PpcF128 if ty.is_integer() => raw,
                Kind::F128 => e.value("llvm.bitcast", &[raw], float_type(ctx, *kind), vec![])?,
                Kind::F16 | Kind::BF16 | Kind::F32 | Kind::F64 | Kind::F80 => {
                    let narrow = e.value("llvm.trunc", &[raw], e.int(n), vec![])?;
                    e.value("llvm.bitcast", &[narrow], float_type(ctx, *kind), vec![])?
                }
                Kind::Ptr => {
                    let narrow = e.value("llvm.trunc", &[raw], e.int(64), vec![])?;
                    let address = e.value("llvm.inttoptr", &[narrow], ptr, vec![])?;
                    // a function value is the address of the function in a slot, and a function type in the signature of the call
                    if FunctionType::try_from(*ty).is_ok() {
                        e.value("builtin.unrealized_conversion_cast", &[address], *ty, vec![])?
                    } else {
                        address
                    }
                }
                Kind::PpcF128 => return Err("MLIR has no ppc_fp128 type".into()),
                Kind::Narrow(_) => return Err("a small float is not passed to native code".into()),
                Kind::Struct(_) => return Err("a struct by value is not passed to native code".into()),
                Kind::Void => return Err("a void parameter".into()),
            };
            values.push(value);
        }
        let results: Vec<Type> = ret.iter().map(|(_, t)| *t).collect();
        let call = e.op(
            "func.call",
            &values,
            &results,
            vec![("callee", FlatSymbolRefAttribute::new(ctx, name).into())],
        )?;
        if let (Some((Kind::Int { bits, .. }, _)), Some(result)) = (ret, call) {
            if bits > 128 {
                // the caller put the address of room for the words in the result slot
                let slot_value = e.value(
                    "llvm.load",
                    &[e.slot(out, 0)?],
                    i128t,
                    vec![("alignment", e.i64_attr(16))],
                )?;
                let address = e.value("llvm.trunc", &[slot_value], e.int(64), vec![])?;
                let buffer = e.value("llvm.inttoptr", &[address], ptr, vec![])?;
                e.op(
                    "llvm.store",
                    &[result, buffer],
                    &[],
                    vec![("alignment", e.i64_attr(8))],
                )?;
            }
        }
        if let (Some((kind, ty)), Some(result)) = (ret, call) {
            let bits_value = match kind {
                // (a result wider than 128 bits was stored through its buffer above)
                Kind::Int { bits, .. } if bits > 128 => result,
                Kind::Int { bits: 128, .. } => result,
                Kind::Int { bits, .. } if bits > 64 => {
                    e.value("llvm.zext", &[result], i128t, vec![])?
                }
                Kind::Int { .. } => {
                    let int = if ty.is_index() {
                        e.value("arith.index_cast", &[result], e.int(64), vec![])?
                    } else {
                        result
                    };
                    e.value("llvm.zext", &[int], i128t, vec![])?
                }
                Kind::F80 | Kind::PpcF128 if ty.is_integer() => result,
                Kind::F128 => e.value("llvm.bitcast", &[result], i128t, vec![])?,
                Kind::F16 | Kind::BF16 | Kind::F32 | Kind::F64 | Kind::F80 => {
                    let int = e.value("llvm.bitcast", &[result], e.int(bits(kind)), vec![])?;
                    e.value("llvm.zext", &[int], i128t, vec![])?
                }
                Kind::Ptr => {
                    // (a function value goes out as its address)
                    let address = if FunctionType::try_from(ty).is_ok() {
                        e.value("builtin.unrealized_conversion_cast", &[result], ptr, vec![])?
                    } else {
                        result
                    };
                    let int = e.value("llvm.ptrtoint", &[address], e.int(64), vec![])?;
                    e.value("llvm.zext", &[int], i128t, vec![])?
                }
                Kind::PpcF128 => return Err("MLIR has no ppc_fp128 type".into()),
                Kind::Narrow(_) => return Err("a small float is not passed to native code".into()),
                Kind::Struct(_) => return Err("a struct by value is not returned from native code".into()),
                Kind::Vector { elem, lanes } => {
                    // the caller put the address of room for the lanes in the result slot
                    let (element, rank) = vector_parts(ty);
                    let scalable = is_scalable(ty);
                    let mut current = if rank > 1 {
                        e.value(
                            "vector.shape_cast",
                            &[result],
                            flat_vector(element, lanes, scalable),
                            vec![],
                        )?
                    } else {
                        result
                    };
                    if element.is_index() {
                        current = e.value(
                            "arith.index_cast",
                            &[current],
                            flat_vector(e.int(64), lanes, scalable),
                            vec![],
                        )?;
                    } else if let dark_lang_dil::vm::ffi::Scalar::Int { bits, .. } = elem {
                        let storage = (elem.bytes() * 8) as u32;
                        if storage != bits {
                            current = e.value(
                                "arith.extui",
                                &[current],
                                flat_vector(e.int(storage), lanes, scalable),
                                vec![],
                            )?;
                        }
                    }
                    let slot_value = e.value(
                        "llvm.load",
                        &[e.slot(out, 0)?],
                        i128t,
                        vec![("alignment", e.i64_attr(16))],
                    )?;
                    let address = e.value("llvm.trunc", &[slot_value], e.int(64), vec![])?;
                    let buffer = e.value("llvm.inttoptr", &[address], ptr, vec![])?;
                    e.op(
                        "llvm.store",
                        &[current, buffer],
                        &[],
                        vec![("alignment", e.i64_attr(1))],
                    )?;
                    result
                }
                Kind::Memref { rank } => {
                    // the caller put the address of room for the descriptor in the result slot: MLIR's descriptor struct goes there
                    let word = e.int(64);
                    let mut fields = vec![ptr, ptr, word];
                    if rank > 0 {
                        fields.push(llvm_type::array(word, rank as u32));
                        fields.push(llvm_type::array(word, rank as u32));
                    }
                    let descriptor = llvm_type::r#struct(ctx, &fields, false);
                    let as_struct = e.value(
                        "builtin.unrealized_conversion_cast",
                        &[result],
                        descriptor,
                        vec![],
                    )?;
                    let slot_value = e.value(
                        "llvm.load",
                        &[e.slot(out, 0)?],
                        i128t,
                        vec![("alignment", e.i64_attr(16))],
                    )?;
                    let address = e.value("llvm.trunc", &[slot_value], e.int(64), vec![])?;
                    let buffer = e.value("llvm.inttoptr", &[address], ptr, vec![])?;
                    e.op(
                        "llvm.store",
                        &[as_struct, buffer],
                        &[],
                        vec![("alignment", e.i64_attr(8))],
                    )?;
                    result
                }
                Kind::Void => return Err("a void result".into()),
            };
            if !matches!(kind, Kind::Int { bits, .. } if bits > 128)
                && !matches!(kind, Kind::Memref { .. } | Kind::Vector { .. })
            {
                let target = e.slot(out, 0)?;
                e.op(
                    "llvm.store",
                    &[bits_value, target],
                    &[],
                    vec![("alignment", e.i64_attr(16))],
                )?;
            }
        }
        e.op("func.return", &[], &[], vec![])?;
    }
    let region = Region::new();
    region.append_block(body);
    let function_type = FunctionType::new(ctx, &[ptr, ptr], &[]);
    let function = OperationBuilder::new("func.func", location)
        .add_attributes(&[
            (
                Identifier::new(ctx, "sym_name"),
                StringAttribute::new(ctx, &format!("{name}$boxed")).into(),
            ),
            (
                Identifier::new(ctx, "function_type"),
                TypeAttribute::new(function_type.into()).into(),
            ),
        ])
        .add_regions([region])
        .build()
        .map_err(|e| format!("{name}$boxed: {e}"))?;
    module_body.append_operation(function);
    Ok(())
}

/// An unconditional branch to `target` with `operands` (what the entry of a loop's continuation ends with).
pub(crate) fn branch<'c, 'b>(
    location: Location<'c>,
    operands: &[Value<'c, '_>],
    target: &BlockRef<'c, 'b>,
) -> Result<melior::ir::Operation<'c>, String> {
    OperationBuilder::new("cf.br", location)
        .add_operands(operands)
        .add_successors(&[&**target])
        .build()
        .map_err(|e| format!("{e}"))
}

/// A function `name` of this type with a body.
pub(crate) fn function<'c>(
    ctx: &'c Context,
    location: Location<'c>,
    name: &str,
    function_type: FunctionType<'c>,
    body: Region<'c>,
) -> Result<melior::ir::Operation<'c>, String> {
    OperationBuilder::new("func.func", location)
        .add_attributes(&[
            (
                Identifier::new(ctx, "sym_name"),
                StringAttribute::new(ctx, name).into(),
            ),
            (
                Identifier::new(ctx, "function_type"),
                TypeAttribute::new(function_type.into()).into(),
            ),
        ])
        .add_regions([body])
        .build()
        .map_err(|e| format!("{name}: {e}"))
}


/// At the start of `block`: when the cell at `cell` is not zero, go to `exit`, and otherwise to `cont`. The cell is read every time (`volatile`): code that
/// is waiting for better code of the same loop looks at it at each trip.
pub(crate) fn poll<'c, 'b>(
    ctx: &'c Context,
    location: Location<'c>,
    block: &'b Block<'c>,
    cell: u64,
    exit: &Block<'c>,
    cont: &Block<'c>,
) -> Result<(), String> {
    let e = Emitter { ctx, block, location };
    let ptr: Type = llvm_type::pointer(ctx, 0);
    let at = e.value("arith.constant", &[], e.int(64), vec![("value", e.i64_attr(cell as i64))])?;
    let address = e.value("llvm.inttoptr", &[at], ptr, vec![])?;
    let word = e.value(
        "llvm.load",
        &[address],
        e.int(64),
        vec![("alignment", e.i64_attr(8)), ("volatile_", Attribute::unit(ctx))],
    )?;
    let zero = e.value("arith.constant", &[], e.int(64), vec![("value", e.i64_attr(0))])?;
    // (the predicate `ne` is 1 in MLIR's enum)
    let ready = e.value("arith.cmpi", &[word, zero], e.int(1), vec![("predicate", e.i64_attr(1))])?;
    let branch = OperationBuilder::new("cf.cond_br", location)
        .add_operands(&[ready])
        .add_successors(&[exit, cont])
        .add_attributes(&[(Identifier::new(ctx, "operandSegmentSizes"), DenseI32ArrayAttribute::new(ctx, &[1, 0, 0]).into())])
        .build()
        .map_err(|e| format!("cf.cond_br: {e}"))?;
    block.append_operation(branch);
    Ok(())
}

/// In `block`: calls the function whose address is in the cell at `cell` (of the type `function`) with `values`, and returns what it returns.
pub(crate) fn forward<'c, 'b>(
    ctx: &'c Context,
    location: Location<'c>,
    block: &'b Block<'c>,
    cell: u64,
    function: FunctionType<'c>,
    values: &[Value<'c, 'b>],
) -> Result<(), String> {
    let e = Emitter { ctx, block, location };
    let ptr: Type = llvm_type::pointer(ctx, 0);
    let at = e.value("arith.constant", &[], e.int(64), vec![("value", e.i64_attr(cell as i64))])?;
    let address = e.value("llvm.inttoptr", &[at], ptr, vec![])?;
    let raw = e.value("llvm.load", &[address], ptr, vec![("alignment", e.i64_attr(8))])?;
    let callee = e.value("builtin.unrealized_conversion_cast", &[raw], function.into(), vec![])?;
    let mut operands = vec![callee];
    operands.extend_from_slice(values);
    let results: Vec<Type<'c>> = (0..function.result_count()).map(|i| function.result(i)).collect::<Result<_, _>>().map_err(|e| e.to_string())?;
    let called = e.op("func.call_indirect", &operands, &results, vec![])?;
    let returned: Vec<Value<'c, 'b>> = called.into_iter().collect();
    e.op("func.return", &returned, &[], vec![])?;
    Ok(())
}

pub(crate) fn deopt_exit<'c, 'b>(
    ctx: &'c Context,
    location: Location<'c>,
    block: &'b Block<'c>,
    symbol: &str,
    values: &[(Kind, Value<'c, 'b>)],
    ret: Option<(Kind, Type<'c>)>,
) -> Result<(), String> {
    let e = Emitter {
        ctx,
        block,
        location,
    };
    let ptr: Type = llvm_type::pointer(ctx, 0);
    let i128t = e.int(128);
    // one slot for each value and one for the result
    let count = values.len() as i64 + 1;
    let size = e.value(
        "arith.constant",
        &[],
        e.int(64),
        vec![("value", e.i64_attr(1))],
    )?;
    let slots = e.value(
        "llvm.alloca",
        &[size],
        ptr,
        vec![
            (
                "elem_type",
                TypeAttribute::new(llvm_type::array(i128t, count as u32)).into(),
            ),
            ("alignment", e.i64_attr(16)),
        ],
    )?;
    for (i, (kind, value)) in values.iter().enumerate() {
        let ty = value.r#type();
        let wide = match kind {
            Kind::Int { .. } => {
                let int = if ty.is_index() {
                    e.value("arith.index_cast", &[*value], e.int(64), vec![])?
                } else {
                    *value
                };
                e.value("llvm.sext", &[int], i128t, vec![])?
            }
            Kind::F32 | Kind::F64 => {
                let int = e.value("llvm.bitcast", &[*value], e.int(bits(*kind)), vec![])?;
                e.value("llvm.zext", &[int], i128t, vec![])?
            }
            Kind::Ptr => {
                let int = e.value("llvm.ptrtoint", &[*value], e.int(64), vec![])?;
                e.value("llvm.zext", &[int], i128t, vec![])?
            }
            // a memref travels as the address of its descriptor's words (the descriptor struct is stored in the frame and its address goes in the slot)
            Kind::Memref { rank } => {
                let words = e.value(
                    "arith.constant",
                    &[],
                    e.int(64),
                    vec![("value", e.i64_attr(1))],
                )?;
                let buffer = e.value(
                    "llvm.alloca",
                    &[words],
                    ptr,
                    vec![
                        (
                            "elem_type",
                            TypeAttribute::new(llvm_type::array(e.int(64), 3 + 2 * *rank as u32)).into(),
                        ),
                        ("alignment", e.i64_attr(8)),
                    ],
                )?;
                e.op(
                    "llvm.store",
                    &[*value, buffer],
                    &[],
                    vec![("alignment", e.i64_attr(8))],
                )?;
                let int = e.value("llvm.ptrtoint", &[buffer], e.int(64), vec![])?;
                e.value("llvm.zext", &[int], i128t, vec![])?
            }
            other => return Err(format!("a {other:?} does not go in a slot")),
        };
        e.op(
            "llvm.store",
            &[wide, e.slot(slots, i as i64)?],
            &[],
            vec![("alignment", e.i64_attr(16))],
        )?;
    }
    let result_slot = e.slot(slots, values.len() as i64)?;
    e.op(
        "func.call",
        &[slots, result_slot],
        &[],
        vec![("callee", FlatSymbolRefAttribute::new(ctx, symbol).into())],
    )?;
    let returned: Vec<Value<'c, 'b>> = match ret {
        None => Vec::new(),
        Some((kind, ty)) => {
            let raw = e.value(
                "llvm.load",
                &[result_slot],
                i128t,
                vec![("alignment", e.i64_attr(16))],
            )?;
            vec![match kind {
                Kind::Int { bits, .. } if bits <= 64 => {
                    let narrow = e.value("llvm.trunc", &[raw], e.int(if ty.is_index() { 64 } else { bits }), vec![])?;
                    if ty.is_index() {
                        e.value("arith.index_cast", &[narrow], ty, vec![])?
                    } else {
                        narrow
                    }
                }
                Kind::F32 | Kind::F64 => {
                    let narrow = e.value("llvm.trunc", &[raw], e.int(bits(kind)), vec![])?;
                    e.value("llvm.bitcast", &[narrow], ty, vec![])?
                }
                Kind::Ptr => {
                    let narrow = e.value("llvm.trunc", &[raw], e.int(64), vec![])?;
                    e.value("llvm.inttoptr", &[narrow], ptr, vec![])?
                }
                other => return Err(format!("a {other:?} does not come back in a slot")),
            }]
        }
    };
    e.op("func.return", &returned, &[], vec![])?;
    Ok(())
}

/// Declares the entry of the VM called `symbol` (`void(slots, result)`).
pub(crate) fn declare_resume<'c>(
    ctx: &'c Context,
    module_body: &BlockRef<'c, '_>,
    symbol: &str,
) -> Result<(), String> {
    let ptr: Type = llvm_type::pointer(ctx, 0);
    let location = Location::unknown(ctx);
    let function = OperationBuilder::new("func.func", location)
        .add_attributes(&[
            (
                Identifier::new(ctx, "sym_name"),
                StringAttribute::new(ctx, symbol).into(),
            ),
            (
                Identifier::new(ctx, "function_type"),
                TypeAttribute::new(FunctionType::new(ctx, &[ptr, ptr], &[]).into()).into(),
            ),
            (
                Identifier::new(ctx, "sym_visibility"),
                StringAttribute::new(ctx, "private").into(),
            ),
        ])
        .add_regions([Region::new()])
        .build()
        .map_err(|e| format!("{symbol}: {e}"))?;
    module_body.append_operation(function);
    Ok(())
}
