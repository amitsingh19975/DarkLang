//! The MLIR side of the `gen` dialect (`shim/gen/Gen.td`, `doc/generics.md` stage 3): what a generic body does to a type parameter, and the
//! parameter itself as `!gen.param<i>`, its position in the function's header.

use melior::{
    Context,
    ir::{Type, TypeLike},
};

unsafe extern "C" {
    // `shim/gen/gen.cpp`
    pub(crate) fn dark_mlir_load_gen(context: mlir_sys::MlirContext);
    fn dark_mlir_gen_param(context: mlir_sys::MlirContext, index: u32) -> mlir_sys::MlirType;
    fn dark_mlir_gen_param_index(ty: mlir_sys::MlirType) -> i32;
    fn dark_mlir_gen_struct(context: mlir_sys::MlirContext, fields: *const mlir_sys::MlirType, count: usize, layout: u32) -> mlir_sys::MlirType;
    fn dark_mlir_gen_array(context: mlir_sys::MlirContext, length: i64, elem: mlir_sys::MlirType) -> mlir_sys::MlirType;
    fn dark_mlir_llvm_array_length(ty: mlir_sys::MlirType) -> i64;
    // `shim/gen/specialize.cpp`
    fn dark_mlir_gen_specialize(module: mlir_sys::MlirOperation, rules: *const Rules, error: *mut std::ffi::c_char, capacity: usize) -> i32;
}

/// `gen-specialize`: makes an instance of each generic function (a `func.func` with `generics`) for each set of concrete types its calls give,
/// with its `gen` ops rewritten to `arith`, points the calls at them, and removes the generic functions. The number of instances made.
pub fn specialize(module: &mut melior::ir::Module<'_>) -> Result<u32, String> {
    let mut error = vec![0 as std::ffi::c_char; 512];
    let mut answerer = Answerer::host();
    let rules = Rules { cx: &mut answerer as *mut Answerer as *mut std::ffi::c_void, ask: answer };
    // SAFETY: the module's operation, the rules (alive for the call: the shim does not keep them), and a buffer of the size given
    let made = unsafe { dark_mlir_gen_specialize(module.as_operation().to_raw(), &rules, error.as_mut_ptr(), error.len()) };
    if made < 0 {
        // SAFETY: the shim wrote a string ended by a zero into the buffer
        let why = unsafe { std::ffi::CStr::from_ptr(error.as_ptr()) };
        return Err(format!("gen-specialize: {}", why.to_string_lossy()));
    }
    Ok(made as u32)
}

/// `!gen.param<index>`: the type parameter at `index` of the generic function it is used in.
pub fn param(context: &Context, index: u32) -> Type<'_> {
    // SAFETY: a type of this context, made by the dialect's own constructor (the dialect is loaded by `jit::context`)
    unsafe { Type::from_raw(dark_mlir_gen_param(context.to_raw(), index)) }
}

/// The `gen` op an op MLIR does not take on a parameter's type is built as, its real one deferred until it is specialized (DIL's
/// `defer_for_mlir` says which); the attribute that names the real one.
pub const DEFERRED: &str = "gen.op";
pub const DEFERRED_NAME: &str = "deferred";

/// The size a value parameter has in a vector's type until `gen-specialize` gives it its own: `PLACEHOLDER + index`. MLIR's vector has only
/// numbers for sizes, so a vector with a parameter is a real `vector` whose size is this number (and every vector op takes it); no real vector
/// is that long.
pub const PLACEHOLDER: i64 = 1 << 20;

/// The length of a [`array`] that is the value parameter at `index`.
pub fn value_length(index: u32) -> i64 {
    -1 - i64::from(index)
}

/// `!gen.struct<[fields], layout>`: a struct with a type parameter in a field, `fields` in the order they are declared, `layout` DIL's
/// flags (`StructLayout`'s bits: 1 `reorder`, 2 `packed`).
pub fn structure<'c>(context: &'c Context, fields: &[Type<'c>], layout: dark_lang_dil::parser::ir::types::StructLayout) -> Type<'c> {
    let layout = u32::from(layout.bits());
    let raw: Vec<mlir_sys::MlirType> = fields.iter().map(|t| t.to_raw()).collect();
    // SAFETY: types of this context; the array is read during the call
    unsafe { Type::from_raw(dark_mlir_gen_struct(context.to_raw(), raw.as_ptr(), raw.len(), layout)) }
}

/// `!gen.array<length, elem>`: an array with a parameter in it ([`value_length`] for a length that is a value parameter).
pub fn array<'c>(context: &'c Context, length: i64, elem: Type<'c>) -> Type<'c> {
    // SAFETY: a type of this context, made by the dialect's own constructor
    unsafe { Type::from_raw(dark_mlir_gen_array(context.to_raw(), length, elem.to_raw())) }
}

/// The position of a `!gen.param<i>`, or `None` for another type.
pub fn param_index(ty: Type<'_>) -> Option<u32> {
    // SAFETY: reads the type only
    let index = unsafe { dark_mlir_gen_param_index(ty.to_raw()) };
    u32::try_from(index).ok()
}

// MARK: The rules, from DIL

/// What `gen-specialize` asks DIL, so an instance takes the form concrete code has: one implementation of each rule, DIL's (`layout`, the
/// `gen` meaning table). The shim calls `ask` with a question, the MLIR types it is about, an argument, a name, and a buffer
/// for the answer; it returns how much of the buffer it wrote, or -1 when DIL has no answer.
#[repr(C)]
struct Rules {
    cx: *mut std::ffi::c_void,
    ask: unsafe extern "C" fn(*mut std::ffi::c_void, i32, *const mlir_sys::MlirType, usize, i64, *const std::ffi::c_char, *mut i64, usize) -> i64,
}

/// The questions (`shim/gen/specialize.cpp` has the same numbers).
mod question {
    /// `types`: the fields of a struct, `arg` its layout flags: the declared fields in the order they are placed (`physical_order_for`).
    pub const ORDER: i32 = 2;
    /// `types`: the fields of a packed struct, `arg` `field * 4 + layout flags`; field -1: its bits; field i: its bit offset and width
    /// (`bit_offsets_for`).
    pub const PACKED: i32 = 4;
    /// `name` a `gen` op, `types[0]` its operand's type: the concrete op and the predicate of a comparison, as bytes (`meaning`).
    pub const MEANING: i32 = 5;
    /// `types[0]` to `types[1]`, `arg` 1 for a `gen.cast {unsigned}`: the op it is (`cast_meaning`), as bytes; nothing when the types are
    /// the same.
    pub const CAST: i32 = 6;
    /// `types[0]`: `[size, align]` in bytes (`layout_for`), for `gen.sizeof` / `gen.alignof`.
    pub const LAYOUT: i32 = 7;
}

/// The DIL side of the rules: the types it is asked about, as DIL's, in a context of its own.
struct Answerer {
    dil: dark_lang_dil::parser::ir::context::Context,
    rules: dark_lang_dil::parser::ir::layout::Rules,
}

impl Answerer {
    /// For the machine this runs on: the JIT's.
    fn host() -> Answerer {
        let target = dark_lang_features::target::TargetSpec::host(true);
        Answerer { dil: dark_lang_dil::parser::ir::context::Context::new(), rules: dark_lang_dil::parser::ir::layout::Rules::of(&target) }
    }

    /// The DIL type an MLIR type of an instance is (a laid-out struct is a struct of C's order).
    fn dil_type(&self, ty: mlir_sys::MlirType) -> Option<dark_lang_dil::parser::ir::ids::TypeId> {
        use dark_lang_dil::parser::ir::types::{Dim, Field, FloatKind, StructLayout, Type as D, VecDim};
        use mlir_sys::*;
        let ctx = &self.dil;
        // SAFETY: each call only reads the type, which is alive for the question
        let made = unsafe {
            if mlirTypeIsAInteger(ty) {
                D::Integer(mlirIntegerTypeGetWidth(ty))
            } else if mlirTypeIsAIndex(ty) {
                D::Index
            } else if mlirTypeIsAF16(ty) {
                D::Float(FloatKind::F16)
            } else if mlirTypeIsABF16(ty) {
                D::Float(FloatKind::BF16)
            } else if mlirTypeIsAF32(ty) {
                D::Float(FloatKind::F32)
            } else if mlirTypeIsAF64(ty) {
                D::Float(FloatKind::F64)
            } else if mlirTypeIsALLVMPointerType(ty) {
                D::Ptr
            } else if mlirTypeIsALLVMStructType(ty) {
                let n = mlirLLVMStructTypeGetNumElementTypes(ty);
                let mut fields = Vec::new();
                for i in 0..n {
                    let name = ctx.value_store().string_literals().intern(i.to_string());
                    fields.push(Field { name, ty: self.dil_type(mlirLLVMStructTypeGetElementType(ty, i))? });
                }
                D::Struct { fields: fields.into(), layout: StructLayout::empty() }
            } else if dark_mlir_llvm_array_length(ty) >= 0 {
                let elem = self.dil_type(mlirLLVMArrayTypeGetElementType(ty))?;
                D::Array { elem, len: Dim::Fixed(dark_mlir_llvm_array_length(ty) as u64) }
            } else if mlirTypeIsAVector(ty) {
                let elem = self.dil_type(mlirShapedTypeGetElementType(ty))?;
                let mut dims = Vec::new();
                for d in 0..mlirShapedTypeGetRank(ty) as isize {
                    let n = u32::try_from(mlirShapedTypeGetDimSize(ty, d)).ok()?;
                    dims.push(if mlirVectorTypeIsDimScalable(ty, d) { VecDim::Scalable(n) } else { VecDim::Fixed(n) });
                }
                D::Vector { elem, dims: dims.into() }
            } else if mlirTypeIsAMemRef(ty) {
                let elem = self.dil_type(mlirShapedTypeGetElementType(ty))?;
                let dims = (0..mlirShapedTypeGetRank(ty) as isize)
                    .map(|d| match mlirShapedTypeGetDimSize(ty, d) {
                        n if n < 0 => Dim::Dynamic,
                        n => Dim::Fixed(n as u64),
                    })
                    .collect();
                D::Memref { elem, dims, attrs: dark_lang_dil::parser::ir::ids::AttrId::INVALID }
            } else if mlirTypeIsAComplex(ty) {
                D::Complex(self.dil_type(mlirComplexTypeGetElementType(ty))?)
            } else {
                return None;
            }
        };
        Some(ctx.intern_type(made))
    }

    /// A struct of `fields` (named by position) with `layout`, as DIL's.
    fn structure(&self, layout: dark_lang_dil::parser::ir::types::StructLayout, fields: &[mlir_sys::MlirType]) -> Option<dark_lang_dil::parser::ir::ids::TypeId> {
        use dark_lang_dil::parser::ir::types::{Field, Type as D};
        let fields = fields
            .iter()
            .enumerate()
            .map(|(i, &t)| Some(Field { name: self.dil.value_store().string_literals().intern(i.to_string()), ty: self.dil_type(t)? }))
            .collect::<Option<Vec<_>>>()?
            .into();
        Some(self.dil.intern_type(D::Struct { fields, layout }))
    }

    /// The answer to `question`, as numbers (or the bytes of a name, packed one to a number).
    fn answer(&self, question: i32, types: &[mlir_sys::MlirType], arg: i64, name: &str) -> Option<Vec<i64>> {
        use dark_lang_dil::parser::{
            dialects::generic,
            ir::{
                layout::{bit_offsets_for, bit_size_for, layout_for, physical_order_for},
                types::StructLayout,
            },
        };
        let (ctx, width) = (&self.dil, self.rules);
        let text = |s: &str| Some(s.bytes().map(i64::from).collect::<Vec<_>>());
        match question {
            question::ORDER => {
                let fields = types.iter().map(|&t| self.dil_type(t)).collect::<Option<Vec<_>>>()?;
                let layout = StructLayout::from_bits(u8::try_from(arg).ok()?)?;
                Some(physical_order_for(width, ctx, &fields, layout).into_iter().map(|i| i as i64).collect())
            }
            question::PACKED => {
                let (field, flags) = (arg.div_euclid(4), arg.rem_euclid(4));
                let packed = self.structure(StructLayout::from_bits(flags as u8)? | StructLayout::PACKED, types)?;
                if field < 0 {
                    return Some(vec![bit_size_for(width, ctx, packed)? as i64]);
                }
                let offsets = bit_offsets_for(width, ctx, packed)?;
                let ty = self.dil_type(*types.get(field as usize)?)?;
                Some(vec![*offsets.get(field as usize)? as i64, bit_size_for(width, ctx, ty)? as i64])
            }
            question::MEANING => {
                let kind = generic::kind_of(ctx, self.dil_type(*types.first()?)?)?;
                let m = generic::meaning_with_sign(name, kind, arg == 1)?;
                text(&format!("{}\0{}", m.op, m.predicate.unwrap_or("")))
            }
            question::CAST => {
                let (from, to) = (self.dil_type(*types.first()?)?, self.dil_type(*types.get(1)?)?);
                match generic::cast_meaning(ctx, from, to, arg == 1) {
                    Some(m) => text(m.op),
                    None if from == to => Some(Vec::new()),
                    None => None,
                }
            }
            question::LAYOUT => {
                let ty = self.dil_type(*types.first()?)?;
                let l = layout_for(width, ctx, ty)?;
                Some(vec![l.size as i64, l.align as i64])
            }
            _ => None,
        }
    }
}

/// The `ask` of [`Rules`].
unsafe extern "C" fn answer(
    cx: *mut std::ffi::c_void,
    question: i32,
    types: *const mlir_sys::MlirType,
    count: usize,
    arg: i64,
    name: *const std::ffi::c_char,
    out: *mut i64,
    capacity: usize,
) -> i64 {
    // SAFETY: `cx` is the `Answerer` `specialize` passed, alive for the call; the shim gives `count` types, a name ended by a zero (or
    // null), and a buffer of `capacity` numbers
    let (answerer, types, name) = unsafe {
        (
            &*(cx as *const Answerer),
            if count == 0 { &[][..] } else { std::slice::from_raw_parts(types, count) },
            if name.is_null() { "" } else { std::ffi::CStr::from_ptr(name).to_str().unwrap_or("") },
        )
    };
    match answerer.answer(question, types, arg, name) {
        Some(values) if values.len() <= capacity => {
            // SAFETY: the buffer holds `capacity` numbers, and this writes no more
            unsafe { std::ptr::copy_nonoverlapping(values.as_ptr(), out, values.len()) };
            values.len() as i64
        }
        _ => -1,
    }
}

#[cfg(test)]
mod tests {
    use melior::ir::{Module, operation::OperationLike};

    use super::*;
    use crate::jit;

    const GENERIC: &str = "func.func @poly(%x: !gen.param<0>, %a: !gen.param<0>) -> !gen.param<0> {
  %xx = gen.mul %x, %x : !gen.param<0>
  %ax = gen.mul %a, %xx : !gen.param<0>
  %one = gen.one : !gen.param<0>
  %r = gen.add %ax, %one : !gen.param<0>
  %lt = gen.lt %r, %x : !gen.param<0> -> i1
  %n = gen.neg %r : !gen.param<0>
  %f = gen.cast %n : !gen.param<0> to f64
  return %r : !gen.param<0>
}
func.func @lanes(%v: vector<4x!gen.param<1>>, %m: memref<?x!gen.param<0>>) -> vector<4x!gen.param<1>> {
  %s = gen.add %v, %v : vector<4x!gen.param<1>>
  return %s : vector<4x!gen.param<1>>
}";

    #[test]
    fn generic_mlir_parses_verifies_and_prints_back() {
        let context = jit::context();
        let module = Module::parse(&context, GENERIC).expect("parses");
        assert!(module.as_operation().verify(), "verifies");
        let printed = module.as_operation().to_string();
        for op in ["gen.mul", "gen.one", "gen.lt", "gen.neg", "gen.cast", "vector<4x!gen.param<1>>", "memref<?x!gen.param<0>>"] {
            assert!(printed.contains(op), "{op}:\n{printed}");
        }
        // what it printed parses to itself
        let again = Module::parse(&context, &printed).expect("reparses");
        assert_eq!(again.as_operation().to_string(), printed);
    }

    #[test]
    fn a_param_type_is_made_and_read_back() {
        let context = jit::context();
        let t = param(&context, 3);
        assert_eq!(param_index(t), Some(3));
        assert_eq!(t.to_string(), "!gen.param<3>");
        assert_eq!(param_index(Type::index(&context)), None);
    }

    /// A generic DIL function becomes MLIR as it is: its parameters are `!gen.param<i>` and its `gen` ops cross by name.
    #[test]
    fn a_generic_dil_function_is_built_as_generic_mlir() {
        use std::sync::Arc;
        let ctx = Arc::new(dark_lang_dil::parser::ir::context::Context::new());
        let module = dark_lang_dil::vm::parse_module(
            &ctx,
            "func.func @poly(%x: !gen.t<0: number>, %a: !gen.t<0: number>) -> !gen.t<0: number> {\n %xx = gen.mul %x, %x : !gen.t<0: number>\n %ax = gen.mul %a, %xx : !gen.t<0: number>\n \
             %one = gen.one : !gen.t<0: number>\n %r = gen.add %ax, %one : !gen.t<0: number>\n %lt = gen.lt %r, %x : !gen.t<0: number>\n %f = gen.cast %r : !gen.t<0: number> to f64\n func.return %r : !gen.t<0: number>\n}",
            "poly.dil",
        )
        .expect("parses");
        let compiled = crate::frontend::Compiled { ctx, module };
        let context = jit::context();
        let built = crate::build::build(&context, &compiled).unwrap_or_else(|e| panic!("{e}"));
        assert!(built.as_operation().verify(), "verifies:\n{}", built.as_operation());
        let printed = built.as_operation().to_string();
        for want in ["!gen.param<0>", "gen.mul", "gen.one", "gen.add", "gen.lt", "gen.cast"] {
            assert!(printed.contains(want), "{want}:\n{printed}");
        }
    }

    const PROGRAM: &str = "func.func @poly(%x: !gen.t<0: number>, %a: !gen.t<0: number>, %b: !gen.t<0: number>) -> !gen.t<0: number> {\n %xx = gen.mul %x, %x : !gen.t<0: number>\n %ax = gen.mul %a, %xx : !gen.t<0: number>\n \
                           %r = gen.add %ax, %b : !gen.t<0: number>\n func.return %r : !gen.t<0: number>\n}\n\
                           func.func @shift(%a: !gen.t<0: number>) -> f64 {\n %n = gen.neg %a : !gen.t<0: number>\n %one = gen.one : !gen.t<0: number>\n %s = gen.add %n, %one : !gen.t<0: number>\n \
                           %lt = gen.lt %s, %a : !gen.t<0: number>\n %f = gen.cast %s : !gen.t<0: number> to f64\n func.return %f : f64\n}\n\
                           func.func @pi(%x: i64) -> i64 {\n %r = func.call @poly(%x, %x, %x) : (i64, i64, i64) -> i64\n func.return %r : i64\n}\n\
                           func.func @pf(%x: f64) -> f64 {\n %r = func.call @poly(%x, %x, %x) : (f64, f64, f64) -> f64\n func.return %r : f64\n}\n\
                           func.func @si(%x: i32) -> f64 {\n %r = func.call @shift(%x) : (i32) -> f64\n func.return %r : f64\n}\n\
                           func.func @sf(%x: f32) -> f64 {\n %r = func.call @shift(%x) : (f32) -> f64\n func.return %r : f64\n}";

    /// The same generic program, specialized in MLIR and run natively, and specialized in DIL and run on the VM: the same answers.
    #[test]
    fn generic_code_specialized_in_mlir_runs_natively_as_the_vm_runs_it() {
        use std::sync::Arc;

        use dark_lang_dil::vm::{Value, Vm};

        use crate::orc::OrcJit;

        let ctx = Arc::new(dark_lang_dil::parser::ir::context::Context::new());
        let module = dark_lang_dil::vm::parse_module(&ctx, PROGRAM, "generic.dil").expect("parses");
        let compiled = crate::frontend::Compiled { ctx, module };
        let context = jit::context();
        let mut built = crate::build::build(&context, &compiled).unwrap_or_else(|e| panic!("{e}"));
        jit::lower(&context, &mut built).unwrap_or_else(|e| panic!("{e}"));
        let orc = OrcJit::new().expect("a JIT");
        orc.add_module(&built, 2).expect("compiles");
        // SAFETY: the functions of this module, with these signatures
        let (pi, pf, si, sf): (extern "C" fn(i64) -> i64, extern "C" fn(f64) -> f64, extern "C" fn(i32) -> f64, extern "C" fn(f32) -> f64) = unsafe {
            (
                std::mem::transmute(orc.lookup("pi").expect("pi")),
                std::mem::transmute(orc.lookup("pf").expect("pf")),
                std::mem::transmute(orc.lookup("si").expect("si")),
                std::mem::transmute(orc.lookup("sf").expect("sf")),
            )
        };

        let vm = Vm::new();
        vm.set_leak_report(false);
        vm.add_source(PROGRAM).unwrap_or_else(|e| panic!("{e}"));
        for x in [-3i64, 0, 2, 7] {
            assert_eq!(vm.call("pi", &[Value::Int(x)]), Ok(Value::Int(pi(x))), "pi({x})");
            assert_eq!(vm.call("si", &[Value::Int(x)]), Ok(Value::Float(si(x as i32))), "si({x})");
        }
        for x in [-1.5f64, 0.0, 2.25] {
            assert_eq!(vm.call("pf", &[Value::Float(x)]), Ok(Value::Float(pf(x))), "pf({x})");
            assert_eq!(vm.call("sf", &[Value::Float(x)]), Ok(Value::Float(sf(x as f32))), "sf({x})");
        }
        assert_eq!(pi(3), 30);
        assert_eq!(sf(2.5), -1.5);
    }

    /// `gen.cast {unsigned}` crosses to MLIR with its flag, and an instance widens and converts as the VM does: an `i8` of 200 (-56 signed).
    #[test]
    fn an_unsigned_cast_runs_natively_as_the_vm_runs_it() {
        use std::sync::Arc;

        use dark_lang_dil::vm::{Value, Vm};

        use crate::orc::OrcJit;

        const SRC: &str = "func.func @widen(%a: !gen.t<0: number>) -> i64 {\n %w = gen.cast %a : !gen.t<0: number> to i64\n func.return %w : i64\n}\n\
                           func.func @widenu(%a: !gen.t<0: number>) -> i64 {\n %w = gen.cast %a {unsigned} : !gen.t<0: number> to i64\n func.return %w : i64\n}\n\
                           func.func @floatu(%a: !gen.t<0: number>) -> f64 {\n %w = gen.cast %a {unsigned} : !gen.t<0: number> to f64\n func.return %w : f64\n}\n\
                           func.func @s(%x: i8) -> i64 {\n %r = func.call @widen(%x) : (i8) -> i64\n func.return %r : i64\n}\n\
                           func.func @u(%x: i8) -> i64 {\n %r = func.call @widenu(%x) : (i8) -> i64\n func.return %r : i64\n}\n\
                           func.func @fu(%x: i8) -> f64 {\n %r = func.call @floatu(%x) : (i8) -> f64\n func.return %r : f64\n}";
        let ctx = Arc::new(dark_lang_dil::parser::ir::context::Context::new());
        let module = dark_lang_dil::vm::parse_module(&ctx, SRC, "unsigned.dil").expect("parses");
        let compiled = crate::frontend::Compiled { ctx, module };
        let context = jit::context();
        let mut built = crate::build::build(&context, &compiled).unwrap_or_else(|e| panic!("{e}"));
        assert!(built.as_operation().to_string().contains("unsigned"), "the flag crosses:\n{}", built.as_operation());
        jit::lower(&context, &mut built).unwrap_or_else(|e| panic!("{e}"));
        let orc = OrcJit::new().expect("a JIT");
        orc.add_module(&built, 2).expect("compiles");
        // SAFETY: the functions of this module, with these signatures
        let (s, u, fu): (extern "C" fn(i8) -> i64, extern "C" fn(i8) -> i64, extern "C" fn(i8) -> f64) = unsafe {
            (
                std::mem::transmute(orc.lookup("s").expect("s")),
                std::mem::transmute(orc.lookup("u").expect("u")),
                std::mem::transmute(orc.lookup("fu").expect("fu")),
            )
        };
        let vm = Vm::new();
        vm.set_leak_report(false);
        vm.add_source(SRC).unwrap_or_else(|e| panic!("{e}"));
        for x in [-56i8, 0, 7, 127, -1] {
            assert_eq!(vm.call("s", &[Value::Int(i64::from(x))]), Ok(Value::Int(s(x))), "s({x})");
            assert_eq!(vm.call("u", &[Value::Int(i64::from(x))]), Ok(Value::Int(u(x))), "u({x})");
            assert_eq!(vm.call("fu", &[Value::Int(i64::from(x))]), Ok(Value::Float(fu(x))), "fu({x})");
        }
        assert_eq!((s(-56), u(-56), fu(-56)), (-56, 200, 200.0));
    }

    /// One instance per set of types, named after them; the generic functions are gone.
    #[test]
    fn mlir_specialization_makes_one_instance_per_set_of_types() {
        use std::sync::Arc;
        let ctx = Arc::new(dark_lang_dil::parser::ir::context::Context::new());
        let module = dark_lang_dil::vm::parse_module(&ctx, PROGRAM, "generic.dil").expect("parses");
        let compiled = crate::frontend::Compiled { ctx, module };
        let context = jit::context();
        let mut built = crate::build::build(&context, &compiled).unwrap_or_else(|e| panic!("{e}"));
        assert_eq!(specialize(&mut built), Ok(4));
        assert!(built.as_operation().verify(), "verifies:\n{}", built.as_operation());
        let printed = built.as_operation().to_string();
        for name in ["@poly$i64", "@poly$f64", "@shift$i32", "@shift$f32"] {
            assert!(printed.contains(name), "{name}:\n{printed}");
        }
        assert!(!printed.contains("gen."), "no gen op or type is left:\n{printed}");
    }

    /// A generic function nothing calls is dropped by lowering, so the rest still reaches LLVM.
    #[test]
    fn an_uncalled_generic_function_is_dropped_when_lowering() {
        use std::sync::Arc;
        let ctx = Arc::new(dark_lang_dil::parser::ir::context::Context::new());
        let module = dark_lang_dil::vm::parse_module(
            &ctx,
            "func.func @twice(%a: !gen.t<0: number>) -> !gen.t<0: number> {\n %s = gen.add %a, %a : !gen.t<0: number>\n func.return %s : !gen.t<0: number>\n}\n\
             func.func @answer() -> i64 {\n %c = arith.constant 42 : i64\n func.return %c : i64\n}",
            "lib.dil",
        )
        .expect("parses");
        let compiled = crate::frontend::Compiled { ctx, module };
        let context = jit::context();
        let mut built = crate::build::build(&context, &compiled).unwrap_or_else(|e| panic!("{e}"));
        jit::lower(&context, &mut built).unwrap_or_else(|e| panic!("{e}"));
        let orc = crate::orc::OrcJit::new().expect("a JIT");
        orc.add_module(&built, 2).expect("compiles");
        // SAFETY: a function of this module, with this signature
        let answer: extern "C" fn() -> i64 = unsafe { std::mem::transmute(orc.lookup("answer").expect("answer")) };
        assert_eq!(answer(), 42);
    }

    /// What the native path leaves to MLIR: a generic function MLIR can hold stays generic, a value parameter as a memref's or a vector's size
    /// and an allocation of a parameter's size included; one with a parameter in a struct is specialized in DIL, and so is a generic function
    /// that calls one MLIR cannot hold.
    const MIXED: &str = "!T = !gen.t<0: number>\n!R = struct<reorder, t: i8, a: !T, b: !T>\n\
                         func.func @poly(%x: !T, %a: !T) -> !T {\n %xx = gen.mul %x, %x : !T\n %r = gen.add %xx, %a : !T\n func.return %r : !T\n}\n\
                         func.func @first(%m: memref<#gen.v<1>x!T>) -> !T {\n %z = arith.constant 0 : index\n %v = memref.load %m[%z] : memref<#gen.v<1>x!T>\n func.return %v : !T\n}\n\
                         func.func @same(%m: memref<#gen.v<1>x!T>) -> memref<#gen.v<1>x!T> {\n func.return %m : memref<#gen.v<1>x!T>\n}\n\
                         func.func @made(%x: !T, %like: memref<#gen.v<1>x!T>) -> !T {\n %m = memref.alloca() : memref<#gen.v<1>x!T>\n %z = arith.constant 0 : index\n \
                         memref.store %x, %m[%z] : memref<#gen.v<1>x!T>\n %v = memref.load %m[%z] : memref<#gen.v<1>x!T>\n func.return %v : !T\n}\n\
                         func.func @lanes(%v: vector<#gen.v<1>x!T>) -> vector<#gen.v<1>x!T> {\n %s = gen.add %v, %v : vector<#gen.v<1>x!T>\n func.return %s : vector<#gen.v<1>x!T>\n}\n\
                         func.func @lane1(%v: vector<#gen.v<0>xi64>) -> i64 {\n %e = vector.extract %v[1] : i64 from vector<#gen.v<0>xi64>\n func.return %e : i64\n}\n\
                         func.func @at0(%a: array<#gen.v<1>x!T>) -> !T {\n %x = array.extract %a, 0 : array<#gen.v<1>x!T>\n func.return %x : !T\n}\n\
                         func.func @pick(%x: !T) -> !T {\n %r = gen.mul %x, %x : !T\n func.return %r : !T\n}\n\
                         func.func @sum(%p: !R) -> !T {\n %a = struct.extract %p, a : !R\n %b = struct.extract %p, b : !R\n %s = gen.add %a, %b : !T\n func.return %s : !T\n}\n\
                         func.func @twice_sum(%x: !T) -> !T {\n %t = arith.constant 1 : i8\n %p = struct.make %t, %x, %x : !R\n %s = func.call @sum(%p) : (!R) -> !T\n func.return %s : !T\n}\n\
                         func.func @pi(%x: i64) -> i64 {\n %r = func.call @poly(%x, %x) : (i64, i64) -> i64\n func.return %r : i64\n}\n\
                         func.func @pf(%x: f64) -> f64 {\n %r = func.call @poly(%x, %x) : (f64, f64) -> f64\n func.return %r : f64\n}\n\
                         func.func @fi(%x: i64) -> i64 {\n %m = memref.alloca() : memref<4xi64>\n %z = arith.constant 0 : index\n memref.store %x, %m[%z] : memref<4xi64>\n \
                         %s = func.call @same(%m) : (memref<4xi64>) -> memref<4xi64>\n %r = func.call @first(%s) : (memref<4xi64>) -> i64\n func.return %r : i64\n}\n\
                         func.func @mi(%x: i64) -> i64 {\n %m = memref.alloca() : memref<3xi64>\n %r = func.call @made(%x, %m) : (i64, memref<3xi64>) -> i64\n func.return %r : i64\n}\n\
                         func.func @ti(%x: i64) -> i64 {\n %r = func.call @twice_sum(%x) : (i64) -> i64\n func.return %r : i64\n}\n\
                         func.func @sq(%x: i64) -> i64 {\n %r = gen.mul %x, %x : i64\n func.return %r : i64\n}\n\
                         func.func @vi(%x: i64) -> i64 {\n %v = vector.splat %x : vector<4xi64>\n %d = func.call @lanes(%v) : (vector<4xi64>) -> vector<4xi64>\n \
                         %e = vector.extract %d[2] : i64 from vector<4xi64>\n %l = func.call @lane1(%d) : (vector<4xi64>) -> i64\n %r = arith.addi %e, %l : i64\n func.return %r : i64\n}\n\
                         func.func @ai(%x: i64) -> i64 {\n %a = array.make %x, %x, %x : array<3xi64>\n %r = func.call @at0(%a) : (array<3xi64>) -> i64\n \
                         %p = func.call @pick(%r) : (i64) -> i64\n func.return %p : i64\n}";

    #[test]
    fn the_native_path_leaves_to_mlir_only_what_it_can_specialize() {
        let context = jit::context();
        let both = crate::frontend::compile_both(&context, MIXED).unwrap_or_else(|e| panic!("{e}"));
        let printed = both.mlir.as_operation().to_string();
        // these reached MLIR generic, and their calls are `gen.call`s
        for call in ["poly", "first", "same", "made", "lanes", "lane1", "at0", "sum", "twice_sum"] {
            assert!(printed.contains(&format!("gen.call @{call}(")), "{call}:\n{printed}");
            assert!(!printed.contains(&format!("@{call}$")), "no DIL instance or entry of {call}:\n{printed}");
        }
        // a value parameter in a memref is `?`, and `gen.dims` says which (input 0, dimension 0 is parameter 1; for `same`, result 0 too)
        assert!(printed.contains("memref<?x!gen.param<0>>"), "{printed}");
        assert!(printed.contains("gen.dims = array<i64: 0, 0, 0, 1>"), "{printed}");
        assert!(printed.contains("gen.dims = array<i64: 0, 0, 0, 1, 1, 0, 0, 1>"), "{printed}");
        // in a vector it is a placeholder number, so any vector op takes it; an allocation of it takes its size from `gen.value`
        assert!(printed.contains("vector<1048577x!gen.param<0>>") && printed.contains("vector<1048576xi64>"), "{printed}");
        assert!(printed.contains("gen.value 1 : index"), "{printed}");
        // a struct or array with a parameter in it is the `gen` dialect's, in declared order with its layout flags (0 C's, 1 `reorder`), and
        // its calls say what they bind (`gen.types`)
        assert!(printed.contains("!gen.struct<[i8, !gen.param<0>, !gen.param<0>], 1>"), "{printed}");
        assert!(printed.contains("!gen.array<-2, !gen.param<0>>"), "{printed}");
        assert!(printed.contains("gen.extractvalue") && printed.contains("gen.types = [i64]"), "{printed}");
        // MLIR's instances have the sizes their calls give: `first$i64$4` takes a `memref<4xi64>`
        let mut module = both.mlir;
        assert_eq!(specialize(&mut module), Ok(11));
        let specialized = module.as_operation().to_string();
        assert!(module.as_operation().verify(), "verifies:\n{specialized}");
        assert!(specialized.contains("@first$i64$4(%arg0: memref<4xi64>)"), "{specialized}");
        assert!(specialized.contains("@same$i64$4(%arg0: memref<4xi64>) -> memref<4xi64>"), "{specialized}");
        // the body still sees `?`, through a cast that canonicalization folds
        assert!(specialized.contains("memref.cast %arg0 : memref<4xi64> to memref<?xi64>"), "{specialized}");
        // the vector has its size, and the allocation's size is the number
        assert!(specialized.contains("@lanes$i64$4(%arg0: vector<4xi64>) -> vector<4xi64>"), "{specialized}");
        assert!(specialized.contains("@lane1$4(%arg0: vector<4xi64>) -> i64"), "{specialized}");
        assert!(specialized.contains("@made$i64$3(") && specialized.contains("arith.constant 3 : index"), "{specialized}");
        // the struct and the array are `llvm`'s, and their fields are read with `llvm.extractvalue`
        assert!(specialized.contains("!llvm.array<3 x i64>"), "{specialized}");
        assert!(specialized.contains("llvm.extractvalue"), "{specialized}");
        // the `reorder` struct is placed as DIL places it (`physical_order_for`, asked): the `i64`s before the `i8`
        assert!(specialized.contains("!llvm.struct<(i64, i64, i8)>"), "{specialized}");
        assert!(!specialized.contains("gen."), "{specialized}");
        // the VM's copy of the IR has no generic function left
        let mut vm_text = String::new();
        dark_lang_dil::parser::ir::dumper::Writer::new(&mut vm_text)
            .write_module(&both.vm.ctx, &both.vm.module)
            .expect("prints");
        assert!(!vm_text.contains("gen."), "{vm_text}");
    }

    /// The native path end to end on the mixed program: MLIR and DIL instances together, with the VM's answers.
    #[test]
    fn the_native_path_runs_generic_code_as_the_vm_does() {
        use dark_lang_dil::vm::{Value, Vm};

        use crate::orc::OrcJit;

        let context = jit::context();
        let compiled = crate::frontend::compile(MIXED).unwrap_or_else(|e| panic!("{e}"));
        let mut built = crate::build::build(&context, &compiled).unwrap_or_else(|e| panic!("{e}"));
        jit::lower(&context, &mut built).unwrap_or_else(|e| panic!("{e}"));
        let orc = OrcJit::new().expect("a JIT");
        orc.add_module(&built, 2).expect("compiles");
        // SAFETY: the functions of this module, with these signatures
        type I = extern "C" fn(i64) -> i64;
        let (pi, pf, fi, ti, sq, mi, vi, ai): (I, extern "C" fn(f64) -> f64, I, I, I, I, I, I) = unsafe {
            (
                std::mem::transmute(orc.lookup("pi").expect("pi")),
                std::mem::transmute(orc.lookup("pf").expect("pf")),
                std::mem::transmute(orc.lookup("fi").expect("fi")),
                std::mem::transmute(orc.lookup("ti").expect("ti")),
                // a `gen` op on a concrete type, lowered by `gen-specialize` natively and by `lower-gen` for the VM
                std::mem::transmute(orc.lookup("sq").expect("sq")),
                std::mem::transmute(orc.lookup("mi").expect("mi")),
                std::mem::transmute(orc.lookup("vi").expect("vi")),
                std::mem::transmute(orc.lookup("ai").expect("ai")),
            )
        };
        let vm = Vm::new();
        vm.set_leak_report(false);
        vm.add_source(MIXED).unwrap_or_else(|e| panic!("{e}"));
        for x in [-3i64, 0, 5] {
            assert_eq!(vm.call("pi", &[Value::Int(x)]), Ok(Value::Int(pi(x))), "pi({x})");
            assert_eq!(vm.call("fi", &[Value::Int(x)]), Ok(Value::Int(fi(x))), "fi({x})");
            assert_eq!(vm.call("ti", &[Value::Int(x)]), Ok(Value::Int(ti(x))), "ti({x})");
            assert_eq!(vm.call("sq", &[Value::Int(x)]), Ok(Value::Int(sq(x))), "sq({x})");
            assert_eq!(vm.call("mi", &[Value::Int(x)]), Ok(Value::Int(mi(x))), "mi({x})");
            assert_eq!(vm.call("vi", &[Value::Int(x)]), Ok(Value::Int(vi(x))), "vi({x})");
            assert_eq!(vm.call("ai", &[Value::Int(x)]), Ok(Value::Int(ai(x))), "ai({x})");
        }
        assert_eq!(vm.call("pf", &[Value::Float(1.5)]), Ok(Value::Float(pf(1.5))));
        assert_eq!((pi(3), fi(7), ti(4), sq(-6), mi(9), vi(5), ai(6)), (12, 7, 8, 36, 9, 20, 36));
    }

    /// An allocation of a parameter's size when the call's size is not known (`?`): the instance takes it from the argument it came from.
    #[test]
    fn an_allocation_takes_a_size_that_is_not_known_from_the_argument() {
        use crate::orc::OrcJit;
        const SRC: &str = "!T = !gen.t<0: number>\n\
            func.func @fill(%x: !T, %like: memref<#gen.v<1>x!T>) -> !T {\n %m = memref.alloca() : memref<#gen.v<1>x!T>\n %c = arith.constant 0 : index\n \
            %n = memref.dim %m, %c : memref<#gen.v<1>x!T>\n %last = arith.subi %n, %c : index\n memref.store %x, %m[%c] : memref<#gen.v<1>x!T>\n \
            %v = memref.load %m[%c] : memref<#gen.v<1>x!T>\n func.return %v : !T\n}\n\
            func.func @size(%x: i64, %n: index) -> index {\n %m = memref.alloca(%n) : memref<?xi64>\n %r = func.call @fill(%x, %m) : (i64, memref<?xi64>) -> i64\n \
            %ri = arith.index_cast %r : i64 to index\n %c = arith.constant 0 : index\n %d = memref.dim %m, %c : memref<?xi64>\n %out = arith.addi %d, %ri : index\n func.return %out : index\n}";
        let context = jit::context();
        let compiled = crate::frontend::compile(SRC).unwrap_or_else(|e| panic!("{e}"));
        let mut built = crate::build::build(&context, &compiled).unwrap_or_else(|e| panic!("{e}"));
        assert!(built.as_operation().to_string().contains("gen.call @fill"), "{}", built.as_operation());
        let mut probe = Module::parse(&context, &built.as_operation().to_string()).expect("prints back");
        specialize(&mut probe).unwrap_or_else(|e| panic!("{e}"));
        let text = probe.as_operation().to_string();
        assert!(text.contains("memref.dim %arg1"), "the size of the argument:\n{text}");
        jit::lower(&context, &mut built).unwrap_or_else(|e| panic!("{e}"));
        let orc = OrcJit::new().expect("a JIT");
        orc.add_module(&built, 2).expect("compiles");
        // SAFETY: a function of this module, with this signature
        let size: extern "C" fn(i64, usize) -> usize = unsafe { std::mem::transmute(orc.lookup("size").expect("size")) };
        assert_eq!(size(7, 5), 12);
        // the VM's instance (specialized in DIL) takes it the same way
        let vm = dark_lang_dil::vm::Vm::new();
        vm.set_leak_report(false);
        vm.add_source(SRC).unwrap_or_else(|e| panic!("{e}"));
        let args = [dark_lang_dil::vm::Value::Int(7), dark_lang_dil::vm::Value::Int(5)];
        assert_eq!(vm.call("size", &args), Ok(dark_lang_dil::vm::Value::Int(size(7, 5) as i64)));
    }

    /// A scalable size beside a value parameter (`vector<[4]x#gen.v<1>x…>`): the placeholder keeps the vector's scalable flags, so the
    /// instance is `vector<[4]x2x…>`. Checked as MLIR only: running it needs a CPU with scalable vectors.
    #[test]
    fn a_scalable_size_stays_beside_a_value_parameter() {
        const SRC: &str = "!T = !gen.t<0: number>\n\
            func.func @twice(%v: vector<[4]x#gen.v<1>x!T>) -> vector<[4]x#gen.v<1>x!T> {\n %s = gen.add %v, %v : vector<[4]x#gen.v<1>x!T>\n \
            func.return %s : vector<[4]x#gen.v<1>x!T>\n}\n\
            func.func @go(%v: vector<[4]x2xf32>) -> vector<[4]x2xf32> {\n %r = func.call @twice(%v) : (vector<[4]x2xf32>) -> vector<[4]x2xf32>\n \
            func.return %r : vector<[4]x2xf32>\n}";
        let context = jit::context();
        let compiled = crate::frontend::compile(SRC).unwrap_or_else(|e| panic!("{e}"));
        let mut built = crate::build::build(&context, &compiled).unwrap_or_else(|e| panic!("{e}"));
        let printed = built.as_operation().to_string();
        assert!(printed.contains("vector<[4]x1048577x!gen.param<0>>") && printed.contains("gen.call @twice("), "{printed}");
        assert_eq!(specialize(&mut built), Ok(1));
        let specialized = built.as_operation().to_string();
        assert!(built.as_operation().verify(), "{specialized}");
        assert!(specialized.contains("@twice$f32$2(%arg0: vector<[4]x2xf32>) -> vector<[4]x2xf32>"), "{specialized}");
        assert!(specialized.contains("arith.addf"), "{specialized}");
    }

    /// What DIL lays out by the sizes of the types crosses a call: a `reorder` struct returned to concrete code (its fields placed by the
    /// instance's types), a packed struct (the integer of its bits, as `lower-packed` makes it), and an op MLIR does not take on a parameter
    /// (`llvm.load` of one), deferred as `gen.op`. DIL's rules are asked, not copied, and the answers are the VM's.
    const ACROSS: &str = "!T = !gen.t<0: number>\n\
        func.func @wrap(%x: !T) -> struct<reorder, t: i8, v: !T> {\n %t = arith.constant 3 : i8\n %u = struct.make %t, %x : struct<reorder, t: i8, v: !T>\n func.return %u : struct<reorder, t: i8, v: !T>\n}\n\
        func.func @pk(%x: !T, %y: !T) -> struct<packed, a: !T, b: !T> {\n %p = struct.make %x, %y : struct<packed, a: !T, b: !T>\n \
        func.return %p : struct<packed, a: !T, b: !T>\n}\n\
        func.func @second(%p: struct<packed, a: !T, b: !T>) -> !T {\n %b = struct.extract %p, b : struct<packed, a: !T, b: !T>\n func.return %b : !T\n}\n\
        func.func @deref(%p: !llvm.ptr) -> !T {\n %v = llvm.load %p : !llvm.ptr -> !T\n func.return %v : !T\n}\n\
        func.func @ui(%x: i64) -> i64 {\n %u = func.call @wrap(%x) : (i64) -> struct<reorder, t: i8, v: i64>\n %v = struct.extract %u, v : struct<reorder, t: i8, v: i64>\n \
        %t = struct.extract %u, t : struct<reorder, t: i8, v: i64>\n %w = arith.extsi %t : i8 to i64\n %r = arith.addi %v, %w : i64\n func.return %r : i64\n}\n\
        func.func @uf(%x: f32) -> i64 {\n %u = func.call @wrap(%x) : (f32) -> struct<reorder, t: i8, v: f32>\n %t = struct.extract %u, t : struct<reorder, t: i8, v: f32>\n \
        %r = arith.extsi %t : i8 to i64\n func.return %r : i64\n}\n\
        func.func @pi(%x: i8, %y: i8) -> i8 {\n %p = func.call @pk(%x, %y) : (i8, i8) -> struct<packed, a: i8, b: i8>\n \
        %b = func.call @second(%p) : (struct<packed, a: i8, b: i8>) -> i8\n %a = struct.extract %p, a : struct<packed, a: i8, b: i8>\n %r = arith.subi %b, %a : i8\n func.return %r : i8\n}\n\
        func.func @di(%x: i64) -> i64 {\n %one = arith.constant 1 : i64\n %p = llvm.alloca %one x i64 : (i64) -> !llvm.ptr\n llvm.store %x, %p : i64, !llvm.ptr\n \
        %v = func.call @deref(%p) : (!llvm.ptr) -> i64\n func.return %v : i64\n}";

    #[test]
    fn layouts_dil_chooses_cross_calls_into_mlir_instances() {
        use dark_lang_dil::vm::{Value, Vm};

        use crate::orc::OrcJit;

        let context = jit::context();
        let compiled = crate::frontend::compile(ACROSS).unwrap_or_else(|e| panic!("{e}"));
        let mut built = crate::build::build(&context, &compiled).unwrap_or_else(|e| panic!("{e}"));
        let printed = built.as_operation().to_string();
        // all four reached MLIR generic; the two structs are the `gen` dialect's, the load waits as `gen.op`
        for call in ["wrap", "pk", "second", "deref"] {
            assert!(printed.contains(&format!("gen.call @{call}(")), "{call}:\n{printed}");
        }
        assert!(printed.contains("!gen.struct<[i8, !gen.param<0>], 1>") && printed.contains("!gen.struct<[!gen.param<0>, !gen.param<0>], 2>"), "{printed}");
        assert!(printed.contains("\"gen.op\"") && printed.contains("deferred = \"llvm.load\""), "{printed}");
        let mut probe = Module::parse(&context, &printed).expect("prints back");
        specialize(&mut probe).unwrap_or_else(|e| panic!("{e}"));
        let specialized = probe.as_operation().to_string();
        // DIL's forms: the `reorder` struct the most aligned field first, the packed struct of two `i8`s an `i16`, the load an `llvm.load` again
        assert!(specialized.contains("@wrap$i64(%arg0: i64) -> !llvm.struct<(i64, i8)>"), "{specialized}");
        assert!(specialized.contains("@wrap$f32(%arg0: f32) -> !llvm.struct<(f32, i8)>"), "{specialized}");
        assert!(specialized.contains("@pk$i8(%arg0: i8, %arg1: i8) -> i16"), "{specialized}");
        assert!(specialized.contains("llvm.load") && !specialized.contains("gen."), "{specialized}");

        jit::lower(&context, &mut built).unwrap_or_else(|e| panic!("{e}"));
        let orc = OrcJit::new().expect("a JIT");
        orc.add_module(&built, 2).expect("compiles");
        // SAFETY: the functions of this module, with these signatures
        let (ui, uf, pi, di): (extern "C" fn(i64) -> i64, extern "C" fn(f32) -> i64, extern "C" fn(i8, i8) -> i8, extern "C" fn(i64) -> i64) = unsafe {
            (
                std::mem::transmute(orc.lookup("ui").expect("ui")),
                std::mem::transmute(orc.lookup("uf").expect("uf")),
                std::mem::transmute(orc.lookup("pi").expect("pi")),
                std::mem::transmute(orc.lookup("di").expect("di")),
            )
        };
        let vm = Vm::new();
        vm.set_leak_report(false);
        vm.add_source(ACROSS).unwrap_or_else(|e| panic!("{e}"));
        for x in [-5i64, 0, 77] {
            assert_eq!(vm.call("ui", &[Value::Int(x)]), Ok(Value::Int(ui(x))), "ui({x})");
            assert_eq!(vm.call("di", &[Value::Int(x)]), Ok(Value::Int(di(x))), "di({x})");
        }
        for x in [1.5f32, -2.0] {
            assert_eq!(vm.call("uf", &[Value::Float(f64::from(x))]), Ok(Value::Int(uf(x))), "uf({x})");
        }
        assert_eq!(vm.call("pi", &[Value::Int(3), Value::Int(10)]), Ok(Value::Int(i64::from(pi(3, 10)))));
        // the tag the instance put in is read where concrete code looks for it; `pi` reads the packed struct back
        assert_eq!((ui(7), uf(1.5), pi(3, 10), di(42)), (10, 3, 7, 42));
    }

    #[test]
    fn sizeof_alignof_and_unsigned_ops_match_between_mlir_and_vm() {
        use dark_lang_dil::vm::{Value, Vm};
        use crate::orc::OrcJit;

        let src = "func.func @layout_sum(%x: !gen.t<0>) -> index {\n\
                     %s = gen.sizeof : !gen.t<0>\n\
                     %a = gen.alignof : !gen.t<0>\n\
                     %r = arith.addi %s, %a : index\n\
                     func.return %r : index\n\
                   }\n\
                   func.func @udiv(%a: !gen.t<0: integer>, %b: !gen.t<0: integer>) -> !gen.t<0: integer> {\n\
                     %q = gen.div %a, %b {unsigned} : !gen.t<0: integer>\n\
                     func.return %q : !gen.t<0: integer>\n\
                   }\n\
                   func.func @s_i64(%x: i64) -> index {\n %r = func.call @layout_sum(%x) : (i64) -> index\n func.return %r : index\n}\n\
                   func.func @u8_div(%a: i8, %b: i8) -> i8 {\n %r = func.call @udiv(%a, %b) : (i8, i8) -> i8\n func.return %r : i8\n}";
        let context = jit::context();
        let compiled = crate::frontend::compile(src).unwrap_or_else(|e| panic!("{e}"));
        let mut built = crate::build::build(&context, &compiled).unwrap_or_else(|e| panic!("{e}"));
        let printed = built.as_operation().to_string();
        assert!(printed.contains("gen.sizeof") && printed.contains("gen.alignof"), "{printed}");

        jit::lower(&context, &mut built).unwrap_or_else(|e| panic!("{e}"));
        let orc = OrcJit::new().expect("a JIT");
        orc.add_module(&built, 2).expect("compiles");
        // SAFETY: signatures match the DIL functions above
        let (s_i64, u8_div): (extern "C" fn(i64) -> i64, extern "C" fn(u8, u8) -> u8) = unsafe {
            (
                std::mem::transmute(orc.lookup("s_i64").expect("s_i64")),
                std::mem::transmute(orc.lookup("u8_div").expect("u8_div")),
            )
        };
        let vm = Vm::new();
        vm.set_leak_report(false);
        vm.add_source(src).unwrap_or_else(|e| panic!("{e}"));
        assert_eq!(s_i64(0), 16);
        assert_eq!(vm.call("s_i64", &[Value::Int(0)]), Ok(Value::Int(16)));
        assert_eq!(u8_div(200, 2), 100);
        assert_eq!(vm.call("u8_div", &[Value::Int(200), Value::Int(2)]), Ok(Value::Int(100)));
    }

    /// `gen.drop` in a native instance calls what the generic call names for the type, also through a nested generic call,
    /// and is nothing without one: the VM's answers.
    #[test]
    fn gen_drop_calls_the_instances_drop_function_natively_as_the_vm_does() {
        use dark_lang_dil::vm::{Value, Vm};

        use crate::orc::OrcJit;

        // dropping a counter adds one to it
        const DROPS: &str = "func.func @record(%m: memref<1xi64>) {\n\
              %z = arith.constant 0 : index\n\
              %one = arith.constant 1 : i64\n\
              %old = memref.load %m[%z] : memref<1xi64>\n\
              %new = arith.addi %old, %one : i64\n\
              memref.store %new, %m[%z] : memref<1xi64>\n\
              func.return\n\
            }\n\
            func.func @done(%x: !gen.t<0>) {\n gen.drop %x : !gen.t<0>\n func.return\n }\n\
            func.func @twice(%x: !gen.t<0>, %y: !gen.t<0>) {\n\
              func.call @done(%x) : (!gen.t<0>) -> ()\n\
              func.call @done(%y) : (!gen.t<0>) -> ()\n\
              func.return\n\
            }\n\
            func.func @f(%start: i64) -> i64 {\n\
              %c = memref.alloca() : memref<1xi64>\n\
              %z = arith.constant 0 : index\n\
              memref.store %start, %c[%z] : memref<1xi64>\n\
              func.call @twice(%c, %c) {drops = [@record]} : (memref<1xi64>, memref<1xi64>) -> ()\n\
              func.call @done(%c) : (memref<1xi64>) -> ()\n\
              %r = memref.load %c[%z] : memref<1xi64>\n\
              func.return %r : i64\n\
            }";

        let context = jit::context();
        let compiled = crate::frontend::compile(DROPS).unwrap_or_else(|e| panic!("{e}"));
        let mut built = crate::build::build(&context, &compiled).unwrap_or_else(|e| panic!("{e}"));
        let printed = built.as_operation().to_string();
        assert!(printed.contains("gen.drop") && printed.contains("gen.drops = [@record]"), "{printed}");
        jit::lower(&context, &mut built).unwrap_or_else(|e| panic!("{e}"));
        let orc = OrcJit::new().expect("a JIT");
        orc.add_module(&built, 2).expect("compiles");
        // SAFETY: a function of this module, with this signature
        let f: extern "C" fn(i64) -> i64 = unsafe { std::mem::transmute(orc.lookup("f").expect("f")) };

        let vm = Vm::new();
        vm.set_leak_report(false);
        vm.add_source(DROPS).unwrap_or_else(|e| panic!("{e}"));
        assert_eq!(vm.call("f", &[Value::Int(5)]), Ok(Value::Int(f(5))));
        // two drops through `twice`, none through the plain call
        assert_eq!(f(40), 42);
    }

    /// `gen-specialize` refuses a `gen.drop` of a type the call says is consumed by hand.
    #[test]
    fn gen_specialize_refuses_to_drop_a_value_consumed_by_hand() {
        const SRC: &str = "func.func @done(%x: !gen.t<0>) {\n gen.drop %x : !gen.t<0>\n func.return\n }\n\
            func.func @f(%a: i64) {\n func.call @done(%a) {drops = [\"explicit\"]} : (i64) -> ()\n func.return\n }";
        let context = jit::context();
        let compiled = crate::frontend::compile(SRC).unwrap_or_else(|e| panic!("{e}"));
        let mut built = crate::build::build(&context, &compiled).unwrap_or_else(|e| panic!("{e}"));
        let error = jit::lower(&context, &mut built).expect_err("an explicit value is dropped").to_string();
        assert!(error.contains("consumed by hand"), "{error}");
    }

    #[test]
    fn the_verifier_rejects_mismatched_operands() {
        let context = jit::context();
        let bad = "func.func @f(%a: !gen.param<0>, %b: !gen.param<1>) -> !gen.param<0> {
  %s = gen.add %a, %b : !gen.param<0>
  return %s : !gen.param<0>
}";
        let parsed = Module::parse(&context, bad);
        assert!(parsed.is_none_or(|m| !m.as_operation().verify()), "operands of two parameters are not the same type");
    }
}
