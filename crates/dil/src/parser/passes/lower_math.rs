//! `lower-math`: a `math` function on a float becomes a call of the library function of that name.
//!
//! ```text
//! %r = math.sin %x : f32      =>   %r = func.call @sinf(%x) : (f32) -> f32
//! %r = math.sin %y : f64      =>   %r = func.call @sin(%y) : (f64) -> f64
//! ```
//!
//! The program declares what it calls (`func.func private @sinf(f32) -> f32`), as it does for `@malloc`: which math
//! library backs a program is its choice. A target with an instruction for the function does not run this pass.
//! Only scalar `f32` and `f64` are lowered. What no C function is but is easy to write is written out: `absi` is a select,
//! `rsqrt` is `1 / sqrt`, `isnan` is an unordered comparison with itself and `fpowi` is `pow` of the converted exponent.
//! The others (`ipowi`, `ctpop` and its kin, `isinf`, `isfinite`, `isnormal`, `bswap`, and anything on a vector or a tensor)
//! are left as they are, for a target that has an instruction for them.

use smallvec::smallvec;

use crate::parser::{
    ir::{
        attr::AttrValue,
        ids::ValueId,
        loc::TokenSpanIndex,
        types::{FloatKind, Type},
    },
    rewrite::{GreedyConfig, OpSpec, PatternPass, PatternSet},
};

/// The `math` ops and the C function each is.
const FUNCTIONS: &[(&str, &str)] = &[
    ("math.absf", "fabs"),
    ("math.acos", "acos"),
    ("math.acosh", "acosh"),
    ("math.asin", "asin"),
    ("math.asinh", "asinh"),
    ("math.atan", "atan"),
    ("math.atan2", "atan2"),
    ("math.atanh", "atanh"),
    ("math.cbrt", "cbrt"),
    ("math.ceil", "ceil"),
    ("math.copysign", "copysign"),
    ("math.cos", "cos"),
    ("math.cosh", "cosh"),
    ("math.erf", "erf"),
    ("math.erfc", "erfc"),
    ("math.exp", "exp"),
    ("math.exp2", "exp2"),
    ("math.expm1", "expm1"),
    ("math.floor", "floor"),
    ("math.fma", "fma"),
    ("math.log", "log"),
    ("math.log10", "log10"),
    ("math.log1p", "log1p"),
    ("math.log2", "log2"),
    ("math.powf", "pow"),
    ("math.round", "round"),
    ("math.roundeven", "roundeven"),
    ("math.sin", "sin"),
    ("math.sinh", "sinh"),
    ("math.sqrt", "sqrt"),
    ("math.tan", "tan"),
    ("math.tanh", "tanh"),
    ("math.trunc", "trunc"),
];

pub fn lower_math() -> PatternPass {
    let mut set = PatternSet::new();
    for &(op, function) in FUNCTIONS {
        set.on(op).named("math-to-libm").run(move |rw, op| {
            let operands: Vec<ValueId> = rw
                .module()
                .op(op)
                .operands
                .iter()
                .map(|u| u.value)
                .collect();
            let ty = rw.module().value(*rw.results(op).first()?).ty;
            let suffix = match rw.ctx().get_type(ty)? {
                Type::Float(FloatKind::F32) => "f",
                Type::Float(FloatKind::F64) => "",
                _ => return None,
            };
            let name = rw.module().intern_ident(&format!("{function}{suffix}"));
            let sym = rw.ctx().intern_attr(AttrValue::SymbolRef(
                smallvec![name],
                TokenSpanIndex::INVALID,
            ));
            rw.replace_with(
                op,
                OpSpec::new("func.call")
                    .operands(&operands)
                    .result(ty)
                    .attr("callee", sym),
            )
        });
    }
    // `|x|` of an integer: negated when it is below zero
    set.on("math.absi").named("math-absi").run(|rw, op| {
        let [x] = rw.operands::<1>(op)?;
        let ty = rw.module().value(x).ty;
        if !matches!(rw.ctx().get_type(ty)?, Type::Integer(_) | Type::Signed(_)) {
            return None;
        }
        let zero_attr = {
            let id = rw.module().intern_int(0);
            let inner = rw
                .ctx()
                .intern_attr(AttrValue::Int(id, TokenSpanIndex::INVALID));
            rw.ctx().intern_attr(AttrValue::Typed {
                value: inner,
                ty,
                span: TokenSpanIndex::INVALID,
            })
        };
        let zero = rw.constant(op, zero_attr, ty);
        let negated = rw.create_before(
            op,
            OpSpec::new("arith.subi").operands(&[zero, x]).result(ty),
        );
        let negated = rw.results(negated)[0];
        let i1 = rw.ctx().intern_type(Type::Integer(1));
        let slt = rw.module().intern_string("slt");
        let predicate = rw
            .ctx()
            .intern_attr(AttrValue::Str(slt, TokenSpanIndex::INVALID));
        let below = rw.create_before(
            op,
            OpSpec::new("arith.cmpi")
                .operands(&[x, zero])
                .result(i1)
                .attr("predicate", predicate),
        );
        let below = rw.results(below)[0];
        rw.replace_with(
            op,
            OpSpec::new("arith.select")
                .operands(&[below, negated, x])
                .result(ty),
        )
    });
    // `1 / sqrt(x)`
    set.on("math.rsqrt").named("math-rsqrt").run(|rw, op| {
        let [x] = rw.operands::<1>(op)?;
        let ty = rw.module().value(x).ty;
        let suffix = match rw.ctx().get_type(ty)? {
            Type::Float(FloatKind::F32) => "f",
            Type::Float(FloatKind::F64) => "",
            _ => return None,
        };
        let name = rw.module().intern_ident(&format!("sqrt{suffix}"));
        let sym = rw.ctx().intern_attr(AttrValue::SymbolRef(
            smallvec![name],
            TokenSpanIndex::INVALID,
        ));
        let root = rw.create_before(
            op,
            OpSpec::new("func.call")
                .operand(x)
                .result(ty)
                .attr("callee", sym),
        );
        let root = rw.results(root)[0];
        let one = {
            let real = dark_lang_common::value_store::Real::new(
                rug::Integer::from(10),
                rug::Integer::from(-1),
                true,
            );
            let inner = rw.ctx().intern_attr(AttrValue::Real(
                rw.module().buf.value_store.intern_real(real),
                TokenSpanIndex::INVALID,
            ));
            let typed = rw.ctx().intern_attr(AttrValue::Typed {
                value: inner,
                ty,
                span: TokenSpanIndex::INVALID,
            });
            rw.constant(op, typed, ty)
        };
        rw.replace_with(
            op,
            OpSpec::new("arith.divf").operands(&[one, root]).result(ty),
        )
    });
    // not equal to itself
    set.on("math.isnan").named("math-isnan").run(|rw, op| {
        let [x] = rw.operands::<1>(op)?;
        let ty = rw.module().value(x).ty;
        if !matches!(
            rw.ctx().get_type(ty)?,
            Type::Float(FloatKind::F32 | FloatKind::F64)
        ) {
            return None;
        }
        let i1 = rw.ctx().intern_type(Type::Integer(1));
        let uno = rw.module().intern_string("uno");
        let predicate = rw
            .ctx()
            .intern_attr(AttrValue::Str(uno, TokenSpanIndex::INVALID));
        rw.replace_with(
            op,
            OpSpec::new("arith.cmpf")
                .operands(&[x, x])
                .result(i1)
                .attr("predicate", predicate),
        )
    });
    // `pow(x, (float) n)`
    set.on("math.fpowi").named("math-fpowi").run(|rw, op| {
        let [x, n] = rw.operands::<2>(op)?;
        let ty = rw.module().value(x).ty;
        let suffix = match rw.ctx().get_type(ty)? {
            Type::Float(FloatKind::F32) => "f",
            Type::Float(FloatKind::F64) => "",
            _ => return None,
        };
        let exponent = rw.create_before(op, OpSpec::new("arith.sitofp").operand(n).result(ty));
        let exponent = rw.results(exponent)[0];
        let name = rw.module().intern_ident(&format!("pow{suffix}"));
        let sym = rw.ctx().intern_attr(AttrValue::SymbolRef(
            smallvec![name],
            TokenSpanIndex::INVALID,
        ));
        rw.replace_with(
            op,
            OpSpec::new("func.call")
                .operands(&[x, exponent])
                .result(ty)
                .attr("callee", sym),
        )
    });
    PatternPass::new("lower-math", set).with_config(GreedyConfig {
        reseed: false,
        ..GreedyConfig::default()
    })
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use dark_lang_diagnostics::consumer::{Consumer, StringConsumer};

    use crate::parser::{
        pass::{PassManager, PassRegistry, Pipeline},
        passes::register_standard,
    };
    use crate::testing::convert::run;

    #[test]
    fn a_math_function_on_a_float_is_a_call_of_its_library_function() {
        let mut c = run(
            "func.func private @sinf(f32) -> f32\nfunc.func private @pow(f64, f64) -> f64\n\
            func.func @f(%x: f32, %y: f64, %v: vector<4xf32>) -> (f32, f64, vector<4xf32>) {\n %a = math.sin %x : f32\n %b = math.powf %y, %y : f64\n %c = math.exp %v : vector<4xf32>\n \
            func.return %a, %b, %c : f32, f64, vector<4xf32>\n}",
        );
        assert!(!c.has_error, "{}", c.diagnostics);
        let capture = StringConsumer::new();
        let consumer: Arc<dyn Consumer> = capture.clone();
        let codes = dark_lang_diagnostics::code_registry();
        let mut registry = PassRegistry::new();
        register_standard(&mut registry);
        let mut manager = PassManager::new();
        manager.set_pipeline(Pipeline::parse("lower-math", &registry).unwrap());
        manager
            .run(&c.ctx, &mut c.module, &consumer, &codes)
            .expect("lowers");
        let mut text = String::new();
        crate::parser::ir::dumper::Writer::new(&mut text)
            .write_module(&c.ctx, &c.module)
            .expect("prints");
        assert!(
            text.contains("= func.call @sinf(%x) : (f32) -> (f32)"),
            "{text}"
        );
        assert!(
            text.contains("= func.call @pow(%y, %y) : (f64, f64) -> (f64)"),
            "{text}"
        );
        // a vector is not a scalar: left as it is
        assert!(text.contains("math.exp %v : vector<4xf32>"), "{text}");
    }

    #[test]
    fn what_is_no_c_function_is_written_out() {
        let mut c = run(
            "func.func private @sqrtf(f32) -> f32\nfunc.func private @powf(f32, f32) -> f32\n\
            func.func @f(%i: i32, %x: f32, %n: i32) -> (i32, f32, i1, f32) {\n %a = math.absi %i : i32\n %b = math.rsqrt %x : f32\n %c = math.isnan %x : f32\n %d = math.fpowi %x, %n : f32, i32\n \
            func.return %a, %b, %c, %d : i32, f32, i1, f32\n}",
        );
        assert!(!c.has_error, "{}", c.diagnostics);
        let capture = StringConsumer::new();
        let consumer: Arc<dyn Consumer> = capture.clone();
        let codes = dark_lang_diagnostics::code_registry();
        let mut registry = PassRegistry::new();
        register_standard(&mut registry);
        let mut manager = PassManager::new();
        manager.set_pipeline(
            Pipeline::parse("lower-math, verify-structure, verify-types", &registry).unwrap(),
        );
        manager
            .run(&c.ctx, &mut c.module, &consumer, &codes)
            .unwrap_or_else(|_| panic!("{}", capture.take()));
        let mut text = String::new();
        crate::parser::ir::dumper::Writer::new(&mut text)
            .write_module(&c.ctx, &c.module)
            .expect("prints");
        assert!(!text.contains("math."), "{text}");
        assert!(
            text.contains("arith.select")
                && text.contains("arith.divf")
                && text.contains("cmpf uno")
                && text.contains("func.call @powf"),
            "{text}"
        );
    }
}
