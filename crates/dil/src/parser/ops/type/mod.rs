use dark_lang_common::index::Index;
use dark_lang_common::lexer::token_buffer::TokenIndex;
use dark_lang_diagnostics::emitter::Emitter;
use smallvec::smallvec;

use crate::parser::{
    ir::{block::Op, context::Context, dumper::Writer, ids::TypeId, module::IrModule, types::IrType},
    op::{InferResult, IrCstParser, IrDialect, IrTypeInfer, MatchRule, OpFlags},
};

pub mod cst_parser;

// == Op enum

/// Ops that reflect on types at the IR level.
///
/// All ops are PURE. In a `#const` (JIT) context each folds to a compile-time
/// constant or type token. At runtime each lowers to a witness-table lookup.
///
/// Return types:
///   - `!index`  — integer quantities (sizes, counts, offsets, IDs)
///   - `!bool`   — predicate ops (`is_*`)
///   - `!index`  — type-returning ops also return `!index` (a type ID);
///                 the actual type is recovered via the witness table at runtime
///                 or folded to a type constant in JIT context.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum TypeOp {
    // ── Materialization ───────────────────────────────────────────────────

    /// `%t = type.const !i32`  →  a type LITERAL as a `!type` value.
    ///
    /// Materializes a type into a first-class SSA value (result type `!type`), so
    /// a type can be passed where a value is expected — e.g. an argument to a
    /// `!type` parameter: `func.call @add(%t, %a, %b)`. Mirrors `arith.const`.
    ///
    /// Also the REIFICATION form of a comptime-computed type: the
    /// inference⊗comptime engine replaces an evaluated type-returning `#const`
    /// call with `%t = type.const <result>`. The VM keeps it as-is (a concrete
    /// TypeId constant — a `!type` value IS a TypeId); it is DCE-able and read by
    /// monomorphization to bind a type parameter.
    Const,

    // ── Layout ────────────────────────────────────────────────────────────

    /// `%n = type.sizeof !T`  →  size of `T` in bytes (`!index`)
    Sizeof,
    /// `%n = type.alignof !T`  →  required alignment of `T` in bytes (`!index`)
    Alignof,
    /// `%n = type.bitwidth !T`  →  bit-width of `T` (`!index`); useful for
    /// sub-byte or non-power-of-two integer types where `sizeof * 8 ≠ bitwidth`
    Bitwidth,

    // ── Struct / aggregate ────────────────────────────────────────────────

    /// `%n = type.num_fields !S`  →  number of fields in struct/tuple `S` (`!index`)
    NumFields,
    /// `%n = type.field_offset #{field: "x"} !S`  →  byte offset of named field (`!index`)
    FieldOffset,
    /// `%n = type.field_type #{field: "x"} !S`  →  type ID of named field (`!index`)
    FieldType,
    /// `%n = type.field_type_at #{index: 0} !S`  →  type ID of field by position (`!index`)
    FieldTypeAt,

    // ── Generic / parameterized types ────────────────────────────────────

    /// `%n = type.generic_argc !T`  →  number of type arguments on `T` (`!index`)
    /// e.g. `!Vec<!i32>` → 1, `!Map<!str, !i32>` → 2, `!i32` → 0
    GenericArgc,
    /// `%n = type.generic_arg #{index: 0} !T`  →  type ID of Nth type arg (`!index`)
    GenericArg,

    // ── Function types ────────────────────────────────────────────────────

    /// `%n = type.param_count !fn<...>`  →  number of parameters (`!index`)
    ParamCount,
    /// `%n = type.param_type #{index: 0} !fn<...>`  →  type ID of Nth param (`!index`)
    ParamType,
    /// `%n = type.ret_type !fn<...>`  →  type ID of return type (`!index`)
    RetType,
    /// `%n = type.is_variadic !fn<...>`  →  `!bool`; true if function is variadic
    IsVariadic,

    // ── Pointer / reference ───────────────────────────────────────────────

    /// `%n = type.pointee !ptr<!T>`  →  type ID of the pointee type (`!index`)
    Pointee,

    // ── Identity ──────────────────────────────────────────────────────────

    /// `%n = type.id !T`  →  unique stable integer ID for `T` (`!index`)
    /// Use: runtime type identity checks, dynamic dispatch tag, match-on-type.
    Id,

    // ── Predicates (return !bool) ─────────────────────────────────────────

    /// `%b = type.is_int !T`
    IsInt,
    /// `%b = type.is_float !T`
    IsFloat,
    /// `%b = type.is_ptr !T`
    IsPtr,
    /// `%b = type.is_func !T`
    IsFunc,
    /// `%b = type.is_generic !T`  →  true if `T` has unresolved type parameters
    IsGeneric,
    /// `%b = type.is_concrete !T`  →  true if `T` has no unresolved type parameters
    IsConcrete,

    // ── Comparators (two-type ops, return !bool) ──────────────────────────

    /// `%b = type.eq !T !U`  →  true if `T` and `U` are the same type
    Eq,
    /// `%b = type.neq !T !U`  →  true if `T` and `U` are different types
    Neq,
    /// `%b = type.is_subtype !T !U`  →  true if `T` is a subtype of / assignable to `U`
    IsSubtype,

    // ── Invocability ──────────────────────────────────────────────────────

    /// `%b = type.is_invocable !T`
    /// One-type form: true if `T` is any callable type (func, closure, fn-ptr).
    ///
    /// `%b = type.is_invocable !T !tuple<!A, !B>`
    /// Two-type form: true if `T` is callable with arguments whose types match
    /// the elements of the tuple type `!tuple<!A, !B>`.
    /// Pack arg types into a tuple: `!tuple<!i32, !f64>` for `(i32, f64)`.
    IsInvocable,

    // ── Iteration ─────────────────────────────────────────────────────────

    /// `type.for #{over: "fields"|"generic_args"|"params"} !T { ^body(%idx: !index, %tid: !index): ... }`
    ///
    /// Iterates over a type-level collection and runs the body region once per
    /// element.  Body block receives:
    ///   `%idx` — zero-based position (`!index`)
    ///   `%tid` — type ID of the element (`!index`)
    ///
    /// Valid `over` values:
    ///   "fields"       — struct/tuple fields          (count = `type.num_fields`)
    ///   "generic_args" — type parameters of a generic (count = `type.generic_argc`)
    ///   "params"       — parameters of a function type (count = `type.param_count`)
    For,

    /// `type.yield`  —  terminator inside `type.for` body region.
    Yield,
}

impl TypeOp {
    pub(crate) fn parse(s: &str) -> Option<Self> {
        Some(match s {
            "type.const"         => Self::Const,
            "type.sizeof"        => Self::Sizeof,
            "type.alignof"       => Self::Alignof,
            "type.bitwidth"      => Self::Bitwidth,
            "type.num_fields"    => Self::NumFields,
            "type.field_offset"  => Self::FieldOffset,
            "type.field_type"    => Self::FieldType,
            "type.field_type_at" => Self::FieldTypeAt,
            "type.generic_argc"  => Self::GenericArgc,
            "type.generic_arg"   => Self::GenericArg,
            "type.param_count"   => Self::ParamCount,
            "type.param_type"    => Self::ParamType,
            "type.ret_type"      => Self::RetType,
            "type.is_variadic"   => Self::IsVariadic,
            "type.pointee"       => Self::Pointee,
            "type.id"            => Self::Id,
            "type.is_int"        => Self::IsInt,
            "type.is_float"      => Self::IsFloat,
            "type.is_ptr"        => Self::IsPtr,
            "type.is_func"       => Self::IsFunc,
            "type.is_generic"    => Self::IsGeneric,
            "type.is_concrete"   => Self::IsConcrete,
            "type.eq"            => Self::Eq,
            "type.neq"           => Self::Neq,
            "type.is_subtype"    => Self::IsSubtype,
            "type.is_invocable"  => Self::IsInvocable,
            "type.for"           => Self::For,
            "type.yield"         => Self::Yield,
            _ => return None,
        })
    }

    pub(crate) const fn as_str(self) -> &'static str {
        match self {
            Self::Const        => "type.const",
            Self::Sizeof       => "type.sizeof",
            Self::Alignof      => "type.alignof",
            Self::Bitwidth     => "type.bitwidth",
            Self::NumFields    => "type.num_fields",
            Self::FieldOffset  => "type.field_offset",
            Self::FieldType    => "type.field_type",
            Self::FieldTypeAt  => "type.field_type_at",
            Self::GenericArgc  => "type.generic_argc",
            Self::GenericArg   => "type.generic_arg",
            Self::ParamCount   => "type.param_count",
            Self::ParamType    => "type.param_type",
            Self::RetType      => "type.ret_type",
            Self::IsVariadic   => "type.is_variadic",
            Self::Pointee      => "type.pointee",
            Self::Id           => "type.id",
            Self::IsInt        => "type.is_int",
            Self::IsFloat      => "type.is_float",
            Self::IsPtr        => "type.is_ptr",
            Self::IsFunc       => "type.is_func",
            Self::IsGeneric    => "type.is_generic",
            Self::IsConcrete   => "type.is_concrete",
            Self::Eq           => "type.eq",
            Self::Neq          => "type.neq",
            Self::IsSubtype    => "type.is_subtype",
            Self::IsInvocable  => "type.is_invocable",
            Self::For          => "type.for",
            Self::Yield        => "type.yield",
        }
    }
}

// == Type inference

/// Result-type hook for `type.const`: its result is always `!type` (a `!type`
/// value IS a TypeId). Other `type.*` ops have no hook yet (their result typing
/// lands with the type-dialect rework), so `get_type_infer` returns `None` for
/// them — unchanged from today.
struct TypeConstInfer;

impl IrTypeInfer for TypeConstInfer {
    fn infer(
        &self,
        _op: &Op,
        _module: &IrModule,
        _operand_types: &[TypeId],
        ctx: &Context,
        _emitter: &Emitter<'_, TokenIndex>,
    ) -> InferResult {
        InferResult::Inferred(smallvec![ctx.intern_type(IrType::TypeVal)])
    }
}

static INFER_TYPE_CONST: TypeConstInfer = TypeConstInfer;

// == Dialect

#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct TypeDialect;

impl IrDialect for TypeDialect {
    fn name(&self) -> &'static str {
        "type"
    }

    fn match_rules(&self) -> &'static [MatchRule] {
        &[MatchRule::Prefix("type.")]
    }

    fn valid_ops(&self) -> &'static [&'static str] {
        const OPS: &[&str] = &[
            TypeOp::Const.as_str(),
            TypeOp::Sizeof.as_str(),
            TypeOp::Alignof.as_str(),
            TypeOp::Bitwidth.as_str(),
            TypeOp::NumFields.as_str(),
            TypeOp::FieldOffset.as_str(),
            TypeOp::FieldType.as_str(),
            TypeOp::FieldTypeAt.as_str(),
            TypeOp::GenericArgc.as_str(),
            TypeOp::GenericArg.as_str(),
            TypeOp::ParamCount.as_str(),
            TypeOp::ParamType.as_str(),
            TypeOp::RetType.as_str(),
            TypeOp::IsVariadic.as_str(),
            TypeOp::Pointee.as_str(),
            TypeOp::Id.as_str(),
            TypeOp::IsInt.as_str(),
            TypeOp::IsFloat.as_str(),
            TypeOp::IsPtr.as_str(),
            TypeOp::IsFunc.as_str(),
            TypeOp::IsGeneric.as_str(),
            TypeOp::IsConcrete.as_str(),
            TypeOp::Eq.as_str(),
            TypeOp::Neq.as_str(),
            TypeOp::IsSubtype.as_str(),
            TypeOp::IsInvocable.as_str(),
            TypeOp::For.as_str(),
            TypeOp::Yield.as_str(),
        ];
        OPS
    }

    fn matches(&self, name: &str, _ctx: crate::parser::op::ParseContext) -> bool {
        TypeOp::parse(name).is_some()
    }

    fn flags(&self, name: &str) -> OpFlags {
        match TypeOp::parse(name) {
            Some(TypeOp::Yield)  => OpFlags::IS_TERMINATOR,
            Some(TypeOp::For)    => OpFlags::HAS_REGION,
            // All other type ops are pure — no side effects.
            // In JIT context fold to constants; at runtime witness-table lookup.
            _ => OpFlags::PURE,
        }
    }

    fn get_cst_parser(&self) -> Option<&dyn IrCstParser> {
        Some(self)
    }

    fn get_type_infer(&self, op_name: &str) -> Option<&'static dyn IrTypeInfer> {
        match TypeOp::parse(op_name) {
            Some(TypeOp::Const) => Some(&INFER_TYPE_CONST),
            // Other type ops have no inference hook yet (type-dialect rework).
            _ => None,
        }
    }

    fn dump_op(
        &self,
        writer: &mut Writer<'_, '_>,
        ctx: &Context,
        module: &IrModule,
        op: &Op,
    ) -> std::fmt::Result {
        use std::fmt::Write as _;

        let op_name = Writer::string(module, op.op_name);

        // type.for and type.yield delegate to generic dumper — they have
        // a region / no special type-arg shape.
        match TypeOp::parse(op_name) {
            Some(TypeOp::For | TypeOp::Yield) => {
                return writer.write_generic_op(ctx, module, op);
            }
            _ => {}
        }

        // `type.const` carries its type in `type_sig.inputs` (moved off `outputs`
        // so inference doesn't read it as the result type). Write `type.const !T`.
        if let Some(TypeOp::Const) = TypeOp::parse(op_name) {
            write!(writer, "{op_name}")?;
            if let Some(sig) = &op.type_sig {
                for &ty in &sig.inputs {
                    write!(writer, " ")?;
                    writer.write_type(ctx, module, ty)?;
                }
            }
            return Ok(());
        }

        // All other type ops: write `op_name [attrs] !T [!U ...]`
        write!(writer, "{op_name}")?;

        // Optional attr dict — carries field name, index, `over` key, etc.
        if op.attrs.is_valid() {
            write!(writer, " ")?;
            writer.write_attrs(ctx, module, op.attrs)?;
        }

        // Type args live in type_sig.outputs (fallback `convert_type_sig`
        // collects bare type children of OpBody into outputs).
        // Single-type ops: one entry. Two-type ops (eq/neq/is_subtype): two.
        if let Some(sig) = &op.type_sig {
            for &ty in &sig.outputs {
                write!(writer, " ")?;
                writer.write_type(ctx, module, ty)?;
            }
        }

        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testing::compile;

    /// `type.const !i32` parses, routes its type ARG into `type_sig.inputs`
    /// (not `outputs`, which Pass-1 inference would mistake for the result type),
    /// and round-trips through the dumper.
    #[test]
    fn type_const_routes_type_arg_to_inputs_and_round_trips() {
        let r = compile(
            r#"
            func.def @f() -> !i32 {
            ^entry:
                %t = type.const !i32;
                %c = arith.const 0 : !i32;
                ctrl.ret %c : !i32;
            }
            "#,
        )
        .expect("parse ok");

        let op = r
            .module
            .ops
            .iter()
            .find(|(_, o)| r.module.get_string(o.op_name) == "type.const")
            .map(|(id, _)| id)
            .expect("type.const present");

        let sig = r.module.op(op).type_sig.as_ref().expect("type_sig");
        assert_eq!(sig.inputs.len(), 1, "type arg lives in inputs");
        assert!(sig.outputs.is_empty(), "no outputs (else read as result type)");
        assert!(
            matches!(r.ctx.get_type(sig.inputs[0]), Some(IrType::Integer(32))),
            "the carried type is !i32"
        );
        assert_eq!(r.module.op(op).results.len(), 1, "one !type result");

        // Round-trips: the dump contains `type.const !i32`.
        assert!(
            r.dump().contains("type.const !i32"),
            "dump round-trips: {}",
            r.dump()
        );
    }

    /// The dependent-type call shape parses + converts without error: a `!type`
    /// param fed by a `type.const`, and value-typed params (`%a : %T`).
    #[test]
    fn dependent_call_with_type_const_parses() {
        let r = compile(
            r#"
            func.def @add(%T : !type, %a : %T, %b : %T) -> %T {
            ^entry:
                %r = arith.addi %a, %b : %T;
                ctrl.ret %r : %T;
            }
            func.def @rt(%a : !i32, %b : !i32) -> !i32 {
            ^entry:
                %t = type.const !i32;
                %r = func.call @add(%t, %a, %b) : (!type, !i32, !i32) -> !i32;
                ctrl.ret %r : !i32;
            }
            "#,
        )
        .expect("parse ok");
        assert!(
            r.module
                .ops
                .iter()
                .any(|(_, o)| r.module.get_string(o.op_name) == "type.const"),
            "type.const materialized the type argument"
        );
    }
}
