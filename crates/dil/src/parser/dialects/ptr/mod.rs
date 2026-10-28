//! The `ptr` dialect: addresses, and the memory behind them.
//!
//! ```text
//! %p = ptr.null                       the address that points at nothing
//! %v = ptr.load %p : i32              read a value of the type after the colon
//! ptr.store %v, %p : i32              write one
//! %q = ptr.offset %p, %n : i32        the address `%n` values of that type further on (`%n` is an index)
//! %a = ptr.alloca %n : i32            room for `%n` values on the stack (the count may be left out: one)
//! %h = ptr.alloc %n : i32             the same on the heap; give it back with `ptr.free`
//! ptr.free %h
//! %i = ptr.to_int %p : ptr to i64     %p = ptr.from_int %i : i64 to ptr
//! %p = ptr.from_memref %m : memref<4xi32> to ptr          the address of a buffer's first element
//! %m = ptr.to_memref %p, %n : ptr to memref<?xi32>        a buffer view; one index per `?` dimension
//! ```
//!
//! `ptr` is one type, not a pointer to something: an address says where, not what. The type an op
//! reads, writes or steps over is written on the op, as every type in dil is. Arithmetic and
//! comparisons on addresses go through `ptr.to_int`. `ptr` has the trait `type` only.

use crate::parser::{
    cst::dialect::IrCstParser,
    ir::{
        dialect::{dialect::IrDialect, match_rule::MatchRule},
        flags::OpFlags,
    },
};

mod convert;
mod cst_parser;
mod dump;
mod verify;

pub(crate) const OPS: &[&str] = &[
    "ptr.null",
    "ptr.load",
    "ptr.store",
    "ptr.offset",
    "ptr.alloca",
    "ptr.alloc",
    "ptr.free",
    "ptr.to_int",
    "ptr.from_int",
    "ptr.from_memref",
    "ptr.to_memref",
];

#[derive(Debug, Default)]
pub struct PtrDialect;

impl IrDialect for PtrDialect {
    fn name(&self) -> &'static str {
        "ptr"
    }

    fn match_rules(&self) -> &'static [MatchRule] {
        &[MatchRule::Prefix("ptr.")]
    }

    fn valid_ops(&self) -> &'static [&'static str] {
        OPS
    }

    fn op_flags(&self, name: &str) -> OpFlags {
        match name {
            "ptr.null" | "ptr.offset" | "ptr.to_int" | "ptr.from_int" | "ptr.from_memref" | "ptr.to_memref" => {
                OpFlags::PURE
            }
            "ptr.load" => OpFlags::MAY_LOAD | OpFlags::MAY_TRAP,
            "ptr.store" => OpFlags::MAY_STORE | OpFlags::MAY_TRAP,
            "ptr.free" => OpFlags::MAY_STORE,
            // an allocation is not pure: two of them are two places, and an unused one is not
            // the same as none (it may be freed, or counted)
            _ => OpFlags::empty(),
        }
    }

    fn as_cst_parser(&self) -> Option<&dyn IrCstParser> {
        Some(self)
    }

    fn as_converter(&self) -> Option<&dyn crate::parser::convert::dialect::IrConverter> {
        Some(self)
    }

    fn as_type_verifier(&self) -> Option<&dyn crate::parser::verify::TypeVerify> {
        Some(self)
    }

    fn dump(
        &self,
        writer: &mut crate::parser::ir::dumper::Writer<'_>,
        ctx: &crate::parser::ir::context::Context,
        module: &crate::parser::ir::module::Module,
        item: crate::parser::ir::dumper::DumpItem<'_>,
    ) -> Option<std::fmt::Result> {
        dump::dump(writer, ctx, module, item)
    }
}
