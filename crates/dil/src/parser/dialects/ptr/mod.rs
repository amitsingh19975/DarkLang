//! The `ptr` dialect: addresses, and the memory behind them.
//!
//! ```text
//! %p = ptr.null                       the address that points at nothing
//! %v = ptr.load %p : i32              read a value of the type after the colon
//! ptr.store %v, %p : i32              write one
//! %q = ptr.offset %p, %n : i32        the address `%n` values of that type further on (`%n` is an index)
//! %i = ptr.to_int %p : ptr to i64     %p = ptr.from_int %i : i64 to ptr
//! %p = ptr.from_memref %m : memref<4xi32> to ptr          the address of a buffer's first element
//! %m = ptr.to_memref %p, %n : ptr to memref<?xi32>        a buffer view; one index per `?` dimension
//! %o = ptr.atomic_rmw %v, %p {kind = "addf"} : f32          update in one indivisible step; the old value comes back
//! ptr.global @t {bytes = 8, constant} = dense<[1.0, 2.0]> : tensor<2xf32>     %a = ptr.global_address @t
//! ```
//!
//! `ptr.load`, `ptr.store` and the atomics take `{align = N}`: the address is a multiple of N bytes (a power of two; 1 for any
//! address, as when a `u32` is read out of a byte buffer). Without it the address is aligned as the type is. An atomic
//! access cannot be less aligned than its type (`E186`). A backend that wants the alignment on the access gets it there.
//!
//! `ptr` is one type, not a pointer to something: an address says where, not what. The type an op
//! reads, writes or steps over is written on the op, as every type in dil is. Arithmetic and
//! comparisons on addresses go through `ptr.to_int`. `ptr` has the trait `type` only.
//!
//! The dialect does not allocate: memory is made and freed by `memref` (`alloca`, `alloc`,
//! `dealloc`), and an address of it comes from `ptr.from_memref`. `ptr.to_memref` makes a view of
//! memory it does not own, which must not be passed to `memref.dealloc`.

use crate::parser::{
    cst::dialect::IrCstParser,
    declarative::Declarative,
    ir::{
        dialect::{dialect::IrDialect, match_rule::MatchRule},
        flags::OpFlags,
    },
};

mod bridge;
mod field;
mod mlir;
mod specs;
mod static_data;

pub(crate) const OPS: &[&str] = &[
    "ptr.null",
    "ptr.load",
    "ptr.store",
    "ptr.offset",
    "ptr.to_int",
    "ptr.from_int",
    "ptr.from_memref",
    "ptr.to_memref",
    "ptr.alloca",
    "ptr.field",
    "ptr.atomic_rmw",
    "ptr.atomic_cas",
    "ptr.global",
    "ptr.global_address",
];

#[derive(Debug, Default)]
pub struct PtrDialect;

impl Declarative for PtrDialect {
    fn spec(&self, name: &str) -> Option<&'static crate::parser::declarative::OpSpec> {
        specs::find(name)
    }
}

mod vm;

impl IrDialect for PtrDialect {
    fn vm_exec(
        &self,
        frame: &mut crate::vm::VmFrame<'_>,
        op: crate::parser::ir::ids::OpId,
    ) -> Result<Option<crate::vm::Flow>, String> {
        vm::exec(frame, op)
    }

    fn vm_define(
        &self,
        ctx: &crate::parser::ir::context::Context,
        module: &crate::parser::ir::module::Module,
        op: crate::parser::ir::ids::OpId,
        runtime: &dark_lang_common::runtime::Runtime,
    ) -> Result<(), String> {
        vm::define(ctx, module, op, runtime)
    }

    fn mlir_convert(
        &self,
        ctx: &crate::parser::ir::context::Context,
        module: &crate::parser::ir::module::Module,
        op: crate::parser::ir::ids::OpId,
        emit: &mut crate::parser::ir::mlir::MlirEmit,
    ) -> Result<bool, String> {
        mlir::convert(ctx, module, op, emit)
    }

    fn mlir_type(
        &self,
        ctx: &crate::parser::ir::context::Context,
        module: &crate::parser::ir::module::Module,
        ty: crate::parser::ir::ids::TypeId,
        _convert: &dyn Fn(crate::parser::ir::ids::TypeId) -> crate::parser::ir::ids::TypeId,
    ) -> Option<crate::parser::ir::ids::TypeId> {
        mlir::convert_type(ctx, module, ty)
    }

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
        match self.spec(name) {
            Some(spec) => spec.flags,
            // the view is the address and the sizes: nothing is read or written
            None if name == "ptr.to_memref"
                || name == "ptr.field"
                || name == "ptr.global_address" =>
            {
                OpFlags::PURE
            }
            None if name == "ptr.global" => OpFlags::SYMBOL | OpFlags::PURE,
            None => OpFlags::empty(),
        }
    }

    fn lowers_to(&self) -> &'static [&'static str] {
        &["ptr"]
    }

    /// Only the two ops that name a `memref` are lowered (to the descriptor's fields).
    fn backend_ops(&self) -> &'static [&'static str] {
        &[
            "ptr.null",
            "ptr.load",
            "ptr.store",
            "ptr.offset",
            "ptr.to_int",
            "ptr.from_int",
            "ptr.alloca",
            "ptr.atomic_rmw",
            "ptr.atomic_cas",
            "ptr.global",
            "ptr.global_address",
        ]
    }

    fn lowering_patterns(
        &self,
        to: &str,
        patterns: &mut crate::parser::rewrite::PatternSet,
    ) -> bool {
        if to != "ptr" {
            return false;
        }
        crate::parser::dialects::memref::lower_ptr_bridges(patterns);
        true
    }

    fn op_spec(&self, name: &str) -> Option<&'static crate::parser::declarative::OpSpec> {
        specs::find(name)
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
        crate::parser::declarative::dump_item(writer, ctx, module, item, specs::find)
            .or_else(|| bridge::dump(writer, ctx, module, item))
            .or_else(|| match item {
                crate::parser::ir::dumper::DumpItem::Operation(op) => {
                    field::dump(writer, ctx, module, op)
                        .or_else(|| static_data::dump(writer, ctx, module, op))
                }
                _ => None,
            })
    }
}
