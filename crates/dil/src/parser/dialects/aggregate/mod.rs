//! The `struct` and `union` dialects: ops on the aggregate types `struct<x: f32, y: f32>` and
//! `union<i: i32, f: f32>`.
//!
//! ```text
//! %p = struct.make %a, %b : struct<x: f32, y: f32>        one operand per field, in order
//! %x = struct.extract %p, x : struct<x: f32, y: f32>      the field's type
//! %q = struct.insert %v into %p, x : struct<x: f32, y: f32>
//! %u = union.make %v, f : union<i: i32, f: f32>           a union holding that field
//! %w = union.extract %u, i : union<i: i32, f: f32>        reads the storage as that field
//! %a = array.make %x, %y : array<2xi32>                   %e = array.extract %a, 1 : array<2xi32>
//! %b = array.insert %v into %a, 0 : array<2xi32>
//! ```
//!
//! An `array<4xf32>` is `!llvm.array` in MLIR. Its elements are fields named by position, so `array.extract` and `array.insert` take a
//! constant position, as `llvm.extractvalue` does (MLIR has no array dialect of its own: `llvm` has the type and the ops).
//!
//! The field is a bare name stored in the `field` attribute. Naming and generics come from
//! `type.def`: `type.def @point = struct<x: f32, y: f32>`.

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
mod extra;
pub(crate) mod mlir;

pub(crate) use extra::add_layout_patterns;

#[derive(Debug, Default)]
pub struct AggregateDialect;

pub(crate) const OPS: &[&str] = &[
    "struct.make",
    "struct.extract",
    "struct.insert",
    "union.make",
    "union.extract",
    "struct.unpack",
    "array.make",
    "array.extract",
    "array.insert",
    "layout.size_of",
    "layout.align_of",
    "layout.offset_of",
    "layout.cache_line",
    "layout.cache_pad",
    "layout.cache_size",
];

mod vm;

impl IrDialect for AggregateDialect {
    fn vm_exec(
        &self,
        frame: &mut crate::vm::VmFrame<'_>,
        op: crate::parser::ir::ids::OpId,
    ) -> Result<Option<crate::vm::Flow>, String> {
        vm::exec(frame, op)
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
        convert: &dyn Fn(crate::parser::ir::ids::TypeId) -> crate::parser::ir::ids::TypeId,
    ) -> Option<crate::parser::ir::ids::TypeId> {
        mlir::convert_type(ctx, module, ty, convert)
    }

    fn name(&self) -> &'static str {
        "aggregate"
    }

    fn match_rules(&self) -> &'static [MatchRule] {
        &[
            MatchRule::Prefix("struct."),
            MatchRule::Prefix("union."),
            MatchRule::Prefix("array."),
            MatchRule::Prefix("layout."),
        ]
    }

    fn valid_ops(&self) -> &'static [&'static str] {
        OPS
    }

    fn op_flags(&self, name: &str) -> OpFlags {
        if OPS.contains(&name) {
            OpFlags::PURE
        } else {
            OpFlags::empty()
        }
    }

    fn as_cst_parser(&self) -> Option<&dyn IrCstParser> {
        Some(self)
    }

    fn as_converter(&self) -> Option<&dyn crate::parser::convert::dialect::IrConverter> {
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
