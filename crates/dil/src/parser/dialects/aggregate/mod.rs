//! The `struct` and `array` dialects: ops on the aggregate types `struct<x: f32, y: f32>` and
//! `array<4xf32>`.
//!
//! ```text
//! %p = struct.make %a, %b : struct<x: f32, y: f32>        one operand per field, in order
//! %x = struct.extract %p, x : struct<x: f32, y: f32>      the field's type
//! %q = struct.insert %v into %p, x : struct<x: f32, y: f32>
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

pub struct AggregateOp;

impl AggregateOp {
    pub const DIALECT: u16 = crate::parser::ir::dialect::op_id::DialectKind::Aggregate as u16;
    pub const STRUCT_MAKE: crate::parser::ir::dialect::op_id::DialectOpId =
        crate::parser::ir::dialect::op_id::DialectOpId::new(Self::DIALECT, 1);
    pub const STRUCT_EXTRACT: crate::parser::ir::dialect::op_id::DialectOpId =
        crate::parser::ir::dialect::op_id::DialectOpId::new(Self::DIALECT, 2);
    pub const STRUCT_INSERT: crate::parser::ir::dialect::op_id::DialectOpId =
        crate::parser::ir::dialect::op_id::DialectOpId::new(Self::DIALECT, 3);
    pub const STRUCT_UNPACK: crate::parser::ir::dialect::op_id::DialectOpId =
        crate::parser::ir::dialect::op_id::DialectOpId::new(Self::DIALECT, 4);
    pub const ARRAY_MAKE: crate::parser::ir::dialect::op_id::DialectOpId =
        crate::parser::ir::dialect::op_id::DialectOpId::new(Self::DIALECT, 5);
    pub const ARRAY_EXTRACT: crate::parser::ir::dialect::op_id::DialectOpId =
        crate::parser::ir::dialect::op_id::DialectOpId::new(Self::DIALECT, 6);
    pub const ARRAY_INSERT: crate::parser::ir::dialect::op_id::DialectOpId =
        crate::parser::ir::dialect::op_id::DialectOpId::new(Self::DIALECT, 7);
    pub const LAYOUT_SIZE_OF: crate::parser::ir::dialect::op_id::DialectOpId =
        crate::parser::ir::dialect::op_id::DialectOpId::new(Self::DIALECT, 8);
    pub const LAYOUT_ALIGN_OF: crate::parser::ir::dialect::op_id::DialectOpId =
        crate::parser::ir::dialect::op_id::DialectOpId::new(Self::DIALECT, 9);
    pub const LAYOUT_OFFSET_OF: crate::parser::ir::dialect::op_id::DialectOpId =
        crate::parser::ir::dialect::op_id::DialectOpId::new(Self::DIALECT, 10);
    pub const LAYOUT_CACHE_LINE: crate::parser::ir::dialect::op_id::DialectOpId =
        crate::parser::ir::dialect::op_id::DialectOpId::new(Self::DIALECT, 11);
    pub const LAYOUT_CACHE_PAD: crate::parser::ir::dialect::op_id::DialectOpId =
        crate::parser::ir::dialect::op_id::DialectOpId::new(Self::DIALECT, 12);
    pub const LAYOUT_CACHE_SIZE: crate::parser::ir::dialect::op_id::DialectOpId =
        crate::parser::ir::dialect::op_id::DialectOpId::new(Self::DIALECT, 13);

    pub const NAMES: &'static [&'static str] = OPS;

    #[inline]
    pub fn from_name(name: &str) -> Option<crate::parser::ir::dialect::op_id::DialectOpId> {
        match name {
            "struct.make" => Some(Self::STRUCT_MAKE),
            "struct.extract" => Some(Self::STRUCT_EXTRACT),
            "struct.insert" => Some(Self::STRUCT_INSERT),
            "struct.unpack" => Some(Self::STRUCT_UNPACK),
            "array.make" => Some(Self::ARRAY_MAKE),
            "array.extract" => Some(Self::ARRAY_EXTRACT),
            "array.insert" => Some(Self::ARRAY_INSERT),
            "layout.size_of" => Some(Self::LAYOUT_SIZE_OF),
            "layout.align_of" => Some(Self::LAYOUT_ALIGN_OF),
            "layout.offset_of" => Some(Self::LAYOUT_OFFSET_OF),
            "layout.cache_line" => Some(Self::LAYOUT_CACHE_LINE),
            "layout.cache_pad" => Some(Self::LAYOUT_CACHE_PAD),
            "layout.cache_size" => Some(Self::LAYOUT_CACHE_SIZE),
            _ => None,
        }
    }
}

#[derive(Debug, Default)]
pub struct AggregateDialect;

pub(crate) const OPS: &[&str] = &[
    "struct.make",
    "struct.extract",
    "struct.insert",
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
    fn op_dialect_id(&self) -> u16 {
        AggregateOp::DIALECT
    }

    fn op_names(&self) -> &'static [&'static str] {
        AggregateOp::NAMES
    }

    fn lookup_op(&self, name: &str) -> crate::parser::ir::dialect::op_id::DialectOpId {
        AggregateOp::from_name(name)
            .unwrap_or(crate::parser::ir::dialect::op_id::DialectOpId::CUSTOM)
    }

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

    fn as_lsp(&self) -> Option<&dyn crate::parser::ir::dialect::lsp::DialectLsp> {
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

impl crate::parser::ir::dialect::lsp::DialectLsp for AggregateDialect {
    fn hover_op(
        &self,
        lsp: &crate::parser::ir::dialect::lsp::LspContext<'_>,
        op: crate::parser::ir::ids::OpId,
        op_name: &str,
    ) -> Option<String> {
        let base = match op_name {
            "struct.make" => "Constructs a `struct<...>` value from field operands in declaration order.",
            "struct.extract" => "Extracts a named field from a `struct<...>` value.",
            "struct.insert" => "Returns a copy of a `struct<...>` with one named field replaced.",
            "struct.unpack" => "Unpacks all fields of a `struct<...>` into separate SSA results.",
            "array.make" => "Constructs an `array<NxT>` value from element operands.",
            "array.extract" => "Extracts an element at constant index from an `array<NxT>`.",
            "array.insert" => "Returns a copy of an `array<NxT>` with the element at constant index replaced.",
            "layout.size_of" => "Target byte size of a type (`index`).",
            "layout.align_of" => "Target alignment in bytes of a type (`index`).",
            "layout.offset_of" => "Byte offset of a struct field (`index`).",
            "layout.cache_line" => "Target CPU cache line size in bytes (`index`).",
            "layout.cache_pad" => "Padding bytes needed to align a type to a cache line (`index`).",
            "layout.cache_size" => "Size of a type rounded up to a cache line multiple (`index`).",
            _ => return None,
        };
        if let Some(field) = lsp.op_attr_str(op, "field") {
            Some(format!("{base}\n\nField: `{field}`"))
        } else {
            Some(base.to_owned())
        }
    }

    fn completions(
        &self,
        _lsp: &crate::parser::ir::dialect::lsp::LspContext<'_>,
        _offset: usize,
        line_prefix: &str,
        token: &str,
        out: &mut Vec<crate::parser::ir::dialect::lsp::LspCompletionItem>,
    ) {
        use crate::parser::ir::dialect::lsp::{LspCompletionKind, push_matching_items};
        if line_prefix.contains("struct.insert") || line_prefix.contains("array.insert") {
            push_matching_items(
                &[("into", "target aggregate to insert into")],
                LspCompletionKind::Keyword,
                token,
                out,
            );
        }
    }

    fn signature_help(
        &self,
        _lsp: &crate::parser::ir::dialect::lsp::LspContext<'_>,
        _offset: usize,
        line_prefix: &str,
    ) -> Option<crate::parser::ir::dialect::lsp::LspSignature> {
        use crate::parser::ir::dialect::lsp::{
            LspSignature, active_comma_index, line_op_and_rest,
        };
        let (op, rest) = line_op_and_rest(line_prefix)?;
        if rest.is_empty() {
            return None;
        }
        let (label, params): (&str, &[&str]) = match op {
            "struct.make" => ("struct.make %f0, %f1, ... : struct<...>", &["%fields..."]),
            "struct.extract" => ("struct.extract %s, field : struct<...>", &["%s", "field"]),
            "struct.insert" => ("struct.insert %val into %s, field : struct<...>", &["%val into %s", "field"]),
            "array.make" => ("array.make %e0, %e1, ... : array<NxT>", &["%elements..."]),
            "array.extract" => ("array.extract %a, idx : array<NxT>", &["%a", "idx"]),
            "array.insert" => ("array.insert %val into %a, idx : array<NxT>", &["%val into %a", "idx"]),
            "layout.offset_of" => ("layout.offset_of struct<...>, field", &["type", "field"]),
            _ => return None,
        };
        let active = active_comma_index(rest).min(params.len().saturating_sub(1) as u32);
        Some(LspSignature {
            label: label.to_owned(),
            documentation: None,
            parameters: params.iter().map(|s| (*s).to_owned()).collect(),
            active_parameter: Some(active),
        })
    }
}
