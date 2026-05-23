use crate::parser::{
    ir::{block::IrOp, context::Context, dumper::Writer, module::IrModule},
    op::{IrCstParser, IrDialect, MatchRule, OpFlags},
};

pub mod cst_parser;

// ── Op enum ──────────────────────────────────────────────────────────────────

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum SparseTensorOp {
    Compress,
    Convert,
    Coordinates,
    CoordinatesBuffer,
    Expand,
    Foreach,
    HasRuntimeLibrary,
    Insert,
    LevelCoordinates,
    Load,
    NumberOfEntries,
    Out,
    Pack,
    Positions,
    Print,
    PushBack,
    Reduce,
    Reconstruct,
    Select,
    Sort,
    SortCoo,
    StorageSpecifierGet,
    StorageSpecifierInit,
    StorageSpecifierSet,
    Unpack,
    Values,
    Yield,
}

impl SparseTensorOp {
    pub(crate) fn parse(s: &str) -> Option<Self> {
        Some(match s {
            "sparse_tensor.compress" => Self::Compress,
            "sparse_tensor.convert" => Self::Convert,
            "sparse_tensor.coordinates" => Self::Coordinates,
            "sparse_tensor.coordinates_buffer" => Self::CoordinatesBuffer,
            "sparse_tensor.expand" => Self::Expand,
            "sparse_tensor.foreach" => Self::Foreach,
            "sparse_tensor.has_runtime_library" => Self::HasRuntimeLibrary,
            "sparse_tensor.insert" => Self::Insert,
            "sparse_tensor.level_coordinates" => Self::LevelCoordinates,
            "sparse_tensor.load" => Self::Load,
            "sparse_tensor.number_of_entries" => Self::NumberOfEntries,
            "sparse_tensor.out" => Self::Out,
            "sparse_tensor.pack" => Self::Pack,
            "sparse_tensor.positions" => Self::Positions,
            "sparse_tensor.print" => Self::Print,
            "sparse_tensor.push_back" => Self::PushBack,
            "sparse_tensor.reduce" => Self::Reduce,
            "sparse_tensor.reconstruct" => Self::Reconstruct,
            "sparse_tensor.select" => Self::Select,
            "sparse_tensor.sort" => Self::Sort,
            "sparse_tensor.sort_coo" => Self::SortCoo,
            "sparse_tensor.storage_specifier.get" => Self::StorageSpecifierGet,
            "sparse_tensor.storage_specifier.init" => Self::StorageSpecifierInit,
            "sparse_tensor.storage_specifier.set" => Self::StorageSpecifierSet,
            "sparse_tensor.unpack" => Self::Unpack,
            "sparse_tensor.values" => Self::Values,
            "sparse_tensor.yield" => Self::Yield,
            _ => return None,
        })
    }

    pub(crate) const fn as_str(self) -> &'static str {
        match self {
            Self::Compress => "sparse_tensor.compress",
            Self::Convert => "sparse_tensor.convert",
            Self::Coordinates => "sparse_tensor.coordinates",
            Self::CoordinatesBuffer => "sparse_tensor.coordinates_buffer",
            Self::Expand => "sparse_tensor.expand",
            Self::Foreach => "sparse_tensor.foreach",
            Self::HasRuntimeLibrary => "sparse_tensor.has_runtime_library",
            Self::Insert => "sparse_tensor.insert",
            Self::LevelCoordinates => "sparse_tensor.level_coordinates",
            Self::Load => "sparse_tensor.load",
            Self::NumberOfEntries => "sparse_tensor.number_of_entries",
            Self::Out => "sparse_tensor.out",
            Self::Pack => "sparse_tensor.pack",
            Self::Positions => "sparse_tensor.positions",
            Self::Print => "sparse_tensor.print",
            Self::PushBack => "sparse_tensor.push_back",
            Self::Reduce => "sparse_tensor.reduce",
            Self::Reconstruct => "sparse_tensor.reconstruct",
            Self::Select => "sparse_tensor.select",
            Self::Sort => "sparse_tensor.sort",
            Self::SortCoo => "sparse_tensor.sort_coo",
            Self::StorageSpecifierGet => "sparse_tensor.storage_specifier.get",
            Self::StorageSpecifierInit => "sparse_tensor.storage_specifier.init",
            Self::StorageSpecifierSet => "sparse_tensor.storage_specifier.set",
            Self::Unpack => "sparse_tensor.unpack",
            Self::Values => "sparse_tensor.values",
            Self::Yield => "sparse_tensor.yield",
        }
    }
}

// ── Dialect ───────────────────────────────────────────────────────────────────

#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct SparseTensorDialect;

impl IrDialect for SparseTensorDialect {
    fn name(&self) -> &'static str {
        "sparse_tensor"
    }

    fn match_rules(&self) -> &'static [MatchRule] {
        &[MatchRule::Prefix("sparse_tensor.")]
    }

    fn valid_ops(&self) -> &'static [&'static str] {
        const OPS: &[&str] = &[
            SparseTensorOp::Compress.as_str(),
            SparseTensorOp::Convert.as_str(),
            SparseTensorOp::Coordinates.as_str(),
            SparseTensorOp::CoordinatesBuffer.as_str(),
            SparseTensorOp::Expand.as_str(),
            SparseTensorOp::Foreach.as_str(),
            SparseTensorOp::HasRuntimeLibrary.as_str(),
            SparseTensorOp::Insert.as_str(),
            SparseTensorOp::LevelCoordinates.as_str(),
            SparseTensorOp::Load.as_str(),
            SparseTensorOp::NumberOfEntries.as_str(),
            SparseTensorOp::Out.as_str(),
            SparseTensorOp::Pack.as_str(),
            SparseTensorOp::Positions.as_str(),
            SparseTensorOp::Print.as_str(),
            SparseTensorOp::PushBack.as_str(),
            SparseTensorOp::Reduce.as_str(),
            SparseTensorOp::Reconstruct.as_str(),
            SparseTensorOp::Select.as_str(),
            SparseTensorOp::Sort.as_str(),
            SparseTensorOp::SortCoo.as_str(),
            SparseTensorOp::StorageSpecifierGet.as_str(),
            SparseTensorOp::StorageSpecifierInit.as_str(),
            SparseTensorOp::StorageSpecifierSet.as_str(),
            SparseTensorOp::Unpack.as_str(),
            SparseTensorOp::Values.as_str(),
            SparseTensorOp::Yield.as_str(),
        ];
        OPS
    }

    fn matches(&self, name: &str, _ctx: crate::parser::op::ParseContext) -> bool {
        SparseTensorOp::parse(name).is_some()
    }

    fn flags(&self, name: &str) -> OpFlags {
        match SparseTensorOp::parse(name) {
            Some(SparseTensorOp::Yield) => OpFlags::IS_TERMINATOR,
            Some(
                SparseTensorOp::NumberOfEntries
                | SparseTensorOp::Values
                | SparseTensorOp::Positions
                | SparseTensorOp::Coordinates
                | SparseTensorOp::CoordinatesBuffer
                | SparseTensorOp::HasRuntimeLibrary,
            ) => OpFlags::PURE,
            _ => OpFlags::empty(),
        }
    }

    fn get_cst_parser(&self) -> Option<&dyn IrCstParser> {
        Some(self)
    }

    fn dump_op(
        &self,
        writer: &mut Writer<'_, '_>,
        ctx: &Context,
        module: &IrModule,
        op: &IrOp,
        func: &crate::parser::ir::func::IrFunction,
    ) -> std::fmt::Result {
        writer.write_generic_op(ctx, module, op, func)
    }
}
