use crate::parser::{
    cst::dialect::IrCstParser,
    ir::{
        context::Context,
        dialect::{dialect::IrDialect, match_rule::MatchRule},
    },
};

mod convert;
mod cst_parser;
mod dump;
mod elab;
mod expr;
mod lower;
mod map;
mod mlir;
mod more;
mod ops;
mod print;
mod rest;
mod store;

pub use elab::{AffineAttr, ElabError, ElabErrorKind, elaborate_attr};
pub use expr::{AffineBinOp, AffineError, AffineExpr, AffineExprId, AffineMapId, AffineSetId};
pub use map::{AffineMap, AffineSet};
pub use print::AffineDisplay;
pub use store::AffineStore;

/// The kind of payload a `#affine.map` attribute carries (the other is a set).
pub const MAP_KIND: u32 = convert::MAP;
/// The kind of payload of a `#affine.set` attribute.
pub const SET_KIND: u32 = convert::SET;

crate::define_dialect_ops!(
    AffineOp,
    crate::parser::ir::dialect::op_id::DialectKind::Affine,
    "affine",
    {
        MAP => "map",
        SET => "set",
        APPLY => "apply",
        FOR => "for",
        YIELD => "yield",
        LOAD => "load",
        STORE => "store",
        MIN => "min",
        MAX => "max",
        IF => "if",
        PREFETCH => "prefetch",
        LINEARIZE_INDEX => "linearize_index",
        DELINEARIZE_INDEX => "delinearize_index",
        VECTOR_LOAD => "vector_load",
        VECTOR_STORE => "vector_store",
        PARALLEL => "parallel",
        DMA_START => "dma_start",
        DMA_WAIT => "dma_wait",
    }
);

#[derive(Debug, Default)]
pub struct AffineDialect;

impl IrDialect for AffineDialect {
    fn op_dialect_id(&self) -> u16 {
        AffineOp::DIALECT
    }

    fn op_names(&self) -> &'static [&'static str] {
        AffineOp::NAMES
    }

    fn lookup_op(&self, name: &str) -> crate::parser::ir::dialect::op_id::DialectOpId {
        AffineOp::from_name(name).unwrap_or(crate::parser::ir::dialect::op_id::DialectOpId::CUSTOM)
    }

    fn mlir_op_attrs(
        &self,
        ctx: &crate::parser::ir::context::Context,
        module: &crate::parser::ir::module::Module,
        op: crate::parser::ir::ids::OpId,
        attrs: &mut crate::parser::ir::mlir::MlirAttrs,
    ) -> Result<(), String> {
        mlir::attrs(ctx, module, op, attrs)
    }

    fn mlir_operands(
        &self,
        ctx: &crate::parser::ir::context::Context,
        module: &crate::parser::ir::module::Module,
        op: crate::parser::ir::ids::OpId,
    ) -> Option<Vec<crate::parser::ir::ids::ValueId>> {
        mlir::operands(ctx, module, op)
    }

    /// MLIR takes the affine ops it has in the form it has them. The ones that are written here with a map in full (`prefetch`, `linearize_index`,
    /// `delinearize_index`) are lowered first, as the VM does; `affine.parallel` crosses as it is, so the accesses inside it keep the loop's variables as dimensions,
    /// and so does `affine.if`, so an affine loop's body stays affine (and one block: lowering it here would split the body into blocks).
    fn mlir_ops(&self) -> &'static [&'static str] {
        &[
            "affine.map",
            "affine.set",
            "affine.apply",
            "affine.for",
            "affine.if",
            "affine.yield",
            "affine.load",
            "affine.store",
            "affine.min",
            "affine.max",
            "affine.vector_load",
            "affine.vector_store",
            "affine.parallel",
        ]
    }

    fn mlir_needs_lowering(
        &self,
        ctx: &crate::parser::ir::context::Context,
        module: &crate::parser::ir::module::Module,
        op: crate::parser::ir::ids::OpId,
    ) -> bool {
        mlir::needs_lowering(ctx, module, op)
    }

    /// An `affine.if` with no `else` has an empty `else` region in MLIR.
    fn mlir_region_count(
        &self,
        _ctx: &crate::parser::ir::context::Context,
        module: &crate::parser::ir::module::Module,
        op: crate::parser::ir::ids::OpId,
    ) -> usize {
        let regions = module.op(op).regions.len();
        if module.get_string(module.op(op).name) == "affine.if" { regions.max(2) } else { regions }
    }

    fn name(&self) -> &'static str {
        "affine"
    }

    fn match_rules(&self) -> &'static [MatchRule] {
        &[MatchRule::Prefix("affine.")]
    }

    fn valid_ops(&self) -> &'static [&'static str] {
        &[
            "affine.map",
            "affine.set",
            "affine.apply",
            "affine.for",
            "affine.yield",
            "affine.load",
            "affine.store",
            "affine.min",
            "affine.max",
            "affine.if",
            "affine.prefetch",
            "affine.linearize_index",
            "affine.delinearize_index",
            "affine.vector_load",
            "affine.vector_store",
            "affine.parallel",
            "affine.dma_start",
            "affine.dma_wait",
        ]
    }

    fn op_flags(&self, name: &str) -> crate::parser::ir::flags::OpFlags {
        use crate::parser::ir::flags::OpFlags;
        match name {
            "affine.apply" | "affine.min" | "affine.max" => OpFlags::PURE,
            "affine.linearize_index" | "affine.delinearize_index" => OpFlags::PURE,
            "affine.load" | "affine.vector_load" => OpFlags::MAY_LOAD | OpFlags::MAY_TRAP,
            "affine.store" | "affine.vector_store" => OpFlags::MAY_STORE | OpFlags::MAY_TRAP,
            "affine.prefetch" => OpFlags::MAY_STORE,
            "affine.dma_start" | "affine.dma_wait" => OpFlags::MAY_LOAD | OpFlags::MAY_STORE,
            "affine.yield" => OpFlags::TERMINATOR | OpFlags::YIELD,
            _ => OpFlags::empty(),
        }
    }

    fn lowers_to(&self) -> &'static [&'static str] {
        &["scf"]
    }

    fn lowering_patterns(
        &self,
        to: &str,
        patterns: &mut crate::parser::rewrite::PatternSet,
    ) -> bool {
        if to != "scf" {
            return false;
        }
        lower::patterns(patterns);
        true
    }

    fn init_store(&self, ctx: &Context) {
        // create it eagerly so the first parse/dump never races on construction
        let _ = ctx.extension::<AffineStore>();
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
        ctx: &Context,
        module: &crate::parser::ir::module::Module,
        item: crate::parser::ir::dumper::DumpItem<'_>,
    ) -> Option<std::fmt::Result> {
        dump::dump(self, writer, ctx, module, item)
    }
}

impl crate::parser::ir::dialect::lsp::DialectLsp for AffineDialect {
    fn hover_op(
        &self,
        _lsp: &crate::parser::ir::dialect::lsp::LspContext<'_>,
        _op: crate::parser::ir::ids::OpId,
        op_name: &str,
    ) -> Option<String> {
        let doc = match op_name {
            "affine.for" => "Affine loop nest with affine lower/upper bounds and constant step.",
            "affine.parallel" => "Data-parallel affine loop nest over multi-dimensional affine bounds.",
            "affine.if" => "Conditional execution guarded by an integer affine set (`#set`).",
            "affine.yield" => "Yields values from an `affine.for`, `affine.if`, or `affine.parallel` region.",
            "affine.apply" => "Applies an affine map to dimension/symbol `index` operands.",
            "affine.min" => "Computes the minimum of an affine map's results.",
            "affine.max" => "Computes the maximum of an affine map's results.",
            "affine.load" => "Loads a scalar from a `memref` at affine index expressions.",
            "affine.store" => "Stores a scalar to a `memref` at affine index expressions.",
            "affine.vector_load" => "Loads a contiguous vector from a `memref` at affine index expressions.",
            "affine.vector_store" => "Stores a contiguous vector to a `memref` at affine index expressions.",
            "affine.prefetch" => "Hints cache prefetch for a `memref` at affine indices (`read`/`write`, `locality<0..3>`, `data`/`instr`).",
            "affine.linearize_index" => "Linearizes multi-dimensional indices using basis extents.",
            "affine.delinearize_index" => "Delinearizes a flat `index` into multi-dimensional indices.",
            "affine.dma_start" => "Starts an asynchronous DMA transfer between memrefs at affine indices.",
            "affine.dma_wait" => "Waits for an asynchronous affine DMA transfer tag to complete.",
            "affine.map" => "Affine map attribute/expression `(d0, ...)[s0, ...] -> (expr...)`.",
            "affine.set" => "Integer affine constraint set `(d0, ...)[s0, ...] : (cond...)`.",
            _ => return None,
        };
        Some(doc.to_owned())
    }

    fn completions(
        &self,
        _lsp: &crate::parser::ir::dialect::lsp::LspContext<'_>,
        _offset: usize,
        line_prefix: &str,
        token: &str,
        out: &mut Vec<crate::parser::ir::dialect::lsp::LspCompletionItem>,
    ) {
        use crate::parser::ir::dialect::lsp::{
            LspCompletionKind, push_matching_items, push_matching_snippets,
        };
        if line_prefix.contains("affine.for") && !line_prefix.contains('{') {
            push_matching_snippets(
                &[
                    ("to", "to ${1:ub}", "loop upper bound"),
                    ("step", "step ${1:1}", "constant loop step"),
                    ("iter_args", "iter_args(%${1:acc} = %${2:init})", "loop-carried values"),
                ],
                LspCompletionKind::Keyword,
                token,
                out,
            );
        } else if line_prefix.contains("affine.prefetch") {
            push_matching_items(
                &[
                    ("read", "prefetch for read"),
                    ("write", "prefetch for write"),
                    ("locality<0>", "no temporal locality"),
                    ("locality<1>", "low temporal locality"),
                    ("locality<2>", "moderate temporal locality"),
                    ("locality<3>", "high temporal locality"),
                    ("data", "data cache"),
                    ("instr", "instruction cache"),
                ],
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
            "affine.for" => (
                "affine.for %i = lb to ub [step N] [iter_args(%a = %init)] { ... }",
                &["%i = lb to ub", "step", "iter_args"],
            ),
            "affine.load" => ("affine.load %mem[%i, %j] : memref<...>", &["%mem[indices]"]),
            "affine.store" => ("affine.store %val, %mem[%i, %j] : memref<...>", &["%val", "%mem[indices]"]),
            "affine.apply" => ("affine.apply #map(%d0, ...)[%s0, ...]", &["#map", "(dims)[syms]"]),
            "affine.prefetch" => (
                "affine.prefetch %mem[%i], read|write, locality<0..3>, data|instr : memref<...>",
                &["%mem[indices]", "read|write", "locality<N>", "data|instr"],
            ),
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
