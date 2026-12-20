//! The `vector` dialect: operations on fixed-size vectors of scalars. Syntax follows MLIR, with the simplifications
//! noted. Every op but `reduction` is described by a table.
//!
//! ```text
//! %v = vector.splat %x : vector<4xf32>                         the scalar in every lane
//! %v = vector.broadcast %x : f32 to vector<4xf32>              a scalar or a smaller vector in every position
//! %r = vector.fma %a, %b, %c : vector<4xf32>                   a * b + c, rounded once
//! %x = vector.extractelement %v[%i] : vector<4xf32>            (MLIR writes %i : index)
//! %w = vector.insertelement %x, %v[%i] : vector<4xf32>
//! %s = vector.reduction add, %v : vector<4xf32> into f32       (MLIR writes <add>)
//! ```
//!
//! `reduction` kinds: add mul minui minsi maxui maxsi and or xor minnumf maxnumf minimumf maximumf.

use crate::parser::{
    cst::dialect::{CstParserResult, IrCstParser},
    declarative::{Arity, Constraint, OpSpec, OperandSpec, ResultSpec, TypeRule},
    ir::{
        dialect::{dialect::IrDialect, match_rule::MatchRule},
        flags::OpFlags,
    },
};

const fn operand(
    name: &'static str,
    arity: Arity,
    constraint: Constraint,
    ty: TypeRule,
) -> OperandSpec {
    OperandSpec {
        name,
        arity,
        constraint,
        ty,
    }
}

/// `%v = vector.splat %x : vector<4xf32>`
static SPLAT: OpSpec = OpSpec {
    name: "vector.splat",
    operands: &[operand(
        "input",
        Arity::One,
        Constraint::Any,
        TypeRule::Element("result"),
    )],
    results: &[ResultSpec {
        name: "result",
        ty: TypeRule::Free,
        constraint: Constraint::Vector,
    }],
    format: "$input attr-dict : type($result)",
    flags: OpFlags::PURE,
    hidden: &[],
    type_attrs: &[],
};

/// `%v = vector.broadcast %x : f32 to vector<4xf32>`
static BROADCAST: OpSpec = OpSpec {
    name: "vector.broadcast",
    operands: &[operand(
        "source",
        Arity::One,
        Constraint::Any,
        TypeRule::Free,
    )],
    results: &[ResultSpec {
        name: "result",
        ty: TypeRule::Free,
        constraint: Constraint::Vector,
    }],
    format: "$source attr-dict : type($source) to type($result)",
    flags: OpFlags::PURE,
    hidden: &[],
    type_attrs: &[],
};

/// `%r = vector.fma %a, %b, %c : vector<4xf32>`
static FMA: OpSpec = OpSpec {
    name: "vector.fma",
    operands: &[operand(
        "operands",
        Arity::Exactly(3),
        Constraint::FloatLike,
        TypeRule::Free,
    )],
    results: &[ResultSpec {
        name: "result",
        ty: TypeRule::Same("operands"),
        constraint: Constraint::Any,
    }],
    format: "$operands attr-dict : type($operands)",
    flags: OpFlags::PURE,
    hidden: &[],
    type_attrs: &[],
};

/// `%x = vector.extractelement %v[%i] : vector<4xf32>`
static EXTRACTELEMENT: OpSpec = OpSpec {
    name: "vector.extractelement",
    operands: &[
        operand("vector", Arity::One, Constraint::Vector, TypeRule::Free),
        operand("position", Arity::One, Constraint::Index, TypeRule::Index),
    ],
    results: &[ResultSpec {
        name: "result",
        ty: TypeRule::Element("vector"),
        constraint: Constraint::Any,
    }],
    format: "$vector[$position] attr-dict : type($vector)",
    flags: OpFlags::PURE,
    hidden: &[],
    type_attrs: &[],
};

/// `%w = vector.insertelement %x, %v[%i] : vector<4xf32>`
static INSERTELEMENT: OpSpec = OpSpec {
    name: "vector.insertelement",
    operands: &[
        operand(
            "source",
            Arity::One,
            Constraint::Any,
            TypeRule::Element("dest"),
        ),
        operand("dest", Arity::One, Constraint::Vector, TypeRule::Free),
        operand("position", Arity::One, Constraint::Index, TypeRule::Index),
    ],
    results: &[ResultSpec {
        name: "result",
        ty: TypeRule::Same("dest"),
        constraint: Constraint::Any,
    }],
    format: "$source, $dest[$position] attr-dict : type($dest)",
    flags: OpFlags::PURE,
    hidden: &[],
    type_attrs: &[],
};

static ALL: &[&OpSpec] = &[&SPLAT, &BROADCAST, &FMA, &EXTRACTELEMENT, &INSERTELEMENT];

const NAMES: &[&str] = &[
    "vector.splat",
    "vector.broadcast",
    "vector.fma",
    "vector.extractelement",
    "vector.insertelement",
    "vector.reduction",
    "vector.load",
    "vector.store",
    "vector.transfer_read",
    "vector.transfer_write",
    "vector.shuffle",
    "vector.swizzle",
    "vector.shape_cast",
    "vector.bitcast",
    "vector.transpose",
    "vector.outerproduct",
    "vector.extract",
    "vector.insert",
    "vector.create_mask",
    "vector.print",
    "vector.contract",
];

pub(crate) const REDUCTIONS: &[&str] = &[
    "add", "mul", "minui", "minsi", "maxui", "maxsi", "and", "or", "xor", "minnumf", "maxnumf",
    "minimumf", "maximumf",
];

fn find(name: &str) -> Option<&'static OpSpec> {
    ALL.iter().copied().chain(extra::DECLARATIVE.iter().copied()).find(|s| s.name == name)
}

/// Every op of the dialect.
fn all_names() -> &'static [&'static str] {
    static NAMES_ALL: std::sync::OnceLock<Vec<&'static str>> = std::sync::OnceLock::new();
    NAMES_ALL.get_or_init(|| {
        let mut names: Vec<&'static str> = NAMES.to_vec();
        extra::names(&mut names);
        names
    })
}

mod extra;
#[cfg(test)]
mod tests;
mod fold;
mod more;
mod algebra;
mod reduction;

/// Registers the folds and algebraic/swizzle-fusion rewrites on vector ops.
pub fn fold_patterns(set: &mut crate::parser::rewrite::PatternSet) {
    fold::register(set);
    algebra::add_patterns(set);
}

mod mlir;

crate::define_dialect_ops!(
    VectorOp,
    crate::parser::ir::dialect::op_id::DialectKind::Vector,
    "vector",
    {
        SPLAT => "splat",
        BROADCAST => "broadcast",
        FMA => "fma",
        EXTRACTELEMENT => "extractelement",
        INSERTELEMENT => "insertelement",
        REDUCTION => "reduction",
        LOAD => "load",
        STORE => "store",
        TRANSFER_READ => "transfer_read",
        TRANSFER_WRITE => "transfer_write",
        SHUFFLE => "shuffle",
        SWIZZLE => "swizzle",
        SHAPE_CAST => "shape_cast",
        BITCAST => "bitcast",
        TRANSPOSE => "transpose",
        OUTERPRODUCT => "outerproduct",
        EXTRACT => "extract",
        INSERT => "insert",
        CREATE_MASK => "create_mask",
        PRINT => "print",
        CONTRACT => "contract",
    }
);

#[derive(Debug, Default)]
pub struct VectorDialect;

impl crate::parser::declarative::Declarative for VectorDialect {
    fn spec(&self, name: &str) -> Option<&'static OpSpec> {
        find(name)
    }
}

mod vm;
pub(crate) use vm::contract_plan;

impl IrDialect for VectorDialect {
    fn op_dialect_id(&self) -> u16 {
        VectorOp::DIALECT
    }

    fn op_names(&self) -> &'static [&'static str] {
        VectorOp::NAMES
    }

    fn lookup_op(&self, name: &str) -> crate::parser::ir::dialect::op_id::DialectOpId {
        VectorOp::from_name(name).unwrap_or(crate::parser::ir::dialect::op_id::DialectOpId::CUSTOM)
    }

    fn mlir_convert(
        &self,
        ctx: &crate::parser::ir::context::Context,
        module: &crate::parser::ir::module::Module,
        op: crate::parser::ir::ids::OpId,
        emit: &mut crate::parser::ir::mlir::MlirEmit,
    ) -> Result<bool, String> {
        if crate::vm::emu::involves_emulated(ctx, module, op) {
            return crate::vm::emu::convert_vector(ctx, module, op, emit);
        }
        mlir::convert(ctx, module, op, emit)
    }

    fn vm_exec(
        &self,
        frame: &mut crate::vm::VmFrame<'_>,
        op: crate::parser::ir::ids::OpId,
    ) -> Result<Option<crate::vm::Flow>, String> {
        vm::exec(frame, op)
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

    fn as_verifier(&self) -> Option<&dyn crate::parser::verify::DialectVerify> {
        Some(self)
    }

    fn mlir_ops(&self) -> &'static [&'static str] {
        self.valid_ops()
    }

    fn name(&self) -> &'static str {
        "vector"
    }

    fn op_spec(&self, name: &str) -> Option<&'static OpSpec> {
        find(name)
    }

    fn match_rules(&self) -> &'static [MatchRule] {
        &[MatchRule::Prefix("vector.")]
    }

    fn valid_ops(&self) -> &'static [&'static str] {
        all_names()
    }

    fn op_flags(&self, name: &str) -> OpFlags {
        if let Some(flags) = extra::flags(name) {
            return flags;
        }
        match name {
            "vector.reduction" => return OpFlags::PURE,
            "vector.load" | "vector.transfer_read" => return OpFlags::MAY_LOAD,
            "vector.store" | "vector.transfer_write" => return OpFlags::MAY_STORE,
            "vector.print" => return OpFlags::MAY_STORE,
            n if more::OPS.contains(&n) => return OpFlags::PURE,
            _ => {}
        }
        find(name).map_or(OpFlags::empty(), |s| s.flags)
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
        crate::parser::declarative::dump_item(writer, ctx, module, item, find)
            .or_else(|| reduction::dump(writer, ctx, module, item))
            .or_else(|| match item {
                crate::parser::ir::dumper::DumpItem::Operation(op) => more::dump(writer, ctx, module, op).or_else(|| extra::dump(writer, ctx, module, op)),
                _ => None,
            })
    }
}

impl IrCstParser for VectorDialect {
    fn parse_op(&self, p: &mut crate::parser::cst::parser::Parser, name: &str) -> CstParserResult {
        if name == "vector.reduction" {
            return reduction::parse(p);
        }
        if let Some(done) = more::parse(p, name) {
            return done;
        }
        if let Some(done) = extra::parse(p, name) {
            return done;
        }
        match find(name) {
            Some(spec) => crate::parser::declarative::parse(p, spec),
            None => CstParserResult::Skip,
        }
    }
}

impl crate::parser::convert::dialect::IrConverter for VectorDialect {
    fn convert_op(
        &self,
        cx: &mut crate::parser::convert::dialect::OpConv<'_, '_>,
        name: &str,
    ) -> crate::parser::convert::dialect::ConvertResult {
        use crate::parser::convert::dialect::ConvertResult;
        if name == "vector.reduction" {
            reduction::convert(cx);
            return ConvertResult::Success;
        }
        if let Some(done) = more::convert(cx, name) {
            return done;
        }
        if let Some(done) = extra::convert(cx, name) {
            return done;
        }
        match find(name) {
            Some(spec) => {
                crate::parser::declarative::convert(cx, spec);
                ConvertResult::Success
            }
            None => ConvertResult::Skip,
        }
    }
}

const VECTOR_REDUCTION_KINDS: &[(&str, &str)] = &[
    ("add", "sum of all lanes"),
    ("mul", "product of all lanes"),
    ("minui", "unsigned integer minimum"),
    ("minsi", "signed integer minimum"),
    ("maxui", "unsigned integer maximum"),
    ("maxsi", "signed integer maximum"),
    ("and", "bitwise AND across lanes"),
    ("or", "bitwise OR across lanes"),
    ("xor", "bitwise XOR across lanes"),
    ("minnumf", "float minimum (ignoring NaN)"),
    ("maxnumf", "float maximum (ignoring NaN)"),
    ("minimumf", "float minimum (propagating NaN)"),
    ("maximumf", "float maximum (propagating NaN)"),
];

impl crate::parser::ir::dialect::lsp::DialectLsp for VectorDialect {
    fn hover_op(
        &self,
        lsp: &crate::parser::ir::dialect::lsp::LspContext<'_>,
        op: crate::parser::ir::ids::OpId,
        op_name: &str,
    ) -> Option<String> {
        let base = match op_name {
            "vector.splat" => "Broadcasts a scalar value into every lane of a `vector`.",
            "vector.broadcast" => "Broadcasts a scalar or lower-rank vector to a larger `vector` shape.",
            "vector.fma" => "Lane-wise fused multiply-add `a * b + c`.",
            "vector.extractelement" => "Extracts a single lane from a 1D vector at dynamic `index`.",
            "vector.insertelement" => "Inserts a scalar into a 1D vector at dynamic `index`.",
            "vector.reduction" => "Reduces all lanes of a 1D vector into a scalar using a combining kind.",
            "vector.load" => "Loads a contiguous vector from a `memref`.",
            "vector.store" => "Stores a contiguous vector into a `memref`.",
            "vector.transfer_read" => "Reads a vector slice from a `memref`/`tensor` with padding and optional mask.",
            "vector.transfer_write" => "Writes a vector slice into a `memref`/`tensor`.",
            "vector.shuffle" => "Permutes lanes from two input vectors using a constant mask.",
            "vector.swizzle" => "Dynamic table lookup per lane: `result[i] = indices[i] < N ? table[indices[i]] : 0` (lowers to `tbl`/`vtbl2`/`pshufb`/`i8x16.swizzle`/`vrgather.vv`/`vperm`/`vshuf.b` or a portable mux tree).",
            "vector.extract" => "Extracts a scalar or sub-vector at constant positions.",
            "vector.insert" => "Inserts a scalar or sub-vector at constant positions.",
            "vector.contract" => "General vector contraction (dot product, matmul) with affine indexing maps.",
            "vector.outerproduct" => "Outer product of two 1D vectors with optional accumulator.",
            "vector.transpose" => "Permutes the dimensions of a multi-dimensional vector.",
            "vector.shape_cast" => "Flattens or reshapes a vector without changing lane count.",
            "vector.bitcast" => "Bitcasts a vector to another vector type of equal total bit width.",
            "vector.print" => "Debug-prints a vector or scalar value.",
            _ => return None,
        };
        if op_name == "vector.reduction" {
            if let Some(kind) = lsp.op_attr_str(op, "kind") {
                if let Some(&(_, desc)) = VECTOR_REDUCTION_KINDS.iter().find(|&&(k, _)| k == kind) {
                    return Some(format!("{base}\n\nKind `{kind}`: {desc}."));
                }
            }
        }
        Some(base.to_owned())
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
        let before = line_prefix[..line_prefix.len() - token.len()].trim_end();
        if before.ends_with("vector.reduction") {
            push_matching_items(VECTOR_REDUCTION_KINDS, LspCompletionKind::EnumMember, token, out);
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
        match op {
            "vector.reduction" => {
                let params = vec!["kind".to_owned(), "%vec".to_owned()];
                let active = active_comma_index(rest).min(1);
                Some(LspSignature {
                    label: "vector.reduction <kind>, %vec : vector<NxT> into T".to_owned(),
                    documentation: Some("Reduces all lanes of a vector to a scalar.".to_owned()),
                    parameters: params,
                    active_parameter: Some(active),
                })
            }
            "vector.swizzle" => {
                let params = vec!["%table".to_owned(), "%indices".to_owned()];
                let active = active_comma_index(rest).min(1);
                Some(LspSignature {
                    label: "vector.swizzle %table, %indices : vector<NxT>".to_owned(),
                    documentation: Some(
                        "Dynamic lane lookup: `result[i] = indices[i] < N ? table[indices[i]] : 0`."
                            .to_owned(),
                    ),
                    parameters: params,
                    active_parameter: Some(active),
                })
            }
            _ => None,
        }
    }
}
