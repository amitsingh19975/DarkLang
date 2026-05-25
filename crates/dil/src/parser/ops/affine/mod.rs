use std::fmt::Write as _;

use dark_lang_common::{concurrent_pool::ConcurrentPool, define_index, index::Index as _};

use crate::parser::{
    ir::{block::IrOp, context::Context, dumper::Writer, module::IrModule, operand::IrOperand},
    op::{IrCstParser, IrDialect, MatchRule, OpFlags},
};

pub mod cst_parser;
pub mod elaborate;

// == AffineMapId
define_index!(AffineMapId {});
impl From<i32> for AffineMapId {
    fn from(v: i32) -> Self {
        Self::new(v)
    }
}

// == AffineExprId
define_index!(AffineExprId {});
impl From<i32> for AffineExprId {
    fn from(v: i32) -> Self {
        Self::new(v)
    }
}

// == AffineExpr
/// Structured affine expression — pool-allocated, no heap boxes.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum AffineExpr {
    Dim(u32),
    Symbol(u32),
    Const(i64),
    Add(AffineExprId, AffineExprId),
    Mul(AffineExprId, AffineExprId),
    /// `expr ceildiv divisor`
    CeilDiv(AffineExprId, i64),
    /// `expr floordiv divisor`
    FloorDiv(AffineExprId, i64),
    /// `expr mod divisor`
    Mod(AffineExprId, i64),
}

impl AffineExpr {
    fn fmt(
        &self,
        f: &mut String,
        exprs: &ConcurrentPool<AffineExpr, AffineExprId>,
        needs_parens: bool,
    ) {
        match self {
            Self::Dim(d) => write!(f, "d{d}").unwrap(),
            Self::Symbol(s) => write!(f, "s{s}").unwrap(),
            Self::Const(c) => write!(f, "{c}").unwrap(),
            Self::Add(a, b) => {
                if needs_parens {
                    f.push('(');
                }
                exprs.get(*a).fmt(f, exprs, false);
                f.push_str(" + ");
                exprs.get(*b).fmt(f, exprs, false);
                if needs_parens {
                    f.push(')');
                }
            }
            Self::Mul(a, b) => {
                if needs_parens {
                    f.push('(');
                }
                exprs.get(*a).fmt(f, exprs, true);
                f.push_str(" * ");
                exprs.get(*b).fmt(f, exprs, true);
                if needs_parens {
                    f.push(')');
                }
            }
            Self::CeilDiv(a, d) => {
                exprs.get(*a).fmt(f, exprs, true);
                write!(f, " ceildiv {d}").unwrap();
            }
            Self::FloorDiv(a, d) => {
                exprs.get(*a).fmt(f, exprs, true);
                write!(f, " floordiv {d}").unwrap();
            }
            Self::Mod(a, d) => {
                exprs.get(*a).fmt(f, exprs, true);
                write!(f, " mod {d}").unwrap();
            }
        }
    }
}

// == AffineMap
/// `affine_map<(d0, d1, ...)[s0, ...] -> (expr, ...)>`
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct AffineMap {
    pub dims: u32,
    pub symbols: u32,
    pub results: Vec<AffineExprId>,
}

impl AffineMap {
    pub fn write_mlir(&self, f: &mut String, exprs: &ConcurrentPool<AffineExpr, AffineExprId>) {
        // Syntax: #affine.map(d0, d1; s0, s1) -> expr
        //         #affine.map(d0, d1; s0, s1) -> (e0, e1)  — multi-result
        f.push_str("#affine.map(");
        for i in 0..self.dims {
            if i > 0 {
                f.push_str(", ");
            }
            write!(f, "d{i}").unwrap();
        }
        if self.symbols > 0 {
            f.push(';');
            for i in 0..self.symbols {
                if i > 0 {
                    f.push_str(", ");
                } else {
                    f.push(' ');
                }
                write!(f, "s{i}").unwrap();
            }
        }
        f.push(')');
        f.push_str(" -> ");
        if self.results.len() == 1 {
            exprs.get(self.results[0]).fmt(f, exprs, false);
        } else {
            f.push('(');
            for (i, id) in self.results.iter().enumerate() {
                if i > 0 {
                    f.push_str(", ");
                }
                exprs.get(*id).fmt(f, exprs, false);
            }
            f.push(')');
        }
    }
}

// == AffineStore
/// Per-context store for interned affine maps and expressions.
/// Accessible via `ctx.extension::<AffineStore>()`.
#[derive(Default)]
pub struct AffineStore {
    pub maps: ConcurrentPool<AffineMap, AffineMapId>,
    pub exprs: ConcurrentPool<AffineExpr, AffineExprId>,
}

// == Op enum
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum AffineOp {
    For,
    If,
    Parallel,
    Yield,
    Store,
    Load,
    Apply,
    Min,
    Max,
    Prefetch,
    DmaStart,
    DmaWait,
    VectorLoad,
    VectorStore,
    DelinearizeIndex,
    LinearizeIndex,
}

impl AffineOp {
    pub(crate) fn parse(s: &str) -> Option<Self> {
        Some(match s {
            "affine.for" => Self::For,
            "affine.if" => Self::If,
            "affine.parallel" => Self::Parallel,
            "affine.yield" => Self::Yield,
            "affine.store" => Self::Store,
            "affine.load" => Self::Load,
            "affine.apply" => Self::Apply,
            "affine.min" => Self::Min,
            "affine.max" => Self::Max,
            "affine.prefetch" => Self::Prefetch,
            "affine.dma_start" => Self::DmaStart,
            "affine.dma_wait" => Self::DmaWait,
            "affine.vector_load" => Self::VectorLoad,
            "affine.vector_store" => Self::VectorStore,
            "affine.delinearize_index" => Self::DelinearizeIndex,
            "affine.linearize_index" => Self::LinearizeIndex,
            _ => return None,
        })
    }

    pub(crate) const fn as_str(self) -> &'static str {
        match self {
            Self::For => "affine.for",
            Self::If => "affine.if",
            Self::Parallel => "affine.parallel",
            Self::Yield => "affine.yield",
            Self::Store => "affine.store",
            Self::Load => "affine.load",
            Self::Apply => "affine.apply",
            Self::Min => "affine.min",
            Self::Max => "affine.max",
            Self::Prefetch => "affine.prefetch",
            Self::DmaStart => "affine.dma_start",
            Self::DmaWait => "affine.dma_wait",
            Self::VectorLoad => "affine.vector_load",
            Self::VectorStore => "affine.vector_store",
            Self::DelinearizeIndex => "affine.delinearize_index",
            Self::LinearizeIndex => "affine.linearize_index",
        }
    }
}

// == Dialect
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct AffineDialect;

impl IrDialect for AffineDialect {
    fn name(&self) -> &'static str {
        "affine"
    }

    fn match_rules(&self) -> &'static [MatchRule] {
        &[MatchRule::Prefix("affine.")]
    }

    fn valid_ops(&self) -> &'static [&'static str] {
        const OPS: &[&str] = &[
            AffineOp::For.as_str(),
            AffineOp::If.as_str(),
            AffineOp::Parallel.as_str(),
            AffineOp::Yield.as_str(),
            AffineOp::Store.as_str(),
            AffineOp::Load.as_str(),
            AffineOp::Apply.as_str(),
            AffineOp::Min.as_str(),
            AffineOp::Max.as_str(),
            AffineOp::Prefetch.as_str(),
            AffineOp::DmaStart.as_str(),
            AffineOp::DmaWait.as_str(),
            AffineOp::VectorLoad.as_str(),
            AffineOp::VectorStore.as_str(),
            AffineOp::DelinearizeIndex.as_str(),
            AffineOp::LinearizeIndex.as_str(),
        ];
        OPS
    }

    fn matches(&self, name: &str, ctx: crate::parser::op::ParseContext) -> bool {
        use crate::parser::op::ParseContext;
        match ctx {
            ParseContext::AttrAlias => name == "affine.map",
            _ => AffineOp::parse(name).is_some(),
        }
    }

    fn flags(&self, name: &str) -> OpFlags {
        match AffineOp::parse(name) {
            Some(AffineOp::Yield) => OpFlags::IS_TERMINATOR,
            Some(AffineOp::For | AffineOp::If | AffineOp::Parallel) => OpFlags::HAS_REGION,

            // affine.load reads from memory.
            Some(AffineOp::Load | AffineOp::VectorLoad) => OpFlags::MAY_LOAD,
            // affine.store / vector_store write to memory.
            Some(AffineOp::Store | AffineOp::VectorStore) => OpFlags::MAY_STORE,
            // DMA ops touch memory on both ends.
            Some(AffineOp::DmaStart | AffineOp::DmaWait) => {
                OpFlags::MAY_LOAD | OpFlags::MAY_STORE
            }
            // Prefetch is a read hint.
            Some(AffineOp::Prefetch) => OpFlags::MAY_LOAD,

            // Pure index / map computation — no memory access.
            Some(
                AffineOp::Apply
                | AffineOp::Min
                | AffineOp::Max
                | AffineOp::DelinearizeIndex
                | AffineOp::LinearizeIndex,
            ) => OpFlags::PURE,

            _ => OpFlags::empty(),
        }
    }

    fn init_store(&self, ctx: &Context) {
        // Pre-initialise AffineStore so convert/dump never races on creation.
        let _ = ctx.extension::<AffineStore>();
    }

    fn get_cst_parser(&self) -> Option<&dyn IrCstParser> {
        Some(self)
    }

    fn get_ir_converter(&self) -> Option<&dyn crate::parser::ir_op_conv::IrDialectConverter> {
        Some(self)
    }

    fn dump_attr_value(
        &self,
        writer: &mut Writer<'_, '_>,
        ctx: &Context,
        _module: &IrModule,
        kind: &str,
        payload: u64,
    ) -> std::fmt::Result {
        use dark_lang_common::index::Index as _;
        use std::fmt::Write as _;
        let id = AffineMapId::new(payload as i32);
        if !id.is_valid() {
            // No structured data — raw name round-trip (e.g. alias reference).
            return write!(writer, "#{kind}");
        }
        let store = ctx.extension::<AffineStore>();
        let map = store.maps.get(id);
        let mut s = String::new();
        map.write_mlir(&mut s, &store.exprs);
        write!(writer, "{s}")
    }

    fn dump_op(
        &self,
        writer: &mut Writer<'_, '_>,
        ctx: &Context,
        module: &IrModule,
        op: &IrOp,
        func: &crate::parser::ir::func::IrFunction,
    ) -> std::fmt::Result {
        match AffineOp::parse(Writer::string(module, op.op_name)) {
            Some(AffineOp::Apply | AffineOp::Min | AffineOp::Max) => {
                dump_affine_apply(writer, ctx, module, op, func)
            }
            _ => writer.write_generic_op(ctx, module, op, func),
        }
    }
}

// == Affine apply/min/max dump helper

/// Emit `affine.apply <map> (%ssa0, %ssa1) : !type`
///
/// operands[0]  = the affine map (IrOperand::Dialect) or alias (IrOperand::Global)
/// operands[1..] = SSA arguments passed to the map
fn dump_affine_apply(
    writer: &mut Writer<'_, '_>,
    ctx: &Context,
    module: &IrModule,
    op: &IrOp,
    _func: &crate::parser::ir::func::IrFunction,
) -> std::fmt::Result {
    write!(writer, "{}", Writer::string(module, op.op_name))?;

    let mut operands = op.operands.iter();

    // First operand is the map or alias reference.
    if let Some(map_operand) = operands.next() {
        write!(writer, " ")?;
        writer.write_operand(ctx, module, map_operand)?;
        write!(writer, " ")?;
    }

    // Remaining operands are the SSA arguments — wrap in parens.
    let ssa_args: Vec<&IrOperand> = operands.collect();
    if !ssa_args.is_empty() {
        write!(writer, "(")?;
        for (i, arg) in ssa_args.iter().enumerate() {
            if i > 0 {
                write!(writer, ", ")?;
            }
            writer.write_operand(ctx, module, arg)?;
        }
        write!(writer, ")")?;
    }

    // Attr dict (if any extras beyond the map).
    if op.attrs.is_valid() {
        write!(writer, " ")?;
        writer.write_attrs(ctx, module, op.attrs)?;
    }

    // Type sig.
    if let Some(sig) = &op.type_sig {
        writer.write_type_sig(ctx, module, sig)?;
    }

    Ok(())
}
