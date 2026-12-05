use std::sync::Arc;

use reg::DialectRegistry;

use reg::ArcDialect;

use crate::parser::dialects::{
    affine::AffineDialect, aggregate::AggregateDialect, arith::ArithDialect, asm::AsmDialect,
    builtin::BuiltinDialect, cf::CfDialect, dyn_::DynDialect, func::FuncDialect, llvm::LlvmDialect,
    gpu::GpuDialect, complex::ComplexDialect, index::IndexDialect, math::MathDialect, memref::MemrefDialect, rewrite::RewriteDialect, scf::ScfDialect,
    target::TargetDialect, tensor::TensorDialect, typedef::TypeDialect, ub::UbDialect,
    vector::VectorDialect,
};

use super::context::Context;

pub mod dialect;
pub mod ids;
pub mod lsp;
pub mod match_rule;
pub mod reg;

pub fn builtins() -> Vec<ArcDialect> {
    let core: Vec<ArcDialect> = vec![
        Arc::new(BuiltinDialect),
        Arc::new(AffineDialect),
        Arc::new(AsmDialect),
        Arc::new(ArithDialect),
        Arc::new(MathDialect),
        Arc::new(VectorDialect),
        Arc::new(CfDialect),
        Arc::new(FuncDialect),
        Arc::new(ScfDialect),
        Arc::new(GpuDialect),
        Arc::new(MemrefDialect),
        Arc::new(TensorDialect),
        Arc::new(AggregateDialect),
        Arc::new(TypeDialect),
        Arc::new(TargetDialect),
        Arc::new(UbDialect),
        Arc::new(crate::parser::dialects::generic::GenDialect),
        Arc::new(IndexDialect),
        Arc::new(ComplexDialect),
        Arc::new(LlvmDialect),
        Arc::new(DynDialect),
        Arc::new(RewriteDialect),
        Arc::new(crate::parser::dialects::linalg::LinalgDialect::default()),
    ];
    core.into_iter()
        .chain(crate::parser::dialects::tables::all().into_iter().map(|d| Arc::new(d) as ArcDialect))
        .collect()
}

pub fn register_builtins(registery: &mut DialectRegistry, ctx: &Context) {
    let tmp = builtins();
    tmp.iter().for_each(|d| d.init_store(ctx));

    registery.register_all(tmp);
}
