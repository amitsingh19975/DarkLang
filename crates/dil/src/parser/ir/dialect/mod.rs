use std::sync::Arc;

use reg::DialectRegistry;

use reg::ArcDialect;

use crate::parser::dialects::{
    affine::AffineDialect, aggregate::AggregateDialect, arith::ArithDialect, asm::AsmDialect,
    builtin::BuiltinDialect, cf::CfDialect, contract::ContractDialect, coro::CoroDialect, dyn_::DynDialect, func::FuncDialect, llvm::LlvmDialect,
    gpu::GpuDialect, complex::ComplexDialect, index::IndexDialect, math::MathDialect, memref::MemrefDialect, rewrite::RewriteDialect, scf::ScfDialect,
    target::TargetDialect, tensor::TensorDialect, typedef::TypeDialect, ub::UbDialect,
    vector::VectorDialect,
};

use super::context::Context;

pub mod dialect;
pub mod ids;
pub mod lsp;
pub mod match_rule;
pub mod op_id;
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
        Arc::new(ContractDialect),
        Arc::new(CoroDialect),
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

/// Returns a fresh clone of the process-wide pre-built builtin [`DialectRegistry`] (O(1) `Arc`
/// clone of the shared `RadixTrie`) after initializing per-context dialect stores on `ctx`.
pub fn builtin_registry(ctx: &Context) -> DialectRegistry {
    static BUILTINS: std::sync::OnceLock<DialectRegistry> = std::sync::OnceLock::new();
    let base = BUILTINS.get_or_init(|| {
        let mut reg = DialectRegistry::new();
        reg.register_all(builtins());
        reg
    });
    for d in base.dialects() {
        d.init_store(ctx);
    }
    base.clone()
}

pub fn register_builtins(registery: &mut DialectRegistry, ctx: &Context) {
    let tmp = builtins();
    tmp.iter().for_each(|d| d.init_store(ctx));

    registery.register_all(tmp);
}
