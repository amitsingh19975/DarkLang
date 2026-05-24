use std::sync::Arc;

use super::ir::context::Context;

pub(crate) mod affine;
pub(crate) mod arm64;
pub(crate) mod arith;
pub(crate) mod async_dialect;
pub(crate) mod bufferization;
pub(crate) mod cf;
pub(crate) mod cfg_dialect;
pub(crate) mod complex;
pub(crate) mod coro;
pub(crate) mod ctrl;
pub(crate) mod func;
pub(crate) mod gpu;
pub(crate) mod index;
pub(crate) mod linalg;
pub(crate) mod llvm;
pub(crate) mod math;
pub(crate) mod mem;
pub(crate) mod memref;
pub(crate) mod own;
pub(crate) mod quant;
pub(crate) mod scf;
pub(crate) mod shape;
pub(crate) mod sparse_tensor;
pub(crate) mod tensor;
pub(crate) mod target;
pub(crate) mod tosa;
pub(crate) mod type_dialect;
pub(crate) mod vector;

pub fn register_all_dialects(context: &Arc<Context>) {
    context.register_dialects(vec![
        Arc::new(affine::AffineDialect::default()),
        Arc::new(arm64::Arm64Dialect::default()),
        Arc::new(arith::ArithDialect::default()),
        Arc::new(async_dialect::AsyncDialect::default()),
        Arc::new(bufferization::BufferizationDialect::default()),
        Arc::new(cf::CfDialect::default()),
        Arc::new(cfg_dialect::CfgDialect::default()),
        Arc::new(complex::ComplexDialect::default()),
        Arc::new(coro::CoroDialect::default()),
        Arc::new(ctrl::CtrlDialect::default()),
        Arc::new(func::FuncDialect::default()),
        Arc::new(gpu::GpuDialect::default()),
        Arc::new(index::IndexDialect::default()),
        Arc::new(linalg::LinalgDialect::default()),
        Arc::new(llvm::LlvmDialect::default()),
        Arc::new(math::MathDialect::default()),
        Arc::new(mem::MemDialect::default()),
        Arc::new(memref::MemrefDialect::default()),
        Arc::new(own::OwnDialect::default()),
        Arc::new(quant::QuantDialect::default()),
        Arc::new(scf::ScfDialect::default()),
        Arc::new(shape::ShapeDialect::default()),
        Arc::new(sparse_tensor::SparseTensorDialect::default()),
        Arc::new(tensor::TensorDialect::default()),
        Arc::new(target::TargetDialect::default()),
        Arc::new(tosa::TosaDialect::default()),
        Arc::new(type_dialect::TypeDialect::default()),
        Arc::new(vector::VectorDialect::default()),
    ]);
}
