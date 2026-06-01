use std::sync::Arc;

use super::ir::context::Context;

pub(crate) mod affine;
pub(crate) mod arith;
pub mod arm64;
pub(crate) mod r#async;
pub(crate) mod bufferization;
pub(crate) mod cf;
pub(crate) mod cfg;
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
pub(crate) mod r#struct;
pub(crate) mod target;
pub(crate) mod tensor;
pub(crate) mod tosa;
pub(crate) mod r#type;
pub(crate) mod union;
pub(crate) mod vector;

pub fn register_all_dialects(context: &Arc<Context>) {
    context.register_dialects(vec![
        Arc::new(affine::AffineDialect::default()),
        Arc::new(arm64::Arm64Dialect::default()),
        Arc::new(arith::ArithDialect::default()),
        Arc::new(r#async::AsyncDialect::default()),
        Arc::new(bufferization::BufferizationDialect::default()),
        Arc::new(cf::CfDialect::default()),
        Arc::new(cfg::CfgDialect::default()),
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
        Arc::new(r#struct::StructDialect::default()),
        Arc::new(r#type::TypeDialect::default()),
        Arc::new(union::UnionDialect::default()),
        Arc::new(vector::VectorDialect::default()),
    ]);
}
