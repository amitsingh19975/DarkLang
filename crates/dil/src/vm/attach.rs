//! Lower a `#const` function to a `VmFunction` and store it in `Context::vm_funcs`,
//! linking the `FuncInfo` to it. The SSA body is KEPT — the dumper shows the
//! bytecode only when its `show_vm_bytecode` flag is set, otherwise the SSA form.

use crate::old_parser::ir::{block::OpDetail, context::Context, ids::OpId, module::IrModule};

use super::lower::lower_function;

/// Lower `func_op`'s body to a `VmFunction`, register it in `ctx.vm_funcs`, and
/// point the `FuncInfo` at the stored bytecode. The SSA body is left in place.
pub fn lower_and_attach(module: &mut IrModule, ctx: &Context, func_op: OpId) {
    let vmfn = lower_function(module, ctx, func_op);
    let fid = match module.op(func_op).detail {
        OpDetail::Func(fid) => fid,
        _ => return,
    };
    let idx = ctx.add_vm_func(vmfn);
    module.func_mut(fid).vm = Some(idx);
}
