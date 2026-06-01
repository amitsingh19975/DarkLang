use crate::parser::ir::{
    block::Op,
    func::FuncInfo,
    ids::FuncId,
    module::IrModule,
};

#[derive(Copy, Clone)]
pub enum OpRef<'a> {
    Module(&'a IrModule),
    Function(&'a FuncInfo, &'a IrModule),
    Op(&'a Op, &'a IrModule),
}

impl<'a> OpRef<'a> {
    pub fn module(self) -> &'a IrModule {
        match self {
            Self::Module(m) => m,
            Self::Function(_, m) => m,
            Self::Op(_, m) => m,
        }
    }

    pub fn func(self) -> Option<&'a FuncInfo> {
        match self {
            Self::Function(f, _) => Some(f),
            _ => None,
        }
    }

    pub fn op(self) -> Option<&'a Op> {
        match self {
            Self::Op(op, _) => Some(op),
            _ => None,
        }
    }
}

/// Mutable IR node reference passed to `Pass::run`.
///
/// `Function` carries the module plus the `FuncId` of the target function
/// rather than a `&mut FuncInfo`, so the pass can reach both the function
/// detail and the shared arena (ops/regions/blocks/values) through the module.
pub enum OpRefMut<'a> {
    Module(&'a mut IrModule),
    Function(&'a mut IrModule, FuncId),
}

impl<'a> OpRefMut<'a> {
    /// The target function's detail (panics on the Module variant).
    pub fn func(&self) -> &FuncInfo {
        match self {
            Self::Function(m, fid) => m.func(*fid),
            Self::Module(_) => panic!("OpRefMut::func() called on Module variant"),
        }
    }

    pub fn func_mut(&mut self) -> &mut FuncInfo {
        match self {
            Self::Function(m, fid) => m.func_mut(*fid),
            Self::Module(_) => panic!("OpRefMut::func_mut() called on Module variant"),
        }
    }

    pub fn func_id(&self) -> Option<FuncId> {
        match self {
            Self::Function(_, fid) => Some(*fid),
            Self::Module(_) => None,
        }
    }

    pub fn module(&self) -> &IrModule {
        match self {
            Self::Module(m) => m,
            Self::Function(m, _) => m,
        }
    }

    pub fn module_mut(&mut self) -> &mut IrModule {
        match self {
            Self::Module(m) => m,
            Self::Function(m, _) => m,
        }
    }

    pub fn as_ref(&self) -> OpRef<'_> {
        match self {
            Self::Module(m) => OpRef::Module(m),
            Self::Function(m, fid) => OpRef::Function(m.func(*fid), m),
        }
    }
}
