use crate::{function::Function, ids::FunctionId, types::TypeDescriptor, value::Value};

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct CallFrame {
    pub(crate) id: FunctionId,
    pub(crate) pc: usize,
    /// Register file. regs[0] is always zero.
    pub(crate) regs: Vec<Option<Value>>,
    /// Set when a Call/CallTail was interrupted by CoroYield propagating
    /// through the callee. Holds the dst register that the callee's
    /// eventual return value must be written into before this frame resumes.
    pub(crate) pending_call_dst: Option<u32>,
}

impl CallFrame {
    pub(crate) fn new(func: &Function, id: FunctionId) -> Self {
        let mut regs = vec![None; func.reg_count as usize];
        // Register 0 = zero/unit; make it visible as an i64 0.
        regs[0] = Some(Value::splat_int(TypeDescriptor::I64, 0));
        Self {
            id,
            pc: 0,
            regs,
            pending_call_dst: None,
        }
    }

    pub(crate) fn read(&self, reg: u32) -> &Value {
        self.regs[reg as usize]
            .as_ref()
            .unwrap_or_else(|| panic!("read of uninitialised register {}", reg))
    }

    pub(crate) fn write(&mut self, reg: u32, val: Value) {
        if reg == 0 {
            return;
        } // reg 0 is always zero
        self.regs[reg as usize] = Some(val);
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct StackFrame {
    pub(crate) id: FunctionId,
    pub(crate) call_pc: usize,
}
