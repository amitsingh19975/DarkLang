use std::sync::Arc;

use ahash::AHashMap;
use dark_lang_features::simd::native;

use crate::{
    context::{VMAllocator, VMContext, VMPtr},
    coroutine::{Coro, CoroState},
    r#extern::{ExternId, LibraryCache},
    ffi::ffi_dispatch,
    function::Function,
    ids::{DataId, FunctionId, TypeId},
    mat_alloc::{mat_is_local_tile, mat_tile_alloc, mat_tile_free},
    mat_ops::{mat_mul_acc, outer_product},
    module::Module,
    ops::{CallingConv, MatAxis, MatOp, MatSign, MemOrder, Op, TrapCode},
    types::{TypeDescriptor, TypeKind},
    utils::{CallFrame, StackFrame},
    value::{AtomicRmwOp, Value, signed_range, unsigned_max},
};

const MAX_CALL_DEPTH: usize = 512;

#[derive(Debug, Clone)]
pub struct EvalError {
    pub kind: EvalErrorKind,
    /// Bytecode function index where the error occurred.
    pub id: FunctionId,
    /// Byte offset in the function's code stream.
    pub pc: usize,
}

#[derive(Debug, Clone)]
pub enum EvalErrorKind {
    Trap((TrapCode, Option<String>)),
    UnknownOp(u8),
    UndefinedExtern((String, String /*Reson*/)),
    DynamicExternAtCtfe(String),
    CallDepthExceeded,
    HeapError(String),
    BadRegister(u32),
    TypeError(String),
    Unreachable(String),
    CoroYielded(Value),
}

// TODO: Implement diagnostic printing for error

enum BodyResult {
    Return(Value),
    /// Tail call — restart eval_fn with new target and args without
    /// growing the Rust call stack.
    TailCall(FunctionId, Vec<Value>),
}

pub struct Evaluator<'a> {
    /// Context where we allocate stack and heap memory
    context: VMContext,

    /// VM module contains the function bytecode
    module: &'a Module,

    /// Number of times a function is called so we can then use it for jit promotion.
    call_counts: AHashMap<FunctionId, u32>,

    /// Live call stack
    call_stack: Vec<StackFrame>,

    /// Frames accumulated during a coroutine yield unwind. Each eval_fn on the
    /// coroutine's call stack pushes its frame here as the CoroYielded error
    /// propagates upward, so the full virtual call stack can be saved to coro.frames.
    coro_saving: Vec<CallFrame>,

    /// External library cache
    libs: LibraryCache,
}

unsafe impl Send for Evaluator<'_> {}

impl<'a> Evaluator<'a> {
    pub fn new(module: &'a Module) -> Self {
        Self {
            context: Default::default(),
            module,
            call_counts: Default::default(),
            call_stack: vec![],
            coro_saving: Vec::new(),
            libs: LibraryCache::default(),
        }
    }

    pub fn new_in(module: &'a Module, allocator: Arc<dyn VMAllocator>) -> Self {
        Self {
            context: VMContext::new(allocator, None),
            module,
            call_counts: Default::default(),
            call_stack: vec![],
            coro_saving: Vec::new(),
            libs: LibraryCache::default(),
        }
    }

    pub fn free_heap_ptr(&self, ptr: VMPtr) -> Result<(), TrapCode> {
        self.context.heap_free(ptr)
    }

    pub fn context(&self) -> &VMContext {
        return &self.context;
    }

    pub fn eval(&mut self, id: FunctionId, args: Vec<Value>) -> Result<Value, EvalError> {
        self.context.reset();
        self.eval_fn(id, args, 0, 0)
    }

    fn eval_fn(
        &mut self,
        mut id: FunctionId,
        mut args: Vec<Value>,
        call_pc: usize,
        call_depth: usize,
    ) -> Result<Value, EvalError> {
        let count = self.call_counts.entry(id).or_insert(0);
        *count += 1;

        if call_depth >= MAX_CALL_DEPTH {
            return Err(self.err_pop(id, 0, EvalErrorKind::CallDepthExceeded));
        }

        loop {
            let checkpoint = self.context.stack_checkpoint();

            if call_depth > 0 {
                let count = self.call_counts.entry(id).or_insert(0);
                *count += 1;
            }

            let func = self.module.functions.get(&id);

            self.call_stack.push(StackFrame { id, call_pc });

            let mut frame = CallFrame::new(func, id);

            for (i, arg) in args.into_iter().enumerate() {
                frame.write(i as u32 + 1, arg);
            }

            let res = self.eval_fn_body(id, call_depth, func, &mut frame);

            match res {
                Err(e) if matches!(e.kind, EvalErrorKind::CoroYielded(_)) => {
                    self.coro_saving.push(frame);
                    self.call_stack.pop();
                    return Err(e);
                }
                Err(e) => return Err(e),
                Ok(BodyResult::Return(v)) => {
                    self.context
                        .stack_restore(checkpoint)
                        .map_err(|e| self.err_pop(id, frame.pc, EvalErrorKind::Trap((e, None))))?;
                    self.call_stack.pop();
                    return Ok(v);
                }
                Ok(BodyResult::TailCall(new_fid, new_args)) => {
                    self.context
                        .stack_restore(checkpoint)
                        .map_err(|e| self.err_pop(id, frame.pc, EvalErrorKind::Trap((e, None))))?;
                    self.call_stack.pop();

                    id = new_fid;
                    args = new_args;
                }
            }
        }
    }

    fn eval_fn_body(
        &mut self,
        id: FunctionId,
        call_depth: usize,
        func: &Function,
        frame: &mut CallFrame,
    ) -> Result<BodyResult, EvalError> {
        loop {
            let pc = frame.pc;
            let code = func.code.as_slice();

            if pc >= code.len() {
                return Err(self.err_pop(
                    id,
                    pc,
                    EvalErrorKind::Unreachable("PC past end of code".into()),
                ));
            }

            let op_byte = code[pc];
            frame.pc += 1;

            let op: Op = Op::from_byte(op_byte)
                .ok_or_else(|| self.err(id, pc, EvalErrorKind::UnknownOp(op_byte)))?;

            match op {
                Op::ConstInt => {
                    let ty = read_type(&mut frame.pc, code, &self.module);
                    let dst = read_reg(&mut frame.pc, code);
                    let imm = read_i128(&mut frame.pc, code);
                    frame.write(dst, Value::splat_int(ty, imm));
                }
                Op::ConstFloat => {
                    let ty = read_type(&mut frame.pc, code, &self.module);
                    let dst = read_reg(&mut frame.pc, code);
                    let bits = read_u64(&mut frame.pc, code);
                    let imm = f64::from_bits(bits);
                    frame.write(dst, Value::splat_float(ty, imm));
                }
                Op::ConstBool => {
                    let ty = read_type(&mut frame.pc, code, &self.module);
                    let dst = read_reg(&mut frame.pc, code);
                    let v = read_u8(&mut frame.pc, code) != 0;
                    frame.write(dst, Value::splat_bool(ty, v));
                }
                Op::ConstChar => {
                    let ty = read_type(&mut frame.pc, code, &self.module);
                    let dst = read_reg(&mut frame.pc, code);
                    let cp = read_u32(&mut frame.pc, code);
                    let ch = char::from_u32(cp).unwrap_or('\u{FFFD}');
                    frame.write(dst, Value::splat_char(ty, ch));
                }
                Op::Undef => {
                    let ty = read_type(&mut frame.pc, code, &self.module);
                    let dst = read_reg(&mut frame.pc, code);
                    frame.write(dst, Value::undef(ty));
                }
                Op::ConstData => {
                    let ty = read_type(&mut frame.pc, code, &self.module);
                    let dst = read_reg(&mut frame.pc, code);
                    let data_id = DataId::new(read_i32(&mut frame.pc, code));
                    let bytes = self.module.data_bytes_of(data_id);
                    frame.write(dst, Value::from_bytes(ty, bytes));
                }
                Op::ConstNull => {
                    let ty = read_type(&mut frame.pc, code, &self.module);
                    let dst = read_reg(&mut frame.pc, code);
                    frame.write(dst, Value::zero(ty));
                }
                Op::FuncAddr => {
                    let dst = read_reg(&mut frame.pc, code);
                    let fid = FunctionId::new(read_u32(&mut frame.pc, code) as i32);
                    // Stable after seal() — functions never reallocates once evaluation begins.
                    let addr = self.module.functions.address_of(&fid);
                    frame.write(dst, Value::ptr(VMPtr::external(addr as *mut u8)));
                }
                Op::NativeAddr => {
                    let dst = read_reg(&mut frame.pc, code);
                    let is_static = read_u8(&mut frame.pc, code) != 0;
                    let idx = read_u32(&mut frame.pc, code);

                    let ptr = if is_static {
                        self.module.memory().static_ptr(idx as usize)
                    } else {
                        let id = DataId::new(idx as i32);
                        VMPtr::external(self.module.memory().data_ptr(id))
                    };

                    frame.write(dst, Value::ptr(ptr));
                }
                Op::ConstInlineData => {
                    let ty = read_type(&mut frame.pc, code, &self.module);
                    let dst = read_reg(&mut frame.pc, code);

                    let len = ty.size_bytes() as usize;
                    let bytes = &code[frame.pc..(frame.pc + len)];
                    frame.pc += len;

                    frame.write(dst, Value::from_bytes(ty, bytes));
                }
                Op::Add => {
                    let ty = read_type(&mut frame.pc, code, &self.module);
                    let dst = read_reg(&mut frame.pc, code);
                    let lhs = read_reg(&mut frame.pc, code);
                    let rhs = read_reg(&mut frame.pc, code);
                    let lhs = frame.read(lhs);
                    let rhs = frame.read(rhs);
                    frame.write(dst, lhs.add(rhs, ty));
                }
                Op::Sub => {
                    let ty = read_type(&mut frame.pc, code, &self.module);
                    let dst = read_reg(&mut frame.pc, code);
                    let lhs = read_reg(&mut frame.pc, code);
                    let rhs = read_reg(&mut frame.pc, code);
                    let lhs = frame.read(lhs);
                    let rhs = frame.read(rhs);
                    frame.write(dst, lhs.sub(rhs, ty));
                }
                Op::Mul => {
                    let ty = read_type(&mut frame.pc, code, &self.module);
                    let dst = read_reg(&mut frame.pc, code);
                    let lhs = read_reg(&mut frame.pc, code);
                    let rhs = read_reg(&mut frame.pc, code);
                    let lhs = frame.read(lhs);
                    let rhs = frame.read(rhs);
                    frame.write(dst, lhs.mul(rhs, ty));
                }
                Op::SDiv => {
                    let ty = read_type(&mut frame.pc, code, &self.module);
                    let dst = read_reg(&mut frame.pc, code);
                    let lhs = read_reg(&mut frame.pc, code);
                    let rhs = read_reg(&mut frame.pc, code);
                    let lhs = frame.read(lhs);
                    let rhs = frame.read(rhs);
                    frame.write(dst, lhs.sdiv(rhs, ty));
                }
                Op::UDiv => {
                    let ty = read_type(&mut frame.pc, code, &self.module);
                    let dst = read_reg(&mut frame.pc, code);
                    let lhs = read_reg(&mut frame.pc, code);
                    let rhs = read_reg(&mut frame.pc, code);
                    let lhs = frame.read(lhs);
                    let rhs = frame.read(rhs);
                    frame.write(dst, lhs.udiv(rhs, ty));
                }
                Op::SRem => {
                    let ty = read_type(&mut frame.pc, code, &self.module);
                    let dst = read_reg(&mut frame.pc, code);
                    let lhs = read_reg(&mut frame.pc, code);
                    let rhs = read_reg(&mut frame.pc, code);
                    let lhs = frame.read(lhs);
                    let rhs = frame.read(rhs);
                    frame.write(dst, lhs.srem(rhs, ty));
                }
                Op::URem => {
                    let ty = read_type(&mut frame.pc, code, &self.module);
                    let dst = read_reg(&mut frame.pc, code);
                    let lhs = read_reg(&mut frame.pc, code);
                    let rhs = read_reg(&mut frame.pc, code);
                    let lhs = frame.read(lhs);
                    let rhs = frame.read(rhs);
                    frame.write(dst, lhs.urem(rhs, ty));
                }
                Op::Shl => {
                    let ty = read_type(&mut frame.pc, code, &self.module);
                    let dst = read_reg(&mut frame.pc, code);
                    let lhs = read_reg(&mut frame.pc, code);
                    let rhs = read_reg(&mut frame.pc, code);
                    let lhs = frame.read(lhs);
                    let rhs = frame.read(rhs);
                    frame.write(dst, lhs.shl(rhs, ty));
                }
                Op::LShr => {
                    let ty = read_type(&mut frame.pc, code, &self.module);
                    let dst = read_reg(&mut frame.pc, code);
                    let lhs = read_reg(&mut frame.pc, code);
                    let rhs = read_reg(&mut frame.pc, code);
                    let lhs = frame.read(lhs);
                    let rhs = frame.read(rhs);
                    frame.write(dst, lhs.lshr(rhs, ty));
                }
                Op::AShr => {
                    let ty = read_type(&mut frame.pc, code, &self.module);
                    let dst = read_reg(&mut frame.pc, code);
                    let lhs = read_reg(&mut frame.pc, code);
                    let rhs = read_reg(&mut frame.pc, code);
                    let lhs = frame.read(lhs);
                    let rhs = frame.read(rhs);
                    frame.write(dst, lhs.ashr(rhs, ty));
                }
                Op::And => {
                    let ty = read_type(&mut frame.pc, code, &self.module);
                    let dst = read_reg(&mut frame.pc, code);
                    let lhs = read_reg(&mut frame.pc, code);
                    let rhs = read_reg(&mut frame.pc, code);
                    let lhs = frame.read(lhs);
                    let rhs = frame.read(rhs);
                    frame.write(dst, lhs.and(rhs, ty));
                }
                Op::Or => {
                    let ty = read_type(&mut frame.pc, code, &self.module);
                    let dst = read_reg(&mut frame.pc, code);
                    let lhs = read_reg(&mut frame.pc, code);
                    let rhs = read_reg(&mut frame.pc, code);
                    let lhs = frame.read(lhs);
                    let rhs = frame.read(rhs);
                    frame.write(dst, lhs.or(rhs, ty));
                }
                Op::Xor => {
                    let ty = read_type(&mut frame.pc, code, &self.module);
                    let dst = read_reg(&mut frame.pc, code);
                    let lhs = read_reg(&mut frame.pc, code);
                    let rhs = read_reg(&mut frame.pc, code);
                    let lhs = frame.read(lhs);
                    let rhs = frame.read(rhs);
                    frame.write(dst, lhs.xor(rhs, ty));
                }
                Op::Neg => {
                    let ty = read_type(&mut frame.pc, code, &self.module);
                    let dst = read_reg(&mut frame.pc, code);
                    let src = read_reg(&mut frame.pc, code);
                    let src = frame.read(src);
                    frame.write(dst, src.neg(ty));
                }
                Op::Not => {
                    let ty = read_type(&mut frame.pc, code, &self.module);
                    let dst = read_reg(&mut frame.pc, code);
                    let src = read_reg(&mut frame.pc, code);
                    let src = frame.read(src);
                    frame.write(dst, src.not(ty));
                }
                Op::Clz => {
                    let ty = read_type(&mut frame.pc, code, &self.module);
                    let dst = read_reg(&mut frame.pc, code);
                    let src = read_reg(&mut frame.pc, code);
                    let src = frame.read(src);
                    frame.write(dst, src.clz(ty));
                }
                Op::Ctz => {
                    let ty = read_type(&mut frame.pc, code, &self.module);
                    let dst = read_reg(&mut frame.pc, code);
                    let src = read_reg(&mut frame.pc, code);
                    let src = frame.read(src);
                    frame.write(dst, src.ctz(ty));
                }
                Op::Popcnt => {
                    let ty = read_type(&mut frame.pc, code, &self.module);
                    let dst = read_reg(&mut frame.pc, code);
                    let src = read_reg(&mut frame.pc, code);
                    let src = frame.read(src);
                    frame.write(dst, src.popcnt(ty));
                }
                Op::Rol => {
                    let ty = read_type(&mut frame.pc, code, &self.module);
                    let dst = read_reg(&mut frame.pc, code);
                    let lhs = read_reg(&mut frame.pc, code);
                    let rhs = read_reg(&mut frame.pc, code);
                    let lhs = frame.read(lhs);
                    let rhs = frame.read(rhs);
                    frame.write(dst, lhs.rol(rhs, ty));
                }
                Op::Ror => {
                    let ty = read_type(&mut frame.pc, code, &self.module);
                    let dst = read_reg(&mut frame.pc, code);
                    let lhs = read_reg(&mut frame.pc, code);
                    let rhs = read_reg(&mut frame.pc, code);
                    let lhs = frame.read(lhs);
                    let rhs = frame.read(rhs);
                    frame.write(dst, lhs.ror(rhs, ty));
                }
                Op::BSwap => {
                    let ty = read_type(&mut frame.pc, code, &self.module);
                    let dst = read_reg(&mut frame.pc, code);
                    let src = read_reg(&mut frame.pc, code);
                    let src = frame.read(src);
                    frame.write(dst, src.bswap(ty));
                }
                Op::AbsI => {
                    let ty = read_type(&mut frame.pc, code, &self.module);
                    let dst = read_reg(&mut frame.pc, code);
                    let src = read_reg(&mut frame.pc, code);
                    let src = frame.read(src);
                    frame.write(dst, src.absi(ty));
                }
                Op::SMin => {
                    let ty = read_type(&mut frame.pc, code, &self.module);
                    let dst = read_reg(&mut frame.pc, code);
                    let lhs = read_reg(&mut frame.pc, code);
                    let rhs = read_reg(&mut frame.pc, code);
                    let lhs = frame.read(lhs);
                    let rhs = frame.read(rhs);
                    frame.write(dst, lhs.smin(rhs, ty));
                }
                Op::SMax => {
                    let ty = read_type(&mut frame.pc, code, &self.module);
                    let dst = read_reg(&mut frame.pc, code);
                    let lhs = read_reg(&mut frame.pc, code);
                    let rhs = read_reg(&mut frame.pc, code);
                    let lhs = frame.read(lhs);
                    let rhs = frame.read(rhs);
                    frame.write(dst, lhs.smax(rhs, ty));
                }
                Op::UMin => {
                    let ty = read_type(&mut frame.pc, code, &self.module);
                    let dst = read_reg(&mut frame.pc, code);
                    let lhs = read_reg(&mut frame.pc, code);
                    let rhs = read_reg(&mut frame.pc, code);
                    let lhs = frame.read(lhs);
                    let rhs = frame.read(rhs);
                    frame.write(dst, lhs.umin(rhs, ty));
                }
                Op::UMax => {
                    let ty = read_type(&mut frame.pc, code, &self.module);
                    let dst = read_reg(&mut frame.pc, code);
                    let lhs = read_reg(&mut frame.pc, code);
                    let rhs = read_reg(&mut frame.pc, code);
                    let lhs = frame.read(lhs);
                    let rhs = frame.read(rhs);
                    frame.write(dst, lhs.umax(rhs, ty));
                }
                Op::SAddSat => {
                    let ty = read_type(&mut frame.pc, code, &self.module);
                    let dst = read_reg(&mut frame.pc, code);
                    let lhs = read_reg(&mut frame.pc, code);
                    let rhs = read_reg(&mut frame.pc, code);
                    let lhs = frame.read(lhs);
                    let rhs = frame.read(rhs);
                    frame.write(dst, lhs.sadd_sat(rhs, ty));
                }
                Op::UAddSat => {
                    let ty = read_type(&mut frame.pc, code, &self.module);
                    let dst = read_reg(&mut frame.pc, code);
                    let lhs = read_reg(&mut frame.pc, code);
                    let rhs = read_reg(&mut frame.pc, code);
                    let lhs = frame.read(lhs);
                    let rhs = frame.read(rhs);
                    frame.write(dst, lhs.uadd_sat(rhs, ty));
                }
                Op::SSubSat => {
                    let ty = read_type(&mut frame.pc, code, &self.module);
                    let dst = read_reg(&mut frame.pc, code);
                    let lhs = read_reg(&mut frame.pc, code);
                    let rhs = read_reg(&mut frame.pc, code);
                    let lhs = frame.read(lhs);
                    let rhs = frame.read(rhs);
                    frame.write(dst, lhs.ssub_sat(rhs, ty));
                }
                Op::USubSat => {
                    let ty = read_type(&mut frame.pc, code, &self.module);
                    let dst = read_reg(&mut frame.pc, code);
                    let lhs = read_reg(&mut frame.pc, code);
                    let rhs = read_reg(&mut frame.pc, code);
                    let lhs = frame.read(lhs);
                    let rhs = frame.read(rhs);
                    frame.write(dst, lhs.usub_sat(rhs, ty));
                }
                Op::SAddOv => {
                    let ty = read_type(&mut frame.pc, code, &self.module);
                    let dst = read_reg(&mut frame.pc, code);
                    let ov = read_reg(&mut frame.pc, code);
                    let lhs = read_reg(&mut frame.pc, code);
                    let rhs = read_reg(&mut frame.pc, code);
                    let lhs = frame.read(lhs);
                    let rhs = frame.read(rhs);
                    let (result, f) = lhs.sadd_ov(rhs, ty);
                    frame.write(dst, result);
                    frame.write(ov, f);
                }
                Op::UAddOv => {
                    let ty = read_type(&mut frame.pc, code, &self.module);
                    let dst = read_reg(&mut frame.pc, code);
                    let ov = read_reg(&mut frame.pc, code);
                    let lhs = read_reg(&mut frame.pc, code);
                    let rhs = read_reg(&mut frame.pc, code);
                    let lhs = frame.read(lhs);
                    let rhs = frame.read(rhs);
                    let (result, f) = lhs.uadd_ov(rhs, ty);
                    frame.write(dst, result);
                    frame.write(ov, f);
                }
                Op::SSubOv => {
                    let ty = read_type(&mut frame.pc, code, &self.module);
                    let dst = read_reg(&mut frame.pc, code);
                    let ov = read_reg(&mut frame.pc, code);
                    let lhs = read_reg(&mut frame.pc, code);
                    let rhs = read_reg(&mut frame.pc, code);
                    let lhs = frame.read(lhs);
                    let rhs = frame.read(rhs);
                    let (result, f) = lhs.ssub_ov(rhs, ty);
                    frame.write(dst, result);
                    frame.write(ov, f);
                }
                Op::USubOv => {
                    let ty = read_type(&mut frame.pc, code, &self.module);
                    let dst = read_reg(&mut frame.pc, code);
                    let ov = read_reg(&mut frame.pc, code);
                    let lhs = read_reg(&mut frame.pc, code);
                    let rhs = read_reg(&mut frame.pc, code);
                    let lhs = frame.read(lhs);
                    let rhs = frame.read(rhs);
                    let (result, f) = lhs.usub_ov(rhs, ty);
                    frame.write(dst, result);
                    frame.write(ov, f);
                }
                Op::SMulOv => {
                    let ty = read_type(&mut frame.pc, code, &self.module);
                    let dst = read_reg(&mut frame.pc, code);
                    let ov = read_reg(&mut frame.pc, code);
                    let lhs = read_reg(&mut frame.pc, code);
                    let rhs = read_reg(&mut frame.pc, code);
                    let lhs = frame.read(lhs);
                    let rhs = frame.read(rhs);
                    let (result, f) = lhs.smul_ov(rhs, ty);
                    frame.write(dst, result);
                    frame.write(ov, f);
                }
                Op::UMulOv => {
                    let ty = read_type(&mut frame.pc, code, &self.module);
                    let dst = read_reg(&mut frame.pc, code);
                    let ov = read_reg(&mut frame.pc, code);
                    let lhs = read_reg(&mut frame.pc, code);
                    let rhs = read_reg(&mut frame.pc, code);
                    let lhs = frame.read(lhs);
                    let rhs = frame.read(rhs);
                    let (result, f) = lhs.umul_ov(rhs, ty);
                    frame.write(dst, result);
                    frame.write(ov, f);
                }
                Op::UAddCarry => {
                    let ty = read_type(&mut frame.pc, code, &self.module);
                    let dst_reg = read_reg(&mut frame.pc, code);
                    let cout_reg = read_reg(&mut frame.pc, code);
                    let lhs_reg = read_reg(&mut frame.pc, code);
                    let rhs_reg = read_reg(&mut frame.pc, code);
                    let cin_reg = read_reg(&mut frame.pc, code);

                    let lhs = frame.read(lhs_reg);
                    let rhs = frame.read(rhs_reg);
                    let cin = frame.read(cin_reg);

                    match ty.kind {
                        TypeKind::Signed | TypeKind::Unsigned => {
                            let mut res_val = Value::zero(ty);
                            let mut cout_val = Value::zero(ty);

                            for idx in 0..(ty.lanes as usize) {
                                match ty.bit_width {
                                    128 => {
                                        let l = lhs.read_u128(idx, ty);
                                        let r = rhs.read_u128(idx, ty);
                                        let c = cin.read_u128(idx, ty) & 1;

                                        let (sum1, carry1) = l.overflowing_add(r);
                                        let (final_res, carry2) = sum1.overflowing_add(c);

                                        res_val.write_u128(idx, ty, final_res);
                                        cout_val.write_u128(idx, ty, (carry1 | carry2) as u128);
                                    }
                                    64 | 32 | 16 | 8 => {
                                        let l = lhs.read_u64(idx, ty);
                                        let r = rhs.read_u64(idx, ty);
                                        let c = cin.read_u64(idx, ty) & 1;

                                        let (sum, carry) = match ty.bit_width {
                                            64 => {
                                                let (s1, c1) = l.overflowing_add(r);
                                                let (s2, c2) = s1.overflowing_add(c);
                                                (s2 as u64, c1 | c2)
                                            }
                                            32 => {
                                                let (s1, c1) = (l as u32).overflowing_add(r as u32);
                                                let (s2, c2) = s1.overflowing_add(c as u32);
                                                (s2 as u64, c1 | c2)
                                            }
                                            16 => {
                                                let (s1, c1) = (l as u16).overflowing_add(r as u16);
                                                let (s2, c2) = s1.overflowing_add(c as u16);
                                                (s2 as u64, c1 | c2)
                                            }
                                            8 => {
                                                let (s1, c1) = (l as u8).overflowing_add(r as u8);
                                                let (s2, c2) = s1.overflowing_add(c as u8);
                                                (s2 as u64, c1 | c2)
                                            }
                                            _ => unreachable!(),
                                        };

                                        res_val.write_u64(idx, ty, sum);
                                        cout_val.write_u64(idx, ty, carry as u64);
                                    }
                                    _ => {
                                        return Err(self.err_pop(
                                            id,
                                            pc,
                                            EvalErrorKind::TypeError(format!(
                                                "Unsupported width: {}",
                                                ty.bit_width
                                            )),
                                        ));
                                    }
                                }
                            }
                            // Commit results to the frame
                            frame.write(dst_reg, res_val);
                            frame.write(cout_reg, cout_val);
                        }
                        _ => {
                            return Err(self.err_pop(
                                id,
                                pc,
                                EvalErrorKind::TypeError(format!(
                                    "Non-integer type: {:?}",
                                    ty.kind
                                )),
                            ));
                        }
                    }
                }
                Op::USubBorrow => {
                    let ty = read_type(&mut frame.pc, code, &self.module);
                    let dst_reg = read_reg(&mut frame.pc, code);
                    let cout_reg = read_reg(&mut frame.pc, code);
                    let lhs_reg = read_reg(&mut frame.pc, code);
                    let rhs_reg = read_reg(&mut frame.pc, code);
                    let cin_reg = read_reg(&mut frame.pc, code);

                    let lhs = frame.read(lhs_reg);
                    let rhs = frame.read(rhs_reg);
                    let cin = frame.read(cin_reg);

                    match ty.kind {
                        TypeKind::Signed | TypeKind::Unsigned => {
                            let mut res_val = Value::zero(ty);
                            let mut cout_val = Value::zero(ty);

                            for idx in 0..(ty.lanes as usize) {
                                match ty.bit_width {
                                    128 => {
                                        let l = lhs.read_u128(idx, ty);
                                        let r = rhs.read_u128(idx, ty);
                                        let b = cin.read_u128(idx, ty) & 1;

                                        let (diff1, borrow1) = l.overflowing_sub(r);
                                        let (final_diff, borrow2) = diff1.overflowing_sub(b);

                                        res_val.write_u128(idx, ty, final_diff);
                                        cout_val.write_u128(idx, ty, (borrow1 | borrow2) as u128);
                                    }
                                    64 | 32 | 16 | 8 => {
                                        let l = lhs.read_u64(idx, ty);
                                        let r = rhs.read_u64(idx, ty);
                                        let b = cin.read_u64(idx, ty) & 1;

                                        let (diff, borrow) = match ty.bit_width {
                                            64 => {
                                                let (d1, b1) = l.overflowing_sub(r);
                                                let (d2, b2) = d1.overflowing_sub(b);
                                                (d2, b1 | b2)
                                            }
                                            32 => {
                                                let (d1, b1) = (l as u32).overflowing_sub(r as u32);
                                                let (d2, b2) = d1.overflowing_sub(b as u32);
                                                (d2 as u64, b1 | b2)
                                            }
                                            16 => {
                                                let (d1, b1) = (l as u16).overflowing_sub(r as u16);
                                                let (d2, b2) = d1.overflowing_sub(b as u16);
                                                (d2 as u64, b1 | b2)
                                            }
                                            8 => {
                                                let (d1, b1) = (l as u8).overflowing_sub(r as u8);
                                                let (d2, b2) = d1.overflowing_sub(b as u8);
                                                (d2 as u64, b1 | b2)
                                            }
                                            _ => unreachable!(),
                                        };

                                        res_val.write_u64(idx, ty, diff);
                                        cout_val.write_u64(idx, ty, borrow as u64);
                                    }
                                    _ => {
                                        return Err(self.err_pop(
                                            id,
                                            pc,
                                            EvalErrorKind::TypeError(format!(
                                                "Unsupported width: {}",
                                                ty.bit_width
                                            )),
                                        ));
                                    }
                                }
                            }
                            frame.write(dst_reg, res_val);
                            frame.write(cout_reg, cout_val);
                        }
                        _ => {
                            return Err(self.err_pop(
                                id,
                                pc,
                                EvalErrorKind::TypeError(format!(
                                    "Non-integer type: {:?}",
                                    ty.kind
                                )),
                            ));
                        }
                    }
                }
                Op::FAdd => {
                    let ty = read_type(&mut frame.pc, code, &self.module);
                    let dst = read_reg(&mut frame.pc, code);
                    let lhs = read_reg(&mut frame.pc, code);
                    let rhs = read_reg(&mut frame.pc, code);
                    let lhs = frame.read(lhs);
                    let rhs = frame.read(rhs);
                    frame.write(dst, lhs.fadd(rhs, ty));
                }
                Op::FSub => {
                    let ty = read_type(&mut frame.pc, code, &self.module);
                    let dst = read_reg(&mut frame.pc, code);
                    let lhs = read_reg(&mut frame.pc, code);
                    let rhs = read_reg(&mut frame.pc, code);
                    let lhs = frame.read(lhs);
                    let rhs = frame.read(rhs);
                    frame.write(dst, lhs.fsub(rhs, ty));
                }
                Op::FMul => {
                    let ty = read_type(&mut frame.pc, code, &self.module);
                    let dst = read_reg(&mut frame.pc, code);
                    let lhs = read_reg(&mut frame.pc, code);
                    let rhs = read_reg(&mut frame.pc, code);
                    let lhs = frame.read(lhs);
                    let rhs = frame.read(rhs);
                    frame.write(dst, lhs.fmul(rhs, ty));
                }
                Op::FDiv => {
                    let ty = read_type(&mut frame.pc, code, &self.module);
                    let dst = read_reg(&mut frame.pc, code);
                    let lhs = read_reg(&mut frame.pc, code);
                    let rhs = read_reg(&mut frame.pc, code);
                    let lhs = frame.read(lhs);
                    let rhs = frame.read(rhs);
                    frame.write(dst, lhs.fdiv(rhs, ty));
                }
                Op::FRem => {
                    let ty = read_type(&mut frame.pc, code, &self.module);
                    let dst = read_reg(&mut frame.pc, code);
                    let lhs = read_reg(&mut frame.pc, code);
                    let rhs = read_reg(&mut frame.pc, code);
                    let lhs = frame.read(lhs);
                    let rhs = frame.read(rhs);
                    frame.write(dst, lhs.frem(rhs, ty));
                }
                Op::FNeg => {
                    let ty = read_type(&mut frame.pc, code, &self.module);
                    let dst = read_reg(&mut frame.pc, code);
                    let src = read_reg(&mut frame.pc, code);
                    let src = frame.read(src);
                    frame.write(dst, src.fneg(ty));
                }
                Op::FAbs => {
                    let ty = read_type(&mut frame.pc, code, &self.module);
                    let dst = read_reg(&mut frame.pc, code);
                    let src = read_reg(&mut frame.pc, code);
                    let src = frame.read(src);
                    frame.write(dst, src.fabs(ty));
                }
                Op::FSqrt => {
                    let ty = read_type(&mut frame.pc, code, &self.module);
                    let dst = read_reg(&mut frame.pc, code);
                    let src = read_reg(&mut frame.pc, code);
                    let src = frame.read(src);
                    frame.write(dst, src.fsqrt(ty));
                }
                Op::FFloor => {
                    let ty = read_type(&mut frame.pc, code, &self.module);
                    let dst = read_reg(&mut frame.pc, code);
                    let src = read_reg(&mut frame.pc, code);
                    let src = frame.read(src);
                    frame.write(dst, src.ffloor(ty));
                }
                Op::FCeil => {
                    let ty = read_type(&mut frame.pc, code, &self.module);
                    let dst = read_reg(&mut frame.pc, code);
                    let src = read_reg(&mut frame.pc, code);
                    let src = frame.read(src);
                    frame.write(dst, src.fceil(ty));
                }
                Op::FTrunc => {
                    let ty = read_type(&mut frame.pc, code, &self.module);
                    let dst = read_reg(&mut frame.pc, code);
                    let src = read_reg(&mut frame.pc, code);
                    let src = frame.read(src);
                    frame.write(dst, src.ftrunc(ty));
                }
                Op::FRound => {
                    let ty = read_type(&mut frame.pc, code, &self.module);
                    let dst = read_reg(&mut frame.pc, code);
                    let src = read_reg(&mut frame.pc, code);
                    let src = frame.read(src);
                    frame.write(dst, src.fround(ty));
                }
                Op::Fma => {
                    let ty = read_type(&mut frame.pc, code, &self.module);
                    let dst = read_reg(&mut frame.pc, code);
                    let a = read_reg(&mut frame.pc, code);
                    let b = read_reg(&mut frame.pc, code);
                    let c = read_reg(&mut frame.pc, code);
                    let a = frame.read(a);
                    let b = frame.read(b);
                    let c = frame.read(c);
                    frame.write(dst, a.fma(b, c, ty));
                }
                Op::FMin => {
                    let ty = read_type(&mut frame.pc, code, &self.module);
                    let dst = read_reg(&mut frame.pc, code);
                    let lhs = read_reg(&mut frame.pc, code);
                    let rhs = read_reg(&mut frame.pc, code);
                    let lhs = frame.read(lhs);
                    let rhs = frame.read(rhs);
                    frame.write(dst, lhs.fmin(rhs, ty));
                }
                Op::FMax => {
                    let ty = read_type(&mut frame.pc, code, &self.module);
                    let dst = read_reg(&mut frame.pc, code);
                    let lhs = read_reg(&mut frame.pc, code);
                    let rhs = read_reg(&mut frame.pc, code);
                    let lhs = frame.read(lhs);
                    let rhs = frame.read(rhs);
                    frame.write(dst, lhs.fmax(rhs, ty));
                }
                Op::FCopySign => {
                    let ty = read_type(&mut frame.pc, code, &self.module);
                    let dst = read_reg(&mut frame.pc, code);
                    let lhs = read_reg(&mut frame.pc, code);
                    let rhs = read_reg(&mut frame.pc, code);
                    let lhs = frame.read(lhs);
                    let rhs = frame.read(rhs);
                    frame.write(dst, lhs.fcopysign(rhs, ty));
                }
                Op::CmpEq => {
                    let ty = read_type(&mut frame.pc, code, &self.module);
                    let dst = read_reg(&mut frame.pc, code);
                    let lhs = read_reg(&mut frame.pc, code);
                    let rhs = read_reg(&mut frame.pc, code);
                    let lhs = frame.read(lhs);
                    let rhs = frame.read(rhs);
                    frame.write(dst, lhs.cmp_eq(rhs, ty));
                }
                Op::CmpNe => {
                    let ty = read_type(&mut frame.pc, code, &self.module);
                    let dst = read_reg(&mut frame.pc, code);
                    let lhs = read_reg(&mut frame.pc, code);
                    let rhs = read_reg(&mut frame.pc, code);
                    let lhs = frame.read(lhs);
                    let rhs = frame.read(rhs);
                    frame.write(dst, lhs.cmp_ne(rhs, ty));
                }
                Op::CmpSLt => {
                    let ty = read_type(&mut frame.pc, code, &self.module);
                    let dst = read_reg(&mut frame.pc, code);
                    let lhs = read_reg(&mut frame.pc, code);
                    let rhs = read_reg(&mut frame.pc, code);
                    let lhs = frame.read(lhs);
                    let rhs = frame.read(rhs);
                    frame.write(dst, lhs.cmp_slt(rhs, ty));
                }
                Op::CmpSLe => {
                    let ty = read_type(&mut frame.pc, code, &self.module);
                    let dst = read_reg(&mut frame.pc, code);
                    let lhs = read_reg(&mut frame.pc, code);
                    let rhs = read_reg(&mut frame.pc, code);
                    let lhs = frame.read(lhs);
                    let rhs = frame.read(rhs);
                    frame.write(dst, lhs.cmp_sle(rhs, ty));
                }
                Op::CmpSGt => {
                    let ty = read_type(&mut frame.pc, code, &self.module);
                    let dst = read_reg(&mut frame.pc, code);
                    let lhs = read_reg(&mut frame.pc, code);
                    let rhs = read_reg(&mut frame.pc, code);
                    let lhs = frame.read(lhs);
                    let rhs = frame.read(rhs);
                    frame.write(dst, lhs.cmp_sgt(rhs, ty));
                }
                Op::CmpSGe => {
                    let ty = read_type(&mut frame.pc, code, &self.module);
                    let dst = read_reg(&mut frame.pc, code);
                    let lhs = read_reg(&mut frame.pc, code);
                    let rhs = read_reg(&mut frame.pc, code);
                    let lhs = frame.read(lhs);
                    let rhs = frame.read(rhs);
                    frame.write(dst, lhs.cmp_sge(rhs, ty));
                }
                Op::CmpULt => {
                    let ty = read_type(&mut frame.pc, code, &self.module);
                    let dst = read_reg(&mut frame.pc, code);
                    let lhs = read_reg(&mut frame.pc, code);
                    let rhs = read_reg(&mut frame.pc, code);
                    let lhs = frame.read(lhs);
                    let rhs = frame.read(rhs);
                    frame.write(dst, lhs.cmp_ult(rhs, ty));
                }
                Op::CmpULe => {
                    let ty = read_type(&mut frame.pc, code, &self.module);
                    let dst = read_reg(&mut frame.pc, code);
                    let lhs = read_reg(&mut frame.pc, code);
                    let rhs = read_reg(&mut frame.pc, code);
                    let lhs = frame.read(lhs);
                    let rhs = frame.read(rhs);
                    frame.write(dst, lhs.cmp_ule(rhs, ty));
                }
                Op::CmpUGt => {
                    let ty = read_type(&mut frame.pc, code, &self.module);
                    let dst = read_reg(&mut frame.pc, code);
                    let lhs = read_reg(&mut frame.pc, code);
                    let rhs = read_reg(&mut frame.pc, code);
                    let lhs = frame.read(lhs);
                    let rhs = frame.read(rhs);
                    frame.write(dst, lhs.cmp_ugt(rhs, ty));
                }
                Op::CmpUGe => {
                    let ty = read_type(&mut frame.pc, code, &self.module);
                    let dst = read_reg(&mut frame.pc, code);
                    let lhs = read_reg(&mut frame.pc, code);
                    let rhs = read_reg(&mut frame.pc, code);
                    let lhs = frame.read(lhs);
                    let rhs = frame.read(rhs);
                    frame.write(dst, lhs.cmp_uge(rhs, ty));
                }
                Op::FCmpOEq => {
                    let ty = read_type(&mut frame.pc, code, &self.module);
                    let dst = read_reg(&mut frame.pc, code);
                    let lhs = read_reg(&mut frame.pc, code);
                    let rhs = read_reg(&mut frame.pc, code);
                    let lhs = frame.read(lhs);
                    let rhs = frame.read(rhs);
                    frame.write(dst, lhs.fcmp_oeq(rhs, ty));
                }
                Op::FCmpONe => {
                    let ty = read_type(&mut frame.pc, code, &self.module);
                    let dst = read_reg(&mut frame.pc, code);
                    let lhs = read_reg(&mut frame.pc, code);
                    let rhs = read_reg(&mut frame.pc, code);
                    let lhs = frame.read(lhs);
                    let rhs = frame.read(rhs);
                    frame.write(dst, lhs.fcmp_one(rhs, ty));
                }
                Op::FCmpOLt => {
                    let ty = read_type(&mut frame.pc, code, &self.module);
                    let dst = read_reg(&mut frame.pc, code);
                    let lhs_reg = read_reg(&mut frame.pc, code);
                    let rhs_reg = read_reg(&mut frame.pc, code);
                    let lhs = frame.read(lhs_reg);
                    let rhs = frame.read(rhs_reg);
                    frame.write(dst, lhs.fcmp_olt(rhs, ty));
                }
                Op::FCmpOLe => {
                    let ty = read_type(&mut frame.pc, code, &self.module);
                    let dst = read_reg(&mut frame.pc, code);
                    let lhs_reg = read_reg(&mut frame.pc, code);
                    let rhs_reg = read_reg(&mut frame.pc, code);
                    let lhs = frame.read(lhs_reg);
                    let rhs = frame.read(rhs_reg);
                    frame.write(dst, lhs.fcmp_ole(rhs, ty));
                }
                Op::FCmpOGt => {
                    let ty = read_type(&mut frame.pc, code, &self.module);
                    let dst = read_reg(&mut frame.pc, code);
                    let lhs_reg = read_reg(&mut frame.pc, code);
                    let rhs_reg = read_reg(&mut frame.pc, code);
                    let lhs = frame.read(lhs_reg);
                    let rhs = frame.read(rhs_reg);
                    frame.write(dst, lhs.fcmp_ogt(rhs, ty));
                }
                Op::FCmpOGe => {
                    let ty = read_type(&mut frame.pc, code, &self.module);
                    let dst = read_reg(&mut frame.pc, code);
                    let lhs_reg = read_reg(&mut frame.pc, code);
                    let rhs_reg = read_reg(&mut frame.pc, code);
                    let lhs = frame.read(lhs_reg);
                    let rhs = frame.read(rhs_reg);
                    frame.write(dst, lhs.fcmp_oge(rhs, ty));
                }
                Op::FCmpUEq => {
                    let ty = read_type(&mut frame.pc, code, &self.module);
                    let dst = read_reg(&mut frame.pc, code);
                    let lhs_reg = read_reg(&mut frame.pc, code);
                    let rhs_reg = read_reg(&mut frame.pc, code);
                    let lhs = frame.read(lhs_reg);
                    let rhs = frame.read(rhs_reg);
                    frame.write(dst, lhs.fcmp_ueq(rhs, ty));
                }
                Op::FCmpUNe => {
                    let ty = read_type(&mut frame.pc, code, &self.module);
                    let dst = read_reg(&mut frame.pc, code);
                    let lhs_reg = read_reg(&mut frame.pc, code);
                    let rhs_reg = read_reg(&mut frame.pc, code);
                    let lhs = frame.read(lhs_reg);
                    let rhs = frame.read(rhs_reg);
                    frame.write(dst, lhs.fcmp_une(rhs, ty));
                }
                Op::FCmpULt => {
                    let ty = read_type(&mut frame.pc, code, &self.module);
                    let dst = read_reg(&mut frame.pc, code);
                    let lhs_reg = read_reg(&mut frame.pc, code);
                    let rhs_reg = read_reg(&mut frame.pc, code);
                    let lhs = frame.read(lhs_reg);
                    let rhs = frame.read(rhs_reg);
                    frame.write(dst, lhs.fcmp_ult(rhs, ty));
                }
                Op::FCmpULe => {
                    let ty = read_type(&mut frame.pc, code, &self.module);
                    let dst = read_reg(&mut frame.pc, code);
                    let lhs_reg = read_reg(&mut frame.pc, code);
                    let rhs_reg = read_reg(&mut frame.pc, code);
                    let lhs = frame.read(lhs_reg);
                    let rhs = frame.read(rhs_reg);
                    frame.write(dst, lhs.fcmp_ule(rhs, ty));
                }
                Op::FCmpUGt => {
                    let ty = read_type(&mut frame.pc, code, &self.module);
                    let dst = read_reg(&mut frame.pc, code);
                    let lhs_reg = read_reg(&mut frame.pc, code);
                    let rhs_reg = read_reg(&mut frame.pc, code);
                    let lhs = frame.read(lhs_reg);
                    let rhs = frame.read(rhs_reg);
                    frame.write(dst, lhs.fcmp_ugt(rhs, ty));
                }
                Op::FCmpUGe => {
                    let ty = read_type(&mut frame.pc, code, &self.module);
                    let dst = read_reg(&mut frame.pc, code);
                    let lhs_reg = read_reg(&mut frame.pc, code);
                    let rhs_reg = read_reg(&mut frame.pc, code);
                    let lhs = frame.read(lhs_reg);
                    let rhs = frame.read(rhs_reg);
                    frame.write(dst, lhs.fcmp_uge(rhs, ty));
                }
                Op::FIsNan => {
                    let ty = read_type(&mut frame.pc, code, &self.module);
                    let dst = read_reg(&mut frame.pc, code);
                    let src_reg = read_reg(&mut frame.pc, code);
                    let src = frame.read(src_reg);
                    frame.write(dst, src.fisnan(ty));
                }
                Op::FIsInf => {
                    let ty = read_type(&mut frame.pc, code, &self.module);
                    let dst = read_reg(&mut frame.pc, code);
                    let src_reg = read_reg(&mut frame.pc, code);
                    let src = frame.read(src_reg);
                    frame.write(dst, src.fisinf(ty));
                }
                Op::FIsFinite => {
                    let ty = read_type(&mut frame.pc, code, &self.module);
                    let dst = read_reg(&mut frame.pc, code);
                    let src_reg = read_reg(&mut frame.pc, code);
                    let src = frame.read(src_reg);
                    frame.write(dst, src.fisfinite(ty));
                }
                Op::ZExt => {
                    let dst_ty = read_type(&mut frame.pc, code, &self.module);
                    let dst = read_reg(&mut frame.pc, code);
                    let src_ty = read_type(&mut frame.pc, code, &self.module);
                    let src = read_reg(&mut frame.pc, code);
                    let src = frame.read(src);
                    frame.write(dst, src.zext(src_ty, dst_ty));
                }
                Op::SExt => {
                    let dst_ty = read_type(&mut frame.pc, code, &self.module);
                    let dst = read_reg(&mut frame.pc, code);
                    let src_ty = read_type(&mut frame.pc, code, &self.module);
                    let src = read_reg(&mut frame.pc, code);
                    let src = frame.read(src);
                    frame.write(dst, src.sext(src_ty, dst_ty));
                }
                Op::Trunc => {
                    let dst_ty = read_type(&mut frame.pc, code, &self.module);
                    let dst = read_reg(&mut frame.pc, code);
                    let src_ty = read_type(&mut frame.pc, code, &self.module);
                    let src = read_reg(&mut frame.pc, code);
                    let src = frame.read(src);
                    frame.write(dst, src.trunc_int(src_ty, dst_ty));
                }
                Op::SIToFP => {
                    let dst_ty = read_type(&mut frame.pc, code, &self.module);
                    let dst = read_reg(&mut frame.pc, code);
                    let src_ty = read_type(&mut frame.pc, code, &self.module);
                    let src = read_reg(&mut frame.pc, code);
                    let src = frame.read(src);
                    frame.write(dst, src.si_to_fp(src_ty, dst_ty));
                }
                Op::UIToFP => {
                    let dst_ty = read_type(&mut frame.pc, code, &self.module);
                    let dst = read_reg(&mut frame.pc, code);
                    let src_ty = read_type(&mut frame.pc, code, &self.module);
                    let src = read_reg(&mut frame.pc, code);
                    let src = frame.read(src);
                    frame.write(dst, src.ui_to_fp(src_ty, dst_ty));
                }
                Op::FPToSI => {
                    let dst_ty = read_type(&mut frame.pc, code, &self.module);
                    let dst = read_reg(&mut frame.pc, code);
                    let src_ty = read_type(&mut frame.pc, code, &self.module);
                    let src = read_reg(&mut frame.pc, code);
                    let src = frame.read(src);
                    frame.write(dst, src.fp_to_si(src_ty, dst_ty));
                }
                Op::FPToUI => {
                    let dst_ty = read_type(&mut frame.pc, code, &self.module);
                    let dst = read_reg(&mut frame.pc, code);
                    let src_ty = read_type(&mut frame.pc, code, &self.module);
                    let src = read_reg(&mut frame.pc, code);
                    let src = frame.read(src);
                    frame.write(dst, src.fp_to_ui(src_ty, dst_ty));
                }
                Op::FPExt | Op::FPTrunc => {
                    let dst_ty = read_type(&mut frame.pc, code, &self.module);
                    let dst = read_reg(&mut frame.pc, code);
                    let src_ty = read_type(&mut frame.pc, code, &self.module);
                    let src = read_reg(&mut frame.pc, code);
                    let src = frame.read(src);
                    frame.write(dst, src.fp_cast(src_ty, dst_ty));
                }
                Op::Bitcast => {
                    let dst_ty = read_type(&mut frame.pc, code, &self.module);
                    let dst = read_reg(&mut frame.pc, code);
                    let src_ty = read_type(&mut frame.pc, code, &self.module);
                    let src = read_reg(&mut frame.pc, code);
                    let src = frame.read(src);
                    frame.write(dst, src.bitcast(src_ty, dst_ty));
                }
                Op::PtrToInt => {
                    let dst_ty = read_type(&mut frame.pc, code, &self.module);
                    let dst = read_reg(&mut frame.pc, code);
                    let _src_ty = read_type(&mut frame.pc, code, &self.module);
                    let src = read_reg(&mut frame.pc, code);
                    let src = frame.read(src);
                    frame.write(dst, src.ptr_to_int(dst_ty));
                }
                Op::IntToPtr => {
                    let dst_ty = read_type(&mut frame.pc, code, &self.module);
                    let dst = read_reg(&mut frame.pc, code);
                    let _src_ty = read_type(&mut frame.pc, code, &self.module);
                    let src = read_reg(&mut frame.pc, code);
                    let src = frame.read(src);
                    frame.write(dst, src.int_to_ptr(dst_ty));
                }
                Op::IsNull => {
                    let dst = read_reg(&mut frame.pc, code);
                    let src = read_reg(&mut frame.pc, code);
                    let src = frame.read(src);
                    frame.write(
                        dst,
                        Value::splat_bool(TypeDescriptor::BOOL, src.as_ptr().is_null()),
                    );
                }
                Op::ExtractLane => {
                    let ty = read_type(&mut frame.pc, code, &self.module);
                    let dst = read_reg(&mut frame.pc, code);
                    let lane = read_u32(&mut frame.pc, code) as usize;
                    let src = read_reg(&mut frame.pc, code);
                    let src = frame.read(src);
                    frame.write(dst, src.extract_lane(lane, ty));
                }
                Op::InsertLane => {
                    let ty = read_type(&mut frame.pc, code, &self.module);
                    let dst = read_reg(&mut frame.pc, code);
                    let vec = read_reg(&mut frame.pc, code);
                    let scalar = read_reg(&mut frame.pc, code);
                    let lane = read_u32(&mut frame.pc, code) as usize;
                    let src = frame.read(vec);
                    frame.write(dst, src.insert_lane(lane, frame.read(scalar), ty));
                }
                Op::Splat => {
                    let ty = read_type(&mut frame.pc, code, &self.module);
                    let dst = read_reg(&mut frame.pc, code);
                    let src = read_reg(&mut frame.pc, code);
                    let src = frame.read(src);
                    frame.write(dst, Value::splat(src, ty));
                }
                Op::Shuffle => {
                    let ty = read_type(&mut frame.pc, code, &self.module);
                    let dst = read_reg(&mut frame.pc, code);
                    let src = read_reg(&mut frame.pc, code);
                    let idx = read_reg(&mut frame.pc, code);
                    let src = frame.read(src);
                    let idx = frame.read(idx);
                    frame.write(dst, src.shuffle(idx, ty, ty));
                }
                Op::Select => {
                    let ty = read_type(&mut frame.pc, code, &self.module);
                    let dst = read_reg(&mut frame.pc, code);
                    let cond = read_reg(&mut frame.pc, code);
                    let a = read_reg(&mut frame.pc, code);
                    let b = read_reg(&mut frame.pc, code);

                    frame.write(
                        dst,
                        Value::select(frame.read(cond), frame.read(a), frame.read(b), ty),
                    );
                }
                Op::ReduceAdd => {
                    let ty = read_type(&mut frame.pc, code, &self.module);
                    let dst = read_reg(&mut frame.pc, code);
                    let src = read_reg(&mut frame.pc, code);
                    let src = frame.read(src);
                    frame.write(dst, src.reduce_add(ty));
                }
                Op::ReduceMul => {
                    let ty = read_type(&mut frame.pc, code, &self.module);
                    let dst = read_reg(&mut frame.pc, code);
                    let src = read_reg(&mut frame.pc, code);
                    let src = frame.read(src);
                    frame.write(dst, src.reduce_mul(ty));
                }
                Op::ReduceAnd => {
                    let ty = read_type(&mut frame.pc, code, &self.module);
                    let dst = read_reg(&mut frame.pc, code);
                    let src_reg = read_reg(&mut frame.pc, code);
                    let src = frame.read(src_reg);
                    frame.write(dst, src.reduce_and(ty));
                }
                Op::ReduceOr => {
                    let ty = read_type(&mut frame.pc, code, &self.module);
                    let dst = read_reg(&mut frame.pc, code);
                    let src_reg = read_reg(&mut frame.pc, code);
                    let src = frame.read(src_reg);
                    frame.write(dst, src.reduce_or(ty));
                }
                Op::ReduceXor => {
                    let ty = read_type(&mut frame.pc, code, &self.module);
                    let dst = read_reg(&mut frame.pc, code);
                    let src_reg = read_reg(&mut frame.pc, code);
                    let src = frame.read(src_reg);
                    frame.write(dst, src.reduce_xor(ty));
                }
                Op::ReduceMin => {
                    let ty = read_type(&mut frame.pc, code, &self.module);
                    let dst = read_reg(&mut frame.pc, code);
                    let src_reg = read_reg(&mut frame.pc, code);
                    let src = frame.read(src_reg);
                    frame.write(dst, src.reduce_min(ty));
                }
                Op::ReduceMax => {
                    let ty = read_type(&mut frame.pc, code, &self.module);
                    let dst = read_reg(&mut frame.pc, code);
                    let src_reg = read_reg(&mut frame.pc, code);
                    let src = frame.read(src_reg);
                    frame.write(dst, src.reduce_max(ty));
                }
                Op::AllTrue => {
                    let dst = read_reg(&mut frame.pc, code);
                    let src_reg = read_reg(&mut frame.pc, code);
                    let lanes = read_u32(&mut frame.pc, code);
                    let src = frame.read(src_reg);
                    let ty = TypeDescriptor::new(8, lanes, crate::types::TypeKind::Bool);
                    frame.write(dst, src.all_true_reduce(ty));
                }
                Op::AnyTrue => {
                    let dst = read_reg(&mut frame.pc, code);
                    let src_reg = read_reg(&mut frame.pc, code);
                    let lanes = read_u32(&mut frame.pc, code);
                    let src = frame.read(src_reg);
                    let ty = TypeDescriptor::new(8, lanes, crate::types::TypeKind::Bool);
                    frame.write(dst, src.any_true_reduce(ty));
                }
                Op::NarrowSat => {
                    let ty = read_type(&mut frame.pc, code, &self.module);
                    let dst = read_reg(&mut frame.pc, code);
                    let lo = read_reg(&mut frame.pc, code);
                    let hi = read_reg(&mut frame.pc, code);
                    frame.write(dst, Value::narrow_sat(frame.read(lo), frame.read(hi), ty));
                }
                Op::WidenLo => {
                    let dst_ty = read_type(&mut frame.pc, code, &self.module);
                    let dst = read_reg(&mut frame.pc, code);
                    let src_ty = read_type(&mut frame.pc, code, &self.module);
                    let src = read_reg(&mut frame.pc, code);
                    frame.write(dst, frame.read(src).widen_lo(src_ty, dst_ty));
                }
                Op::WidenHi => {
                    let dst_ty = read_type(&mut frame.pc, code, &self.module);
                    let dst = read_reg(&mut frame.pc, code);
                    let src_ty = read_type(&mut frame.pc, code, &self.module);
                    let src = read_reg(&mut frame.pc, code);
                    frame.write(dst, frame.read(src).widen_hi(src_ty, dst_ty));
                }
                Op::AllocStack => {
                    let dst = read_reg(&mut frame.pc, code);
                    let size = read_u32(&mut frame.pc, code) as usize;
                    let align = read_u32(&mut frame.pc, code) as usize;
                    let ptr = self
                        .context
                        .alloc_stack(size, align)
                        .map_err(|e| self.err_pop(id, frame.pc, EvalErrorKind::Trap((e, None))))?;
                    frame.write(dst, Value::ptr(ptr));
                }
                Op::HeapAlloc => {
                    let dst = read_reg(&mut frame.pc, code);
                    let size = read_reg(&mut frame.pc, code);
                    let align = read_reg(&mut frame.pc, code);

                    let size = frame.read(size).as_usize();
                    let align = frame.read(align).as_usize();
                    let ptr = self
                        .context
                        .heap_alloc(size, align, frame.pc)
                        .map_err(|e| self.err_pop(id, frame.pc, EvalErrorKind::Trap((e, None))))?;
                    frame.write(dst, Value::ptr(ptr));
                }
                Op::HeapRealloc => {
                    let dst = read_reg(&mut frame.pc, code);
                    let ptr = read_reg(&mut frame.pc, code);
                    let size = read_reg(&mut frame.pc, code);
                    let align = read_reg(&mut frame.pc, code);

                    let ptr = frame.read(ptr).as_ptr();
                    let size = frame.read(size).as_usize();
                    let align = frame.read(align).as_usize();
                    let ptr = self
                        .context
                        .heap_realloc(ptr, size, align, frame.pc)
                        .map_err(|e| self.err_pop(id, pc, EvalErrorKind::Trap((e, None))))?;
                    frame.write(dst, Value::ptr(ptr));
                }
                Op::HeapAllocZeroed => {
                    let dst = read_reg(&mut frame.pc, code);
                    let count = read_reg(&mut frame.pc, code);
                    let size = read_reg(&mut frame.pc, code);
                    let align = read_reg(&mut frame.pc, code);

                    let size = frame.read(size).as_usize();
                    let align = frame.read(align).as_usize();
                    let count = frame.read(count).as_usize();

                    let total = count.checked_mul(size).ok_or_else(|| {
                        self.err_pop(
                            id,
                            frame.pc,
                            EvalErrorKind::Trap((TrapCode::SizeOverflow, None)),
                        )
                    })?;

                    let ptr = self
                        .context
                        .heap_alloc(total, align, frame.pc)
                        .map_err(|e| self.err_pop(id, frame.pc, EvalErrorKind::Trap((e, None))))?;

                    unsafe {
                        std::slice::from_raw_parts_mut(ptr.resolve(&self.context), total).fill(0);
                    }
                    frame.write(dst, Value::ptr(ptr));
                }
                Op::HeapFree => {
                    let ptr = read_reg(&mut frame.pc, code);
                    let ptr = frame.read(ptr).as_ptr();
                    self.context
                        .heap_free(ptr)
                        .map_err(|e| self.err_pop(id, frame.pc, EvalErrorKind::Trap((e, None))))?;
                }
                Op::BoundsCheck => {
                    let ptr = read_reg(&mut frame.pc, code);
                    let region = read_reg(&mut frame.pc, code);
                    let offset = read_reg(&mut frame.pc, code);
                    let access_size = read_reg(&mut frame.pc, code);

                    let ptr = frame.read(ptr).as_ptr();
                    let region = frame.read(region).as_usize();
                    let offset = frame.read(offset).as_usize();
                    let access_size = frame.read(access_size).as_usize();

                    self.context
                        .op_bounds_check(ptr, region, offset, access_size)
                        .map_err(|e| self.err_pop(id, frame.pc, EvalErrorKind::Trap((e, None))))?;
                }
                Op::Load => {
                    let ty = read_type(&mut frame.pc, code, &self.module);
                    let dst = read_reg(&mut frame.pc, code);
                    let ptr = read_reg(&mut frame.pc, code);
                    let ptr = frame.read(ptr).as_ptr();
                    let bytes = ty.size_bytes() as usize;
                    let src = unsafe {
                        let tmp = std::slice::from_raw_parts(ptr.resolve(&self.context), bytes);
                        Value::from_bytes(ty, tmp)
                    };
                    frame.write(dst, src);
                }
                Op::Store => {
                    let ty = read_type(&mut frame.pc, code, &self.module);
                    let ptr = read_reg(&mut frame.pc, code);
                    let ptr = frame.read(ptr).as_ptr();
                    let src = read_reg(&mut frame.pc, code);
                    let src = frame.read(src);
                    let bytes = ty.size_bytes() as usize;
                    unsafe {
                        let buff = src.as_slice();
                        let len = buff.len().min(bytes);
                        std::slice::from_raw_parts_mut(ptr.resolve(&self.context), bytes)
                            .copy_from_slice(&buff[..len]);
                    };
                }
                Op::LoadOff => {
                    let ty = read_type(&mut frame.pc, code, &self.module);
                    let dst = read_reg(&mut frame.pc, code);
                    let ptr = read_reg(&mut frame.pc, code);
                    let offset = read_i32(&mut frame.pc, code);

                    let ptr = frame.read(ptr).as_ptr();
                    let bytes = ty.size_bytes() as usize;
                    let src = unsafe {
                        let mut ptr = ptr.resolve(&self.context);
                        if offset < 0 {
                            ptr = ptr.sub(offset.abs() as usize)
                        } else {
                            ptr = ptr.add(offset as usize)
                        }
                        let tmp = std::slice::from_raw_parts(ptr, bytes);
                        Value::from_bytes(ty, tmp)
                    };
                    frame.write(dst, src);
                }
                Op::StoreOff => {
                    let ty = read_type(&mut frame.pc, code, &self.module);
                    let ptr = read_reg(&mut frame.pc, code);
                    let offset = read_i32(&mut frame.pc, code);
                    let src = read_reg(&mut frame.pc, code);

                    let ptr = frame.read(ptr).as_ptr();

                    let src = frame.read(src);
                    let bytes = ty.size_bytes() as usize;
                    unsafe {
                        let ptr = ptr.add(offset as isize).resolve(&self.context);
                        let buff = src.as_slice();
                        let len = buff.len().min(bytes);
                        std::slice::from_raw_parts_mut(ptr, bytes).copy_from_slice(&buff[..len]);
                    };
                }
                Op::GetElemPtr => {
                    let _ty = read_type(&mut frame.pc, code, &self.module);
                    let dst = read_reg(&mut frame.pc, code);
                    let ptr = read_reg(&mut frame.pc, code);
                    let offset = read_reg(&mut frame.pc, code);

                    let base = frame.read(ptr).as_ptr();
                    let byte_offset = frame.read(offset).as_isize();

                    let tmp = Value::ptr(base.add(byte_offset));
                    frame.write(dst, tmp);
                }
                Op::MemZero => {
                    let ptr = read_reg(&mut frame.pc, code);
                    let size = read_reg(&mut frame.pc, code);

                    let ptr = frame.read(ptr).as_ptr();
                    let size = frame.read(size).as_usize();

                    unsafe {
                        std::ptr::write_bytes(ptr.resolve(&self.context), 0, size);
                    };
                }
                Op::MemCopy => {
                    let dst = read_reg(&mut frame.pc, code);
                    let src = read_reg(&mut frame.pc, code);
                    let size = read_reg(&mut frame.pc, code);

                    let src = frame.read(src).as_ptr();
                    let dst = frame.read(dst).as_ptr();
                    let size = frame.read(size).as_usize();

                    unsafe {
                        std::ptr::copy_nonoverlapping(
                            src.resolve(&self.context),
                            dst.resolve(&self.context),
                            size,
                        );
                    };
                }
                Op::MemSet => {
                    let ptr = read_reg(&mut frame.pc, code);
                    let val = read_reg(&mut frame.pc, code);
                    let size = read_reg(&mut frame.pc, code);

                    let val = frame.read(val).as_u8();
                    let ptr = frame.read(ptr).as_ptr();
                    let size = frame.read(size).as_usize();

                    unsafe {
                        std::ptr::write_bytes(ptr.resolve(&self.context), val, size);
                    };
                }
                Op::MemMove => {
                    let dst = read_reg(&mut frame.pc, code);
                    let src = read_reg(&mut frame.pc, code);
                    let size = read_reg(&mut frame.pc, code);

                    let src = frame.read(src).as_ptr();
                    let dst = frame.read(dst).as_ptr();
                    let size = frame.read(size).as_usize();

                    unsafe {
                        std::ptr::copy(
                            src.resolve(&self.context),
                            dst.resolve(&self.context),
                            size,
                        );
                    };
                }
                Op::AtomicLoad => {
                    let ty = read_type(&mut frame.pc, code, &self.module);
                    let dst = read_reg(&mut frame.pc, code);
                    let ptr = read_reg(&mut frame.pc, code);
                    let order = MemOrder::from(read_u8(&mut frame.pc, code));
                    let vmptr = frame.read(ptr).as_ptr();

                    let host_ptr = self
                        .context
                        .verify_atomic_access(vmptr, ty.bit_width as usize / 8)
                        .map_err(|e| self.err_pop(id, pc, EvalErrorKind::Trap((e, None))))?;

                    let val = Value::atomic_load(host_ptr, ty, order.into())
                        .map_err(|e| self.err_pop(id, pc, EvalErrorKind::Trap((e, None))))?;
                    frame.write(dst, val);
                }
                Op::AtomicStore => {
                    let ty = read_type(&mut frame.pc, code, &self.module);
                    let ptr = read_reg(&mut frame.pc, code);
                    let val = read_reg(&mut frame.pc, code);
                    let order = MemOrder::from(read_u8(&mut frame.pc, code));

                    let vmptr = frame.read(ptr).as_ptr();
                    let host_ptr = self
                        .context
                        .verify_atomic_access(vmptr, ty.bit_width as usize / 8)
                        .map_err(|e| self.err_pop(id, pc, EvalErrorKind::Trap((e, None))))?;

                    Value::atomic_store(host_ptr, frame.read(val), ty, order.into())
                        .map_err(|e| self.err_pop(id, pc, EvalErrorKind::Trap((e, None))))?;
                }
                Op::AtomicAdd => atomic_rmw!(self, frame, code, id, pc, AtomicRmwOp::Add),
                Op::AtomicSub => atomic_rmw!(self, frame, code, id, pc, AtomicRmwOp::Sub),
                Op::AtomicAnd => atomic_rmw!(self, frame, code, id, pc, AtomicRmwOp::And),
                Op::AtomicOr => atomic_rmw!(self, frame, code, id, pc, AtomicRmwOp::Or),
                Op::AtomicXor => atomic_rmw!(self, frame, code, id, pc, AtomicRmwOp::Xor),
                Op::AtomicSwap => atomic_rmw!(self, frame, code, id, pc, AtomicRmwOp::Swap),
                Op::AtomicCmpXchg => {
                    let ty = read_type(&mut frame.pc, code, &self.module);
                    let dst = read_reg(&mut frame.pc, code);
                    let ok_reg = read_reg(&mut frame.pc, code);
                    let ptr = read_reg(&mut frame.pc, code);
                    let exp_reg = read_reg(&mut frame.pc, code);
                    let des_reg = read_reg(&mut frame.pc, code);
                    let success = MemOrder::from(read_u8(&mut frame.pc, code));
                    let failure = MemOrder::from(read_u8(&mut frame.pc, code));

                    let vmptr = frame.read(ptr).as_ptr();
                    let host_ptr = self
                        .context
                        .verify_atomic_access(vmptr, ty.bit_width as usize / 8)
                        .map_err(|e| self.err_pop(id, pc, EvalErrorKind::Trap((e, None))))?;

                    let (old, ok) = Value::atomic_cas(
                        host_ptr,
                        frame.read(exp_reg),
                        frame.read(des_reg),
                        ty,
                        success.into(),
                        failure.into(),
                    )
                    .map_err(|e| self.err_pop(id, pc, EvalErrorKind::Trap((e, None))))?;

                    frame.write(dst, old);
                    frame.write(ok_reg, ok);
                }
                Op::Fence => {
                    let order = MemOrder::from(read_u8(&mut frame.pc, code));
                    std::sync::atomic::fence(order.into());
                }
                Op::Jump => {
                    let label = read_u32(&mut frame.pc, code);
                    frame.pc = label as usize;
                }
                Op::Branch => {
                    let cond = read_reg(&mut frame.pc, code);
                    let then_label = read_u32(&mut frame.pc, code) as usize;
                    let else_label = read_u32(&mut frame.pc, code) as usize;

                    let cond = frame.read(cond).as_bool();
                    frame.pc = if cond { then_label } else { else_label };
                }
                Op::BranchZero => {
                    let cond = read_reg(&mut frame.pc, code);
                    let zero_label = read_u32(&mut frame.pc, code) as usize;
                    let nonzero_label = read_u32(&mut frame.pc, code) as usize;

                    let cond = frame.read(cond).as_usize();
                    frame.pc = if cond == 0 { zero_label } else { nonzero_label };
                }
                Op::RetVoid => {
                    return Ok(BodyResult::Return(Value::zero(TypeDescriptor::VOID)));
                }
                Op::Ret => {
                    let _ty = read_type(&mut frame.pc, code, &self.module);
                    let val = read_reg(&mut frame.pc, code);
                    return Ok(BodyResult::Return(*frame.read(val)));
                }
                Op::Trap => {
                    let reason = read_u8(&mut frame.pc, code);
                    let Some(code) = TrapCode::try_from(reason) else {
                        return Err(self.err_pop(id, frame.pc, EvalErrorKind::UnknownOp(reason)));
                    };
                    return Err(self.err_pop(id, frame.pc, EvalErrorKind::Trap((code, None))));
                }
                Op::Switch => {
                    let idx_reg = read_reg(&mut frame.pc, code);
                    let default = read_u32(&mut frame.pc, code) as usize;
                    let n = read_u32(&mut frame.pc, code) as usize;

                    let idx = frame.read(idx_reg).as_u64() as usize;

                    let target = if idx < n {
                        let target_off = idx * 4; // each target is a u32
                        let selected = u32::from_le_bytes(
                            code[frame.pc + target_off..frame.pc + target_off + 4]
                                .try_into()
                                .unwrap(),
                        ) as usize;
                        selected
                    } else {
                        default
                    };

                    frame.pc += n * 4; // consume all n targets
                    frame.pc = target;
                }
                Op::Guard => {
                    let cond_reg = read_reg(&mut frame.pc, code);
                    let _resume = read_u32(&mut frame.pc, code); // JIT deopt target, ignored in interpreter
                    let msg_idx = read_u32(&mut frame.pc, code);

                    if !frame.read(cond_reg).as_bool() {
                        // Fetch the message string from the data segment if present.
                        let msg = if msg_idx != 0 {
                            let data_id = DataId::new(msg_idx as i32);
                            let bytes = self.module.data_bytes_of(data_id);
                            std::str::from_utf8(bytes).ok().map(|s| s.to_string())
                        } else {
                            None
                        };
                        return Err(self.err_pop(
                            id,
                            pc,
                            EvalErrorKind::Trap((TrapCode::AssertFailed, msg)),
                        ));
                    }
                }
                Op::GuardNonNull => {
                    let ptr_reg = read_reg(&mut frame.pc, code);
                    let _resume = read_u32(&mut frame.pc, code);

                    if frame.read(ptr_reg).as_ptr().is_null() {
                        return Err(self.err_pop(
                            id,
                            pc,
                            EvalErrorKind::Trap((TrapCode::NullDeref, None)),
                        ));
                    }
                }
                Op::GuardInRange => {
                    let dst_ty = read_type(&mut frame.pc, code, &self.module);
                    let val_reg = read_reg(&mut frame.pc, code);
                    let _resume = read_u32(&mut frame.pc, code);

                    let val = frame.read(val_reg).as_i64();
                    let in_range = match dst_ty.kind {
                        TypeKind::Signed => {
                            let (lo, hi) = signed_range(dst_ty.bit_width);
                            val >= lo && val <= hi
                        }
                        TypeKind::Unsigned | TypeKind::Bool | TypeKind::Char => {
                            let hi = unsigned_max(dst_ty.bit_width) as i64;
                            val >= 0 && val <= hi
                        }
                        _ => true, // non-integer types pass unconditionally
                    };

                    if !in_range {
                        return Err(self.err_pop(
                            id,
                            pc,
                            EvalErrorKind::Trap((TrapCode::CastOutOfRange, None)),
                        ));
                    }
                }
                Op::GuardAlloc => {
                    let ptr_reg = read_reg(&mut frame.pc, code);
                    let _resume = read_u32(&mut frame.pc, code);

                    if frame.read(ptr_reg).as_ptr().is_null() {
                        return Err(self.err_pop(
                            id,
                            pc,
                            EvalErrorKind::Trap((TrapCode::AllocFailed, None)),
                        ));
                    }
                }
                Op::OsrEntry => {
                    let _id = read_u32(&mut frame.pc, code);
                }
                Op::LoopBackedge => {
                    let _id = read_u32(&mut frame.pc, code);
                }
                Op::Call => {
                    let _ty = read_type(&mut frame.pc, code, &self.module);
                    let dst = read_reg(&mut frame.pc, code);
                    let fid = FunctionId::new(read_u32(&mut frame.pc, code) as i32);
                    let arity = read_u16(&mut frame.pc, code);
                    let mut args = vec![];
                    for _ in 0..arity {
                        let reg = read_reg(&mut frame.pc, code);
                        args.push(*frame.read(reg));
                    }

                    let res = self.eval_fn(fid, args, 0, call_depth + 1);
                    match &res {
                        // CoroYield is propagating upward — record where the return value
                        // must go so the resume path can write it when the callee finishes.
                        Err(e) if matches!(e.kind, EvalErrorKind::CoroYielded(_)) => {
                            frame.pending_call_dst = Some(dst);
                        }
                        _ => {}
                    }

                    let val = res?;
                    frame.write(dst, val);
                }
                Op::CallIndirect => {
                    let dst_ty = read_type(&mut frame.pc, code, &self.module);
                    let dst = read_reg(&mut frame.pc, code);
                    let fn_reg = read_reg(&mut frame.pc, code);
                    let n_args = read_u16(&mut frame.pc, code) as usize;

                    let mut args = Vec::with_capacity(n_args);
                    let mut arg_tys = Vec::with_capacity(n_args);
                    for _ in 0..n_args {
                        let ty = read_type(&mut frame.pc, code, &self.module);
                        let reg = read_reg(&mut frame.pc, code);
                        arg_tys.push(ty);
                        args.push(*frame.read(reg));
                    }

                    let fn_ptr = frame.read(fn_reg).as_ptr();

                    let addr = fn_ptr.untagged();
                    let stride = std::mem::size_of::<Function>();
                    let range = self.module.functions.address_range();

                    if range.contains(&addr) && (addr - range.start) % stride == 0 {
                        let fid = FunctionId::new(((addr - range.start) / stride) as i32);
                        let result = self.eval_fn(fid, args, pc, call_depth + 1)?;
                        frame.write(dst, result);
                    } else {
                        let native_fn =
                            unsafe { std::mem::transmute::<usize, unsafe extern "C" fn()>(addr) };
                        std::sync::atomic::fence(std::sync::atomic::Ordering::SeqCst);
                        let result = unsafe {
                            ffi_dispatch(
                                native_fn,
                                CallingConv::C as u8,
                                dst_ty,
                                &arg_tys,
                                &args,
                                None,
                                &self.context,
                            )
                        }
                        .map_err(|e| self.err_pop(id, pc, EvalErrorKind::TypeError(e)))?;
                        std::sync::atomic::fence(std::sync::atomic::Ordering::SeqCst);

                        frame.write(dst, result);
                    }
                }
                Op::CallTail => {
                    let fid = FunctionId::new(read_u32(&mut frame.pc, code) as i32);
                    let arity = read_u16(&mut frame.pc, code);
                    let mut args = vec![];
                    for _ in 0..arity {
                        let reg = read_reg(&mut frame.pc, code);
                        args.push(*frame.read(reg));
                    }
                    return Ok(BodyResult::TailCall(fid, args));
                }
                Op::CallFfi => {
                    let dst_ty = read_type(&mut frame.pc, code, &self.module);
                    let dst = read_reg(&mut frame.pc, code);
                    let symbol_id = ExternId::new(read_u32(&mut frame.pc, code) as i32);
                    let cc = read_u8(&mut frame.pc, code);
                    let n_args = read_u16(&mut frame.pc, code) as usize;

                    let mut vals = Vec::with_capacity(n_args);
                    for _ in 0..n_args {
                        let reg = read_reg(&mut frame.pc, code);
                        vals.push(*frame.read(reg));
                    }

                    let ext = self.module.externs.get(&symbol_id);
                    let fn_ptr = self.libs.resolve(&symbol_id, &self.module).map_err(|e| {
                        let name_id = self.module.externs.get(&symbol_id).name;
                        let name = self.module.strings.get(&name_id);
                        self.err(
                            id,
                            pc,
                            EvalErrorKind::UndefinedExtern((name.to_string(), e)),
                        )
                    })?;

                    std::sync::atomic::fence(std::sync::atomic::Ordering::SeqCst);
                    let result = unsafe {
                        ffi_dispatch(fn_ptr, cc, dst_ty, &ext.args, &vals, None, &self.context)
                    }
                    .map_err(|e| self.err(id, pc, EvalErrorKind::TypeError(e)))?;
                    std::sync::atomic::fence(std::sync::atomic::Ordering::SeqCst);
                    frame.write(dst, result);
                }
                Op::CallFfiVarargs => {
                    let dst_ty = read_type(&mut frame.pc, code, &self.module);
                    let dst = read_reg(&mut frame.pc, code);
                    let symbol_id = ExternId::new(read_u32(&mut frame.pc, code) as i32);
                    let cc = read_u8(&mut frame.pc, code);
                    let n_fixed = read_u16(&mut frame.pc, code) as usize;
                    let n_varargs = read_u16(&mut frame.pc, code) as usize;

                    let ext = self.module.externs.get(&symbol_id);
                    let fn_ptr = self.libs.resolve(&symbol_id, &self.module).map_err(|e| {
                        let name_id = self.module.externs.get(&symbol_id).name;
                        let name = self.module.strings.get(&name_id);
                        self.err(
                            id,
                            pc,
                            EvalErrorKind::UndefinedExtern((name.to_string(), e)),
                        )
                    })?;

                    let mut vals = Vec::with_capacity(n_fixed + n_varargs);
                    for _ in 0..n_fixed {
                        let reg = read_reg(&mut frame.pc, code);
                        vals.push(*frame.read(reg));
                    }

                    let mut vararg_tys = Vec::with_capacity(n_varargs);
                    for _ in 0..n_varargs {
                        let vty = read_type(&mut frame.pc, code, &self.module);
                        let vreg = read_reg(&mut frame.pc, code);
                        vararg_tys.push(vty);
                        vals.push(*frame.read(vreg));
                    }

                    let all_tys: Vec<TypeDescriptor> = ext
                        .args
                        .iter()
                        .cloned()
                        .chain(vararg_tys.iter().cloned())
                        .collect();

                    std::sync::atomic::fence(std::sync::atomic::Ordering::SeqCst);
                    let result = unsafe {
                        ffi_dispatch(
                            fn_ptr,
                            cc,
                            dst_ty,
                            &all_tys,
                            &vals,
                            Some(n_fixed),
                            &self.context,
                        )
                    }
                    .map_err(|e| self.err(id, pc, EvalErrorKind::TypeError(e)))?;
                    std::sync::atomic::fence(std::sync::atomic::Ordering::SeqCst);

                    frame.write(dst, result);
                }
                Op::MakeCallback => todo!(),
                Op::DestroyCallback => todo!(),
                Op::CtfeAssert => {
                    let cond = read_reg(&mut frame.pc, code);
                    let msg_idx = read_u32(&mut frame.pc, code);

                    let cond = frame.read(cond).as_bool();
                    let msg = DataId::new(msg_idx as i32);
                    let message = self.module.data_bytes_of(msg);
                    if cond == false {
                        return Err(self.err_pop(
                            id,
                            frame.pc,
                            EvalErrorKind::Trap((
                                TrapCode::AssertFailed,
                                Some(std::str::from_utf8(message).unwrap().to_string()),
                            )),
                        ));
                    }
                }
                Op::SizeOf => {
                    let dst = read_reg(&mut frame.pc, code);
                    let ty = read_type(&mut frame.pc, code, &self.module);

                    frame.write(dst, Value::splat_int(TypeDescriptor::U64, ty.size_bytes()));
                }
                Op::AlignOf => {
                    let dst = read_reg(&mut frame.pc, code);
                    let ty = read_type(&mut frame.pc, code, &self.module);

                    frame.write(dst, Value::splat_int(TypeDescriptor::U64, ty.alignment()));
                }
                Op::LaneCount => {
                    let dst = read_reg(&mut frame.pc, code);
                    let ty = read_type(&mut frame.pc, code, &self.module);

                    frame.write(dst, Value::splat_int(TypeDescriptor::U64, ty.lanes));
                }
                Op::CallDepth => {
                    let dst = read_reg(&mut frame.pc, code);
                    frame.write(dst, Value::splat_int(TypeDescriptor::U64, call_depth));
                }
                Op::Prefetch => {
                    let ptr_reg = read_reg(&mut frame.pc, code);
                    let write = read_u8(&mut frame.pc, code);
                    let locality = read_u8(&mut frame.pc, code);

                    let vmptr = frame.read(ptr_reg).as_ptr();
                    if !vmptr.is_null() {
                        let host_ptr = vmptr.resolve(&self.context);

                        #[cfg(target_arch = "x86_64")]
                        unsafe {
                            use std::arch::x86_64::{
                                _MM_HINT_ET0, _MM_HINT_ET1, _MM_HINT_NTA, _MM_HINT_T0, _MM_HINT_T1,
                                _MM_HINT_T2, _mm_prefetch,
                            };
                            let p = host_ptr as *const i8;
                            match (write, locality) {
                                (0, 0) => _mm_prefetch(p, _MM_HINT_NTA),
                                (0, 1) => _mm_prefetch(p, _MM_HINT_T2),
                                (0, 2) => _mm_prefetch(p, _MM_HINT_T1),
                                (0, _) => _mm_prefetch(p, _MM_HINT_T0),
                                (_, 0) => _mm_prefetch(p, _MM_HINT_ET0),
                                (_, _) => _mm_prefetch(p, _MM_HINT_ET1),
                            }
                        }

                        #[cfg(target_arch = "aarch64")]
                        unsafe {
                            let p = host_ptr as *const ();
                            match (write, locality) {
                                (0, 0) => {
                                    std::arch::asm!("prfm pldl1strm, [{p}]", p = in(reg) p, options(nostack, readonly, preserves_flags))
                                }
                                (0, 1) => {
                                    std::arch::asm!("prfm pldl3keep, [{p}]", p = in(reg) p, options(nostack, readonly, preserves_flags))
                                }
                                (0, 2) => {
                                    std::arch::asm!("prfm pldl2keep, [{p}]", p = in(reg) p, options(nostack, readonly, preserves_flags))
                                }
                                (0, _) => {
                                    std::arch::asm!("prfm pldl1keep, [{p}]", p = in(reg) p, options(nostack, readonly, preserves_flags))
                                }
                                (_, 0) => {
                                    std::arch::asm!("prfm pstl1strm, [{p}]", p = in(reg) p, options(nostack, preserves_flags))
                                }
                                (_, 1) => {
                                    std::arch::asm!("prfm pstl3keep, [{p}]", p = in(reg) p, options(nostack, preserves_flags))
                                }
                                (_, 2) => {
                                    std::arch::asm!("prfm pstl2keep, [{p}]", p = in(reg) p, options(nostack, preserves_flags))
                                }
                                (_, _) => {
                                    std::arch::asm!("prfm pstl1keep, [{p}]", p = in(reg) p, options(nostack, preserves_flags))
                                }
                            }
                        }

                        #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
                        {
                            let _ = (write, locality);
                            unsafe { std::hint::black_box(host_ptr.read_volatile()) };
                        }
                    }
                }
                Op::MemBarrier => {
                    std::sync::atomic::fence(std::sync::atomic::Ordering::SeqCst);
                }
                Op::SpinHint => {
                    std::hint::spin_loop();
                }
                Op::Breakpoint => {
                    eprintln!("[vm] breakpoint hit");
                    eprintln!("  function: {:?}", id);
                    eprintln!("  pc:       0x{:04X}", pc);
                    eprintln!("  depth:    {}", call_depth);
                    eprintln!("  regs:");
                    for (i, reg) in frame.regs.iter().enumerate() {
                        if let Some(val) = reg {
                            eprintln!("    r{:<4} = {:?}", i, val);
                        }
                    }
                    eprintln!("  call stack:");
                    for (depth, sf) in self.call_stack.iter().enumerate() {
                        eprintln!(
                            "    [{}] {:?} (called from pc=0x{:04X})",
                            depth, sf.id, sf.call_pc
                        );
                    }

                    // Trap into an attached native debugger if one is present.
                    #[cfg(target_arch = "x86_64")]
                    unsafe {
                        std::arch::asm!("int3", options(nostack, nomem, preserves_flags));
                    }

                    #[cfg(target_arch = "aarch64")]
                    unsafe {
                        std::arch::asm!("brk #0", options(nostack, nomem, preserves_flags));
                    }

                    #[cfg(target_arch = "riscv64")]
                    unsafe {
                        std::arch::asm!("ebreak", options(nostack, nomem, preserves_flags));
                    }
                    #[cfg(not(any(
                        target_arch = "x86_64",
                        target_arch = "aarch64",
                        target_arch = "riscv64",
                    )))]
                    {
                        unsafe {
                            libc::raise(libc::SIGTRAP);
                        }
                    }
                }
                Op::ThreadSpawn => todo!(),
                Op::ThreadJoin => todo!(),
                Op::ThreadDetach => todo!(),
                Op::ThreadId => todo!(),
                Op::ThreadYield => todo!(),
                Op::TlsCreate => todo!(),
                Op::TlsDestroy => todo!(),
                Op::TlsGet => todo!(),
                Op::TlsSet => todo!(),
                Op::CoroCreate => {
                    let dst = read_reg(&mut frame.pc, code);
                    let id = FunctionId::new(read_u32(&mut frame.pc, code) as i32);
                    let stack_reg = read_reg(&mut frame.pc, code);
                    let stack_size = frame.read(stack_reg).as_usize();
                    let stack_size = if stack_size == 0 {
                        64 * 1024
                    } else {
                        stack_size
                    };

                    let ptr: VMPtr = self
                        .context
                        .heap_alloc(
                            std::mem::size_of::<Coro>(),
                            std::mem::align_of::<Coro>(),
                            pc,
                        )
                        .map_err(|e| self.err_pop(id, frame.pc, EvalErrorKind::Trap((e, None))))?;

                    unsafe {
                        let ptr = ptr.resolve(&self.context) as *mut Coro;
                        std::ptr::write(
                            ptr,
                            Coro {
                                state: CoroState::Suspended,
                                fn_id: id,
                                fn_started: false,
                                frames: Vec::new(),
                                context: VMContext::with_stack_size(Some(stack_size)),
                                inbox: None,
                                outbox: None,
                            },
                        );
                    }
                    frame.write(dst, Value::ptr(ptr));
                }
                Op::CoroResume => {
                    let _dst_ty = read_type(&mut frame.pc, code, &self.module);
                    let dst = read_reg(&mut frame.pc, code);
                    let handle_reg = read_reg(&mut frame.pc, code);
                    let _in_ty = read_type(&mut frame.pc, code, &self.module);
                    let in_val_reg = read_reg(&mut frame.pc, code);

                    let handle = frame.read(handle_reg).as_ptr();
                    let in_val = *frame.read(in_val_reg);

                    // SAFETY: handle was produced by CoroCreate and is still live.
                    debug_assert!(!handle.is_stack());
                    debug_assert!(!handle.is_null());
                    let coro = unsafe { &mut *(handle.resolve(&self.context) as *mut Coro) };

                    if !matches!(coro.state, CoroState::Suspended) {
                        return Err(self.err_pop(
                            id,
                            pc,
                            EvalErrorKind::Trap((TrapCode::BadCoroState, None)),
                        ));
                    }

                    coro.state = CoroState::Running;

                    // Deliver in_val. On first resume this is the function's first argument.
                    // On subsequent resumes it is stored in inbox; the coroutine reads it as
                    // the implicit return value of its last CoroYield instruction.
                    coro.inbox = Some(in_val);

                    // MARK: Swap evaluator state
                    // We hand the evaluator's context to the coroutine and take its context.
                    // self.context is now the coroutine's isolated VMContext; alloc_stack
                    // calls inside the coroutine go there and survive across yields.
                    let caller_context = std::mem::replace(
                        &mut self.context,
                        std::mem::replace(&mut coro.context, VMContext::default()),
                    );
                    // coro_saving must be empty before we start accumulating coroutine frames.
                    debug_assert!(self.coro_saving.is_empty());

                    let result = if !coro.fn_started {
                        coro.fn_started = true;
                        self.eval_fn(coro.fn_id, vec![in_val], pc, call_depth + 1)
                    } else {
                        let mut frames = std::mem::take(&mut coro.frames);
                        // frames[last] = innermost (where yield happened)
                        // frames[0]    = outermost
                        let mut pending_val: Option<Value> = None;

                        loop {
                            let mut cur = match frames.pop() {
                                Some(f) => f,
                                // Stack exhausted — the last return value is the coro return.
                                None => {
                                    break Ok(pending_val
                                        .unwrap_or_else(|| Value::zero(TypeDescriptor::VOID)));
                                }
                            };

                            // If the outer frame was interrupted mid-Call, deliver the return
                            // value from the frame we just finished before continuing.
                            if let Some(val) = pending_val.take() {
                                if let Some(d) = cur.pending_call_dst.take() {
                                    cur.write(d, val);
                                }
                            }

                            let cur_id = cur.id;
                            let func = self.module.functions.get(&cur_id);

                            match self.eval_fn_body(cur_id, call_depth + 1, func, &mut cur) {
                                Ok(BodyResult::Return(val)) => {
                                    // Thread this value into the next outer frame.
                                    pending_val = Some(val);
                                    // continue loop — will pop the next outer frame
                                }
                                Ok(BodyResult::TailCall(new_fid, new_args)) => {
                                    match self.eval_fn(new_fid, new_args, pc, call_depth + 1) {
                                        Ok(val) => {
                                            pending_val = Some(val);
                                        }
                                        Err(e) => break Err(e),
                                    }
                                }
                                Err(e) if matches!(e.kind, EvalErrorKind::CoroYielded(_)) => {
                                    self.coro_saving.reverse();
                                    // Remaining outer frames + newly saved inner frames.
                                    frames.append(&mut self.coro_saving);
                                    coro.frames = frames;

                                    let yielded = match e.kind {
                                        EvalErrorKind::CoroYielded(v) => v,
                                        _ => unreachable!(),
                                    };
                                    break Err(EvalError {
                                        kind: EvalErrorKind::CoroYielded(yielded),
                                        id: e.id,
                                        pc: e.pc,
                                    });
                                }
                                Err(e) => {
                                    self.coro_saving.clear();
                                    break Err(e);
                                }
                            }
                        }
                    };

                    // MARK: Restore evaluator state
                    let coro_context = std::mem::replace(&mut self.context, caller_context);
                    coro.context = coro_context;

                    match result {
                        Ok(ret_val) => {
                            coro.state = CoroState::Done;
                            debug_assert!(self.coro_saving.is_empty());
                            frame.write(dst, ret_val);
                        }
                        Err(ref e) if matches!(e.kind, EvalErrorKind::CoroYielded(_)) => {
                            let yielded = match e.kind {
                                EvalErrorKind::CoroYielded(v) => v,
                                _ => unreachable!(),
                            };

                            // coro_saving now contains every frame from the coroutine's call
                            // stack, innermost-first (each eval_fn pushed as it unwound).
                            // Reverse so coro.frames[0] is outermost, [last] is innermost.
                            self.coro_saving.reverse();
                            coro.frames = std::mem::take(&mut self.coro_saving);

                            coro.state = CoroState::Suspended;
                            frame.write(dst, yielded);
                        }
                        Err(e) => {
                            // Real trap inside the coroutine — clean up and propagate.
                            self.coro_saving.clear();
                            coro.state = CoroState::Done; // coroutine cannot continue
                            return Err(e);
                        }
                    }
                }
                Op::CoroYield => {
                    let _val_ty = read_type(&mut frame.pc, code, &self.module);
                    let val_reg = read_reg(&mut frame.pc, code);
                    let val = *frame.read(val_reg);

                    return Err(self.err(id, frame.pc, EvalErrorKind::CoroYielded(val)));
                }
                Op::CoroGetState => {
                    let dst = read_reg(&mut frame.pc, code);
                    let handle_reg = read_reg(&mut frame.pc, code);
                    let handle = frame.read(handle_reg).as_ptr();
                    debug_assert!(!handle.is_stack());
                    debug_assert!(!handle.is_null());
                    let coro = unsafe { &*(handle.resolve(&self.context) as *const Coro) };
                    frame.write(dst, Value::splat_int(TypeDescriptor::U8, coro.state as u8));
                }
                Op::CoroDestroy => {
                    let handle_reg = read_reg(&mut frame.pc, code);
                    let handle = frame.read(handle_reg).as_ptr();
                    debug_assert!(!handle.is_stack());
                    debug_assert!(!handle.is_null());
                    let coro = unsafe { &mut *(handle.resolve(&self.context) as *mut Coro) };

                    if matches!(coro.state, CoroState::Running) {
                        return Err(self.err_pop(
                            id,
                            pc,
                            EvalErrorKind::Trap((TrapCode::CoroDestroyRunning, None)),
                        ));
                    }

                    // Drop the coroutine's frames and context. The context drop frees its
                    // heap allocations; coro.frames drop frees the register files.
                    unsafe { std::ptr::drop_in_place(coro) };
                    // Free the Coro header itself.
                    self.context
                        .heap_free(handle)
                        .map_err(|e| self.err_pop(id, pc, EvalErrorKind::Trap((e, None))))?;
                }
                Op::Label => {
                    read_u32(&mut frame.pc, code);
                }
                Op::MatTileAlloc => {
                    let ty = read_type(&mut frame.pc, code, &self.module);
                    let dst = read_reg(&mut frame.pc, code);
                    let row_reg = read_reg(&mut frame.pc, code);
                    let col_reg = read_reg(&mut frame.pc, code);

                    let rows = frame.read(row_reg).as_u32() as usize;
                    let mut cols = frame.read(col_reg).as_u32() as usize;
                    let esize = ty.size_bytes() as usize;
                    let lanes = native::ALIGN / esize; // elements per vector register
                    // make multiple of vector length so we can load and store without
                    // worry.
                    cols = cols.next_multiple_of(lanes);
                    let size = rows * cols * ty.size_bytes() as usize;

                    let tile = mat_tile_alloc(size);
                    frame.write(dst, Value::new_mat(tile, rows as u16, cols as u16));
                }
                Op::MatTileFree => {
                    let tile = read_reg(&mut frame.pc, code);
                    let val = frame.read(tile).as_mat();

                    if !mat_is_local_tile(val.ptr) {
                        return Err(self.err_pop(
                            id,
                            pc,
                            EvalErrorKind::Trap((TrapCode::BadTileFree, None)),
                        ));
                    }

                    mat_tile_free(val.ptr);
                }
                Op::MatTileZero => {
                    let tile = read_reg(&mut frame.pc, code);
                    let val = frame.read(tile).as_mat();
                    if !mat_is_local_tile(val.ptr) {
                        return Err(self.err_pop(
                            id,
                            pc,
                            EvalErrorKind::Trap((TrapCode::BadTilePtr, None)),
                        ));
                    }
                    let size = val.size();
                    unsafe {
                        std::ptr::write_bytes(val.ptr, 0, size);
                    }
                }
                Op::MatTileGetSlice => {
                    let ty = read_type(&mut frame.pc, code, &self.module);
                    let dst = read_reg(&mut frame.pc, code);
                    let tile = read_reg(&mut frame.pc, code);
                    let mat = frame.read(tile).as_mat();
                    let axis: MatAxis = read_u8(&mut frame.pc, code)
                        .try_into()
                        .map_err(|e| self.err_pop(id, pc, EvalErrorKind::Trap((e, None))))?;
                    let slice_idx_reg = read_reg(&mut frame.pc, code);
                    let slice_idx = frame.read(slice_idx_reg).as_u32() as u16;

                    // Bounds check
                    // Bounds check.
                    let dim_bound = match axis {
                        MatAxis::Row => mat.rows,
                        MatAxis::Column => mat.cols,
                    };
                    if slice_idx >= dim_bound {
                        return Err(self.err_pop(
                            id,
                            pc,
                            EvalErrorKind::Trap((
                                TrapCode::TileSliceOutOfBounds,
                                Some(format!(
                                    "tile {} slice index {} >= dimension {}",
                                    match axis {
                                        MatAxis::Row => "row",
                                        MatAxis::Column => "col",
                                    },
                                    slice_idx,
                                    dim_bound,
                                )),
                            )),
                        ));
                    }

                    let elem_size = ty.size_bytes() as usize;

                    let ptr = mat.ptr;
                    let val = unsafe {
                        match axis {
                            MatAxis::Row => {
                                let row_offset =
                                    (slice_idx as usize) * (mat.cols as usize) * elem_size;
                                let ptr = ptr.add(row_offset);
                                let rows = 1;
                                let cols = mat.cols;
                                Value::new_mat(ptr, rows, cols)
                            }
                            // Column Slice: Non-contiguous. Returns pointer to the first element of the column.
                            // Note: The caller/JIT must use the stride (info.cols) to iterate.
                            MatAxis::Column => {
                                let col_offset = (slice_idx as usize) * elem_size;
                                let ptr = ptr.add(col_offset);
                                let rows = mat.rows;
                                let cols = 1;
                                Value::new_mat(ptr, rows, cols)
                            }
                        }
                    };

                    frame.write(dst, val)
                }
                Op::MatTileSetSlice => {
                    let ty = read_type(&mut frame.pc, code, &self.module);
                    let tile = read_reg(&mut frame.pc, code);
                    let axis: MatAxis = read_u8(&mut frame.pc, code)
                        .try_into()
                        .map_err(|e| self.err_pop(id, pc, EvalErrorKind::Trap((e, None))))?;
                    let slice_idx_reg = read_reg(&mut frame.pc, code);
                    let val_reg = read_reg(&mut frame.pc, code);

                    let mat = frame.read(tile).as_mat();
                    let slice_idx = frame.read(slice_idx_reg).as_u32() as u16;

                    // Bounds check.
                    let dim_bound = match axis {
                        MatAxis::Row => mat.rows,
                        MatAxis::Column => mat.cols,
                    };
                    if slice_idx >= dim_bound {
                        return Err(self.err_pop(
                            id,
                            pc,
                            EvalErrorKind::Trap((
                                TrapCode::TileSliceOutOfBounds,
                                Some(format!(
                                    "tile {} slice index {} >= dimension {}",
                                    match axis {
                                        MatAxis::Row => "row",
                                        MatAxis::Column => "col",
                                    },
                                    slice_idx,
                                    dim_bound,
                                )),
                            )),
                        ));
                    }

                    // Number of lanes to write and per-element byte size.
                    let len = match axis {
                        MatAxis::Row => mat.cols,
                        MatAxis::Column => mat.rows,
                    } as usize;
                    let esize = ty.size_bytes() as usize;

                    // val must have at least `len` lanes worth of data.
                    let val = frame.read(val_reg);
                    let val_bytes = val.as_slice();

                    unsafe {
                        let base = mat.ptr;
                        match axis {
                            MatAxis::Row => {
                                // Contiguous: the whole row is at ptr + slice_idx * cols * esize.
                                let row_off = slice_idx as usize * mat.cols as usize * esize;
                                std::ptr::copy_nonoverlapping(
                                    val_bytes.as_ptr(),
                                    base.add(row_off),
                                    len * esize,
                                );
                            }
                            MatAxis::Column => {
                                // Strided: element i is at ptr + (i * cols + slice_idx) * esize.
                                for i in 0..len {
                                    let tile_off =
                                        (i * mat.cols as usize + slice_idx as usize) * esize;
                                    std::ptr::copy_nonoverlapping(
                                        val_bytes.as_ptr().add(i * esize),
                                        base.add(tile_off),
                                        esize,
                                    );
                                }
                            }
                        }
                    }
                }
                Op::MatTileLoad => {
                    let ty = read_type(&mut frame.pc, code, &self.module);
                    let tile_reg = read_reg(&mut frame.pc, code);
                    let ptr_reg = read_reg(&mut frame.pc, code);
                    let stride_reg = read_reg(&mut frame.pc, code);

                    let mat = frame.read(tile_reg).as_mat();
                    let src_base = frame.read(ptr_reg).as_ptr().resolve(&self.context);
                    let stride_bytes = frame.read(stride_reg).as_u32() as usize;
                    let rows = mat.rows as usize;
                    let esize = ty.size_bytes() as usize;
                    let row_bytes = mat.cols as usize * esize;

                    if stride_bytes < row_bytes {
                        return Err(self.err_pop(
                            id,
                            pc,
                            EvalErrorKind::Trap((
                                TrapCode::TileStrideUnderflow,
                                Some(format!(
                                    "stride_bytes {} < cols ({}) * esize ({}) = {}",
                                    stride_bytes, mat.cols, esize, row_bytes,
                                )),
                            )),
                        ));
                    }

                    unsafe {
                        for row in 0..rows {
                            let src = src_base.add(row * stride_bytes);
                            let dst = mat.ptr.add(row * row_bytes);
                            std::ptr::copy_nonoverlapping(src, dst, row_bytes);
                        }
                    }
                }
                Op::MatTileStore => {
                    let ty = read_type(&mut frame.pc, code, &self.module);
                    let tile_reg = read_reg(&mut frame.pc, code);
                    let ptr_reg = read_reg(&mut frame.pc, code);
                    let stride_reg = read_reg(&mut frame.pc, code);

                    let mat = frame.read(tile_reg).as_mat();
                    let dst_base = frame.read(ptr_reg).as_ptr().resolve(&self.context);
                    let stride_bytes = frame.read(stride_reg).as_u32() as usize;
                    let rows = mat.rows as usize;
                    let esize = ty.size_bytes() as usize;
                    let row_bytes = mat.cols as usize * esize;

                    if stride_bytes < row_bytes {
                        return Err(self.err_pop(
                            id,
                            pc,
                            EvalErrorKind::Trap((
                                TrapCode::TileStrideUnderflow,
                                Some(format!(
                                    "stride_bytes {} < cols ({}) * esize ({}) = {}",
                                    stride_bytes, mat.cols, esize, row_bytes,
                                )),
                            )),
                        ));
                    }

                    unsafe {
                        for row in 0..rows {
                            let src = mat.ptr.add(row * row_bytes);
                            let dst = dst_base.add(row * stride_bytes);
                            std::ptr::copy_nonoverlapping(src, dst, row_bytes);
                        }
                    }
                }
                Op::OuterProductAcc => {
                    let acc_ty = read_type(&mut frame.pc, code, &self.module);
                    let src_ty = read_type(&mut frame.pc, code, &self.module);
                    let tile_reg = read_reg(&mut frame.pc, code);
                    let col_vec_reg = read_reg(&mut frame.pc, code);
                    let row_vec_reg = read_reg(&mut frame.pc, code);
                    let op: MatOp = read_u8(&mut frame.pc, code)
                        .try_into()
                        .map_err(|e| self.err_pop(id, pc, EvalErrorKind::Trap((e, None))))?;
                    let signed: MatSign = read_u8(&mut frame.pc, code)
                        .try_into()
                        .map_err(|e| self.err_pop(id, pc, EvalErrorKind::Trap((e, None))))?;

                    let mat = frame.read(tile_reg).as_mat();
                    let col_vec = frame.read(col_vec_reg);
                    let row_vec = frame.read(row_vec_reg);

                    outer_product(
                        acc_ty,
                        src_ty,
                        &mat,
                        col_vec.as_slice().as_ptr(),
                        row_vec.as_slice().as_ptr(),
                        op,
                        signed,
                    )
                    .map_err(|msg| {
                        self.err_pop(
                            id,
                            pc,
                            EvalErrorKind::Trap((
                                TrapCode::UnsupportedTypePair,
                                Some(format!("{} (acc={:?}, src={:?})", msg, acc_ty, src_ty)),
                            )),
                        )
                    })?;
                }
                Op::MatMulAcc => {
                    let acc_ty = read_type(&mut frame.pc, code, &self.module);
                    let src_ty = read_type(&mut frame.pc, code, &self.module);
                    let dst_reg = read_reg(&mut frame.pc, code);
                    let a_reg = read_reg(&mut frame.pc, code);
                    let b_reg = read_reg(&mut frame.pc, code);
                    let op: MatOp = read_u8(&mut frame.pc, code)
                        .try_into()
                        .map_err(|e| self.err_pop(id, pc, EvalErrorKind::Trap((e, None))))?;
                    let signed: MatSign = read_u8(&mut frame.pc, code)
                        .try_into()
                        .map_err(|e| self.err_pop(id, pc, EvalErrorKind::Trap((e, None))))?;

                    let dst = frame.read(dst_reg).as_mat();
                    let a = frame.read(a_reg).as_mat();
                    let b = frame.read(b_reg).as_mat();

                    // Shape check before entering the K-loop.
                    if a.rows != dst.rows || b.cols != dst.cols || a.cols != b.rows {
                        return Err(self.err_pop(
                            id,
                            pc,
                            EvalErrorKind::Trap((
                                TrapCode::MatMulShapeMismatch,
                                Some(format!(
                                    "MatMulAcc shape mismatch: a({}x{}), b({}x{}), dst({}x{})",
                                    a.rows, a.cols, b.rows, b.cols, dst.rows, dst.cols,
                                )),
                            )),
                        ));
                    }

                    mat_mul_acc(acc_ty, src_ty, &dst, &a, &b, op, signed).map_err(|msg| {
                        self.err_pop(
                            id,
                            pc,
                            EvalErrorKind::Trap((
                                TrapCode::UnsupportedTypePair,
                                Some(format!("{} (acc={:?}, src={:?})", msg, acc_ty, src_ty)),
                            )),
                        )
                    })?;
                }
                Op::StreamingMode => {}
            }
        }
    }

    fn err(&self, id: FunctionId, pc: usize, kind: EvalErrorKind) -> EvalError {
        EvalError { kind, id, pc }
    }
    fn err_pop(&mut self, id: FunctionId, pc: usize, kind: EvalErrorKind) -> EvalError {
        let e = self.err(id, pc, kind);
        self.call_stack.pop();
        e
    }
}

// MARK: Bytes read/write helpers

#[inline]
fn read_u8(pc: &mut usize, code: &[u8]) -> u8 {
    let v = code[*pc];
    *pc += 1;
    v
}
#[inline]
fn read_u16(pc: &mut usize, code: &[u8]) -> u16 {
    let v = u16::from_le_bytes(code[*pc..*pc + 2].try_into().unwrap());
    *pc += 2;
    v
}
#[inline]
fn read_u32(pc: &mut usize, code: &[u8]) -> u32 {
    let v = u32::from_le_bytes(code[*pc..*pc + 4].try_into().unwrap());
    *pc += 4;
    v
}
#[inline]
fn read_i32(pc: &mut usize, code: &[u8]) -> i32 {
    let v = i32::from_le_bytes(code[*pc..*pc + 4].try_into().unwrap());
    *pc += 4;
    v
}
#[inline]
fn read_u64(pc: &mut usize, code: &[u8]) -> u64 {
    let v = u64::from_le_bytes(code[*pc..*pc + 8].try_into().unwrap());
    *pc += 8;
    v
}
#[inline]
fn read_i64(pc: &mut usize, code: &[u8]) -> i64 {
    let v = i64::from_le_bytes(code[*pc..*pc + 8].try_into().unwrap());
    *pc += 8;
    v
}
#[inline]
fn read_i128(pc: &mut usize, code: &[u8]) -> i128 {
    let v = i128::from_le_bytes(code[*pc..*pc + 16].try_into().unwrap());
    *pc += 16;
    v
}
#[inline]
fn read_u128(pc: &mut usize, code: &[u8]) -> u128 {
    let v = u128::from_le_bytes(code[*pc..*pc + 16].try_into().unwrap());
    *pc += 16;
    v
}
#[inline]
fn read_reg(pc: &mut usize, code: &[u8]) -> u32 {
    read_u32(pc, code)
}
#[inline]
fn read_type(pc: &mut usize, code: &[u8], module: &Module) -> TypeDescriptor {
    let id = TypeId::new(read_u32(pc, code) as i32);
    *module.types.get(&id)
}

macro_rules! atomic_rmw {
    ($self:expr, $frame:expr, $code:expr, $id:expr, $pc:expr, $op:expr) => {{
        let ty = read_type(&mut $frame.pc, $code, &$self.module);
        let dst = read_reg(&mut $frame.pc, $code);
        let ptr = read_reg(&mut $frame.pc, $code);
        let val = read_reg(&mut $frame.pc, $code);
        let order = MemOrder::from(read_u8(&mut $frame.pc, $code));

        let vmptr = $frame.read(ptr).as_ptr();
        let host_ptr = $self
            .context
            .verify_atomic_access(vmptr, ty.bit_width as usize / 8)
            .map_err(|e| $self.err_pop($id, $pc, EvalErrorKind::Trap((e, None))))?;

        let old = Value::atomic_rmw(host_ptr, $frame.read(val), ty, $op, order.into())
            .map_err(|e| $self.err_pop($id, $pc, EvalErrorKind::Trap((e, None))))?;
        $frame.write(dst, old);
    }};
}

use atomic_rmw;
