use ahash::AHashMap;
use dark_lang_common::index::Index;
use dark_lang_diagnostics::span::Span;
use dark_lang_features::simd::native;

use crate::{
    r#extern::ExternId,
    ids::{DataId, FunctionId, LabelId, RegId, StaticId, TypeId},
    ops::{CallingConv, MatAxis, MatOp, MatSign, MemOrder, Op, StreamingFlags, TrapCode},
};

// MARK: Bytecode Function

// A single compiled function. The bytecode stream is a flat Vec<u8>.
// Labels are resolved to byte offsets in a post-emit fixup pass.
#[derive(Debug, Clone, Default)]
pub struct Function {
    /// Raw bytecode stream.
    pub(crate) code: Vec<u8>,

    /// label_id -> byte offset into `code`. u32::MAX = unresolved.
    pub(crate) label_offsets: Vec<u32>,

    /// Pending label patches: (byte offset of the u32 placeholder, label_id).
    pending_patches: Vec<(usize, (LabelId, Option<Span>))>,

    /// Total number of virtual registers allocated so far.
    pub(crate) reg_count: u32,

    /// Number of function parameters (first `param_count` regs hold args).
    pub(crate) params: Vec<TypeId>,

    /// Return type of this function.
    pub(crate) ret_type: TypeId,

    /// Function Id of self
    pub(crate) self_id: FunctionId,

    /// Location Span: pc offset -> Span
    pub(crate) location: AHashMap<u32, Span>,
}

impl Function {
    pub fn new(params: Vec<TypeId>, ret_type: TypeId) -> Self {
        Self::new_with_id(FunctionId::INVALID, params, ret_type)
    }

    pub fn new_with_id(self_id: FunctionId, params: Vec<TypeId>, ret_type: TypeId) -> Self {
        Self {
            code: Vec::new(),
            label_offsets: Vec::new(),
            pending_patches: Vec::new(),
            reg_count: params.len() as u32 + 1,
            params,
            ret_type,
            self_id,
            location: Default::default(),
        }
    }

    // =========================================================================
    // MARK: Register and label allocation
    // =========================================================================

    pub fn get_param_reg(&self, index: u32) -> RegId {
        RegId::new(index as i32 + 1)
    }

    pub fn zero_reg(&self) -> RegId {
        RegId::new(0)
    }

    pub fn alloc_reg(&mut self) -> RegId {
        let id = RegId::new(self.reg_count as i32);
        self.reg_count += 1;
        id
    }

    pub fn alloc_label(&mut self) -> LabelId {
        let id = LabelId::new(self.label_offsets.len() as i32);
        self.label_offsets.push(u32::MAX); // unresolved sentinel
        id
    }

    /// Bind `label` to the current write position and emit the Label instruction.
    /// Must be called before emitting the Phi nodes and body of a block.
    pub fn bind_label(&mut self, label: LabelId, span: Option<Span>) {
        self.label_offsets[label.value() as usize] = self.code.len() as u32;
        self.emit_op(Op::Label, span);
        self.emit_u32(label.as_unsigned());
    }

    /// Patch all pending label references. Call after emitting all instructions,
    /// before handing the function to the interpreter or JIT.
    pub fn fixup(&mut self) {
        for (off, (label_id, span)) in self.pending_patches.drain(..) {
            debug_assert!(label_id.is_valid());
            let target = self.label_offsets[label_id.value() as usize];
            if let Some(s) = span {
                self.location.insert(self.code.len() as u32, s);
            }
            self.code[off..off + 4].copy_from_slice(&target.to_le_bytes());
        }
    }

    // =========================================================================
    // MARK: Low-level emit helpers
    // =========================================================================

    #[inline]
    fn emit_op(&mut self, op: Op, span: Option<Span>) {
        if let Some(s) = span {
            self.location.insert(self.code.len() as u32, s);
        }
        self.code.push(op as u8);
    }
    #[inline]
    fn emit_u8(&mut self, v: u8) {
        self.code.push(v);
    }
    #[inline]
    fn emit_u16(&mut self, v: u16) {
        self.code.extend_from_slice(&v.to_le_bytes());
    }
    #[inline]
    fn emit_u32(&mut self, v: u32) {
        self.code.extend_from_slice(&v.to_le_bytes());
    }
    #[inline]
    fn emit_i32(&mut self, v: i32) {
        self.code.extend_from_slice(&v.to_le_bytes());
    }
    #[inline]
    fn emit_u64(&mut self, v: u64) {
        self.code.extend_from_slice(&v.to_le_bytes());
    }
    #[inline]
    fn emit_i64(&mut self, v: i64) {
        self.code.extend_from_slice(&v.to_le_bytes());
    }

    #[inline]
    fn emit_u128(&mut self, v: u128) {
        self.code.extend_from_slice(&v.to_le_bytes());
    }

    #[inline]
    fn emit_i128(&mut self, v: i128) {
        self.code.extend_from_slice(&v.to_le_bytes());
    }

    #[inline]
    fn emit_bytes(&mut self, v: &[u8]) {
        self.code.extend_from_slice(v);
    }

    #[inline]
    fn emit_type(&mut self, ty: TypeId) {
        debug_assert!(ty.is_valid());
        self.emit_u32(ty.as_unsigned());
    }

    #[inline]
    fn emit_reg(&mut self, r: RegId) {
        debug_assert!(r.is_valid());
        self.emit_u32(r.as_unsigned());
    }

    /// Emit a label reference as a u32 placeholder, recording it for fixup.
    fn emit_label_ref(&mut self, label: LabelId, span: Option<Span>) {
        debug_assert!(label.is_valid());
        let off = self.code.len();
        self.emit_u32(0); // placeholder, filled by fixup()
        self.pending_patches.push((off, (label, span)));
    }

    // =========================================================================
    // MARK: Instruction shape helpers
    // =========================================================================

    /// op TypeId dst:Reg lhs:Reg rhs:Reg
    fn binop(
        &mut self,
        op: Op,
        span: Option<Span>,
        ty: TypeId,
        dst: RegId,
        lhs: RegId,
        rhs: RegId,
    ) {
        self.emit_op(op, span);
        self.emit_type(ty);
        self.emit_reg(dst);
        self.emit_reg(lhs);
        self.emit_reg(rhs);
    }

    /// op TypeId dst:Reg src:Reg
    fn unop(&mut self, op: Op, span: Option<Span>, ty: TypeId, dst: RegId, src: RegId) {
        self.emit_op(op, span);
        self.emit_type(ty);
        self.emit_reg(dst);
        self.emit_reg(src);
    }

    /// op src_TypeId dst:Reg lhs:Reg rhs:Reg
    /// Comparisons use src_TypeId (operand type); result type is inferred as bool<N>.
    fn cmpop(
        &mut self,
        op: Op,
        span: Option<Span>,
        src_ty: TypeId,
        dst: RegId,
        lhs: RegId,
        rhs: RegId,
    ) {
        self.binop(op, span, src_ty, dst, lhs, rhs);
    }

    /// op dst_TypeId dst:Reg src_TypeId src:Reg
    fn conv2(
        &mut self,
        op: Op,
        span: Option<Span>,
        dst_ty: TypeId,
        dst: RegId,
        src_ty: TypeId,
        src: RegId,
    ) {
        self.emit_op(op, span);
        self.emit_type(dst_ty);
        self.emit_reg(dst);
        self.emit_type(src_ty);
        self.emit_reg(src);
    }

    /// op TypeId dst:Reg ov:Reg lhs:Reg rhs:Reg
    /// Overflow-checked arithmetic: writes result to dst and bool<N> flag to ov.
    fn ovop(
        &mut self,
        op: Op,
        span: Option<Span>,
        ty: TypeId,
        dst: RegId,
        ov: RegId,
        lhs: RegId,
        rhs: RegId,
    ) {
        self.emit_op(op, span);
        self.emit_type(ty);
        self.emit_reg(dst);
        self.emit_reg(ov);
        self.emit_reg(lhs);
        self.emit_reg(rhs);
    }

    // =========================================================================
    // MARK: Constants
    // =========================================================================

    pub fn const_int(&mut self, span: Option<Span>, ty: TypeId, dst: RegId, value: i128) {
        self.emit_op(Op::ConstInt, span);
        self.emit_type(ty);
        self.emit_reg(dst);
        self.emit_i128(value);
    }

    pub fn const_float(&mut self, span: Option<Span>, ty: TypeId, dst: RegId, value: f64) {
        self.emit_op(Op::ConstFloat, span);
        self.emit_type(ty);
        self.emit_reg(dst);
        self.emit_u64(value.to_bits());
    }

    pub fn const_bool(&mut self, span: Option<Span>, ty: TypeId, dst: RegId, value: bool) {
        self.emit_op(Op::ConstBool, span);
        self.emit_type(ty);
        self.emit_reg(dst);
        self.emit_u8(value as u8);
    }

    pub fn const_char(&mut self, span: Option<Span>, ty: TypeId, dst: RegId, value: char) {
        self.emit_op(Op::ConstChar, span);
        self.emit_type(ty);
        self.emit_reg(dst);
        self.emit_u32(value as u32);
    }

    pub fn undef(&mut self, span: Option<Span>, ty: TypeId, dst: RegId) {
        self.emit_op(Op::Undef, span);
        self.emit_type(ty);
        self.emit_reg(dst);
    }

    pub fn const_data(&mut self, span: Option<Span>, ty: TypeId, dst: RegId, data_id: DataId) {
        self.emit_op(Op::ConstData, span);
        self.emit_type(ty);
        self.emit_reg(dst);
        debug_assert!(data_id.is_valid());
        self.emit_u32(data_id.as_unsigned());
    }

    /// Emit a typed null pointer constant. `ty` must be a pointer type.
    pub fn const_null(&mut self, span: Option<Span>, ty: TypeId, dst: RegId) {
        self.emit_op(Op::ConstNull, span);
        self.emit_type(ty);
        self.emit_reg(dst);
    }

    /// Load the address of a VM function as a callable function pointer.
    pub fn func_addr(&mut self, span: Option<Span>, dst: RegId, fn_id: FunctionId) {
        debug_assert!(fn_id.is_valid());
        self.emit_op(Op::FuncAddr, span);
        self.emit_reg(dst);
        self.emit_u32(fn_id.as_unsigned());
    }

    /// Load the address of a native symbol from the extern symbol table.
    pub fn native_addr(&mut self, span: Option<Span>, dst: RegId, is_static: bool, symbol_id: u32) {
        self.emit_op(Op::NativeAddr, span);
        self.emit_reg(dst);
        self.emit_u8(is_static as u8);
        self.emit_u32(symbol_id);
    }

    /// Load simd bytes
    pub fn const_inline_data(
        &mut self,
        span: Option<Span>,
        ty: TypeId,
        dst: RegId,
        bytes: [u8; native::ALIGN],
    ) {
        self.emit_op(Op::ConstInlineData, span);
        self.emit_type(ty);
        self.emit_reg(dst);
        self.emit_bytes(&bytes);
    }

    // =========================================================================
    // MARK: Integer arithmetic
    // =========================================================================

    pub fn add(&mut self, span: Option<Span>, ty: TypeId, dst: RegId, lhs: RegId, rhs: RegId) {
        self.binop(Op::Add, span, ty, dst, lhs, rhs);
    }
    pub fn sub(&mut self, span: Option<Span>, ty: TypeId, dst: RegId, lhs: RegId, rhs: RegId) {
        self.binop(Op::Sub, span, ty, dst, lhs, rhs);
    }
    pub fn mul(&mut self, span: Option<Span>, ty: TypeId, dst: RegId, lhs: RegId, rhs: RegId) {
        self.binop(Op::Mul, span, ty, dst, lhs, rhs);
    }
    pub fn sdiv(&mut self, span: Option<Span>, ty: TypeId, dst: RegId, lhs: RegId, rhs: RegId) {
        self.binop(Op::SDiv, span, ty, dst, lhs, rhs);
    }
    pub fn udiv(&mut self, span: Option<Span>, ty: TypeId, dst: RegId, lhs: RegId, rhs: RegId) {
        self.binop(Op::UDiv, span, ty, dst, lhs, rhs);
    }
    pub fn srem(&mut self, span: Option<Span>, ty: TypeId, dst: RegId, lhs: RegId, rhs: RegId) {
        self.binop(Op::SRem, span, ty, dst, lhs, rhs);
    }
    pub fn urem(&mut self, span: Option<Span>, ty: TypeId, dst: RegId, lhs: RegId, rhs: RegId) {
        self.binop(Op::URem, span, ty, dst, lhs, rhs);
    }
    pub fn shl(&mut self, span: Option<Span>, ty: TypeId, dst: RegId, lhs: RegId, rhs: RegId) {
        self.binop(Op::Shl, span, ty, dst, lhs, rhs);
    }
    pub fn lshr(&mut self, span: Option<Span>, ty: TypeId, dst: RegId, lhs: RegId, rhs: RegId) {
        self.binop(Op::LShr, span, ty, dst, lhs, rhs);
    }
    pub fn ashr(&mut self, span: Option<Span>, ty: TypeId, dst: RegId, lhs: RegId, rhs: RegId) {
        self.binop(Op::AShr, span, ty, dst, lhs, rhs);
    }
    pub fn and(&mut self, span: Option<Span>, ty: TypeId, dst: RegId, lhs: RegId, rhs: RegId) {
        self.binop(Op::And, span, ty, dst, lhs, rhs);
    }
    pub fn or(&mut self, span: Option<Span>, ty: TypeId, dst: RegId, lhs: RegId, rhs: RegId) {
        self.binop(Op::Or, span, ty, dst, lhs, rhs);
    }
    pub fn xor(&mut self, span: Option<Span>, ty: TypeId, dst: RegId, lhs: RegId, rhs: RegId) {
        self.binop(Op::Xor, span, ty, dst, lhs, rhs);
    }
    pub fn rol(&mut self, span: Option<Span>, ty: TypeId, dst: RegId, lhs: RegId, rhs: RegId) {
        self.binop(Op::Rol, span, ty, dst, lhs, rhs);
    }
    pub fn ror(&mut self, span: Option<Span>, ty: TypeId, dst: RegId, lhs: RegId, rhs: RegId) {
        self.binop(Op::Ror, span, ty, dst, lhs, rhs);
    }
    pub fn smin(&mut self, span: Option<Span>, ty: TypeId, dst: RegId, lhs: RegId, rhs: RegId) {
        self.binop(Op::SMin, span, ty, dst, lhs, rhs);
    }
    pub fn smax(&mut self, span: Option<Span>, ty: TypeId, dst: RegId, lhs: RegId, rhs: RegId) {
        self.binop(Op::SMax, span, ty, dst, lhs, rhs);
    }
    pub fn umin(&mut self, span: Option<Span>, ty: TypeId, dst: RegId, lhs: RegId, rhs: RegId) {
        self.binop(Op::UMin, span, ty, dst, lhs, rhs);
    }
    pub fn umax(&mut self, span: Option<Span>, ty: TypeId, dst: RegId, lhs: RegId, rhs: RegId) {
        self.binop(Op::UMax, span, ty, dst, lhs, rhs);
    }

    pub fn neg(&mut self, span: Option<Span>, ty: TypeId, dst: RegId, src: RegId) {
        self.unop(Op::Neg, span, ty, dst, src);
    }
    pub fn not(&mut self, span: Option<Span>, ty: TypeId, dst: RegId, src: RegId) {
        self.unop(Op::Not, span, ty, dst, src);
    }
    pub fn clz(&mut self, span: Option<Span>, ty: TypeId, dst: RegId, src: RegId) {
        self.unop(Op::Clz, span, ty, dst, src);
    }
    pub fn ctz(&mut self, span: Option<Span>, ty: TypeId, dst: RegId, src: RegId) {
        self.unop(Op::Ctz, span, ty, dst, src);
    }
    pub fn popcnt(&mut self, span: Option<Span>, ty: TypeId, dst: RegId, src: RegId) {
        self.unop(Op::Popcnt, span, ty, dst, src);
    }
    pub fn bswap(&mut self, span: Option<Span>, ty: TypeId, dst: RegId, src: RegId) {
        self.unop(Op::BSwap, span, ty, dst, src);
    }
    pub fn absi(&mut self, span: Option<Span>, ty: TypeId, dst: RegId, src: RegId) {
        self.unop(Op::AbsI, span, ty, dst, src);
    }

    // Saturating arithmetic
    pub fn sadd_sat(&mut self, span: Option<Span>, ty: TypeId, dst: RegId, lhs: RegId, rhs: RegId) {
        self.binop(Op::SAddSat, span, ty, dst, lhs, rhs);
    }
    pub fn uadd_sat(&mut self, span: Option<Span>, ty: TypeId, dst: RegId, lhs: RegId, rhs: RegId) {
        self.binop(Op::UAddSat, span, ty, dst, lhs, rhs);
    }
    pub fn ssub_sat(&mut self, span: Option<Span>, ty: TypeId, dst: RegId, lhs: RegId, rhs: RegId) {
        self.binop(Op::SSubSat, span, ty, dst, lhs, rhs);
    }
    pub fn usub_sat(&mut self, span: Option<Span>, ty: TypeId, dst: RegId, lhs: RegId, rhs: RegId) {
        self.binop(Op::USubSat, span, ty, dst, lhs, rhs);
    }

    // Overflow-checked arithmetic — `ov` receives a bool<N> per-lane overflow mask.
    pub fn sadd_ov(
        &mut self,
        span: Option<Span>,
        ty: TypeId,
        dst: RegId,
        ov: RegId,
        lhs: RegId,
        rhs: RegId,
    ) {
        self.ovop(Op::SAddOv, span, ty, dst, ov, lhs, rhs);
    }
    pub fn uadd_ov(
        &mut self,
        span: Option<Span>,
        ty: TypeId,
        dst: RegId,
        ov: RegId,
        lhs: RegId,
        rhs: RegId,
    ) {
        self.ovop(Op::UAddOv, span, ty, dst, ov, lhs, rhs);
    }
    pub fn ssub_ov(
        &mut self,
        span: Option<Span>,
        ty: TypeId,
        dst: RegId,
        ov: RegId,
        lhs: RegId,
        rhs: RegId,
    ) {
        self.ovop(Op::SSubOv, span, ty, dst, ov, lhs, rhs);
    }
    pub fn usub_ov(
        &mut self,
        span: Option<Span>,
        ty: TypeId,
        dst: RegId,
        ov: RegId,
        lhs: RegId,
        rhs: RegId,
    ) {
        self.ovop(Op::USubOv, span, ty, dst, ov, lhs, rhs);
    }
    pub fn smul_ov(
        &mut self,
        span: Option<Span>,
        ty: TypeId,
        dst: RegId,
        ov: RegId,
        lhs: RegId,
        rhs: RegId,
    ) {
        self.ovop(Op::SMulOv, span, ty, dst, ov, lhs, rhs);
    }
    pub fn umul_ov(
        &mut self,
        span: Option<Span>,
        ty: TypeId,
        dst: RegId,
        ov: RegId,
        lhs: RegId,
        rhs: RegId,
    ) {
        self.ovop(Op::UMulOv, span, ty, dst, ov, lhs, rhs);
    }

    pub fn uadd_carry(
        &mut self,
        span: Option<Span>,
        ty: TypeId,
        dst: RegId,
        cout: RegId,
        lhs: RegId,
        rhs: RegId,
        cin: RegId,
    ) {
        self.emit_op(Op::UAddCarry, span);
        self.emit_type(ty);
        self.emit_reg(dst);
        self.emit_reg(cout);
        self.emit_reg(lhs);
        self.emit_reg(rhs);
        self.emit_reg(cin);
    }

    pub fn usub_borrow(
        &mut self,
        span: Option<Span>,
        ty: TypeId,
        dst: RegId,
        cout: RegId,
        lhs: RegId,
        rhs: RegId,
        cin: RegId,
    ) {
        self.emit_op(Op::USubBorrow, span);
        self.emit_type(ty);
        self.emit_reg(dst);
        self.emit_reg(cout);
        self.emit_reg(lhs);
        self.emit_reg(rhs);
        self.emit_reg(cin);
    }

    // =========================================================================
    // MARK: Float arithmetic
    // =========================================================================

    pub fn fadd(&mut self, span: Option<Span>, ty: TypeId, dst: RegId, lhs: RegId, rhs: RegId) {
        self.binop(Op::FAdd, span, ty, dst, lhs, rhs);
    }
    pub fn fsub(&mut self, span: Option<Span>, ty: TypeId, dst: RegId, lhs: RegId, rhs: RegId) {
        self.binop(Op::FSub, span, ty, dst, lhs, rhs);
    }
    pub fn fmul(&mut self, span: Option<Span>, ty: TypeId, dst: RegId, lhs: RegId, rhs: RegId) {
        self.binop(Op::FMul, span, ty, dst, lhs, rhs);
    }
    pub fn fdiv(&mut self, span: Option<Span>, ty: TypeId, dst: RegId, lhs: RegId, rhs: RegId) {
        self.binop(Op::FDiv, span, ty, dst, lhs, rhs);
    }
    pub fn frem(&mut self, span: Option<Span>, ty: TypeId, dst: RegId, lhs: RegId, rhs: RegId) {
        self.binop(Op::FRem, span, ty, dst, lhs, rhs);
    }
    pub fn fmin(&mut self, span: Option<Span>, ty: TypeId, dst: RegId, lhs: RegId, rhs: RegId) {
        self.binop(Op::FMin, span, ty, dst, lhs, rhs);
    }
    pub fn fmax(&mut self, span: Option<Span>, ty: TypeId, dst: RegId, lhs: RegId, rhs: RegId) {
        self.binop(Op::FMax, span, ty, dst, lhs, rhs);
    }
    pub fn fcopysign(
        &mut self,
        span: Option<Span>,
        ty: TypeId,
        dst: RegId,
        mag: RegId,
        sign: RegId,
    ) {
        self.binop(Op::FCopySign, span, ty, dst, mag, sign);
    }

    pub fn fneg(&mut self, span: Option<Span>, ty: TypeId, dst: RegId, src: RegId) {
        self.unop(Op::FNeg, span, ty, dst, src);
    }
    pub fn fabs(&mut self, span: Option<Span>, ty: TypeId, dst: RegId, src: RegId) {
        self.unop(Op::FAbs, span, ty, dst, src);
    }
    pub fn fsqrt(&mut self, span: Option<Span>, ty: TypeId, dst: RegId, src: RegId) {
        self.unop(Op::FSqrt, span, ty, dst, src);
    }
    pub fn ffloor(&mut self, span: Option<Span>, ty: TypeId, dst: RegId, src: RegId) {
        self.unop(Op::FFloor, span, ty, dst, src);
    }
    pub fn fceil(&mut self, span: Option<Span>, ty: TypeId, dst: RegId, src: RegId) {
        self.unop(Op::FCeil, span, ty, dst, src);
    }
    pub fn ftrunc(&mut self, span: Option<Span>, ty: TypeId, dst: RegId, src: RegId) {
        self.unop(Op::FTrunc, span, ty, dst, src);
    }
    pub fn fround(&mut self, span: Option<Span>, ty: TypeId, dst: RegId, src: RegId) {
        self.unop(Op::FRound, span, ty, dst, src);
    }

    pub fn fma(
        &mut self,
        span: Option<Span>,
        ty: TypeId,
        dst: RegId,
        a: RegId,
        b: RegId,
        c: RegId,
    ) {
        self.emit_op(Op::Fma, span);
        self.emit_type(ty);
        self.emit_reg(dst);
        self.emit_reg(a);
        self.emit_reg(b);
        self.emit_reg(c);
    }

    // =========================================================================
    // MARK: Comparisons
    // =========================================================================

    pub fn cmp_eq(
        &mut self,
        span: Option<Span>,
        src_ty: TypeId,
        dst: RegId,
        lhs: RegId,
        rhs: RegId,
    ) {
        self.cmpop(Op::CmpEq, span, src_ty, dst, lhs, rhs);
    }
    pub fn cmp_ne(
        &mut self,
        span: Option<Span>,
        src_ty: TypeId,
        dst: RegId,
        lhs: RegId,
        rhs: RegId,
    ) {
        self.cmpop(Op::CmpNe, span, src_ty, dst, lhs, rhs);
    }
    pub fn cmp_slt(
        &mut self,
        span: Option<Span>,
        src_ty: TypeId,
        dst: RegId,
        lhs: RegId,
        rhs: RegId,
    ) {
        self.cmpop(Op::CmpSLt, span, src_ty, dst, lhs, rhs);
    }
    pub fn cmp_sle(
        &mut self,
        span: Option<Span>,
        src_ty: TypeId,
        dst: RegId,
        lhs: RegId,
        rhs: RegId,
    ) {
        self.cmpop(Op::CmpSLe, span, src_ty, dst, lhs, rhs);
    }
    pub fn cmp_sgt(
        &mut self,
        span: Option<Span>,
        src_ty: TypeId,
        dst: RegId,
        lhs: RegId,
        rhs: RegId,
    ) {
        self.cmpop(Op::CmpSGt, span, src_ty, dst, lhs, rhs);
    }
    pub fn cmp_sge(
        &mut self,
        span: Option<Span>,
        src_ty: TypeId,
        dst: RegId,
        lhs: RegId,
        rhs: RegId,
    ) {
        self.cmpop(Op::CmpSGe, span, src_ty, dst, lhs, rhs);
    }
    pub fn cmp_ult(
        &mut self,
        span: Option<Span>,
        src_ty: TypeId,
        dst: RegId,
        lhs: RegId,
        rhs: RegId,
    ) {
        self.cmpop(Op::CmpULt, span, src_ty, dst, lhs, rhs);
    }
    pub fn cmp_ule(
        &mut self,
        span: Option<Span>,
        src_ty: TypeId,
        dst: RegId,
        lhs: RegId,
        rhs: RegId,
    ) {
        self.cmpop(Op::CmpULe, span, src_ty, dst, lhs, rhs);
    }
    pub fn cmp_ugt(
        &mut self,
        span: Option<Span>,
        src_ty: TypeId,
        dst: RegId,
        lhs: RegId,
        rhs: RegId,
    ) {
        self.cmpop(Op::CmpUGt, span, src_ty, dst, lhs, rhs);
    }
    pub fn cmp_uge(
        &mut self,
        span: Option<Span>,
        src_ty: TypeId,
        dst: RegId,
        lhs: RegId,
        rhs: RegId,
    ) {
        self.cmpop(Op::CmpUGe, span, src_ty, dst, lhs, rhs);
    }

    pub fn fcmp_oeq(
        &mut self,
        span: Option<Span>,
        src_ty: TypeId,
        dst: RegId,
        lhs: RegId,
        rhs: RegId,
    ) {
        self.cmpop(Op::FCmpOEq, span, src_ty, dst, lhs, rhs);
    }
    pub fn fcmp_one(
        &mut self,
        span: Option<Span>,
        src_ty: TypeId,
        dst: RegId,
        lhs: RegId,
        rhs: RegId,
    ) {
        self.cmpop(Op::FCmpONe, span, src_ty, dst, lhs, rhs);
    }
    pub fn fcmp_olt(
        &mut self,
        span: Option<Span>,
        src_ty: TypeId,
        dst: RegId,
        lhs: RegId,
        rhs: RegId,
    ) {
        self.cmpop(Op::FCmpOLt, span, src_ty, dst, lhs, rhs);
    }
    pub fn fcmp_ole(
        &mut self,
        span: Option<Span>,
        src_ty: TypeId,
        dst: RegId,
        lhs: RegId,
        rhs: RegId,
    ) {
        self.cmpop(Op::FCmpOLe, span, src_ty, dst, lhs, rhs);
    }
    pub fn fcmp_ogt(
        &mut self,
        span: Option<Span>,
        src_ty: TypeId,
        dst: RegId,
        lhs: RegId,
        rhs: RegId,
    ) {
        self.cmpop(Op::FCmpOGt, span, src_ty, dst, lhs, rhs);
    }
    pub fn fcmp_oge(
        &mut self,
        span: Option<Span>,
        src_ty: TypeId,
        dst: RegId,
        lhs: RegId,
        rhs: RegId,
    ) {
        self.cmpop(Op::FCmpOGe, span, src_ty, dst, lhs, rhs);
    }
    pub fn fcmp_ueq(
        &mut self,
        span: Option<Span>,
        src_ty: TypeId,
        dst: RegId,
        lhs: RegId,
        rhs: RegId,
    ) {
        self.cmpop(Op::FCmpUEq, span, src_ty, dst, lhs, rhs);
    }
    pub fn fcmp_une(
        &mut self,
        span: Option<Span>,
        src_ty: TypeId,
        dst: RegId,
        lhs: RegId,
        rhs: RegId,
    ) {
        self.cmpop(Op::FCmpUNe, span, src_ty, dst, lhs, rhs);
    }
    pub fn fcmp_ult(
        &mut self,
        span: Option<Span>,
        src_ty: TypeId,
        dst: RegId,
        lhs: RegId,
        rhs: RegId,
    ) {
        self.cmpop(Op::FCmpULt, span, src_ty, dst, lhs, rhs);
    }
    pub fn fcmp_ule(
        &mut self,
        span: Option<Span>,
        src_ty: TypeId,
        dst: RegId,
        lhs: RegId,
        rhs: RegId,
    ) {
        self.cmpop(Op::FCmpULe, span, src_ty, dst, lhs, rhs);
    }
    pub fn fcmp_ugt(
        &mut self,
        span: Option<Span>,
        src_ty: TypeId,
        dst: RegId,
        lhs: RegId,
        rhs: RegId,
    ) {
        self.cmpop(Op::FCmpUGt, span, src_ty, dst, lhs, rhs);
    }
    pub fn fcmp_uge(
        &mut self,
        span: Option<Span>,
        src_ty: TypeId,
        dst: RegId,
        lhs: RegId,
        rhs: RegId,
    ) {
        self.cmpop(Op::FCmpUGe, span, src_ty, dst, lhs, rhs);
    }

    /// Shared body for FIsNan / FIsInf / FIsFinite — op src_TypeId dst:Reg src:Reg
    fn ftest(&mut self, op: Op, span: Option<Span>, src_ty: TypeId, dst: RegId, src: RegId) {
        self.emit_op(op, span);
        self.emit_type(src_ty);
        self.emit_reg(dst);
        self.emit_reg(src);
    }
    pub fn fis_nan(&mut self, span: Option<Span>, src_ty: TypeId, dst: RegId, src: RegId) {
        self.ftest(Op::FIsNan, span, src_ty, dst, src);
    }
    pub fn fis_inf(&mut self, span: Option<Span>, src_ty: TypeId, dst: RegId, src: RegId) {
        self.ftest(Op::FIsInf, span, src_ty, dst, src);
    }
    pub fn fis_finite(&mut self, span: Option<Span>, src_ty: TypeId, dst: RegId, src: RegId) {
        self.ftest(Op::FIsFinite, span, src_ty, dst, src);
    }

    // =========================================================================
    // MARK: Type conversions
    // =========================================================================

    pub fn zext(
        &mut self,
        span: Option<Span>,
        dst_ty: TypeId,
        dst: RegId,
        src_ty: TypeId,
        src: RegId,
    ) {
        self.conv2(Op::ZExt, span, dst_ty, dst, src_ty, src);
    }
    pub fn sext(
        &mut self,
        span: Option<Span>,
        dst_ty: TypeId,
        dst: RegId,
        src_ty: TypeId,
        src: RegId,
    ) {
        self.conv2(Op::SExt, span, dst_ty, dst, src_ty, src);
    }
    pub fn trunc_int(
        &mut self,
        span: Option<Span>,
        dst_ty: TypeId,
        dst: RegId,
        src_ty: TypeId,
        src: RegId,
    ) {
        self.conv2(Op::Trunc, span, dst_ty, dst, src_ty, src);
    }
    pub fn si_to_fp(
        &mut self,
        span: Option<Span>,
        dst_ty: TypeId,
        dst: RegId,
        src_ty: TypeId,
        src: RegId,
    ) {
        self.conv2(Op::SIToFP, span, dst_ty, dst, src_ty, src);
    }
    pub fn ui_to_fp(
        &mut self,
        span: Option<Span>,
        dst_ty: TypeId,
        dst: RegId,
        src_ty: TypeId,
        src: RegId,
    ) {
        self.conv2(Op::UIToFP, span, dst_ty, dst, src_ty, src);
    }
    pub fn fp_to_si(
        &mut self,
        span: Option<Span>,
        dst_ty: TypeId,
        dst: RegId,
        src_ty: TypeId,
        src: RegId,
    ) {
        self.conv2(Op::FPToSI, span, dst_ty, dst, src_ty, src);
    }
    pub fn fp_to_ui(
        &mut self,
        span: Option<Span>,
        dst_ty: TypeId,
        dst: RegId,
        src_ty: TypeId,
        src: RegId,
    ) {
        self.conv2(Op::FPToUI, span, dst_ty, dst, src_ty, src);
    }
    pub fn fp_ext(
        &mut self,
        span: Option<Span>,
        dst_ty: TypeId,
        dst: RegId,
        src_ty: TypeId,
        src: RegId,
    ) {
        self.conv2(Op::FPExt, span, dst_ty, dst, src_ty, src);
    }
    pub fn fp_trunc(
        &mut self,
        span: Option<Span>,
        dst_ty: TypeId,
        dst: RegId,
        src_ty: TypeId,
        src: RegId,
    ) {
        self.conv2(Op::FPTrunc, span, dst_ty, dst, src_ty, src);
    }
    pub fn bitcast(
        &mut self,
        span: Option<Span>,
        dst_ty: TypeId,
        dst: RegId,
        src_ty: TypeId,
        src: RegId,
    ) {
        self.conv2(Op::Bitcast, span, dst_ty, dst, src_ty, src);
    }
    pub fn ptr_to_int(
        &mut self,
        span: Option<Span>,
        dst_ty: TypeId,
        dst: RegId,
        src_ty: TypeId,
        src: RegId,
    ) {
        self.conv2(Op::PtrToInt, span, dst_ty, dst, src_ty, src);
    }
    pub fn int_to_ptr(
        &mut self,
        span: Option<Span>,
        dst_ty: TypeId,
        dst: RegId,
        src_ty: TypeId,
        src: RegId,
    ) {
        self.conv2(Op::IntToPtr, span, dst_ty, dst, src_ty, src);
    }

    /// Test whether a vec<1, ptr> is null. Result is bool<1>.
    pub fn is_null(&mut self, span: Option<Span>, dst: RegId, ptr: RegId) {
        self.emit_op(Op::IsNull, span);
        self.emit_reg(dst);
        self.emit_reg(ptr);
    }

    // =========================================================================
    // MARK: Vector / lane ops
    // =========================================================================

    pub fn extract_lane(
        &mut self,
        span: Option<Span>,
        dst_ty: TypeId,
        dst: RegId,
        src: RegId,
        lane: u32,
    ) {
        self.emit_op(Op::ExtractLane, span);
        self.emit_type(dst_ty);
        self.emit_reg(dst);
        self.emit_reg(src);
        self.emit_u32(lane);
    }

    pub fn insert_lane(
        &mut self,
        span: Option<Span>,
        dst_ty: TypeId,
        dst: RegId,
        vec: RegId,
        scalar: RegId,
        lane: u32,
    ) {
        self.emit_op(Op::InsertLane, span);
        self.emit_type(dst_ty);
        self.emit_reg(dst);
        self.emit_reg(vec);
        self.emit_reg(scalar);
        self.emit_u32(lane);
    }

    /// Splat: broadcast a vec<1> to vec<N>. dst_ty encodes the target lane count.
    pub fn splat(&mut self, span: Option<Span>, dst_ty: TypeId, dst: RegId, src: RegId) {
        self.emit_op(Op::Splat, span);
        self.emit_type(dst_ty);
        self.emit_reg(dst);
        self.emit_reg(src);
    }

    pub fn shuffle(
        &mut self,
        span: Option<Span>,
        dst_ty: TypeId,
        dst: RegId,
        src: RegId,
        idx: RegId,
    ) {
        self.emit_op(Op::Shuffle, span);
        self.emit_type(dst_ty);
        self.emit_reg(dst);
        self.emit_reg(src);
        self.emit_reg(idx);
    }

    pub fn select(
        &mut self,
        span: Option<Span>,
        ty: TypeId,
        dst: RegId,
        cond: RegId,
        a: RegId,
        b: RegId,
    ) {
        self.emit_op(Op::Select, span);
        self.emit_type(ty);
        self.emit_reg(dst);
        self.emit_reg(cond);
        self.emit_reg(a);
        self.emit_reg(b);
    }

    pub fn reduce_add(&mut self, span: Option<Span>, dst_ty: TypeId, dst: RegId, src: RegId) {
        self.unop(Op::ReduceAdd, span, dst_ty, dst, src);
    }
    pub fn reduce_mul(&mut self, span: Option<Span>, dst_ty: TypeId, dst: RegId, src: RegId) {
        self.unop(Op::ReduceMul, span, dst_ty, dst, src);
    }
    pub fn reduce_and(&mut self, span: Option<Span>, dst_ty: TypeId, dst: RegId, src: RegId) {
        self.unop(Op::ReduceAnd, span, dst_ty, dst, src);
    }
    pub fn reduce_or(&mut self, span: Option<Span>, dst_ty: TypeId, dst: RegId, src: RegId) {
        self.unop(Op::ReduceOr, span, dst_ty, dst, src);
    }
    pub fn reduce_xor(&mut self, span: Option<Span>, dst_ty: TypeId, dst: RegId, src: RegId) {
        self.unop(Op::ReduceXor, span, dst_ty, dst, src);
    }
    pub fn reduce_min(&mut self, span: Option<Span>, dst_ty: TypeId, dst: RegId, src: RegId) {
        self.unop(Op::ReduceMin, span, dst_ty, dst, src);
    }
    pub fn reduce_max(&mut self, span: Option<Span>, dst_ty: TypeId, dst: RegId, src: RegId) {
        self.unop(Op::ReduceMax, span, dst_ty, dst, src);
    }

    /// Reduce bool<N> → bool<1>: true iff all lanes are true. Identity on bool<1>.
    pub fn all_true(&mut self, span: Option<Span>, dst: RegId, src: RegId, lane: u32) {
        self.emit_op(Op::AllTrue, span);
        self.emit_reg(dst);
        self.emit_reg(src);
        self.emit_u32(lane);
    }

    /// Reduce bool<N> → bool<1>: true iff any lane is true. Identity on bool<1>.
    pub fn any_true(&mut self, span: Option<Span>, dst: RegId, src: RegId, lane: u32) {
        self.emit_op(Op::AnyTrue, span);
        self.emit_reg(dst);
        self.emit_reg(src);
        self.emit_u32(lane);
    }

    /// Signed-saturating narrowing concat: two vec<N, wide> → one vec<2N, narrow>.
    pub fn narrow_sat(
        &mut self,
        span: Option<Span>,
        dst_ty: TypeId,
        dst: RegId,
        lo: RegId,
        hi: RegId,
    ) {
        self.emit_op(Op::NarrowSat, span);
        self.emit_type(dst_ty);
        self.emit_reg(dst);
        self.emit_reg(lo);
        self.emit_reg(hi);
    }

    /// Sign-extend the low N lanes of src vec<2N, narrow> → vec<N, wide>.
    pub fn widen_lo(
        &mut self,
        span: Option<Span>,
        dst_ty: TypeId,
        dst: RegId,
        src_ty: TypeId,
        src: RegId,
    ) {
        self.emit_op(Op::WidenLo, span);
        self.emit_type(dst_ty);
        self.emit_reg(dst);
        self.emit_type(src_ty);
        self.emit_reg(src);
    }

    /// Sign-extend the high N lanes of src vec<2N, narrow> → vec<N, wide>.
    pub fn widen_hi(
        &mut self,
        span: Option<Span>,
        dst_ty: TypeId,
        dst: RegId,
        src_ty: TypeId,
        src: RegId,
    ) {
        self.emit_op(Op::WidenHi, span);
        self.emit_type(dst_ty);
        self.emit_reg(dst);
        self.emit_type(src_ty);
        self.emit_reg(src);
    }

    // =========================================================================
    // MARK: Memory — allocators
    // =========================================================================

    /// Allocate a frame-scoped stack slot of `size` bytes aligned to `align`.
    /// Both `size` and `align` are runtime register values (vec<1, usize>).
    /// The pointer is invalidated when the function returns; never pass to HeapFree.
    pub fn alloc_stack(&mut self, span: Option<Span>, dst: RegId, size: u32, align: u32) {
        self.emit_op(Op::AllocStack, span);
        self.emit_reg(dst);
        self.emit_u32(size);
        self.emit_u32(align);
    }

    /// Allocate on the native heap. Returns null on failure — check with is_null or guard_alloc.
    pub fn heap_alloc(&mut self, span: Option<Span>, dst: RegId, size: RegId, align: RegId) {
        self.emit_op(Op::HeapAlloc, span);
        self.emit_reg(dst);
        self.emit_reg(size);
        self.emit_reg(align);
    }

    /// Resize a heap allocation. null ptr = fresh alloc; zero size = free.
    pub fn heap_realloc(
        &mut self,
        span: Option<Span>,
        dst: RegId,
        ptr: RegId,
        size: RegId,
        align: RegId,
    ) {
        self.emit_op(Op::HeapRealloc, span);
        self.emit_reg(dst);
        self.emit_reg(ptr);
        self.emit_reg(size);
        self.emit_reg(align);
    }

    /// Allocate `count` elements of `size` bytes each, zero-initialised.
    /// Traps SizeOverflow if count*size overflows usize.
    pub fn heap_alloc_zeroed(
        &mut self,
        span: Option<Span>,
        dst: RegId,
        count: RegId,
        size: RegId,
        align: RegId,
    ) {
        self.emit_op(Op::HeapAllocZeroed, span);
        self.emit_reg(dst);
        self.emit_reg(count);
        self.emit_reg(size);
        self.emit_reg(align);
    }

    /// Free a HeapAlloc pointer. Traps BadFree on wrong-origin pointers.
    pub fn heap_free(&mut self, span: Option<Span>, ptr: RegId) {
        self.emit_op(Op::HeapFree, span);
        self.emit_reg(ptr);
    }

    // =========================================================================
    // MARK: Memory — bounds check
    // =========================================================================

    /// Guard: traps OutOfBounds if [offset .. offset+access_size) falls outside
    /// [0 .. region_size). Insert immediately before the Load or Store it guards.
    pub fn bounds_check(
        &mut self,
        span: Option<Span>,
        ptr: RegId,
        region_size: RegId,
        offset: RegId,
        access_size: RegId,
    ) {
        self.emit_op(Op::BoundsCheck, span);
        self.emit_reg(ptr);
        self.emit_reg(region_size);
        self.emit_reg(offset);
        self.emit_reg(access_size);
    }

    // =========================================================================
    // MARK: Memory — load / store / pointer arithmetic
    // =========================================================================

    pub fn load(&mut self, span: Option<Span>, dst_ty: TypeId, dst: RegId, ptr: RegId) {
        self.emit_op(Op::Load, span);
        self.emit_type(dst_ty);
        self.emit_reg(dst);
        self.emit_reg(ptr);
    }

    pub fn store(&mut self, span: Option<Span>, val_ty: TypeId, ptr: RegId, val: RegId) {
        self.emit_op(Op::Store, span);
        self.emit_type(val_ty);
        self.emit_reg(ptr);
        self.emit_reg(val);
    }

    pub fn load_off(
        &mut self,
        span: Option<Span>,
        dst_ty: TypeId,
        dst: RegId,
        ptr: RegId,
        offset: i32,
    ) {
        self.emit_op(Op::LoadOff, span);
        self.emit_type(dst_ty);
        self.emit_reg(dst);
        self.emit_reg(ptr);
        self.emit_i32(offset);
    }

    pub fn store_off(
        &mut self,
        span: Option<Span>,
        val_ty: TypeId,
        ptr: RegId,
        offset: i32,
        val: RegId,
    ) {
        self.emit_op(Op::StoreOff, span);
        self.emit_type(val_ty);
        self.emit_reg(ptr);
        self.emit_i32(offset);
        self.emit_reg(val);
    }

    pub fn get_elem_ptr(
        &mut self,
        span: Option<Span>,
        dst_ty: TypeId,
        dst: RegId,
        ptr: RegId,
        offset: RegId,
    ) {
        self.emit_op(Op::GetElemPtr, span);
        self.emit_type(dst_ty);
        self.emit_reg(dst);
        self.emit_reg(ptr);
        self.emit_reg(offset);
    }

    pub fn mem_zero(&mut self, span: Option<Span>, ptr: RegId, size: RegId) {
        self.emit_op(Op::MemZero, span);
        self.emit_reg(ptr);
        self.emit_reg(size);
    }

    pub fn mem_copy(&mut self, span: Option<Span>, dst_ptr: RegId, src_ptr: RegId, size: RegId) {
        self.emit_op(Op::MemCopy, span);
        self.emit_reg(dst_ptr);
        self.emit_reg(src_ptr);
        self.emit_reg(size);
    }

    pub fn mem_set(&mut self, span: Option<Span>, ptr: RegId, val: RegId, size: RegId) {
        self.emit_op(Op::MemSet, span);
        self.emit_reg(ptr);
        self.emit_reg(val);
        self.emit_reg(size);
    }

    pub fn mem_move(&mut self, span: Option<Span>, dst_ptr: RegId, src_ptr: RegId, size: RegId) {
        self.emit_op(Op::MemMove, span);
        self.emit_reg(dst_ptr);
        self.emit_reg(src_ptr);
        self.emit_reg(size);
    }

    // =========================================================================
    // MARK: Atomics
    // =========================================================================

    pub fn atomic_load(
        &mut self,
        span: Option<Span>,
        dst_ty: TypeId,
        dst: RegId,
        ptr: RegId,
        order: MemOrder,
    ) {
        self.emit_op(Op::AtomicLoad, span);
        self.emit_type(dst_ty);
        self.emit_reg(dst);
        self.emit_reg(ptr);
        self.emit_u8(order as u8);
    }

    pub fn atomic_store(
        &mut self,
        span: Option<Span>,
        val_ty: TypeId,
        ptr: RegId,
        val: RegId,
        order: MemOrder,
    ) {
        self.emit_op(Op::AtomicStore, span);
        self.emit_type(val_ty);
        self.emit_reg(ptr);
        self.emit_reg(val);
        self.emit_u8(order as u8);
    }

    /// Shared body for fetch-and-modify atomics (Add/Sub/And/Or/Xor/Swap).
    fn atomic_rmw(
        &mut self,
        op: Op,
        span: Option<Span>,
        ty: TypeId,
        dst: RegId,
        ptr: RegId,
        val: RegId,
        order: MemOrder,
    ) {
        self.emit_op(op, span);
        self.emit_type(ty);
        self.emit_reg(dst);
        self.emit_reg(ptr);
        self.emit_reg(val);
        self.emit_u8(order as u8);
    }

    pub fn atomic_add(
        &mut self,
        span: Option<Span>,
        ty: TypeId,
        dst: RegId,
        ptr: RegId,
        val: RegId,
        order: MemOrder,
    ) {
        self.atomic_rmw(Op::AtomicAdd, span, ty, dst, ptr, val, order);
    }
    pub fn atomic_sub(
        &mut self,
        span: Option<Span>,
        ty: TypeId,
        dst: RegId,
        ptr: RegId,
        val: RegId,
        order: MemOrder,
    ) {
        self.atomic_rmw(Op::AtomicSub, span, ty, dst, ptr, val, order);
    }
    pub fn atomic_and(
        &mut self,
        span: Option<Span>,
        ty: TypeId,
        dst: RegId,
        ptr: RegId,
        val: RegId,
        order: MemOrder,
    ) {
        self.atomic_rmw(Op::AtomicAnd, span, ty, dst, ptr, val, order);
    }
    pub fn atomic_or(
        &mut self,
        span: Option<Span>,
        ty: TypeId,
        dst: RegId,
        ptr: RegId,
        val: RegId,
        order: MemOrder,
    ) {
        self.atomic_rmw(Op::AtomicOr, span, ty, dst, ptr, val, order);
    }
    pub fn atomic_xor(
        &mut self,
        span: Option<Span>,
        ty: TypeId,
        dst: RegId,
        ptr: RegId,
        val: RegId,
        order: MemOrder,
    ) {
        self.atomic_rmw(Op::AtomicXor, span, ty, dst, ptr, val, order);
    }
    pub fn atomic_swap(
        &mut self,
        span: Option<Span>,
        ty: TypeId,
        dst: RegId,
        ptr: RegId,
        val: RegId,
        order: MemOrder,
    ) {
        self.atomic_rmw(Op::AtomicSwap, span, ty, dst, ptr, val, order);
    }

    /// Compare-and-swap. Writes old value to `dst` and bool<1> success flag to `ok`.
    pub fn atomic_cmp_xchg(
        &mut self,
        span: Option<Span>,
        ty: TypeId,
        dst: RegId,
        ok: RegId,
        ptr: RegId,
        expected: RegId,
        desired: RegId,
        succ_order: MemOrder,
        fail_order: MemOrder,
    ) {
        self.emit_op(Op::AtomicCmpXchg, span);
        self.emit_type(ty);
        self.emit_reg(dst);
        self.emit_reg(ok);
        self.emit_reg(ptr);
        self.emit_reg(expected);
        self.emit_reg(desired);
        self.emit_u8(succ_order as u8);
        self.emit_u8(fail_order as u8);
    }

    pub fn fence(&mut self, span: Option<Span>, order: MemOrder) {
        self.emit_op(Op::Fence, span);
        self.emit_u8(order as u8);
    }

    // =========================================================================
    // MARK: Control flow
    // =========================================================================

    pub fn jump(&mut self, span: Option<Span>, label: LabelId) {
        self.emit_op(Op::Jump, span);
        self.emit_label_ref(label, span);
    }

    /// cond must be bool<1>. Use all_true / any_true to reduce wider bool<N> first.
    pub fn branch(
        &mut self,
        span: Option<Span>,
        cond: RegId,
        then_label: (LabelId, Option<Span>),
        else_label: (LabelId, Option<Span>),
    ) {
        self.emit_op(Op::Branch, span);
        self.emit_reg(cond);
        self.emit_label_ref(then_label.0, then_label.1);
        self.emit_label_ref(else_label.0, else_label.1);
    }

    /// cond must be integer vec<1>. Branches on cond == 0.
    pub fn branch_zero(
        &mut self,
        span: Option<Span>,
        cond: RegId,
        zero_label: (LabelId, Option<Span>),
        nonzero_label: (LabelId, Option<Span>),
    ) {
        self.emit_op(Op::BranchZero, span);
        self.emit_reg(cond);
        self.emit_label_ref(zero_label.0, zero_label.1);
        self.emit_label_ref(nonzero_label.0, nonzero_label.1);
    }

    pub fn ret_void(&mut self, span: Option<Span>) {
        self.emit_op(Op::RetVoid, span);
    }

    pub fn ret(&mut self, span: Option<Span>, ty: TypeId, val: RegId) {
        self.emit_op(Op::Ret, span);
        self.emit_type(ty);
        self.emit_reg(val);
    }

    pub fn trap(&mut self, span: Option<Span>, reason: TrapCode) {
        self.emit_op(Op::Trap, span);
        self.emit_u8(reason as u8);
    }

    /// idx must be integer vec<1>. Jumps to targets[idx] or default if out-of-range.
    pub fn switch(
        &mut self,
        span: Option<Span>,
        idx: RegId,
        default: (LabelId, Option<Span>),
        targets: &[(LabelId, Option<Span>)],
    ) {
        self.emit_op(Op::Switch, span);
        self.emit_reg(idx);
        self.emit_label_ref(default.0, default.1);
        self.emit_u32(targets.len() as u32);
        for &(t, span) in targets {
            self.emit_label_ref(t, span);
        }
    }

    // =========================================================================
    // MARK: JIT guards / deoptimisation
    // =========================================================================

    /// Deopt if bool<1> cond is false. resume_pc is a bytecode byte offset.
    /// msg is a string table index for debug output (0 = no message).
    pub fn guard(&mut self, span: Option<Span>, cond: RegId, resume_pc: u32, msg: u32) {
        self.emit_op(Op::Guard, span);
        self.emit_reg(cond);
        self.emit_u32(resume_pc);
        self.emit_u32(msg);
    }

    /// Deopt if ptr is null.
    pub fn guard_non_null(&mut self, span: Option<Span>, ptr: RegId, resume_pc: u32) {
        self.emit_op(Op::GuardNonNull, span);
        self.emit_reg(ptr);
        self.emit_u32(resume_pc);
    }

    /// Deopt if val cannot be represented in ty without truncation.
    pub fn guard_in_range(&mut self, span: Option<Span>, ty: TypeId, val: RegId, resume_pc: u32) {
        self.emit_op(Op::GuardInRange, span);
        self.emit_type(ty);
        self.emit_reg(val);
        self.emit_u32(resume_pc);
    }

    /// Deopt / trap with AllocFailed if ptr is null. Convenience for post-HeapAlloc checks.
    pub fn guard_alloc(&mut self, span: Option<Span>, ptr: RegId, resume_pc: u32) {
        self.emit_op(Op::GuardAlloc, span);
        self.emit_reg(ptr);
        self.emit_u32(resume_pc);
    }

    /// Mark an OSR entry point. osr_id must be unique within the function.
    pub fn osr_entry(&mut self, span: Option<Span>, osr_id: u32) {
        self.emit_op(Op::OsrEntry, span);
        self.emit_u32(osr_id);
    }

    /// Hot loop back-edge hint. osr_id must match the OsrEntry at the loop top.
    pub fn loop_backedge(&mut self, span: Option<Span>, osr_id: u32) {
        self.emit_op(Op::LoopBackedge, span);
        self.emit_u32(osr_id);
    }

    // =========================================================================
    // MARK: Calls
    // =========================================================================

    pub fn call(
        &mut self,
        span: Option<Span>,
        dst_ty: TypeId,
        dst: RegId,
        fn_id: FunctionId,
        args: &[RegId],
    ) {
        debug_assert!(fn_id.is_valid());
        self.emit_op(Op::Call, span);
        self.emit_type(dst_ty);
        self.emit_reg(dst);
        self.emit_u32(fn_id.as_unsigned());
        self.emit_u16(args.len() as u16);
        for &a in args {
            self.emit_reg(a);
        }
    }

    pub fn call_indirect(
        &mut self,
        span: Option<Span>,
        dst_ty: TypeId,
        dst: RegId,
        fn_ptr: RegId,
        args: &[(TypeId, RegId)],
    ) {
        self.emit_op(Op::CallIndirect, span);
        self.emit_type(dst_ty);
        self.emit_reg(dst);
        self.emit_reg(fn_ptr);
        self.emit_u16(args.len() as u16);
        for &(t, a) in args {
            self.emit_type(t);
            self.emit_reg(a);
        }
    }

    /// Tail call. Must be in tail position. Reuses the current call frame.
    pub fn call_tail(&mut self, span: Option<Span>, fn_id: FunctionId, args: &[RegId]) {
        debug_assert!(fn_id.is_valid());
        self.emit_op(Op::CallTail, span);
        self.emit_u32(fn_id.as_unsigned());
        self.emit_u16(args.len() as u16);
        for &a in args {
            self.emit_reg(a);
        }
    }

    // FFI calls — all args and return value must be vec<1>.

    pub fn call_ffi(
        &mut self,
        span: Option<Span>,
        dst_ty: TypeId,
        dst: RegId,
        symbol_id: ExternId,
        cc: CallingConv,
        args: &[RegId],
    ) {
        self.emit_op(Op::CallFfi, span);
        self.emit_type(dst_ty);
        self.emit_reg(dst);
        self.emit_u32(symbol_id.as_unsigned());
        self.emit_u8(cc as u8);
        self.emit_u16(args.len() as u16);
        for &a in args {
            self.emit_reg(a);
        }
    }

    /// Variadic FFI call.
    /// `fixed_args` are the typed fixed parameters.
    /// `varargs` pairs each variadic argument with its explicit TypeId so the
    /// ABI layer can determine register vs. stack placement.
    pub fn call_ffi_varargs(
        &mut self,
        span: Option<Span>,
        dst_ty: TypeId,
        dst: RegId,
        symbol_id: ExternId,
        cc: CallingConv,
        fixed_args: &[RegId],
        varargs: &[(TypeId, RegId)],
    ) {
        self.emit_op(Op::CallFfiVarargs, span);
        self.emit_type(dst_ty);
        self.emit_reg(dst);
        self.emit_u32(symbol_id.as_unsigned());
        self.emit_u8(cc as u8);
        self.emit_u16(fixed_args.len() as u16);
        self.emit_u16(varargs.len() as u16);
        for &a in fixed_args {
            self.emit_reg(a);
        }
        for &(ty, a) in varargs {
            self.emit_type(ty);
            self.emit_reg(a);
        }
    }

    /// Create a native C-callable trampoline that re-enters the VM.
    /// Returns vec<1, ptr> pointing to the trampoline.
    pub fn make_callback(
        &mut self,
        span: Option<Span>,
        dst: RegId,
        fn_id: FunctionId,
        cc: CallingConv,
    ) {
        debug_assert!(fn_id.is_valid());
        self.emit_op(Op::MakeCallback, span);
        self.emit_reg(dst);
        self.emit_u32(fn_id.as_unsigned());
        self.emit_u8(cc as u8);
    }

    /// Release a trampoline created by make_callback.
    pub fn destroy_callback(&mut self, span: Option<Span>, cb_ptr: RegId) {
        self.emit_op(Op::DestroyCallback, span);
        self.emit_reg(cb_ptr);
    }

    // =========================================================================
    // MARK: Intrinsics
    // =========================================================================

    pub fn ctfe_assert(&mut self, span: Option<Span>, cond: RegId, msg_str: DataId) {
        debug_assert!(msg_str.is_valid());
        self.emit_op(Op::CtfeAssert, span);
        self.emit_reg(cond);
        self.emit_u32(msg_str.as_unsigned());
    }

    pub fn size_of(&mut self, span: Option<Span>, dst: RegId, query_ty: TypeId) {
        self.emit_op(Op::SizeOf, span);
        self.emit_reg(dst);
        self.emit_type(query_ty);
    }
    pub fn align_of(&mut self, span: Option<Span>, dst: RegId, query_ty: TypeId) {
        self.emit_op(Op::AlignOf, span);
        self.emit_reg(dst);
        self.emit_type(query_ty);
    }
    pub fn lane_count(&mut self, span: Option<Span>, dst: RegId, query_ty: TypeId) {
        self.emit_op(Op::LaneCount, span);
        self.emit_reg(dst);
        self.emit_type(query_ty);
    }

    pub fn call_depth(&mut self, span: Option<Span>, dst: RegId) {
        self.emit_op(Op::CallDepth, span);
        self.emit_reg(dst);
    }

    /// `write`: false = prefetch for read, true = prefetch for write.
    /// `locality`: NonTemporal=0, L3=1, L2=2, L1=3.
    pub fn prefetch(
        &mut self,
        span: Option<Span>,
        ptr: RegId,
        write: bool,
        locality: PrefetchLocality,
    ) {
        self.emit_op(Op::Prefetch, span);
        self.emit_reg(ptr);
        self.emit_u8(write as u8);
        self.emit_u8(locality as u8);
    }

    pub fn mem_barrier(&mut self, span: Option<Span>) {
        self.emit_op(Op::MemBarrier, span);
    }
    pub fn spin_hint(&mut self, span: Option<Span>) {
        self.emit_op(Op::SpinHint, span);
    }
    pub fn breakpoint(&mut self, span: Option<Span>) {
        self.emit_op(Op::Breakpoint, span);
    }

    // =========================================================================
    // MARK: Threads
    // =========================================================================

    /// Spawn a new OS thread running `fn_id` with `args`. Returns vec<1, ptr>
    /// thread handle in `dst`. Must be passed to thread_join or thread_detach
    /// exactly once. In CTFE mode runs synchronously before returning.
    pub fn thread_spawn(
        &mut self,
        span: Option<Span>,
        dst: RegId,
        fn_id: FunctionId,
        args: &[RegId],
    ) {
        debug_assert!(fn_id.is_valid());
        self.emit_op(Op::ThreadSpawn, span);
        self.emit_reg(dst);
        self.emit_u32(fn_id.as_unsigned());
        self.emit_u16(args.len() as u16);
        for &a in args {
            self.emit_reg(a);
        }
    }

    /// Block until `handle` exits; write its return value (of type `dst_ty`) to `dst`.
    /// The handle is invalidated. Traps ThreadAlreadyDone if already joined/detached.
    pub fn thread_join(&mut self, span: Option<Span>, dst_ty: TypeId, dst: RegId, handle: RegId) {
        self.emit_op(Op::ThreadJoin, span);
        self.emit_type(dst_ty);
        self.emit_reg(dst);
        self.emit_reg(handle);
    }

    /// Detach `handle` — thread runs independently; handle is invalidated.
    /// In CTFE mode this is a no-op (the function already completed synchronously).
    pub fn thread_detach(&mut self, span: Option<Span>, handle: RegId) {
        self.emit_op(Op::ThreadDetach, span);
        self.emit_reg(handle);
    }

    /// Current OS thread ID → vec<1, u64>. Value is unique among live threads.
    pub fn thread_id(&mut self, span: Option<Span>, dst: RegId) {
        self.emit_op(Op::ThreadId, span);
        self.emit_reg(dst);
    }

    /// Voluntarily yield the current OS time slice (sched_yield / SwitchToThread).
    /// No-op in CTFE mode.
    pub fn thread_yield(&mut self, span: Option<Span>) {
        self.emit_op(Op::ThreadYield, span);
    }

    /// Allocate a process-wide TLS key. `destructor_fn` = -1 means no destructor.
    /// Returns vec<1, u64> key in `dst`. The destructor is called with the slot's
    /// value on thread exit when the value is non-null.
    pub fn tls_create(&mut self, span: Option<Span>, dst: RegId, destructor_fn: FunctionId) {
        self.emit_op(Op::TlsCreate, span);
        self.emit_reg(dst);
        self.emit_i32(destructor_fn.value());
    }

    /// Destroy a TLS key. Does not call destructors for any thread's current value.
    pub fn tls_destroy(&mut self, span: Option<Span>, key: RegId) {
        self.emit_op(Op::TlsDestroy, span);
        self.emit_reg(key);
    }

    /// Read the calling thread's value for TLS `key` → vec<1, ptr>.
    /// Returns null if the slot has never been written by this thread.
    pub fn tls_get(&mut self, span: Option<Span>, dst: RegId, key: RegId) {
        self.emit_op(Op::TlsGet, span);
        self.emit_reg(dst);
        self.emit_reg(key);
    }

    /// Write `val` (vec<1, ptr>) to the calling thread's slot for TLS `key`.
    pub fn tls_set(&mut self, span: Option<Span>, key: RegId, val: RegId) {
        self.emit_op(Op::TlsSet, span);
        self.emit_reg(key);
        self.emit_reg(val);
    }

    // =========================================================================
    // MARK: Coroutines
    // =========================================================================

    /// Allocate a coroutine backed by `fn_id`. `stack_size` = 0 means the
    /// implementation default (typically 64 KiB). Returns vec<1, ptr> handle
    /// in `dst`; initial state is Suspended. Pass initial arguments on the
    /// first coro_resume call.
    pub fn coro_create(
        &mut self,
        span: Option<Span>,
        dst: RegId,
        fn_id: FunctionId,
        stack_size: RegId,
    ) {
        debug_assert!(fn_id.is_valid());
        self.emit_op(Op::CoroCreate, span);
        self.emit_reg(dst);
        self.emit_u32(fn_id.as_unsigned());
        self.emit_reg(stack_size);
    }

    /// Resume a Suspended coroutine, sending `in_val` (of type `in_ty`) into it.
    /// Blocks until it yields or returns. `dst` (of type `dst_ty`) receives
    /// the yielded value or, on final return, the function return value.
    /// Traps BadCoroState if the coroutine is Running or Done.
    pub fn coro_resume(
        &mut self,
        span: Option<Span>,
        dst_ty: TypeId,
        dst: RegId,
        handle: RegId,
        in_ty: TypeId,
        in_val: RegId,
    ) {
        self.emit_op(Op::CoroResume, span);
        self.emit_type(dst_ty);
        self.emit_reg(dst);
        self.emit_reg(handle);
        self.emit_type(in_ty);
        self.emit_reg(in_val);
    }

    /// Suspend the current coroutine, sending `val` (of type `val_ty`) to the
    /// resumer as the result of its coro_resume call. Execution resumes here
    /// on the next coro_resume. Traps CoroYieldOutside if called from non-coroutine context.
    pub fn coro_yield(&mut self, span: Option<Span>, val_ty: TypeId, val: RegId) {
        self.emit_op(Op::CoroYield, span);
        self.emit_type(val_ty);
        self.emit_reg(val);
    }

    /// Query the lifecycle state of a coroutine → vec<1, u8> using CoroState values.
    /// Returns Running when queried from inside the coroutine itself.
    pub fn coro_get_state(&mut self, span: Option<Span>, dst: RegId, handle: RegId) {
        self.emit_op(Op::CoroGetState, span);
        self.emit_reg(dst);
        self.emit_reg(handle);
    }

    /// Destroy a Suspended or Done coroutine and release its stack.
    /// Traps CoroDestroyRunning if the coroutine is currently Running.
    pub fn coro_destroy(&mut self, span: Option<Span>, handle: RegId) {
        self.emit_op(Op::CoroDestroy, span);
        self.emit_reg(handle);
    }

    /// Emit a `NativeAddr` instruction loading the address of a data segment entry.
    pub fn data_addr(&mut self, span: Option<Span>, dst: RegId, id: DataId) {
        self.emit_op(Op::NativeAddr, span);
        self.emit_reg(dst);
        self.emit_u8(0); // is_static = false
        self.emit_u32(id.value() as u32);
    }

    /// Emit a `NativeAddr` instruction loading the address of a static allocation.
    pub fn static_addr(&mut self, span: Option<Span>, dst: RegId, id: StaticId) {
        self.emit_op(Op::NativeAddr, span);
        self.emit_reg(dst);
        self.emit_u8(1); // is_static = true
        self.emit_u32(id.as_unsigned());
    }

    /// Emit a `FuncAddr` instruction loading the address of a native extern symbol.
    pub fn extern_addr(&mut self, span: Option<Span>, dst: RegId, id: ExternId) {
        self.emit_op(Op::FuncAddr, span);
        self.emit_reg(dst);
        self.emit_u8(1); // is_extern = true
        self.emit_u32(id.value() as u32);
    }

    // =========================================================================
    // MARK: Matrix tile ops (SME / emulated)
    // =========================================================================

    /// Allocate a tile of `ty` with runtime dimensions `rows` x `cols`.
    /// Returns a vec<1, ptr> handle. Must be paired with exactly one mat_tile_free.
    pub fn mat_tile_alloc(
        &mut self,
        span: Option<Span>,
        ty: TypeId,
        dst: RegId,
        rows: RegId,
        cols: RegId,
    ) {
        self.emit_op(Op::MatTileAlloc, span);
        self.emit_type(ty);
        self.emit_reg(dst);
        self.emit_reg(rows);
        self.emit_reg(cols);
    }

    /// Free a tile allocated by mat_tile_alloc. The handle in `tile` is invalidated.
    pub fn mat_tile_free(&mut self, span: Option<Span>, tile: RegId) {
        self.emit_op(Op::MatTileFree, span);
        self.emit_reg(tile);
    }

    /// Zero-fill all elements of `tile` in-place.
    pub fn mat_tile_zero(&mut self, span: Option<Span>, tile: RegId) {
        self.emit_op(Op::MatTileZero, span);
        self.emit_reg(tile);
    }

    /// Extract one row or column slice from a tile into a vector register.
    /// `axis` is MatAxis::Row (0) or MatAxis::Column (1).
    /// Result type is vec<dim, ty> where dim = cols (Row) or rows (Column).
    pub fn mat_tile_get_slice(
        &mut self,
        span: Option<Span>,
        dst_ty: TypeId,
        dst: RegId,
        tile: RegId,
        axis: MatAxis,
        slice_idx: RegId,
    ) {
        self.emit_op(Op::MatTileGetSlice, span);
        self.emit_type(dst_ty);
        self.emit_reg(dst);
        self.emit_reg(tile);
        self.emit_u8(axis as u8);
        self.emit_reg(slice_idx);
    }

    /// Write a vector register into one row or column slice of a tile.
    /// `val` must have the same element type and lane count as the slice dimension.
    pub fn mat_tile_set_slice(
        &mut self,
        span: Option<Span>,
        val_ty: TypeId,
        tile: RegId,
        axis: MatAxis,
        slice_idx: RegId,
        val: RegId,
    ) {
        self.emit_op(Op::MatTileSetSlice, span);
        self.emit_type(val_ty);
        self.emit_reg(tile);
        self.emit_u8(axis as u8);
        self.emit_reg(slice_idx);
        self.emit_reg(val);
    }

    /// Load tile contents from row-major memory at `ptr` with `stride_bytes` between rows.
    /// Use bounds_check before this instruction to guard the pointer range.
    pub fn mat_tile_load(
        &mut self,
        span: Option<Span>,
        ty: TypeId,
        tile: RegId,
        ptr: RegId,
        stride_bytes: RegId,
    ) {
        self.emit_op(Op::MatTileLoad, span);
        self.emit_type(ty);
        self.emit_reg(tile);
        self.emit_reg(ptr);
        self.emit_reg(stride_bytes);
    }

    /// Store tile contents to row-major memory at `ptr` with `stride_bytes` between rows.
    /// Use bounds_check before this instruction to guard the destination range.
    pub fn mat_tile_store(
        &mut self,
        span: Option<Span>,
        ty: TypeId,
        tile: RegId,
        ptr: RegId,
        stride_bytes: RegId,
    ) {
        self.emit_op(Op::MatTileStore, span);
        self.emit_type(ty);
        self.emit_reg(tile);
        self.emit_reg(ptr);
        self.emit_reg(stride_bytes);
    }

    /// Outer-product accumulate: tile += col_vec (x) row_vec (or subtract if op = MatOp::Subtract).
    /// `acc_ty` is the accumulator element type; `src_ty` is the input vector element type.
    /// `signed` selects SMOPA vs UMOPA for integer types; ignored for float.
    pub fn outer_product_acc(
        &mut self,
        span: Option<Span>,
        acc_ty: TypeId,
        src_ty: TypeId,
        tile: RegId,
        col_vec: RegId,
        row_vec: RegId,
        op: MatOp,
        signed: MatSign,
    ) {
        self.emit_op(Op::OuterProductAcc, span);
        self.emit_type(acc_ty);
        self.emit_type(src_ty);
        self.emit_reg(tile);
        self.emit_reg(col_vec);
        self.emit_reg(row_vec);
        self.emit_u8(op as u8);
        self.emit_u8(signed as u8);
    }

    /// Matrix multiply-accumulate: dst_tile += a_tile * b_tile.
    /// Lowers to a K-loop of outer products in the interpreter; JIT fuses when dims match a ZA tile.
    pub fn mat_mul_acc(
        &mut self,
        span: Option<Span>,
        acc_ty: TypeId,
        src_ty: TypeId,
        dst_tile: RegId,
        a_tile: RegId,
        b_tile: RegId,
        op: MatOp,
        signed: MatSign,
    ) {
        self.emit_op(Op::MatMulAcc, span);
        self.emit_type(acc_ty);
        self.emit_type(src_ty);
        self.emit_reg(dst_tile);
        self.emit_reg(a_tile);
        self.emit_reg(b_tile);
        self.emit_u8(op as u8);
        self.emit_u8(signed as u8);
    }

    /// Enable or disable ARM SME streaming mode and/or ZA storage.
    /// `flags` is a StreamingFlags bitmask; `enable` is 0 = disable, 1 = enable.
    /// Acts as a scheduling fence in JIT mode; no-op in the interpreter and CTFE.
    pub fn streaming_mode(&mut self, span: Option<Span>, flags: StreamingFlags, enable: bool) {
        self.emit_op(Op::StreamingMode, span);
        self.emit_u8(flags as u8);
        self.emit_u8(enable as u8);
    }
}

// =============================================================================
// MARK: Prefetch locality enum
// =============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
#[repr(u8)]
pub enum PrefetchLocality {
    /// Non-temporal: evict from all cache levels after one use.
    NonTemporal = 0,
    /// L3 / least-recently-used cache.
    L3 = 1,
    /// L2 cache.
    L2 = 2,
    /// L1 cache (closest to the CPU).
    L1 = 3,
}

impl From<u8> for PrefetchLocality {
    fn from(value: u8) -> Self {
        match value {
            1 => Self::L3,
            2 => Self::L2,
            3 => Self::L1,
            _ => Self::NonTemporal,
        }
    }
}
