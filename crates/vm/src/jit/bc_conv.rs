// =============================================================================
// MARK: BytecodeReader — cursor over the raw byte stream
// =============================================================================

use ahash::AHashMap;
use dark_lang_common::index::Index;
use dark_lang_features::simd::native;
use smallvec::SmallVec;

use crate::{
    r#extern::ExternId,
    function::Function,
    ids::{DataId, FunctionId, RegId, StaticId, TypeId},
    module::Module,
    ops::{CallingConv, MatAxis, MatOp, MatSign, Op, StreamingFlags, TrapCode},
    types::TypeDescriptor,
};

use super::{
    func_id::FuncId,
    hir::{
        AllocHint, AtomicOp, BinOp, BlockId, CallTarget, CastOp, CmpOp, HirFunc, HirId, HirModule,
        HirNode, HirOp, MemOrder, NodeAux, OverflowOp, UnaryOp,
    },
    value::ConstVal,
};

struct BytecodeReader<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> BytecodeReader<'a> {
    fn new(buf: &'a [u8]) -> Self {
        Self { buf, pos: 0 }
    }

    fn remaining(&self) -> usize {
        self.buf.len() - self.pos
    }
    fn is_empty(&self) -> bool {
        self.pos >= self.buf.len()
    }
    fn tell(&self) -> usize {
        self.pos
    }
    fn seek(&mut self, pos: usize) {
        self.pos = pos;
    }

    fn u8(&mut self) -> u8 {
        let v = self.buf[self.pos];
        self.pos += 1;
        v
    }
    fn u16le(&mut self) -> u16 {
        let v = u16::from_le_bytes(self.buf[self.pos..self.pos + 2].try_into().unwrap());
        self.pos += 2;
        v
    }
    fn u32le(&mut self) -> u32 {
        let v = u32::from_le_bytes(self.buf[self.pos..self.pos + 4].try_into().unwrap());
        self.pos += 4;
        v
    }
    fn i32le(&mut self) -> i32 {
        let v = i32::from_le_bytes(self.buf[self.pos..self.pos + 4].try_into().unwrap());
        self.pos += 4;
        v
    }
    fn i64le(&mut self) -> i64 {
        let v = i64::from_le_bytes(self.buf[self.pos..self.pos + 8].try_into().unwrap());
        self.pos += 8;
        v
    }
    fn u64le(&mut self) -> u64 {
        let v = u64::from_le_bytes(self.buf[self.pos..self.pos + 8].try_into().unwrap());
        self.pos += 8;
        v
    }
    fn i128le(&mut self) -> i128 {
        let v = i128::from_le_bytes(self.buf[self.pos..self.pos + 16].try_into().unwrap());
        self.pos += 16;
        v
    }
    fn u128le(&mut self) -> u128 {
        let v = u128::from_le_bytes(self.buf[self.pos..self.pos + 16].try_into().unwrap());
        self.pos += 16;
        v
    }

    fn read_bytes(&mut self, len: usize) -> &[u8] {
        let v = &self.buf[self.pos..(self.pos + len)];
        self.pos += len;
        v
    }

    fn reg(&mut self) -> RegId {
        RegId::new(self.i32le())
    }
    fn type_id(&mut self) -> TypeId {
        TypeId::new(self.i32le())
    }
    fn label(&mut self) -> u32 {
        self.u32le()
    }
    fn func_id(&mut self) -> FunctionId {
        FunctionId::new(self.i32le())
    }
    fn data_id(&mut self) -> DataId {
        DataId::new(self.i32le())
    }
    fn static_id(&mut self) -> StaticId {
        StaticId::new(self.i32le())
    }
    fn external_id(&mut self) -> ExternId {
        ExternId::new(self.i32le())
    }
}

// =============================================================================
// MARK: TranslateError
// =============================================================================

#[derive(Debug)]
pub enum TranslateError {
    UnknownOpcode { offset: usize, byte: u8 },
    RegOutOfRange { reg: u8, n_regs: usize },
    UnknownLabel { label_id: u32 },
    MisplacedPhi { offset: usize },
    Truncated { at: usize },
    BadTypeId { id: u8 },
}

impl std::fmt::Display for TranslateError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{self:?}")
    }
}

type Result<T> = std::result::Result<T, TranslateError>;

// =============================================================================
// MARK: PhiPatch — deferred phi input resolution
// =============================================================================

struct PhiPatch {
    phi_id: HirId,
    pred_label: u32,
    src_reg: RegId,
}

// =============================================================================
// MARK: Translator
// =============================================================================

pub struct Translator<'m, 'h> {
    module: &'m Module,
    hir_module: &'h mut HirModule<'m>,
    label_to_block: AHashMap<u32, BlockId>,
    reg_map: AHashMap<RegId, HirId>,
    block_exit_reg_map: AHashMap<BlockId, AHashMap<RegId, HirId>>,
    phi_patches: Vec<PhiPatch>,
    terminated: bool,
}

impl<'m, 'h> Translator<'m, 'h> {
    pub fn new(module: &'m Module, hir_module: &'h mut HirModule<'m>) -> Self {
        Self {
            module,
            hir_module,
            label_to_block: AHashMap::new(),
            reg_map: AHashMap::new(),
            block_exit_reg_map: AHashMap::new(),
            phi_patches: Vec::new(),
            terminated: false,
        }
    }

    fn def(&mut self, reg: RegId, id: HirId) {
        self.reg_map.insert(reg, id);
    }
    fn use_reg(&self, reg: RegId) -> HirId {
        self.reg_map.get(&reg).copied().unwrap_or(HirId::INVALID)
    }

    fn block_for_label(&self, label_id: u32) -> Result<BlockId> {
        self.label_to_block
            .get(&label_id)
            .copied()
            .ok_or(TranslateError::UnknownLabel { label_id })
    }

    // =========================================================================
    // MARK: Pass 1 — collect labels
    // =========================================================================

    fn scan_blocks(&mut self, r: &mut BytecodeReader<'_>, func: &mut HirFunc) -> Result<()> {
        let start = r.tell();
        while !r.is_empty() {
            let offset = r.tell();
            let byte = r.u8();
            let op = Op::from_byte(byte).ok_or(TranslateError::UnknownOpcode { offset, byte })?;
            if op == Op::Label {
                let label_id = r.label();
                let block_id = func.push_block_labelled(format!("bb_{label_id}"));
                self.label_to_block.insert(offset as u32, block_id);
            } else {
                skip_operands(r, op, &self.module)?;
            }
        }
        r.seek(start);
        Ok(())
    }

    // =========================================================================
    // MARK: Pass 2 — translate
    // =========================================================================

    pub fn translate(&mut self, f: &Function) -> Result<FuncId> {
        if let Some(id) = self.hir_module.func_mapping.get(&f.self_id) {
            return Ok(*id);
        }

        let bytecode = f.code.as_slice();
        let mut func = HirFunc::new();
        let mut r = BytecodeReader::new(bytecode);
        self.scan_blocks(&mut r, &mut func)?;
        let mut cur_block = BlockId::BB_ENTRY;
        self.terminated = false;

        for (i, &ty) in f.params.iter().enumerate() {
            let reg = f.get_param_reg(i as u32);
            let id = func.emit(cur_block, HirNode::new(HirOp::Param(i as u32), ty));
            self.def(reg, id);
        }

        {
            let id = func.const_val(cur_block, TypeId::ZERO_REG, ConstVal::Int(0));
            self.def(f.zero_reg(), id);
        }

        while !r.is_empty() {
            let offset = r.tell();
            let byte = r.u8();
            let op = Op::from_byte(byte).ok_or(TranslateError::UnknownOpcode { offset, byte })?;

            if op == Op::Label {
                let _label_id = r.label();

                let next_block = self.block_for_label(offset as u32)?;
                if !self.terminated {
                    func.emit(
                        cur_block,
                        HirNode::new(HirOp::Jump { target: next_block }, TypeId::VOID),
                    );
                }

                self.block_exit_reg_map
                    .insert(cur_block, self.reg_map.clone());
                cur_block = next_block;
                self.terminated = false;
                continue;
            }

            if self.terminated {
                skip_operands(&mut r, op, &self.module)?;
                continue;
            }

            self.translate_op(&mut func, &mut r, &mut cur_block, op)?;
        }

        self.block_exit_reg_map
            .insert(cur_block, self.reg_map.clone());
        self.apply_phi_patches(&mut func)?;

        let new_id = self.hir_module.add_func(func);
        self.hir_module.func_mapping.insert(f.self_id, new_id);
        Ok(new_id)
    }

    // =========================================================================
    // MARK: Per-opcode translation
    // =========================================================================

    fn translate_op(
        &mut self,
        func: &mut HirFunc,
        r: &mut BytecodeReader<'_>,
        cur_block: &mut BlockId,
        op: Op,
    ) -> Result<()> {
        let m = self.module;

        match op {
            // =================================================================
            // MARK: Constants
            // =================================================================
            Op::ConstInt => {
                let ty = r.type_id();
                let dst = r.reg();
                let imm = r.i128le();
                self.emit_def(func, *cur_block, dst, HirOp::Const(ConstVal::Int(imm)), ty);
            }
            Op::ConstFloat => {
                let ty = r.type_id();
                let dst = r.reg();
                let raw = r.u64le();
                self.emit_def(
                    func,
                    *cur_block,
                    dst,
                    HirOp::Const(ConstVal::Float(f64::from_bits(raw))),
                    ty,
                );
            }
            Op::ConstBool => {
                let ty = r.type_id();
                let dst = r.reg();
                let val = r.u8() != 0;
                self.emit_def(func, *cur_block, dst, HirOp::Const(ConstVal::Bool(val)), ty);
            }
            Op::ConstChar => {
                let ty = r.type_id();
                let dst = r.reg();
                let cp = char::from_u32(r.u32le()).unwrap_or('\u{FFFD}');
                self.emit_def(func, *cur_block, dst, HirOp::Const(ConstVal::Char(cp)), ty);
            }
            Op::Undef => {
                let ty = r.type_id();
                let dst = r.reg();
                self.emit_def(func, *cur_block, dst, HirOp::Const(ConstVal::Undef), ty);
            }
            // ConstData = TypeId dst:Reg data_id:i32le
            Op::ConstData => {
                let ty = r.type_id();
                let dst = r.reg();
                let did = r.data_id();
                self.emit_def(func, *cur_block, dst, HirOp::DataAddr(did), ty);
            }
            Op::ConstNull => {
                let ty = r.type_id();
                let dst = r.reg();
                self.emit_def(func, *cur_block, dst, HirOp::Const(ConstVal::Null), ty);
            }
            // FuncAddr = dst:Reg fn:i32le
            Op::FuncAddr => {
                let dst = r.reg();
                let fn_id = FunctionId::new(r.i32le());
                self.emit_def(
                    func,
                    *cur_block,
                    dst,
                    HirOp::FuncAddr(fn_id.into()),
                    TypeId::OPAQUE_PTR,
                );
            }
            // NativeAddr = dst:Reg is_static:u8 symbol_id:i32le
            Op::NativeAddr => {
                let dst = r.reg();
                let is_static = r.u8() != 0;
                if is_static {
                    let sid = r.static_id();
                    self.emit_def(
                        func,
                        *cur_block,
                        dst,
                        HirOp::StaticAddr(sid),
                        TypeId::OPAQUE_PTR,
                    );
                } else {
                    let eid = r.data_id();
                    self.emit_def(
                        func,
                        *cur_block,
                        dst,
                        HirOp::DataAddr(eid),
                        TypeId::OPAQUE_PTR,
                    );
                }
            }

            Op::ConstInlineData => {
                let ty_id = r.type_id();
                let dst = r.reg();
                let bytes = r.read_bytes(native::ALIGN); // reads exactly n bytes from stream

                let mut tmp = [0u8; native::ALIGN];
                tmp.copy_from_slice(bytes);

                let id = func.emit(
                    *cur_block,
                    HirNode::new(HirOp::Const(ConstVal::Bytes(tmp)), ty_id),
                );
                self.def(dst, id);
            }

            // =================================================================
            // MARK: Integer arithmetic — binary  (TypeId dst lhs rhs)
            // =================================================================
            Op::Add
            | Op::Sub
            | Op::Mul
            | Op::SDiv
            | Op::UDiv
            | Op::SRem
            | Op::URem
            | Op::Shl
            | Op::LShr
            | Op::AShr
            | Op::And
            | Op::Or
            | Op::Xor
            | Op::Rol
            | Op::Ror
            | Op::SMin
            | Op::SMax
            | Op::UMin
            | Op::UMax
            | Op::SAddSat
            | Op::UAddSat
            | Op::SSubSat
            | Op::USubSat => {
                let ty = r.type_id();
                let dst = r.reg();
                let lhs = self.use_reg(r.reg());
                let rhs = self.use_reg(r.reg());
                self.emit_def2(
                    func,
                    *cur_block,
                    dst,
                    HirOp::BinOp(ibinop(op)),
                    ty,
                    [lhs, rhs],
                );
            }

            // =================================================================
            // MARK: Integer arithmetic — unary  (TypeId dst src)
            // =================================================================
            Op::Neg | Op::Not | Op::Clz | Op::Ctz | Op::Popcnt | Op::BSwap | Op::AbsI => {
                let ty = r.type_id();
                let dst = r.reg();
                let src = self.use_reg(r.reg());
                self.emit_def2(
                    func,
                    *cur_block,
                    dst,
                    HirOp::UnaryOp(iunaryop(op)),
                    ty,
                    [src],
                );
            }

            // =================================================================
            // MARK: Overflow-checked  (TypeId dst ov lhs rhs)
            // =================================================================
            Op::SAddOv | Op::UAddOv | Op::SSubOv | Op::USubOv | Op::SMulOv | Op::UMulOv => {
                let ty = r.type_id();
                let dst = r.reg();
                let ov = r.reg();
                let lhs = self.use_reg(r.reg());
                let rhs = self.use_reg(r.reg());
                self.emit_pair(
                    func,
                    *cur_block,
                    dst,
                    ov,
                    HirOp::OverflowOp(overflowop(op)),
                    ty,
                    m.get_type(TypeDescriptor::BOOL).unwrap(),
                    &[lhs, rhs],
                );
            }

            // =================================================================
            // MARK: Add-with-carry / Sub-with-borrow  (TypeId dst cout lhs rhs cin)
            // =================================================================
            Op::UAddCarry => {
                let ty = r.type_id();
                let dst = r.reg();
                let cout = r.reg();
                let lhs = self.use_reg(r.reg());
                let rhs = self.use_reg(r.reg());
                let cin = self.use_reg(r.reg());
                self.emit_pair(
                    func,
                    *cur_block,
                    dst,
                    cout,
                    HirOp::UAddCarry,
                    ty,
                    m.get_type(TypeDescriptor::BOOL).unwrap(),
                    &[lhs, rhs, cin],
                );
            }
            Op::USubBorrow => {
                let ty = r.type_id();
                let dst = r.reg();
                let cout = r.reg();
                let lhs = self.use_reg(r.reg());
                let rhs = self.use_reg(r.reg());
                let cin = self.use_reg(r.reg());
                self.emit_pair(
                    func,
                    *cur_block,
                    dst,
                    cout,
                    HirOp::USubBorrow,
                    ty,
                    m.get_type(TypeDescriptor::BOOL).unwrap(),
                    &[lhs, rhs, cin],
                );
            }

            // =================================================================
            // MARK: Float arithmetic — binary  (TypeId dst lhs rhs)
            // =================================================================
            Op::FAdd
            | Op::FSub
            | Op::FMul
            | Op::FDiv
            | Op::FRem
            | Op::FMin
            | Op::FMax
            | Op::FCopySign => {
                let ty = r.type_id();
                let dst = r.reg();
                let lhs = self.use_reg(r.reg());
                let rhs = self.use_reg(r.reg());
                self.emit_def2(
                    func,
                    *cur_block,
                    dst,
                    HirOp::BinOp(fbinop(op)),
                    ty,
                    [lhs, rhs],
                );
            }

            // =================================================================
            // MARK: Float arithmetic — unary  (TypeId dst src)
            // =================================================================
            Op::FNeg | Op::FAbs | Op::FSqrt | Op::FFloor | Op::FCeil | Op::FTrunc | Op::FRound => {
                let ty = r.type_id();
                let dst = r.reg();
                let src = self.use_reg(r.reg());
                self.emit_def2(
                    func,
                    *cur_block,
                    dst,
                    HirOp::UnaryOp(funaryop(op)),
                    ty,
                    [src],
                );
            }

            // FMA = TypeId dst a b c
            Op::Fma => {
                let ty = r.type_id();
                let dst = r.reg();
                let a = self.use_reg(r.reg());
                let b = self.use_reg(r.reg());
                let c = self.use_reg(r.reg());
                self.emit_def2(func, *cur_block, dst, HirOp::Fma, ty, [a, b, c]);
            }

            // =================================================================
            // MARK: Comparisons  (src_TypeId dst lhs rhs)  → bool<N>
            // =================================================================
            Op::CmpEq
            | Op::CmpNe
            | Op::CmpSLt
            | Op::CmpSLe
            | Op::CmpSGt
            | Op::CmpSGe
            | Op::CmpULt
            | Op::CmpULe
            | Op::CmpUGt
            | Op::CmpUGe
            | Op::FCmpOEq
            | Op::FCmpONe
            | Op::FCmpOLt
            | Op::FCmpOLe
            | Op::FCmpOGt
            | Op::FCmpOGe
            | Op::FCmpUEq
            | Op::FCmpUNe
            | Op::FCmpULt
            | Op::FCmpULe
            | Op::FCmpUGt
            | Op::FCmpUGe => {
                let src_ty = r.type_id();
                let dst = r.reg();
                let lhs = self.use_reg(r.reg());
                let rhs = self.use_reg(r.reg());
                let lanes = m.types.get(&src_ty).lanes as u32;
                let res_ty = m
                    .get_type(TypeDescriptor::bool_n(lanes))
                    .expect("bool<N> must exist by default");
                self.emit_def2(
                    func,
                    *cur_block,
                    dst,
                    HirOp::Cmp(cmpop(op)),
                    res_ty,
                    [lhs, rhs],
                );
            }

            // Float predicates  (src_TypeId dst src)  → bool<N>
            Op::FIsNan | Op::FIsInf | Op::FIsFinite => {
                let src_ty = r.type_id();
                let dst = r.reg();
                let src = self.use_reg(r.reg());
                let lanes = m.types.get(&src_ty).lanes as u32;
                let res_ty = m
                    .get_type(TypeDescriptor::bool_n(lanes))
                    .expect("bool<N> must exist by default");
                let uop = match op {
                    Op::FIsNan => UnaryOp::FIsNan,
                    Op::FIsInf => UnaryOp::FIsInf,
                    Op::FIsFinite => UnaryOp::FIsFinite,
                    _ => unreachable!(),
                };
                self.emit_def2(func, *cur_block, dst, HirOp::UnaryOp(uop), res_ty, [src]);
            }

            // =================================================================
            // MARK: Type conversions  (dst_TypeId dst src_TypeId src)
            // =================================================================
            Op::ZExt
            | Op::SExt
            | Op::Trunc
            | Op::SIToFP
            | Op::UIToFP
            | Op::FPToSI
            | Op::FPToUI
            | Op::FPExt
            | Op::FPTrunc
            | Op::Bitcast
            | Op::PtrToInt
            | Op::IntToPtr => {
                let dst_ty = r.type_id();
                let dst = r.reg();
                let _src_ty = r.type_id();
                let src = self.use_reg(r.reg());
                self.emit_def2(
                    func,
                    *cur_block,
                    dst,
                    HirOp::Cast(castop(op)),
                    dst_ty,
                    [src],
                );
            }

            // IsNull = dst ptr
            Op::IsNull => {
                let dst = r.reg();
                let ptr = self.use_reg(r.reg());
                self.emit_def2(
                    func,
                    *cur_block,
                    dst,
                    HirOp::IsNull,
                    m.get_type(TypeDescriptor::BOOL).unwrap(),
                    [ptr],
                );
            }

            // =================================================================
            // MARK: Vector / lane ops
            // =================================================================

            // ExtractLane = dst_TypeId dst src lane:u32le
            Op::ExtractLane => {
                let dst_ty = r.type_id();
                let dst = r.reg();
                let src = self.use_reg(r.reg());
                let lane = r.u32le() as u8;
                let id = func.emit(*cur_block, {
                    let mut n = HirNode::with_inputs_static(HirOp::ExtractLane, dst_ty, [src]);
                    n.aux = NodeAux::LaneIndex(lane);
                    n
                });
                self.def(dst, id);
            }

            // InsertLane = dst_TypeId dst vec scalar lane:u32le
            Op::InsertLane => {
                let dst_ty = r.type_id();
                let dst = r.reg();
                let vec = self.use_reg(r.reg());
                let scalar = self.use_reg(r.reg());
                let lane = r.u32le() as u8;
                let id = func.emit(*cur_block, {
                    let mut n =
                        HirNode::with_inputs_static(HirOp::InsertLane, dst_ty, [vec, scalar]);
                    n.aux = NodeAux::LaneIndex(lane);
                    n
                });
                self.def(dst, id);
            }

            // Splat = dst_TypeId dst src
            Op::Splat => {
                let dst_ty = r.type_id();
                let dst = r.reg();
                let src = self.use_reg(r.reg());
                self.emit_def2(func, *cur_block, dst, HirOp::Splat, dst_ty, [src]);
            }

            // Shuffle = dst_TypeId dst src idx
            Op::Shuffle => {
                let dst_ty = r.type_id();
                let dst = r.reg();
                let src = self.use_reg(r.reg());
                let idx = self.use_reg(r.reg());
                self.emit_def2(func, *cur_block, dst, HirOp::Shuffle, dst_ty, [src, idx]);
            }

            // Select = TypeId dst cond a b
            Op::Select => {
                let ty = r.type_id();
                let dst = r.reg();
                let cond = self.use_reg(r.reg());
                let a = self.use_reg(r.reg());
                let b = self.use_reg(r.reg());
                self.emit_def2(func, *cur_block, dst, HirOp::Select, ty, [cond, a, b]);
            }

            // Reduce* = src_TypeId dst src
            // Result is the scalar element type of the input vector.
            Op::ReduceAdd
            | Op::ReduceMul
            | Op::ReduceAnd
            | Op::ReduceOr
            | Op::ReduceXor
            | Op::ReduceMin
            | Op::ReduceMax => {
                let src_ty_id = r.type_id();
                let dst = r.reg();
                let src = self.use_reg(r.reg());
                let ty = m.types.get(&src_ty_id);
                let dst_ty = m.get_type(ty.with_lanes(1)).unwrap();
                self.emit_def2(func, *cur_block, dst, reduce_op(op), dst_ty, [src]);
            }

            // AllTrue / AnyTrue = dst src lanes:u32le  → bool
            Op::AllTrue | Op::AnyTrue => {
                let dst = r.reg();
                let src = self.use_reg(r.reg());
                let _lanes = r.u32le();
                let hir_op = if op == Op::AllTrue {
                    HirOp::AllTrue
                } else {
                    HirOp::AnyTrue
                };
                self.emit_def2(
                    func,
                    *cur_block,
                    dst,
                    hir_op,
                    m.get_type(TypeDescriptor::BOOL).unwrap(),
                    [src],
                );
            }

            // NarrowSat = dst_TypeId dst lo hi
            Op::NarrowSat => {
                let dst_ty = r.type_id();
                let dst = r.reg();
                let lo = self.use_reg(r.reg());
                let hi = self.use_reg(r.reg());
                self.emit_def2(
                    func,
                    *cur_block,
                    dst,
                    HirOp::BinOp(BinOp::UMin),
                    dst_ty,
                    [lo, hi],
                );
            }

            // WidenLo / WidenHi = dst_TypeId dst src_TypeId src
            Op::WidenLo | Op::WidenHi => {
                let dst_ty = r.type_id();
                let dst = r.reg();
                let _src_ty = r.type_id();
                let src = self.use_reg(r.reg());
                let cast = if op == Op::WidenLo {
                    CastOp::Zext
                } else {
                    CastOp::Sext
                };
                self.emit_def2(func, *cur_block, dst, HirOp::Cast(cast), dst_ty, [src]);
            }

            // =================================================================
            // MARK: Memory — allocators
            // =================================================================

            // AllocStack = dst size:u32le align:u32le
            Op::AllocStack => {
                let dst = r.reg();
                let size = r.u32le();
                let align = r.u32le();
                self.emit_def(
                    func,
                    *cur_block,
                    dst,
                    HirOp::AllocStack { size, align },
                    TypeId::OPAQUE_PTR,
                );
            }

            // HeapAlloc = dst size:Reg align:Reg
            Op::HeapAlloc => {
                let dst = r.reg();
                let size = self.use_reg(r.reg());
                let align = self.use_reg(r.reg());
                self.emit_def2(
                    func,
                    *cur_block,
                    dst,
                    HirOp::Alloc {
                        hint: AllocHint::Heap,
                    },
                    TypeId::OPAQUE_PTR,
                    [size, align],
                );
            }

            // HeapRealloc = dst ptr size align
            Op::HeapRealloc => {
                let dst = r.reg();
                let ptr = self.use_reg(r.reg());
                let size = self.use_reg(r.reg());
                let align = self.use_reg(r.reg());
                self.emit_def2(
                    func,
                    *cur_block,
                    dst,
                    HirOp::Alloc {
                        hint: AllocHint::Realloc,
                    },
                    TypeId::OPAQUE_PTR,
                    [ptr, size, align],
                );
            }

            // HeapAllocZeroed = dst count size align
            Op::HeapAllocZeroed => {
                let dst = r.reg();
                let count = self.use_reg(r.reg());
                let size = self.use_reg(r.reg());
                let align = self.use_reg(r.reg());
                self.emit_def2(
                    func,
                    *cur_block,
                    dst,
                    HirOp::Alloc {
                        hint: AllocHint::HeapZeroed,
                    },
                    TypeId::OPAQUE_PTR,
                    [count, size, align],
                );
            }

            // HeapFree = ptr  (void)
            Op::HeapFree => {
                let ptr = self.use_reg(r.reg());
                func.emit(
                    *cur_block,
                    HirNode::with_inputs_static(HirOp::Free, TypeId::VOID, [ptr]),
                );
            }

            // BoundsCheck = ptr region_size offset access_size  (void — traps on OOB)
            Op::BoundsCheck => {
                let ptr = self.use_reg(r.reg());
                let region = self.use_reg(r.reg());
                let off = self.use_reg(r.reg());
                let acc = self.use_reg(r.reg());
                func.emit(
                    *cur_block,
                    HirNode::with_inputs_static(
                        HirOp::BoundsCheck,
                        TypeId::VOID,
                        [ptr, region, off, acc],
                    ),
                );
            }

            // =================================================================
            // MARK: Memory — load / store / pointer ops
            // =================================================================

            // Load = dst_TypeId dst ptr
            Op::Load => {
                let dst_ty = r.type_id();
                let dst = r.reg();
                let ptr = self.use_reg(r.reg());
                self.emit_def2(func, *cur_block, dst, HirOp::Load, dst_ty, [ptr]);
            }

            // Store = val_TypeId ptr val  (void)
            Op::Store => {
                let _ty = r.type_id();
                let ptr = self.use_reg(r.reg());
                let val = self.use_reg(r.reg());
                func.emit(
                    *cur_block,
                    HirNode::with_inputs_static(HirOp::Store, TypeId::VOID, [ptr, val]),
                );
            }

            // LoadOff = dst_TypeId dst ptr offset:i32le — lowered to GEP + Load
            Op::LoadOff => {
                let dst_ty = r.type_id();
                let dst = r.reg();
                let base = self.use_reg(r.reg());
                let off = r.i32le();
                let off_id = func.emit(
                    *cur_block,
                    HirNode::new(
                        HirOp::Const(ConstVal::Int(off as i128)),
                        m.get_type(TypeDescriptor::I32).unwrap(),
                    ),
                );
                let gep = func.emit(
                    *cur_block,
                    HirNode::with_inputs_static(
                        HirOp::GetElemPtr,
                        TypeId::OPAQUE_PTR,
                        [base, off_id],
                    ),
                );
                self.emit_def2(func, *cur_block, dst, HirOp::Load, dst_ty, [gep]);
            }

            // StoreOff = val_TypeId ptr offset:i32le val  (void) — lowered to GEP + Store
            Op::StoreOff => {
                let _ty = r.type_id();
                let base = self.use_reg(r.reg());
                let off = r.i32le();
                let val = self.use_reg(r.reg());
                let off_id = func.emit(
                    *cur_block,
                    HirNode::new(
                        HirOp::Const(ConstVal::Int(off as i128)),
                        m.get_type(TypeDescriptor::I32).unwrap(),
                    ),
                );
                let gep = func.emit(
                    *cur_block,
                    HirNode::with_inputs_static(
                        HirOp::GetElemPtr,
                        TypeId::OPAQUE_PTR,
                        [base, off_id],
                    ),
                );
                func.emit(
                    *cur_block,
                    HirNode::with_inputs_static(HirOp::Store, TypeId::VOID, [gep, val]),
                );
            }

            // GetElemPtr = dst_TypeId dst ptr offset:Reg
            Op::GetElemPtr => {
                let dst_ty = r.type_id();
                let dst = r.reg();
                let base = self.use_reg(r.reg());
                let off = self.use_reg(r.reg());
                self.emit_def2(
                    func,
                    *cur_block,
                    dst,
                    HirOp::GetElemPtr,
                    dst_ty,
                    [base, off],
                );
            }

            // MemZero = ptr size  (void)
            Op::MemZero => {
                let ptr = self.use_reg(r.reg());
                let size = self.use_reg(r.reg());
                func.emit(
                    *cur_block,
                    HirNode::with_inputs_static(HirOp::MemZero, TypeId::VOID, [ptr, size]),
                );
            }

            // MemCopy = dst_ptr src_ptr size  (void)
            Op::MemCopy => {
                let dst_ptr = self.use_reg(r.reg());
                let src_ptr = self.use_reg(r.reg());
                let size = self.use_reg(r.reg());
                func.emit(
                    *cur_block,
                    HirNode::with_inputs_static(
                        HirOp::MemCopy,
                        TypeId::VOID,
                        [dst_ptr, src_ptr, size],
                    ),
                );
            }

            // MemSet = ptr val size  (void)
            Op::MemSet => {
                let ptr = self.use_reg(r.reg());
                let val = self.use_reg(r.reg());
                let size = self.use_reg(r.reg());
                func.emit(
                    *cur_block,
                    HirNode::with_inputs_static(HirOp::MemSet, TypeId::VOID, [ptr, val, size]),
                );
            }

            // MemMove = dst_ptr src_ptr size  (void)
            Op::MemMove => {
                let dst_ptr = self.use_reg(r.reg());
                let src_ptr = self.use_reg(r.reg());
                let size = self.use_reg(r.reg());
                func.emit(
                    *cur_block,
                    HirNode::with_inputs_static(
                        HirOp::MemMove,
                        TypeId::VOID,
                        [dst_ptr, src_ptr, size],
                    ),
                );
            }

            // =================================================================
            // MARK: Atomics
            // =================================================================

            // AtomicLoad = dst_TypeId dst ptr order:u8
            Op::AtomicLoad => {
                let dst_ty = r.type_id();
                let dst = r.reg();
                let ptr = self.use_reg(r.reg());
                let ord = mem_order(r.u8());
                self.emit_def2(
                    func,
                    *cur_block,
                    dst,
                    HirOp::Atomic(AtomicOp::Load { ord }),
                    dst_ty,
                    [ptr],
                );
            }

            // AtomicStore = val_TypeId ptr val order:u8  (void)
            Op::AtomicStore => {
                let _ty = r.type_id();
                let ptr = self.use_reg(r.reg());
                let val = self.use_reg(r.reg());
                let ord = mem_order(r.u8());
                func.emit(
                    *cur_block,
                    HirNode::with_inputs_static(
                        HirOp::Atomic(AtomicOp::Store { ord }),
                        TypeId::VOID,
                        [ptr, val],
                    ),
                );
            }

            // AtomicRMW = TypeId dst ptr val order:u8
            Op::AtomicAdd
            | Op::AtomicSub
            | Op::AtomicAnd
            | Op::AtomicOr
            | Op::AtomicXor
            | Op::AtomicSwap => {
                let ty = r.type_id();
                let dst = r.reg();
                let ptr = self.use_reg(r.reg());
                let val = self.use_reg(r.reg());
                let ord = mem_order(r.u8());
                self.emit_def2(
                    func,
                    *cur_block,
                    dst,
                    HirOp::Atomic(atomic_rmw(op, ord)),
                    ty,
                    [ptr, val],
                );
            }

            // AtomicCmpXchg = TypeId dst ok ptr expected desired succ:u8 fail:u8
            Op::AtomicCmpXchg => {
                let ty = r.type_id();
                let dst = r.reg();
                let ok = r.reg();
                let ptr = self.use_reg(r.reg());
                let expected = self.use_reg(r.reg());
                let desired = self.use_reg(r.reg());
                let succ = mem_order(r.u8());
                let fail = mem_order(r.u8());
                self.emit_pair(
                    func,
                    *cur_block,
                    dst,
                    ok,
                    HirOp::Atomic(AtomicOp::Cas { succ, fail }),
                    ty,
                    m.get_type(TypeDescriptor::BOOL).unwrap(),
                    &[ptr, expected, desired],
                );
            }

            // Fence = order:u8  (void)
            Op::Fence => {
                let ord = mem_order(r.u8());
                func.emit(*cur_block, HirNode::new(HirOp::Fence(ord), TypeId::VOID));
            }

            // =================================================================
            // MARK: Control flow
            // =================================================================
            Op::Jump => {
                let target = self.block_for_label(r.label())?;
                func.emit(
                    *cur_block,
                    HirNode::new(HirOp::Jump { target }, TypeId::VOID),
                );
                self.terminated = true;
            }

            Op::Branch => {
                let cond = self.use_reg(r.reg());
                let t = r.label();
                let f = r.label();
                let t = self.block_for_label(t)?;
                let f = self.block_for_label(f)?;
                func.emit(
                    *cur_block,
                    HirNode::with_inputs_static(HirOp::Branch { t, f }, TypeId::VOID, [cond]),
                );
                self.terminated = true;
            }

            // BranchZero = cond zero_label nonzero_label — lowered to Cmp(Eq, cond, 0) + Branch
            Op::BranchZero => {
                let cond = self.use_reg(r.reg());
                let zero_blk = self.block_for_label(r.label())?;
                let nonzero_blk = self.block_for_label(r.label())?;
                let zero_const = func.emit(
                    *cur_block,
                    HirNode::new(
                        HirOp::Const(ConstVal::Int(0)),
                        m.get_type(TypeDescriptor::USIZE).unwrap(),
                    ),
                );
                let flag = func.emit(
                    *cur_block,
                    HirNode::with_inputs_static(
                        HirOp::Cmp(CmpOp::Eq),
                        m.get_type(TypeDescriptor::BOOL).unwrap(),
                        [cond, zero_const],
                    ),
                );
                func.emit(
                    *cur_block,
                    HirNode::with_inputs_static(
                        HirOp::Branch {
                            t: zero_blk,
                            f: nonzero_blk,
                        },
                        TypeId::VOID,
                        [flag],
                    ),
                );
                self.terminated = true;
            }

            Op::RetVoid => {
                func.emit(*cur_block, HirNode::new(HirOp::Ret, TypeId::VOID));
                self.terminated = true;
            }

            Op::Ret => {
                let _ty = r.type_id();
                let val = self.use_reg(r.reg());
                func.emit(
                    *cur_block,
                    HirNode::with_inputs_static(HirOp::Ret, TypeId::VOID, [val]),
                );
                self.terminated = true;
            }

            Op::Trap => {
                let code = trap_code(r.u8());
                func.emit(*cur_block, HirNode::new(HirOp::Trap { code }, TypeId::VOID));
                self.terminated = true;
            }

            // Switch = idx default:label n:u32le [label x n]
            Op::Switch => {
                let idx = self.use_reg(r.reg());
                let default = self.block_for_label(r.label())?;
                let n = r.u32le() as usize;
                let arms: Box<[(u64, BlockId)]> = (0..n as u64)
                    .map(|i| -> Result<(u64, BlockId)> {
                        Ok((i, self.block_for_label(r.label())?))
                    })
                    .collect::<Result<Box<_>>>()?;
                func.emit(
                    *cur_block,
                    HirNode::with_inputs_static(
                        HirOp::Switch { default, arms },
                        TypeId::VOID,
                        [idx],
                    ),
                );
                self.terminated = true;
            }

            // =================================================================
            // MARK: JIT guards / deoptimisation
            // =================================================================
            Op::Guard => {
                let cond = self.use_reg(r.reg());
                let _resume_pc = r.u32le();
                let _msg = r.u32le();
                func.emit(
                    *cur_block,
                    HirNode::with_inputs_static(
                        HirOp::Guard { msg: "guard" },
                        TypeId::VOID,
                        [cond],
                    ),
                );
            }

            Op::GuardNonNull => {
                let ptr = self.use_reg(r.reg());
                let _resume_pc = r.u32le();
                func.emit(
                    *cur_block,
                    HirNode::with_inputs_static(HirOp::GuardNonNull, TypeId::VOID, [ptr]),
                );
            }

            Op::GuardInRange => {
                let _ty = r.type_id();
                let val = self.use_reg(r.reg());
                let _resume_pc = r.u32le();
                func.emit(
                    *cur_block,
                    HirNode::with_inputs_static(HirOp::Guard { msg: "range" }, TypeId::VOID, [val]),
                );
            }

            Op::GuardAlloc => {
                let ptr = self.use_reg(r.reg());
                let _resume_pc = r.u32le();
                func.emit(
                    *cur_block,
                    HirNode::with_inputs_static(HirOp::GuardNonNull, TypeId::VOID, [ptr]),
                );
            }

            Op::OsrEntry | Op::LoopBackedge => {
                r.u32le();
            }

            // =================================================================
            // MARK: Calls
            // =================================================================

            // Call = dst_TypeId dst fn n_args:u16le [arg x n]
            Op::Call => {
                let dst_ty = r.type_id();
                let dst = r.reg();
                let fn_id = r.func_id();
                let args = read_args(r, self);
                let f = self.module.get_function(&fn_id);
                let ir_id = self.translate(f)?;
                let id = func.emit(
                    *cur_block,
                    call_node(CallTarget::Direct(ir_id), false, dst_ty, args),
                );
                self.def(dst, id);
            }

            // CallIndirect = dst_TypeId dst fn_ptr n_args:u16le [TypeId arg x n]
            Op::CallIndirect => {
                let dst_ty = r.type_id();
                let dst = r.reg();
                let fp = self.use_reg(r.reg());
                let args = read_typed_args(r, self);
                let id = func.emit(
                    *cur_block,
                    call_node(CallTarget::Indirect(fp), false, dst_ty, args),
                );
                self.def(dst, id);
            }

            // CallTail = fn n_args:u16le [arg x n]  (void — does not return here)
            Op::CallTail => {
                let fn_id = r.func_id();
                let args = read_args(r, self);
                let f = self.module.get_function(&fn_id);
                let ir_id = self.translate(f)?;
                func.emit(
                    *cur_block,
                    call_node(CallTarget::Direct(ir_id), true, TypeId::VOID, args),
                );
                self.terminated = true;
            }

            // CallFfi = dst_TypeId dst symbol_id cc:u8 n_args:u16le [arg x n]
            Op::CallFfi => {
                let dst_ty = r.type_id();
                let dst = r.reg();
                let sym = r.external_id();
                let cc = calling_conv(r.u8());
                let args = read_args(r, self);
                let id = func.emit(
                    *cur_block,
                    call_node(CallTarget::Ffi { sym, cc }, false, dst_ty, args),
                );
                self.def(dst, id);
            }

            // CallFfiVarargs = dst_TypeId dst symbol_id cc:u8
            //                  n_fixed:u16le n_varargs:u16le
            //                  [arg x n_fixed] [TypeId arg x n_varargs]
            Op::CallFfiVarargs => {
                let dst_ty = r.type_id();
                let dst = r.reg();
                let sym = r.external_id();
                let cc = calling_conv(r.u8());
                let n_fixed = r.u16le() as usize;
                let n_vararg = r.u16le() as usize;
                let mut args = SmallVec::<[HirId; 4]>::new();
                for _ in 0..n_fixed {
                    args.push(self.use_reg(r.reg()));
                }
                for _ in 0..n_vararg {
                    r.type_id();
                    args.push(self.use_reg(r.reg()));
                }
                let id = func.emit(
                    *cur_block,
                    call_node(CallTarget::Ffi { sym, cc }, false, dst_ty, args),
                );
                self.def(dst, id);
            }

            Op::MakeCallback => {
                todo!("MakeCallback");
            }
            Op::DestroyCallback => {
                todo!("DestroyCallback");
            }

            // =================================================================
            // MARK: Intrinsics
            // =================================================================
            Op::CtfeAssert => {
                let cond = self.use_reg(r.reg());
                let _msg = r.u32le();
                func.emit(
                    *cur_block,
                    HirNode::with_inputs_static(
                        HirOp::Guard { msg: "ctfe_assert" },
                        TypeId::VOID,
                        [cond],
                    ),
                );
            }

            // SizeOf / AlignOf / LaneCount = dst TypeId — placeholder; resolved by layout pass
            Op::SizeOf | Op::AlignOf | Op::LaneCount => {
                let dst = r.reg();
                r.type_id();
                self.emit_def(
                    func,
                    *cur_block,
                    dst,
                    HirOp::Const(ConstVal::Undef),
                    m.get_type(TypeDescriptor::USIZE).unwrap(),
                );
            }

            Op::CallDepth => {
                let dst = r.reg();
                self.emit_def(
                    func,
                    *cur_block,
                    dst,
                    rt_call(FuncId::RT_CALL_DEPTH),
                    m.get_type(TypeDescriptor::USIZE).unwrap(),
                );
            }

            Op::Prefetch => {
                let _ptr = self.use_reg(r.reg());
                let _write = r.u8();
                let _locality = r.u8();
                // Pure hint — no node emitted.
            }

            Op::MemBarrier => {
                func.emit(
                    *cur_block,
                    HirNode::new(HirOp::Fence(MemOrder::SeqCst), TypeId::VOID),
                );
            }

            Op::SpinHint | Op::Breakpoint => {
                let rt = if op == Op::SpinHint {
                    FuncId::RT_SPIN_HINT
                } else {
                    FuncId::RT_BREAKPOINT
                };
                func.emit(*cur_block, HirNode::new(rt_call(rt), TypeId::VOID));
            }

            // =================================================================
            // MARK: Threads
            // =================================================================

            // ThreadSpawn = dst fn n_args:u16le [arg x n]
            Op::ThreadSpawn => {
                let dst = r.reg();
                let _fn = r.func_id();
                let args = read_args(r, self);
                let id = func.emit(
                    *cur_block,
                    call_node(
                        rt_call_target(FuncId::RT_THREAD_SPAWN),
                        false,
                        TypeId::OPAQUE_PTR,
                        args,
                    ),
                );
                self.def(dst, id);
            }

            Op::ThreadJoin => {
                let dst_ty = r.type_id();
                let dst = r.reg();
                let handle = self.use_reg(r.reg());
                self.emit_def2(
                    func,
                    *cur_block,
                    dst,
                    rt_call(FuncId::RT_THREAD_JOIN),
                    dst_ty,
                    [handle],
                );
            }

            Op::ThreadDetach => {
                let handle = self.use_reg(r.reg());
                func.emit(
                    *cur_block,
                    HirNode::with_inputs_static(
                        rt_call(FuncId::RT_THREAD_DETACH),
                        TypeId::VOID,
                        [handle],
                    ),
                );
            }

            Op::ThreadId => {
                let dst = r.reg();
                self.emit_def(
                    func,
                    *cur_block,
                    dst,
                    rt_call(FuncId::RT_THREAD_ID),
                    m.get_type(TypeDescriptor::USIZE).unwrap(),
                );
            }

            Op::ThreadYield => {
                func.emit(
                    *cur_block,
                    HirNode::new(rt_call(FuncId::RT_THREAD_YIELD), TypeId::VOID),
                );
            }

            // TlsCreate = dst destructor_fn:i32le
            Op::TlsCreate => {
                let dst = r.reg();
                let dtor = r.i32le();
                let dtor_id = func.emit(
                    *cur_block,
                    HirNode::new(
                        HirOp::Const(ConstVal::Int(dtor as i128)),
                        m.get_type(TypeDescriptor::USIZE).unwrap(),
                    ),
                );
                self.emit_def2(
                    func,
                    *cur_block,
                    dst,
                    rt_call(FuncId::RT_TLS_CREATE),
                    m.get_type(TypeDescriptor::USIZE).unwrap(),
                    [dtor_id],
                );
            }

            Op::TlsDestroy => {
                let key = self.use_reg(r.reg());
                func.emit(
                    *cur_block,
                    HirNode::with_inputs_static(
                        rt_call(FuncId::RT_TLS_DESTROY),
                        TypeId::VOID,
                        [key],
                    ),
                );
            }

            Op::TlsGet => {
                let dst = r.reg();
                let key = self.use_reg(r.reg());
                self.emit_def2(
                    func,
                    *cur_block,
                    dst,
                    rt_call(FuncId::RT_TLS_GET),
                    TypeId::OPAQUE_PTR,
                    [key],
                );
            }

            Op::TlsSet => {
                let key = self.use_reg(r.reg());
                let val = self.use_reg(r.reg());
                func.emit(
                    *cur_block,
                    HirNode::with_inputs_static(
                        rt_call(FuncId::RT_TLS_SET),
                        TypeId::VOID,
                        [key, val],
                    ),
                );
            }

            // =================================================================
            // MARK: Coroutines
            // =================================================================
            Op::CoroCreate => {
                let dst = r.reg();
                let _fn_id = r.func_id();
                let stack_size = self.use_reg(r.reg());
                self.emit_def2(
                    func,
                    *cur_block,
                    dst,
                    rt_call(FuncId::RT_CORO_CREATE),
                    TypeId::OPAQUE_PTR,
                    [stack_size],
                );
            }

            Op::CoroResume => {
                let dst_ty = r.type_id();
                let dst = r.reg();
                let handle = self.use_reg(r.reg());
                let _in_ty = r.type_id();
                let in_val = self.use_reg(r.reg());
                self.emit_def2(
                    func,
                    *cur_block,
                    dst,
                    rt_call(FuncId::RT_CORO_RESUME),
                    dst_ty,
                    [handle, in_val],
                );
            }

            Op::CoroYield => {
                let _ty = r.type_id();
                let val = self.use_reg(r.reg());
                func.emit(
                    *cur_block,
                    HirNode::with_inputs_static(
                        rt_call(FuncId::RT_CORO_YIELD),
                        TypeId::VOID,
                        [val],
                    ),
                );
            }

            Op::CoroGetState => {
                let dst = r.reg();
                let handle = self.use_reg(r.reg());
                self.emit_def2(
                    func,
                    *cur_block,
                    dst,
                    rt_call(FuncId::RT_CORO_GET_STATE),
                    m.get_type(TypeDescriptor::U8).unwrap(),
                    [handle],
                );
            }

            Op::CoroDestroy => {
                let handle = self.use_reg(r.reg());
                func.emit(
                    *cur_block,
                    HirNode::with_inputs_static(
                        rt_call(FuncId::RT_CORO_DESTROY),
                        TypeId::VOID,
                        [handle],
                    ),
                );
            }

            // =================================================================
            // MARK: Matrix / SME-like operations
            // =================================================================

            // MatTileAlloc = TypeId dst rows cols
            Op::MatTileAlloc => {
                let elem_ty = r.type_id();
                let dst = r.reg();
                let rows = self.use_reg(r.reg());
                let cols = self.use_reg(r.reg());
                let id = func.emit(
                    *cur_block,
                    HirNode::with_inputs_static(
                        HirOp::MatTileAlloc {
                            elem_ty,
                            za_resident: false,
                        },
                        TypeId::OPAQUE_PTR,
                        [rows, cols],
                    ),
                );
                self.def(dst, id);
            }

            Op::MatTileFree => {
                let tile = self.use_reg(r.reg());
                func.emit(
                    *cur_block,
                    HirNode::with_inputs_static(HirOp::MatTileFree, TypeId::VOID, [tile]),
                );
            }

            Op::MatTileZero => {
                let tile = self.use_reg(r.reg());
                func.emit(
                    *cur_block,
                    HirNode::with_inputs_static(HirOp::MatTileZero, TypeId::VOID, [tile]),
                );
            }

            // MatTileGetSlice = dst_TypeId dst tile axis:u8 slice_idx
            Op::MatTileGetSlice => {
                let dst_ty = r.type_id();
                let dst = r.reg();
                let tile = self.use_reg(r.reg());
                let axis = mat_axis(r.u8());
                let slice_idx = self.use_reg(r.reg());
                let id = func.emit(*cur_block, {
                    let mut n =
                        HirNode::with_inputs_static(HirOp::MatGetSlice, dst_ty, [tile, slice_idx]);
                    n.aux = NodeAux::SliceAccess { axis, ty: dst_ty };
                    n
                });
                self.def(dst, id);
            }

            // MatTileSetSlice = val_TypeId tile axis:u8 slice_idx val  (void)
            Op::MatTileSetSlice => {
                let val_ty = r.type_id();
                let tile = self.use_reg(r.reg());
                let axis = mat_axis(r.u8());
                let slice_idx = self.use_reg(r.reg());
                let val = self.use_reg(r.reg());
                func.emit(*cur_block, {
                    let mut n = HirNode::with_inputs_static(
                        HirOp::MatSetSlice,
                        TypeId::VOID,
                        [tile, slice_idx, val],
                    );
                    n.aux = NodeAux::SliceAccess { axis, ty: val_ty };
                    n
                });
            }

            // MatTileLoad = tile_TypeId tile ptr stride_bytes  (void)
            Op::MatTileLoad => {
                let _tile_ty = r.type_id();
                let tile = self.use_reg(r.reg());
                let ptr = self.use_reg(r.reg());
                let stride = self.use_reg(r.reg());
                func.emit(
                    *cur_block,
                    HirNode::with_inputs_static(
                        HirOp::MatTileLoad,
                        TypeId::VOID,
                        [tile, ptr, stride],
                    ),
                );
            }

            // MatTileStore = tile_TypeId tile ptr stride_bytes  (void)
            Op::MatTileStore => {
                let _tile_ty = r.type_id();
                let tile = self.use_reg(r.reg());
                let ptr = self.use_reg(r.reg());
                let stride = self.use_reg(r.reg());
                func.emit(
                    *cur_block,
                    HirNode::with_inputs_static(
                        HirOp::MatTileStore,
                        TypeId::VOID,
                        [tile, ptr, stride],
                    ),
                );
            }

            // OuterProductAcc = acc_TypeId src_TypeId tile col_vec row_vec op:u8 signed:u8  (void)
            Op::OuterProductAcc => {
                let acc_ty = r.type_id();
                let src_ty = r.type_id();
                let tile = self.use_reg(r.reg());
                let col_vec = self.use_reg(r.reg());
                let row_vec = self.use_reg(r.reg());
                let op_byte = r.u8();
                let signed = r.u8();
                func.emit(
                    *cur_block,
                    HirNode::with_inputs_static(
                        HirOp::ZaOuterProduct {
                            acc_ty,
                            src_ty,
                            op: mat_op(op_byte),
                            signed: mat_sign(signed),
                        },
                        TypeId::VOID,
                        [tile, col_vec, row_vec],
                    ),
                );
            }

            // MatMulAcc = acc_TypeId src_TypeId dst_tile a_tile b_tile op:u8 signed:u8  (void)
            Op::MatMulAcc => {
                let _acc_ty = r.type_id();
                let _src_ty = r.type_id();
                let dst_tile = self.use_reg(r.reg());
                let a_tile = self.use_reg(r.reg());
                let b_tile = self.use_reg(r.reg());
                let _op = r.u8();
                let _signed = r.u8();
                func.emit(
                    *cur_block,
                    HirNode::with_inputs_static(
                        rt_call(FuncId::RT_MAT_MUL_ACC),
                        TypeId::VOID,
                        [dst_tile, a_tile, b_tile],
                    ),
                );
            }

            // StreamingMode = flags:u8 enable:u8  (void)
            Op::StreamingMode => {
                let flags = streaming_flags(r.u8());
                let enable = r.u8() != 0;
                func.emit(
                    *cur_block,
                    HirNode::new(HirOp::StreamingFence { flags, enable }, TypeId::VOID),
                );
            }

            Op::Label => unreachable!("Label should be handled before translate_op"),
        }

        Ok(())
    }

    // =========================================================================
    // MARK: Emit helpers
    // =========================================================================

    #[inline]
    fn emit_def(&mut self, func: &mut HirFunc, block: BlockId, dst: RegId, op: HirOp, ty: TypeId) {
        let id = func.emit(block, HirNode::new(op, ty));
        self.def(dst, id);
    }

    #[inline]
    fn emit_def2<const N: usize>(
        &mut self,
        func: &mut HirFunc,
        block: BlockId,
        dst: RegId,
        op: HirOp,
        ty: TypeId,
        inputs: [HirId; N],
    ) {
        let id = func.emit(block, HirNode::with_inputs_static(op, ty, inputs));
        self.def(dst, id);
    }

    fn emit_pair(
        &mut self,
        func: &mut HirFunc,
        block: BlockId,
        dst_reg: RegId,
        sec_reg: RegId,
        op: HirOp,
        primary_ty: TypeId,
        secondary_ty: TypeId,
        inputs: &[HirId],
    ) {
        let primary = HirNode::with_inputs(op, primary_ty, inputs);
        let secondary = HirNode::new(HirOp::Const(ConstVal::Undef), secondary_ty);
        let (p_id, s_id) = func.push_pair(primary, secondary);
        func.append_to(block, p_id);
        self.def(dst_reg, p_id);
        self.def(sec_reg, s_id);
    }

    // =========================================================================
    // MARK: Phi patch resolution
    // =========================================================================

    fn apply_phi_patches(&self, func: &mut HirFunc) -> Result<()> {
        for patch in &self.phi_patches {
            let pred_block = self.block_for_label(patch.pred_label)?;
            let val_id = self
                .block_exit_reg_map
                .get(&pred_block)
                .and_then(|m| m.get(&patch.src_reg).copied())
                .unwrap_or(HirId::INVALID);
            func.add_phi_input(patch.phi_id, pred_block, val_id);
        }
        Ok(())
    }
}

// =============================================================================
// MARK: skip_operands
// =============================================================================

fn skip_operands(r: &mut BytecodeReader<'_>, op: Op, _module: &Module) -> Result<()> {
    macro_rules! s1 {
        () => {
            r.u8();
        };
    }
    // macro_rules! s2 {
    //     () => {
    //         r.u16le();
    //     };
    // }
    macro_rules! s4 {
        () => {
            r.u32le();
        };
    }
    macro_rules! s8 {
        () => {
            r.u64le();
        };
    }
    macro_rules! s16 {
        () => {
            r.u128le();
        };
    }
    macro_rules! rn {
        ($n:expr) => {
            for _ in 0..$n {
                r.u32le();
            }
        };
    }

    match op {
        Op::ConstInt => {
            rn!(2);
            s16!();
        }
        Op::ConstFloat => {
            rn!(2);
            s8!();
        }
        Op::ConstBool => {
            rn!(2);
            s1!();
        }
        Op::ConstChar => {
            rn!(3);
        }
        Op::Undef | Op::ConstNull => {
            rn!(2);
        }
        Op::ConstData => {
            rn!(3);
        }
        Op::FuncAddr => {
            rn!(2);
        }
        Op::NativeAddr => {
            s4!();
            s1!();
            s4!();
        }
        Op::ConstInlineData => {
            s4!();
            rn!(1); // dst:Reg
            for _ in 0..native::ALIGN {
                s1!();
            }
        }

        Op::Add
        | Op::Sub
        | Op::Mul
        | Op::SDiv
        | Op::UDiv
        | Op::SRem
        | Op::URem
        | Op::Shl
        | Op::LShr
        | Op::AShr
        | Op::And
        | Op::Or
        | Op::Xor
        | Op::Rol
        | Op::Ror
        | Op::SMin
        | Op::SMax
        | Op::UMin
        | Op::UMax
        | Op::SAddSat
        | Op::UAddSat
        | Op::SSubSat
        | Op::USubSat => {
            rn!(4);
        }

        Op::Neg | Op::Not | Op::Clz | Op::Ctz | Op::Popcnt | Op::BSwap | Op::AbsI => {
            rn!(3);
        }

        Op::SAddOv | Op::UAddOv | Op::SSubOv | Op::USubOv | Op::SMulOv | Op::UMulOv => {
            rn!(5);
        }
        Op::UAddCarry | Op::USubBorrow => {
            rn!(6);
        }

        Op::FAdd
        | Op::FSub
        | Op::FMul
        | Op::FDiv
        | Op::FRem
        | Op::FMin
        | Op::FMax
        | Op::FCopySign => {
            rn!(4);
        }

        Op::FNeg | Op::FAbs | Op::FSqrt | Op::FFloor | Op::FCeil | Op::FTrunc | Op::FRound => {
            rn!(3);
        }

        Op::Fma => {
            rn!(5);
        }

        Op::CmpEq
        | Op::CmpNe
        | Op::CmpSLt
        | Op::CmpSLe
        | Op::CmpSGt
        | Op::CmpSGe
        | Op::CmpULt
        | Op::CmpULe
        | Op::CmpUGt
        | Op::CmpUGe
        | Op::FCmpOEq
        | Op::FCmpONe
        | Op::FCmpOLt
        | Op::FCmpOLe
        | Op::FCmpOGt
        | Op::FCmpOGe
        | Op::FCmpUEq
        | Op::FCmpUNe
        | Op::FCmpULt
        | Op::FCmpULe
        | Op::FCmpUGt
        | Op::FCmpUGe => {
            rn!(4);
        }

        Op::FIsNan | Op::FIsInf | Op::FIsFinite => {
            rn!(3);
        }

        Op::ZExt
        | Op::SExt
        | Op::Trunc
        | Op::SIToFP
        | Op::UIToFP
        | Op::FPToSI
        | Op::FPToUI
        | Op::FPExt
        | Op::FPTrunc
        | Op::Bitcast
        | Op::PtrToInt
        | Op::IntToPtr => {
            rn!(4);
        }

        Op::IsNull => {
            rn!(2);
        }
        Op::ExtractLane => {
            rn!(4);
        }
        Op::InsertLane => {
            rn!(5);
        }
        Op::Splat => {
            rn!(3);
        }
        Op::Shuffle => {
            rn!(4);
        }
        Op::Select => {
            rn!(5);
        }

        Op::ReduceAdd
        | Op::ReduceMul
        | Op::ReduceAnd
        | Op::ReduceOr
        | Op::ReduceXor
        | Op::ReduceMin
        | Op::ReduceMax => {
            rn!(3);
        }

        Op::AllTrue | Op::AnyTrue => {
            rn!(3);
        }
        Op::NarrowSat => {
            rn!(4);
        }
        Op::WidenLo | Op::WidenHi => {
            rn!(4);
        }
        Op::AllocStack => {
            rn!(3);
        }
        Op::HeapAlloc => {
            rn!(3);
        }
        Op::HeapRealloc => {
            rn!(4);
            s1!();
        }
        Op::HeapAllocZeroed => {
            rn!(4);
        }
        Op::HeapFree => {
            s4!();
        }
        Op::BoundsCheck => {
            rn!(4);
        }
        Op::Load => {
            rn!(3);
        }
        Op::Store => {
            rn!(3);
        }
        Op::LoadOff => {
            rn!(4);
        }
        Op::StoreOff => {
            rn!(4);
        }
        Op::GetElemPtr => {
            rn!(4);
        }
        Op::MemZero => {
            rn!(2);
        }
        Op::MemCopy | Op::MemMove => {
            rn!(3);
        }
        Op::MemSet => {
            rn!(3);
        }
        Op::AtomicLoad => {
            rn!(3);
            s1!();
        }
        Op::AtomicStore => {
            rn!(3);
            s1!();
        }
        Op::AtomicAdd
        | Op::AtomicSub
        | Op::AtomicAnd
        | Op::AtomicOr
        | Op::AtomicXor
        | Op::AtomicSwap => {
            rn!(4);
            s1!();
        }
        Op::AtomicCmpXchg => {
            rn!(6);
            s1!();
            s1!();
        }
        Op::Fence => {
            s1!();
        }
        Op::Jump => {
            s4!();
        }
        Op::Branch => {
            rn!(3);
        }
        Op::BranchZero => {
            rn!(3);
        }
        Op::RetVoid | Op::MemBarrier | Op::SpinHint | Op::Breakpoint | Op::ThreadYield => {}
        Op::Ret => {
            rn!(2);
        }
        Op::Trap => {
            s1!();
        }
        Op::Switch => {
            s4!();
            s4!();
            let n = r.u32le() as usize;
            rn!(n);
        }
        Op::Guard => {
            rn!(3);
        }
        Op::GuardNonNull | Op::GuardAlloc => {
            rn!(2);
        }
        Op::GuardInRange => {
            rn!(3);
        }
        Op::OsrEntry | Op::LoopBackedge => {
            s4!();
        }
        Op::Call => {
            rn!(3);
            let n = r.u16le() as usize;
            rn!(n);
        }
        Op::CallIndirect => {
            rn!(3);
            let n = r.u16le() as usize;
            rn!(n * 2);
        }
        Op::CallTail => {
            s4!();
            let n = r.u16le() as usize;
            rn!(n);
        }
        Op::CallFfi => {
            rn!(3);
            s1!();
            let n = r.u16le() as usize;
            rn!(n);
        }
        Op::CallFfiVarargs => {
            rn!(3);
            s1!();
            let nf = r.u16le() as usize;
            let nv = r.u16le() as usize;
            rn!(nf);
            rn!(nv * 2);
        }
        Op::MakeCallback => {
            rn!(2);
            s1!();
        }
        Op::DestroyCallback => {
            s4!();
        }
        Op::CtfeAssert => {
            rn!(2);
        }
        Op::SizeOf | Op::AlignOf | Op::LaneCount => {
            rn!(2);
        }
        Op::CallDepth | Op::ThreadId => {
            s4!();
        }
        Op::Prefetch => {
            s4!();
            s1!();
            s1!();
        }
        Op::ThreadSpawn => {
            rn!(2);
            let n = r.u16le() as usize;
            rn!(n);
        }
        Op::ThreadJoin => {
            rn!(3);
        }
        Op::ThreadDetach => {
            s4!();
        }
        Op::TlsCreate => {
            rn!(2);
        }
        Op::TlsDestroy => {
            s4!();
        }
        Op::TlsGet => {
            rn!(2);
        }
        Op::TlsSet => {
            rn!(2);
        }
        Op::CoroCreate => {
            rn!(3);
        }
        Op::CoroResume => {
            rn!(5);
        }
        Op::CoroYield => {
            rn!(2);
        }
        Op::CoroGetState => {
            rn!(2);
        }
        Op::CoroDestroy => {
            s4!();
        }
        Op::MatTileAlloc => {
            rn!(4);
        }
        Op::MatTileFree | Op::MatTileZero => {
            s4!();
        }
        Op::MatTileGetSlice => {
            rn!(3);
            s1!();
            s4!();
        }
        Op::MatTileSetSlice => {
            rn!(2);
            s1!();
            rn!(2);
        }
        Op::MatTileLoad | Op::MatTileStore => {
            rn!(4);
        }
        Op::OuterProductAcc => {
            rn!(5);
            s1!();
            s1!();
        }
        Op::MatMulAcc => {
            rn!(5);
            s1!();
            s1!();
        }
        Op::StreamingMode => {
            s1!();
            s1!();
        }
        Op::Label => unreachable!("Label handled by scan_blocks"),
    }

    Ok(())
}

// =============================================================================
// MARK: Arg readers
// =============================================================================

fn read_args(r: &mut BytecodeReader<'_>, xlat: &Translator<'_, '_>) -> SmallVec<[HirId; 4]> {
    let n = r.u16le() as usize;
    let mut v = SmallVec::with_capacity(n);
    for _ in 0..n {
        v.push(xlat.use_reg(r.reg()));
    }
    v
}

fn read_typed_args(r: &mut BytecodeReader<'_>, xlat: &Translator<'_, '_>) -> SmallVec<[HirId; 4]> {
    let n = r.u16le() as usize;
    let mut v = SmallVec::with_capacity(n);
    for _ in 0..n {
        r.type_id();
        v.push(xlat.use_reg(r.reg()));
    }
    v
}

// =============================================================================
// MARK: Op → HIR enum maps
// =============================================================================

fn ibinop(op: Op) -> BinOp {
    match op {
        Op::Add => BinOp::Add,
        Op::Sub => BinOp::Sub,
        Op::Mul => BinOp::Mul,
        Op::SDiv => BinOp::SDiv,
        Op::UDiv => BinOp::UDiv,
        Op::SRem => BinOp::SRem,
        Op::URem => BinOp::URem,
        Op::Shl => BinOp::Shl,
        Op::LShr => BinOp::LShr,
        Op::AShr => BinOp::AShr,
        Op::And => BinOp::And,
        Op::Or => BinOp::Or,
        Op::Xor => BinOp::Xor,
        Op::Rol => BinOp::Rol,
        Op::Ror => BinOp::Ror,
        Op::SMin => BinOp::SMin,
        Op::SMax => BinOp::SMax,
        Op::UMin => BinOp::UMin,
        Op::UMax => BinOp::UMax,
        Op::SAddSat => BinOp::SAddSat,
        Op::UAddSat => BinOp::UAddSat,
        Op::SSubSat => BinOp::SSubSat,
        Op::USubSat => BinOp::USubSat,
        _ => unreachable!(),
    }
}

fn fbinop(op: Op) -> BinOp {
    match op {
        Op::FAdd => BinOp::FAdd,
        Op::FSub => BinOp::FSub,
        Op::FMul => BinOp::FMul,
        Op::FDiv => BinOp::FDiv,
        Op::FRem => BinOp::FRem,
        Op::FMin => BinOp::FMin,
        Op::FMax => BinOp::FMax,
        Op::FCopySign => BinOp::FCopySign,
        _ => unreachable!(),
    }
}

fn iunaryop(op: Op) -> UnaryOp {
    match op {
        Op::Neg => UnaryOp::Neg,
        Op::Not => UnaryOp::Not,
        Op::Clz => UnaryOp::Clz,
        Op::Ctz => UnaryOp::Ctz,
        Op::Popcnt => UnaryOp::Popcnt,
        Op::BSwap => UnaryOp::Bswap,
        Op::AbsI => UnaryOp::Absi,
        _ => unreachable!(),
    }
}

fn funaryop(op: Op) -> UnaryOp {
    match op {
        Op::FNeg => UnaryOp::FNeg,
        Op::FAbs => UnaryOp::FAbs,
        Op::FSqrt => UnaryOp::FSqrt,
        Op::FFloor => UnaryOp::FFloor,
        Op::FCeil => UnaryOp::FCeil,
        Op::FTrunc => UnaryOp::FTrunc,
        Op::FRound => UnaryOp::FRound,
        _ => unreachable!(),
    }
}

fn overflowop(op: Op) -> OverflowOp {
    match op {
        Op::SAddOv => OverflowOp::SAddOv,
        Op::UAddOv => OverflowOp::UAddOv,
        Op::SSubOv => OverflowOp::SSubOv,
        Op::USubOv => OverflowOp::USubOv,
        Op::SMulOv => OverflowOp::SMulOv,
        Op::UMulOv => OverflowOp::UMulOv,
        _ => unreachable!(),
    }
}

fn cmpop(op: Op) -> CmpOp {
    match op {
        Op::CmpEq => CmpOp::Eq,
        Op::CmpNe => CmpOp::Ne,
        Op::CmpSLt => CmpOp::Slt,
        Op::CmpSLe => CmpOp::Sle,
        Op::CmpSGt => CmpOp::Sgt,
        Op::CmpSGe => CmpOp::Sge,
        Op::CmpULt => CmpOp::Ult,
        Op::CmpULe => CmpOp::Ule,
        Op::CmpUGt => CmpOp::Ugt,
        Op::CmpUGe => CmpOp::Uge,
        Op::FCmpOEq => CmpOp::FOeq,
        Op::FCmpONe => CmpOp::FOne,
        Op::FCmpOLt => CmpOp::FOlt,
        Op::FCmpOLe => CmpOp::FOle,
        Op::FCmpOGt => CmpOp::FOgt,
        Op::FCmpOGe => CmpOp::FOge,
        Op::FCmpUEq => CmpOp::FUeq,
        Op::FCmpUNe => CmpOp::FUne,
        Op::FCmpULt => CmpOp::FUlt,
        Op::FCmpULe => CmpOp::FUle,
        Op::FCmpUGt => CmpOp::FUgt,
        Op::FCmpUGe => CmpOp::FUge,
        _ => unreachable!(),
    }
}

fn castop(op: Op) -> CastOp {
    match op {
        Op::ZExt => CastOp::Zext,
        Op::SExt => CastOp::Sext,
        Op::Trunc => CastOp::TruncInt,
        Op::SIToFP => CastOp::SiToFp,
        Op::UIToFP => CastOp::UiToFp,
        Op::FPToSI => CastOp::FpToSi,
        Op::FPToUI => CastOp::FpToUi,
        Op::FPExt => CastOp::FpExt,
        Op::FPTrunc => CastOp::FpTrunc,
        Op::Bitcast => CastOp::Bitcast,
        Op::PtrToInt => CastOp::PtrToInt,
        Op::IntToPtr => CastOp::IntToPtr,
        _ => unreachable!(),
    }
}

fn reduce_op(op: Op) -> HirOp {
    match op {
        Op::ReduceAdd => HirOp::ReduceAdd,
        Op::ReduceMul => HirOp::ReduceMul,
        Op::ReduceAnd => HirOp::ReduceAnd,
        Op::ReduceOr => HirOp::ReduceOr,
        Op::ReduceXor => HirOp::ReduceXor,
        Op::ReduceMin => HirOp::ReduceMin,
        Op::ReduceMax => HirOp::ReduceMax,
        _ => unreachable!(),
    }
}

// =============================================================================
// MARK: Byte-field decoders
// =============================================================================

fn mem_order(b: u8) -> MemOrder {
    match b {
        0 => MemOrder::Relaxed,
        1 => MemOrder::Acquire,
        2 => MemOrder::Release,
        3 => MemOrder::AcqRel,
        _ => MemOrder::SeqCst,
    }
}

fn trap_code(b: u8) -> TrapCode {
    match b {
        0x01 => TrapCode::DivByZero,
        0x02 => TrapCode::DivOverflow,
        0x03 => TrapCode::OutOfBounds,
        0x04 => TrapCode::NullDeref,
        0x05 => TrapCode::StackOverflow,
        0x06 => TrapCode::CastOutOfRange,
        0x07 => TrapCode::AllocFailed,
        0x08 => TrapCode::UseOfUndef,
        0x09 => TrapCode::AssertFailed,
        _ => TrapCode::Explicit,
    }
}

fn calling_conv(b: u8) -> CallingConv {
    match b {
        1 => CallingConv::SysV64,
        2 => CallingConv::Win64,
        3 => CallingConv::Stdcall,
        4 => CallingConv::Fastcall,
        5 => CallingConv::Vectorcall,
        _ => CallingConv::C,
    }
}

fn atomic_rmw(op: Op, ord: MemOrder) -> AtomicOp {
    match op {
        Op::AtomicAdd => AtomicOp::Add { ord },
        Op::AtomicSub => AtomicOp::Sub { ord },
        Op::AtomicAnd => AtomicOp::And { ord },
        Op::AtomicOr => AtomicOp::Or { ord },
        Op::AtomicXor => AtomicOp::Xor { ord },
        Op::AtomicSwap => AtomicOp::Swap { ord },
        _ => unreachable!(),
    }
}

fn mat_axis(b: u8) -> MatAxis {
    if b == 0 {
        MatAxis::Row
    } else {
        MatAxis::Column
    }
}
fn mat_op(b: u8) -> MatOp {
    if b == 0 {
        MatOp::Accumulate
    } else {
        MatOp::Subtract
    }
}
fn mat_sign(b: u8) -> MatSign {
    if b == 0 {
        MatSign::Unsigned
    } else {
        MatSign::Signed
    }
}

fn streaming_flags(b: u8) -> StreamingFlags {
    match b {
        0b01 => StreamingFlags::StreamingSve,
        0b10 => StreamingFlags::Za,
        _ => StreamingFlags::Both,
    }
}

// =============================================================================
// MARK: Node builder helpers
// =============================================================================

#[inline]
fn rt_call(id: FuncId) -> HirOp {
    HirOp::Call {
        target: CallTarget::Direct(id),
        tail: false,
    }
}

#[inline]
fn rt_call_target(id: FuncId) -> CallTarget {
    CallTarget::Direct(id)
}

fn call_node(target: CallTarget, tail: bool, ty: TypeId, args: SmallVec<[HirId; 4]>) -> HirNode {
    let mut node = HirNode::new(HirOp::Call { target, tail }, ty);
    node.inputs = args.into_vec().into();
    node
}

// =============================================================================
// MARK: Public entry point
// =============================================================================

pub fn translate_function<'m, 'h>(
    func_id: FunctionId,
    module: &'m Module,
    hir_module: &'h mut HirModule<'m>,
) -> Result<FuncId> {
    let f = module.functions.get(&func_id);
    Translator::new(module, hir_module).translate(f)
}
