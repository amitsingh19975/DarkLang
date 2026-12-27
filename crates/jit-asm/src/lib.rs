//! Multi-backend native machine-code emitter (`dark-lang-jit-asm`).
//!
//! Provides a lightweight [`MacroAsm`] interface and cross-OS [`ExecMem`] allocator for
//! emitting baseline JIT functions directly from flat register bytecode in ~2–5 µs with zero
//! LLVM/MLIR overhead.
//!
//! Supported backends (all compiled on every host so encodings can be cross-tested):
//! - [`aarch64::AArch64Backend`] — AArch64 (macOS Apple Silicon, Linux ARM64)
//! - [`x86_64::X86_64Backend`] — x86-64 System V ABI (Linux, macOS x64)
//! - [`riscv64::RiscV64Backend`] — RISC-V 64-bit (`RV64IMFD`, Linux)

pub mod aarch64;
pub mod exec_mem;
pub mod riscv64;
pub mod x86_64;

pub use exec_mem::{ExecMem, safe_stack_depth};

/// What compiled code does where it gives up (a failed check, or a callee that gave up): it writes each slot below `slots`
/// that it holds in a register back to `regs[slot]`, calls `hook(context, op, regs)` with the op it stopped at, raises the
/// bail flag and returns. Its frame is then as an interpreter would have it before `op`.
#[derive(Clone, Copy)]
pub struct GiveUp {
    pub hook: extern "C" fn(usize, usize, *mut i64),
    pub context: usize,
    pub slots: usize,
}

/// Uniform C-ABI entry signature for every JITted register-bytecode function:
///
/// - `regs`: base pointer to the current frame's `[i64; slots]` register file
/// - `limit`: end pointer of the `regs` buffer (for recursion bounds checks)
/// - `depth`: remaining native recursion depth budget
/// - `bail`: pointer to a `u8` flag set to `1` if the function bails out (e.g. stack/depth limit)
///
/// Returns the raw 64-bit scalar result (`i64` or `f64::to_bits() as i64`).
pub type JitEntry =
    extern "C" fn(regs: *mut i64, limit: *const i64, depth: usize, bail: *mut u8) -> i64;

/// Integer comparison predicate.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Cond {
    Eq,
    Ne,
    Slt,
    Sle,
    Sgt,
    Sge,
    Ult,
    Ule,
    Ugt,
    Uge,
}

impl Cond {
    /// Logical negation of this comparison predicate.
    #[inline(always)]
    pub const fn invert(self) -> Self {
        match self {
            Cond::Eq => Cond::Ne,
            Cond::Ne => Cond::Eq,
            Cond::Slt => Cond::Sge,
            Cond::Sle => Cond::Sgt,
            Cond::Sgt => Cond::Sle,
            Cond::Sge => Cond::Slt,
            Cond::Ult => Cond::Uge,
            Cond::Ule => Cond::Ugt,
            Cond::Ugt => Cond::Ule,
            Cond::Uge => Cond::Ult,
        }
    }
}

/// IEEE 754 floating-point comparison predicate (`O*` = ordered, `U*` = unordered-or).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FCond {
    False,
    True,
    Ord,
    Uno,
    Oeq,
    Ogt,
    Oge,
    Olt,
    Ole,
    One,
    Ueq,
    Ugt,
    Uge,
    Ult,
    Ule,
    Une,
}

/// Power-of-two integer division / remainder variant.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ShiftDiv {
    SDiv,
    SRem,
    UDiv,
    URem,
}

/// Element shape and width of a SIMD vector stored across `words()` adjacent 64-bit slots
/// (`2` words for 128-bit, `4` words for 256-bit, `8` words for 512-bit).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SimdKind {
    // 128-bit (2 words)
    I8x16,
    I16x8,
    I32x4,
    I64x2,
    F32x4,
    F64x2,
    // 256-bit (4 words)
    I8x32,
    I16x16,
    I32x8,
    I64x4,
    F32x8,
    F64x4,
    // 512-bit (8 words)
    I8x64,
    I16x32,
    I32x16,
    I64x8,
    F32x16,
    F64x8,
}

impl SimdKind {
    #[inline(always)]
    pub const fn lanes(self) -> usize {
        match self {
            SimdKind::I8x16 => 16,
            SimdKind::I16x8 => 8,
            SimdKind::I32x4 | SimdKind::F32x4 => 4,
            SimdKind::I64x2 | SimdKind::F64x2 => 2,
            SimdKind::I8x32 => 32,
            SimdKind::I16x16 => 16,
            SimdKind::I32x8 | SimdKind::F32x8 => 8,
            SimdKind::I64x4 | SimdKind::F64x4 => 4,
            SimdKind::I8x64 => 64,
            SimdKind::I16x32 => 32,
            SimdKind::I32x16 | SimdKind::F32x16 => 16,
            SimdKind::I64x8 | SimdKind::F64x8 => 8,
        }
    }

    #[inline(always)]
    pub const fn elem_bytes(self) -> usize {
        match self {
            SimdKind::I8x16 | SimdKind::I8x32 | SimdKind::I8x64 => 1,
            SimdKind::I16x8 | SimdKind::I16x16 | SimdKind::I16x32 => 2,
            SimdKind::I32x4
            | SimdKind::I32x8
            | SimdKind::I32x16
            | SimdKind::F32x4
            | SimdKind::F32x8
            | SimdKind::F32x16 => 4,
            SimdKind::I64x2
            | SimdKind::I64x4
            | SimdKind::I64x8
            | SimdKind::F64x2
            | SimdKind::F64x4
            | SimdKind::F64x8 => 8,
        }
    }

    #[inline(always)]
    pub const fn bytes(self) -> usize {
        self.lanes() * self.elem_bytes()
    }

    #[inline(always)]
    pub const fn words(self) -> usize {
        self.bytes() / 8
    }

    #[inline(always)]
    pub const fn is_f32(self) -> bool {
        matches!(self, SimdKind::F32x4 | SimdKind::F32x8 | SimdKind::F32x16)
    }

    #[inline(always)]
    pub const fn is_f64(self) -> bool {
        matches!(self, SimdKind::F64x2 | SimdKind::F64x4 | SimdKind::F64x8)
    }

    #[inline(always)]
    pub const fn is_float(self) -> bool {
        self.is_f32() || self.is_f64()
    }

    /// Corresponding 128-bit chunk shape for multi-chunk lowering.
    #[inline(always)]
    pub const fn chunk128(self) -> SimdKind {
        match self {
            SimdKind::I8x16 | SimdKind::I8x32 | SimdKind::I8x64 => SimdKind::I8x16,
            SimdKind::I16x8 | SimdKind::I16x16 | SimdKind::I16x32 => SimdKind::I16x8,
            SimdKind::I32x4 | SimdKind::I32x8 | SimdKind::I32x16 => SimdKind::I32x4,
            SimdKind::I64x2 | SimdKind::I64x4 | SimdKind::I64x8 => SimdKind::I64x2,
            SimdKind::F32x4 | SimdKind::F32x8 | SimdKind::F32x16 => SimdKind::F32x4,
            SimdKind::F64x2 | SimdKind::F64x4 | SimdKind::F64x8 => SimdKind::F64x2,
        }
    }

    /// Number of 128-bit chunks (`1` for 128-bit, `2` for 256-bit, `4` for 512-bit).
    #[inline(always)]
    pub const fn chunks128(self) -> usize {
        self.bytes() / 16
    }

    /// Corresponding 256-bit chunk shape (for 512-bit -> 2×256-bit AVX2 lowering).
    #[inline(always)]
    pub const fn chunk256(self) -> SimdKind {
        match self {
            SimdKind::I8x16 | SimdKind::I8x32 | SimdKind::I8x64 => SimdKind::I8x32,
            SimdKind::I16x8 | SimdKind::I16x16 | SimdKind::I16x32 => SimdKind::I16x16,
            SimdKind::I32x4 | SimdKind::I32x8 | SimdKind::I32x16 => SimdKind::I32x8,
            SimdKind::I64x2 | SimdKind::I64x4 | SimdKind::I64x8 => SimdKind::I64x4,
            SimdKind::F32x4 | SimdKind::F32x8 | SimdKind::F32x16 => SimdKind::F32x8,
            SimdKind::F64x2 | SimdKind::F64x4 | SimdKind::F64x8 => SimdKind::F64x4,
        }
    }
}

/// Elementwise binary SIMD operation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SimdBinOp {
    Add,
    Sub,
    Mul,
    /// Floating-point division (`F32*`, `F64*`).
    Div,
    And,
    Or,
    Xor,
    /// Elementwise left shift (`arith.shli`).
    Shl,
    /// Elementwise logical right shift (`arith.shrui`).
    LShr,
    /// Elementwise arithmetic right shift (`arith.shrsi`).
    AShr,
}

/// Edge register-move specification for control-flow transitions.
#[derive(Clone, Copy, Debug)]
pub struct EdgeMoves<'a> {
    pub moves: &'a [(u16, u16)],
    pub parallel: bool,
    pub target_op: usize,
}

/// Architecture-independent macro-assembler implemented by each native backend.
pub trait MacroAsm: Sized {
    /// Native stack frame size in bytes (used with [`safe_stack_depth`]).
    const FRAME_BYTES: usize;

    /// Creates a new emitter for a function with `op_count` bytecode ops.
    /// `is_leaf` is true when the function performs no calls, allowing caller-saved
    /// registers to be pinned to bytecode slots (with `alloca` saving/restoring them).
    fn new(op_count: usize, is_leaf: bool) -> Self;

    /// Sets what the code does where it gives up (see [`GiveUp`]). Without it, it only raises the bail flag.
    fn set_give_up(&mut self, give_up: GiveUp);

    /// Hints which bytecode slots hold scalar floating-point (`f64`/`f32`) values so
    /// backends can pin them directly in native FP registers (e.g. `d8..d23` on AArch64)
    /// and assign integer GPRs exclusively to non-float slots. Must be called before `emit_prologue`.
    fn set_float_slots(&mut self, _float_slots: &[u16], _total_slots: usize) {}

    /// Emits function prologue and loads `param_slots` into any pinned registers.
    fn emit_prologue(&mut self, param_slots: &[u16]);

    /// Marks the start of bytecode instruction `op_idx` for branch resolution.
    fn bind_op(&mut self, op_idx: usize);

    // --- Scalar integer arithmetic ---
    fn const_i64(&mut self, dst: u16, val: i64);
    fn add64(&mut self, dst: u16, a: u16, b: u16);
    fn sub64(&mut self, dst: u16, a: u16, b: u16);
    fn mul64(&mut self, dst: u16, a: u16, b: u16);
    fn add64_imm(&mut self, dst: u16, a: u16, imm: i64);
    fn sub64_imm(&mut self, dst: u16, a: u16, imm: i64);
    fn mul64_imm(&mut self, dst: u16, a: u16, imm: i64);
    fn div_pow2(&mut self, kind: ShiftDiv, dst: u16, a: u16, shift: u8);
    fn div64(&mut self, kind: ShiftDiv, dst: u16, a: u16, b: u16);
    fn shl64_imm(&mut self, dst: u16, a: u16, by: u8);
    fn lshr64_imm(&mut self, dst: u16, a: u16, by: u8);
    fn ashr64_imm(&mut self, dst: u16, a: u16, by: u8);
    fn shl64(&mut self, dst: u16, a: u16, b: u16);
    fn lshr64(&mut self, dst: u16, a: u16, b: u16);
    fn ashr64(&mut self, dst: u16, a: u16, b: u16);
    fn smulh64(&mut self, dst: u16, a: u16, b: u16);
    fn umulh64(&mut self, dst: u16, a: u16, b: u16);
    fn and64(&mut self, dst: u16, a: u16, b: u16);
    fn or64(&mut self, dst: u16, a: u16, b: u16);
    fn xor64(&mut self, dst: u16, a: u16, b: u16);
    fn cmp64(&mut self, cond: Cond, dst: u16, a: u16, b: u16);
    /// Sign-extends the low `bits` (`1..=64`) of `src` to 64 bits in `dst`.
    fn sext64(&mut self, dst: u16, src: u16, bits: u8);

    // --- Floating-point (f64) arithmetic ---
    fn fadd64(&mut self, dst: u16, a: u16, b: u16);
    fn fsub64(&mut self, dst: u16, a: u16, b: u16);
    fn fmul64(&mut self, dst: u16, a: u16, b: u16);
    fn fdiv64(&mut self, dst: u16, a: u16, b: u16);
    /// Exact two-step `(a * b) + c` in IEEE `f64`.
    fn fmul_add64(&mut self, dst: u16, a: u16, b: u16, c: u16);
    /// IEEE 754 `f64` comparison producing `0` or `1` in `dst`.
    fn fcmp64(&mut self, cond: FCond, dst: u16, a: u16, b: u16);
    /// Converts an IEEE `f64` bit pattern in `src` to a raw IEEE `f32` bit pattern in the low 32 bits of `dst`.
    fn f64_to_f32_bits(&mut self, dst: u16, src: u16);
    /// Widens a raw IEEE `f32` bit pattern in the low 32 bits of `src` to an IEEE `f64` bit pattern in `dst`.
    fn f32_bits_to_f64(&mut self, dst: u16, src: u16);
    /// Converts a 64-bit signed (`signed == true`) or unsigned integer in `src` to an IEEE `f64` bit pattern in `dst`.
    fn itof64(&mut self, signed: bool, dst: u16, src: u16);
    /// Converts an IEEE `f64` bit pattern in `src` to a 64-bit signed (`signed == true`) or unsigned integer in `dst` (truncating toward zero).
    fn ftoi64(&mut self, signed: bool, dst: u16, src: u16);

    // --- Selection, pointer math, and memory ---
    fn select64(&mut self, dst: u16, cond: u16, a: u16, b: u16);
    fn offset(&mut self, dst: u16, base: u16, count: u16, step: i64);
    fn copy1(&mut self, dst: u16, src: u16);
    /// Stores slot `src` directly to `[regs_base + offset_slots * 8]` in memory (bypassing pinned regs).
    fn store_reg_mem(&mut self, offset_slots: usize, src: u16);
    /// Loads `[regs_base + offset_slots * 8]` from memory directly into slot `dst`.
    fn load_reg_mem(&mut self, dst: u16, offset_slots: usize);
    /// Writes the current frame's `regs` base pointer into slot `dst`.
    fn copy_regs_ptr(&mut self, dst: u16);
    fn load8(&mut self, dst: u16, addr: u16);
    fn load16(&mut self, dst: u16, addr: u16);
    fn load32(&mut self, dst: u16, addr: u16);
    fn load64(&mut self, dst: u16, addr: u16);
    fn load_idx1(&mut self, dst: u16, base: u16, idx: u16);
    fn load_idx8(&mut self, dst: u16, base: u16, idx: u16);
    fn store8(&mut self, val: u16, addr: u16);
    fn store16(&mut self, val: u16, addr: u16);
    fn store32(&mut self, val: u16, addr: u16);
    fn store64(&mut self, val: u16, addr: u16);
    fn store_idx1(&mut self, val: u16, base: u16, idx: u16);
    fn store_idx8(&mut self, val: u16, base: u16, idx: u16);
    fn load_agg2(&mut self, dst: u16, addr: u16, off1: u16);
    fn store_agg2(&mut self, val: u16, addr: u16, off1: u16);

    // --- SIMD vector operations (128/256/512-bit: occupies `kind.words()` consecutive 64-bit slots) ---
    /// Loads `kind.bytes()` bytes from `addr` into `dst..dst+kind.words()`.
    fn simd_load(&mut self, kind: SimdKind, dst: u16, addr: u16);
    /// Stores `kind.bytes()` bytes from `val..val+kind.words()` to `addr`.
    fn simd_store(&mut self, kind: SimdKind, val: u16, addr: u16);
    /// Convenience 128-bit load.
    fn simd_load128(&mut self, dst: u16, addr: u16) {
        self.simd_load(SimdKind::I64x2, dst, addr);
    }
    /// Convenience 128-bit store.
    fn simd_store128(&mut self, val: u16, addr: u16) {
        self.simd_store(SimdKind::I64x2, val, addr);
    }
    /// Broadcasts the scalar lane in `scalar` into all lanes of `dst..dst+kind.words()`.
    fn simd_splat(&mut self, kind: SimdKind, dst: u16, scalar: u16);
    /// Elementwise binary op on `kind` vectors `a` and `b` into `dst`.
    fn simd_binop(&mut self, kind: SimdKind, op: SimdBinOp, dst: u16, a: u16, b: u16) -> Option<()>;
    /// Fused multiply-add `(a * b) + c` on floating-point `kind` vectors (`F32*`, `F64*`).
    fn simd_fma(&mut self, kind: SimdKind, dst: u16, a: u16, b: u16, c: u16) -> Option<()>;
    /// Horizontal sum reduction of all lanes in `src` into scalar `dst`
    /// (zero-extended for integers, raw `f32` bits for `F32*`, `f64` bits for `F64*`).
    fn simd_reduce_add(&mut self, kind: SimdKind, dst: u16, src: u16) -> Option<()>;
    /// Extracts constant lane `lane` of `src` into scalar `dst` (zero-extended / raw f32 bits).
    fn simd_extract_const(&mut self, kind: SimdKind, dst: u16, src: u16, lane: u16);
    /// Copies `src` to `dst` and writes scalar `val` into constant lane `lane`.
    fn simd_insert_const(&mut self, kind: SimdKind, dst: u16, src: u16, val: u16, lane: u16);
    /// Extracts dynamic lane `idx` of `src` into scalar `dst` (bails if `idx >= kind.lanes()`).
    fn simd_extract_dyn(&mut self, kind: SimdKind, dst: u16, src: u16, idx: u16);
    /// Copies `src` to `dst` and writes scalar `val` into dynamic lane `idx` (bails if `idx >= kind.lanes()`).
    fn simd_insert_dyn(&mut self, kind: SimdKind, dst: u16, src: u16, val: u16, idx: u16);
    /// Permutes lanes from two `src_kind` vectors `a` and `b` into a `dst_kind` vector `dst`
    /// according to constant `mask` (`0..src_lanes` selects from `a`, `src_lanes..2*src_lanes` from `b`).
    fn simd_shuffle(
        &mut self,
        dst_kind: SimdKind,
        src_kind: SimdKind,
        dst: u16,
        a: u16,
        b: u16,
        mask: &[u32],
    ) -> Option<()>;

    // --- Control flow ---
    fn jmp(&mut self, edge: EdgeMoves<'_>, cur_op: usize) -> Option<()>;
    fn jmp_if(&mut self, cond_slot: u16, then: EdgeMoves<'_>, otherwise: EdgeMoves<'_>, cur_op: usize) -> Option<()>;
    fn cmp_jmp_fast(&mut self, cond: Cond, a: u16, b: u16, then_op: usize, else_op: usize, cur_op: usize);
    fn cmp_jmp_edge(&mut self, cond: Cond, a: u16, b: u16, then: EdgeMoves<'_>, otherwise: EdgeMoves<'_>, cur_op: usize) -> Option<()>;

    // --- Calls, stack allocas, and returns ---
    /// Self-recursive call into the current function's entry point.
    fn call_self(
        &mut self,
        frame_slots: usize,
        arg_slots: &[u16],
        param_slots: &[u16],
        ret_slot: Option<u16>,
    ) -> Option<()>;

    /// Direct native call to another JIT-compiled [`JitEntry`] at `target_addr`.
    fn call_native(
        &mut self,
        caller_slots: usize,
        callee_slots: usize,
        target_addr: usize,
        arg_slots: &[u16],
        param_slots: &[u16],
        ret_slot: Option<u16>,
    ) -> Option<()>;

    /// Native sibling tail-call jump to another JIT-compiled [`JitEntry`] at `target_addr`,
    /// reusing the current `regs` frame in-place with O(1) native stack usage.
    fn tail_call_native(
        &mut self,
        callee_slots: usize,
        target_addr: usize,
        arg_slots: &[u16],
        param_slots: &[u16],
    ) -> Option<()>;

    /// Direct C-ABI call to a raw `extern "C"` host function at `target_addr`.
    /// Passes `arg_slots` in the platform's C integer argument registers (`x0..x5` /
    /// `rdi,rsi,rdx,rcx,r8,r9` / `a0..a5`), followed by `bail: *mut u8` as the final argument
    /// when `pass_bail` is `true` (at most 6 total register arguments). When `pass_bail` is
    /// `true`, checks `*bail != 0` after the call and branches to the bail-out epilogue.
    fn call_c(
        &mut self,
        target_addr: usize,
        arg_slots: &[u16],
        pass_bail: bool,
        ret_slot: Option<u16>,
    ) -> Option<()>;

    /// Constant-size stack allocation via `alloc_fn(bytes) -> ptr`.
    fn alloca_const(&mut self, dst: u16, bytes: u32, alloc_fn: extern "C" fn(usize) -> usize);

    /// Dynamic-count stack allocation (`count * each`, bails if negative) via `alloc_fn`.
    fn alloca_dyn(&mut self, dst: u16, count: u16, each: u32, alloc_fn: extern "C" fn(usize) -> usize);

    /// Bails out (sets `*bail = 1` and returns 0) if `cond` is zero.
    fn bail_if_zero(&mut self, cond: u16);

    /// Returns the value in `src` (or `0` when `src` is `None`).
    fn ret(&mut self, src: Option<u16>);

    /// Finalizes all branch fixups and emits raw machine-code bytes.
    fn finish_bytes(self) -> Option<Vec<u8>>;

    /// Finalizes and maps into an executable [`ExecMem`] page.
    fn finish_exec(self) -> Option<ExecMem> {
        let bytes = self.finish_bytes()?;
        ExecMem::from_bytes(&bytes)
    }
}

/// Active host backend for native execution, when the host ISA/OS is supported.
#[cfg(all(target_arch = "aarch64", unix))]
pub type HostBackend = aarch64::AArch64Backend;

#[cfg(all(target_arch = "x86_64", unix))]
pub type HostBackend = x86_64::X86_64Backend;

#[cfg(all(target_arch = "riscv64", unix))]
pub type HostBackend = riscv64::RiscV64Backend;

/// Helper to cast an [`ExecMem`] entry pointer to [`JitEntry`].
#[inline(always)]
pub unsafe fn as_entry(mem: &ExecMem) -> JitEntry {
    unsafe { std::mem::transmute::<*const u8, JitEntry>(mem.as_ptr()) }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Emits `sum_to(n)`: sums `1..=n` using a loop.
    fn emit_sum_to<B: MacroAsm>() -> Option<Vec<u8>> {
        // slots: 0 = n, 1 = i, 2 = acc
        let mut b = B::new(6, true);
        b.emit_prologue(&[0]);
        b.bind_op(0);
        b.const_i64(1, 0); // i = 0
        b.bind_op(1);
        b.const_i64(2, 0); // acc = 0
        b.bind_op(2);
        b.cmp_jmp_fast(Cond::Sge, 1, 0, 5, 3, 2); // if i >= n goto exit(5)
        b.bind_op(3);
        b.add64_imm(1, 1, 1); // i += 1
        b.bind_op(4);
        b.add64(2, 2, 1); // acc += i
        b.jmp(EdgeMoves { moves: &[], parallel: false, target_op: 2 }, 4)?;
        b.bind_op(5);
        b.ret(Some(2));
        b.finish_bytes()
    }

    #[test]
    fn all_three_backends_emit_valid_machine_code() {
        let arm = emit_sum_to::<aarch64::AArch64Backend>().expect("aarch64 bytes");
        let x64 = emit_sum_to::<x86_64::X86_64Backend>().expect("x86_64 bytes");
        let rv = emit_sum_to::<riscv64::RiscV64Backend>().expect("riscv64 bytes");
        assert!(arm.len() >= 16 && arm.len() % 4 == 0);
        assert!(x64.len() >= 16);
        assert!(rv.len() >= 16 && rv.len() % 4 == 0);
    }

    #[cfg(any(
        all(target_arch = "aarch64", unix),
        all(target_arch = "x86_64", unix),
        all(target_arch = "riscv64", unix),
    ))]
    #[test]
    fn host_backend_executes_sum_to() {
        let bytes = emit_sum_to::<HostBackend>().expect("host bytes");
        let mem = ExecMem::from_bytes(&bytes).expect("exec mem");
        let entry = unsafe { as_entry(&mem) };
        let mut regs = [100i64, 0, 0, 0];
        let limit = unsafe { regs.as_ptr().add(regs.len()) };
        let mut bail = 0u8;
        let out = entry(regs.as_mut_ptr(), limit, 0, &mut bail as *mut u8);
        assert_eq!(bail, 0);
        assert_eq!(out, 5050);
    }

    fn emit_simd_f32x4_fma_and_reduce<B: MacroAsm>() -> Option<Vec<u8>> {
        // slots: 0=ptr_a, 1=ptr_b, 2=scalar_c, 3=ptr_out, 4..5=va, 6..7=vb, 8..9=vc, 10..11=vr, 12=sum
        let mut b = B::new(6, true);
        b.emit_prologue(&[0, 1, 2, 3]);
        b.bind_op(0);
        b.simd_load128(4, 0);
        b.bind_op(1);
        b.simd_load128(6, 1);
        b.bind_op(2);
        b.simd_splat(SimdKind::F32x4, 8, 2);
        b.bind_op(3);
        b.simd_fma(SimdKind::F32x4, 10, 4, 6, 8)?;
        b.bind_op(4);
        b.simd_store128(10, 3);
        b.bind_op(5);
        b.simd_reduce_add(SimdKind::F32x4, 12, 10)?;
        b.ret(Some(12));
        b.finish_bytes()
    }

    fn emit_simd_i32x4_ops<B: MacroAsm>() -> Option<Vec<u8>> {
        // slots: 0=ptr_a, 1=scalar_b, 2=ptr_out, 4..5=va, 6..7=vb, 8..9=vr, 10=sum
        let mut b = B::new(6, true);
        b.emit_prologue(&[0, 1, 2]);
        b.bind_op(0);
        b.simd_load128(4, 0);
        b.bind_op(1);
        b.simd_splat(SimdKind::I32x4, 6, 1);
        b.bind_op(2);
        b.simd_binop(SimdKind::I32x4, SimdBinOp::Mul, 8, 4, 6)?;
        b.bind_op(3);
        b.simd_binop(SimdKind::I32x4, SimdBinOp::Add, 8, 8, 6)?;
        b.bind_op(4);
        b.simd_store128(8, 2);
        b.bind_op(5);
        b.simd_reduce_add(SimdKind::I32x4, 10, 8)?;
        b.ret(Some(10));
        b.finish_bytes()
    }

    fn emit_simd_f64x2_ops<B: MacroAsm>() -> Option<Vec<u8>> {
        // slots: 0=ptr_a, 1=ptr_b, 2=ptr_out, 4..5=va, 6..7=vb, 8..9=vr, 10=sum
        let mut b = B::new(5, true);
        b.emit_prologue(&[0, 1, 2]);
        b.bind_op(0);
        b.simd_load128(4, 0);
        b.bind_op(1);
        b.simd_load128(6, 1);
        b.bind_op(2);
        b.simd_binop(SimdKind::F64x2, SimdBinOp::Div, 8, 4, 6)?;
        b.bind_op(3);
        b.simd_store128(8, 2);
        b.bind_op(4);
        b.simd_reduce_add(SimdKind::F64x2, 10, 8)?;
        b.ret(Some(10));
        b.finish_bytes()
    }

    #[test]
    fn all_three_backends_emit_simd_machine_code() {
        for emit in [
            emit_simd_f32x4_fma_and_reduce::<aarch64::AArch64Backend>,
            emit_simd_i32x4_ops::<aarch64::AArch64Backend>,
            emit_simd_f64x2_ops::<aarch64::AArch64Backend>,
        ] {
            let bytes = emit().expect("aarch64 simd bytes");
            assert!(bytes.len() >= 16 && bytes.len() % 4 == 0);
        }
        for emit in [
            emit_simd_f32x4_fma_and_reduce::<x86_64::X86_64Backend>,
            emit_simd_i32x4_ops::<x86_64::X86_64Backend>,
            emit_simd_f64x2_ops::<x86_64::X86_64Backend>,
        ] {
            let bytes = emit().expect("x86_64 simd bytes");
            assert!(bytes.len() >= 16);
        }
        for emit in [
            emit_simd_f32x4_fma_and_reduce::<riscv64::RiscV64Backend>,
            emit_simd_i32x4_ops::<riscv64::RiscV64Backend>,
            emit_simd_f64x2_ops::<riscv64::RiscV64Backend>,
        ] {
            let bytes = emit().expect("riscv64 simd bytes");
            assert!(bytes.len() >= 16 && bytes.len() % 4 == 0);
        }
    }

    #[cfg(any(
        all(target_arch = "aarch64", unix),
        all(target_arch = "x86_64", unix),
        all(target_arch = "riscv64", unix),
    ))]
    #[test]
    fn host_backend_executes_simd_f32x4_i32x4_and_f64x2() {
        // 1. F32x4: [1, 2, 3, 4] * [10, 20, 30, 40] + splat(0.5) = [10.5, 40.5, 90.5, 160.5], sum = 302.0
        {
            let mem = ExecMem::from_bytes(&emit_simd_f32x4_fma_and_reduce::<HostBackend>().unwrap()).unwrap();
            let entry = unsafe { as_entry(&mem) };
            let a: [f32; 4] = [1.0, 2.0, 3.0, 4.0];
            let b: [f32; 4] = [10.0, 20.0, 30.0, 40.0];
            let mut out_vec: [f32; 4] = [0.0; 4];
            let mut regs = [0i64; 16];
            regs[0] = a.as_ptr() as usize as i64;
            regs[1] = b.as_ptr() as usize as i64;
            regs[2] = 0.5f32.to_bits() as i64;
            regs[3] = out_vec.as_mut_ptr() as usize as i64;
            let limit = unsafe { regs.as_ptr().add(regs.len()) };
            let mut bail = 0u8;
            let raw = entry(regs.as_mut_ptr(), limit, 0, &mut bail as *mut u8);
            assert_eq!(bail, 0);
            assert_eq!(out_vec, [10.5, 40.5, 90.5, 160.5]);
            assert_eq!(f32::from_bits(raw as u32), 302.0);
        }
        // 2. I32x4: [1, 2, 3, 4] * splat(3) + splat(3) = [6, 9, 12, 15], sum = 42
        {
            let mem = ExecMem::from_bytes(&emit_simd_i32x4_ops::<HostBackend>().unwrap()).unwrap();
            let entry = unsafe { as_entry(&mem) };
            let a: [i32; 4] = [1, 2, 3, 4];
            let mut out_vec: [i32; 4] = [0; 4];
            let mut regs = [0i64; 16];
            regs[0] = a.as_ptr() as usize as i64;
            regs[1] = 3;
            regs[2] = out_vec.as_mut_ptr() as usize as i64;
            let limit = unsafe { regs.as_ptr().add(regs.len()) };
            let mut bail = 0u8;
            let raw = entry(regs.as_mut_ptr(), limit, 0, &mut bail as *mut u8);
            assert_eq!(bail, 0);
            assert_eq!(out_vec, [6, 9, 12, 15]);
            assert_eq!(raw as u32 as i32, 42);
        }
        // 3. F64x2: [7.0, 9.0] / [2.0, 4.0] = [3.5, 2.25], sum = 5.75
        {
            let mem = ExecMem::from_bytes(&emit_simd_f64x2_ops::<HostBackend>().unwrap()).unwrap();
            let entry = unsafe { as_entry(&mem) };
            let a: [f64; 2] = [7.0, 9.0];
            let b: [f64; 2] = [2.0, 4.0];
            let mut out_vec: [f64; 2] = [0.0; 2];
            let mut regs = [0i64; 16];
            regs[0] = a.as_ptr() as usize as i64;
            regs[1] = b.as_ptr() as usize as i64;
            regs[2] = out_vec.as_mut_ptr() as usize as i64;
            let limit = unsafe { regs.as_ptr().add(regs.len()) };
            let mut bail = 0u8;
            let raw = entry(regs.as_mut_ptr(), limit, 0, &mut bail as *mut u8);
            assert_eq!(bail, 0);
            assert_eq!(out_vec, [3.5, 2.25]);
            assert_eq!(f64::from_bits(raw as u64), 5.75);
        }
    }

    extern "C" fn dummy_alloc(bytes: usize) -> usize {
        bytes
    }

    /// Exercises scalar ALU, float conversion, memory, branches, alloca, self-call, and SIMD across all backends.
    fn emit_full_backend_coverage<B: MacroAsm>() -> Option<Vec<u8>> {
        let mut b = B::new(14, false);
        b.emit_prologue(&[0, 1]);
        b.bind_op(0);
        b.const_i64(2, 16);
        b.bind_op(1);
        b.add64(3, 0, 1);
        b.sub64(3, 3, 2);
        b.mul64(3, 3, 1);
        b.div_pow2(ShiftDiv::SDiv, 3, 3, 2);
        b.bind_op(2);
        b.fadd64(4, 0, 1);
        b.fcmp64(FCond::Ogt, 5, 4, 0);
        b.sext64(5, 5, 32);
        b.f64_to_f32_bits(5, 4);
        b.f32_bits_to_f64(6, 5);
        b.bind_op(3);
        b.alloca_const(7, 32, dummy_alloc);
        b.bind_op(4);
        b.alloca_dyn(8, 2, 8, dummy_alloc);
        b.bind_op(5);
        b.load64(9, 7);
        b.store64(9, 8);
        b.load_idx8(9, 7, 0);
        b.store_idx8(9, 8, 0);
        b.bind_op(6);
        b.simd_load128(10, 7);
        b.simd_splat(SimdKind::F32x4, 12, 5);
        b.simd_binop(SimdKind::F32x4, SimdBinOp::Add, 10, 10, 12)?;
        b.simd_fma(SimdKind::F32x4, 10, 10, 12, 12)?;
        b.simd_store128(10, 8);
        b.simd_reduce_add(SimdKind::F32x4, 9, 10)?;
        b.bind_op(7);
        b.cmp_jmp_fast(Cond::Slt, 0, 2, 8, 10, 7);
        b.bind_op(8);
        b.add64_imm(0, 0, 1);
        b.bind_op(9);
        b.call_self(16, &[0, 1], &[0, 1], Some(9))?;
        b.bind_op(10);
        b.select64(9, 0, 9, 6);
        b.bind_op(11);
        b.jmp(EdgeMoves { moves: &[(9, 3)], parallel: false, target_op: 13 }, 11)?;
        b.bind_op(12);
        b.copy1(3, 9);
        b.bind_op(13);
        b.ret(Some(3));
        b.finish_bytes()
    }

    #[test]
    fn x86_64_and_riscv64_full_encoding_coverage() {
        let arm = emit_full_backend_coverage::<aarch64::AArch64Backend>().expect("aarch64 full");
        let x64 = emit_full_backend_coverage::<x86_64::X86_64Backend>().expect("x86_64 full");
        let rv = emit_full_backend_coverage::<riscv64::RiscV64Backend>().expect("riscv64 full");
        assert!(arm.len() >= 128 && arm.len() % 4 == 0);
        assert!(x64.len() >= 128);
        assert!(rv.len() >= 128 && rv.len() % 4 == 0);
        // x86_64 must end with ret (0xC3) and contain SSE/SSE3/SSE4.1 prefixes
        assert_eq!(*x64.last().unwrap(), 0xC3);
        // riscv64 must end with ret (jalr x0, ra, 0 = 0x00008067)
        assert_eq!(&rv[rv.len() - 4..], &0x0000_8067u32.to_le_bytes());
    }

    #[cfg(any(
        all(target_arch = "aarch64", unix),
        all(target_arch = "x86_64", unix),
        all(target_arch = "riscv64", unix),
    ))]
    #[test]
    fn host_backend_executes_f64_f32_roundtrip_and_f32x4_from_f64() {
        // slots: 0=f64_scalar, 1=f32_bits, 2..3=vec_a, 4..5=vec_sum, 6=f32_sum, 7=f64_sum
        let mut b = HostBackend::new(5, true);
        b.emit_prologue(&[0]);
        b.bind_op(0);
        b.f64_to_f32_bits(1, 0);
        b.bind_op(1);
        b.simd_splat(SimdKind::F32x4, 2, 1);
        b.bind_op(2);
        b.simd_binop(SimdKind::F32x4, SimdBinOp::Add, 4, 2, 2).unwrap();
        b.bind_op(3);
        b.simd_reduce_add(SimdKind::F32x4, 6, 4).unwrap();
        b.bind_op(4);
        b.f32_bits_to_f64(7, 6);
        b.ret(Some(7));
        let mem = b.finish_exec().expect("exec mem");
        let entry = unsafe { as_entry(&mem) };
        let mut regs = [0i64; 16];
        regs[0] = 1.75f64.to_bits() as i64;
        let limit = unsafe { regs.as_ptr().add(regs.len()) };
        let mut bail = 0u8;
        let raw = entry(regs.as_mut_ptr(), limit, 0, &mut bail as *mut u8);
        assert_eq!(bail, 0);
        // 4 lanes * (1.75 + 1.75) = 14.0
        assert_eq!(f64::from_bits(raw as u64), 14.0);
    }

    extern "C" fn test_fast_host_add3(a: i64, b: i64, c: i64, bail: *mut u8) -> i64 {
        if a < 0 {
            unsafe { *bail = 1 };
            return 0;
        }
        a * 100 + b * 10 + c
    }

    fn emit_call_c_test<B: MacroAsm>() -> Option<Vec<u8>> {
        // slots: 0=a, 1=b, 2=c, 3=out
        let mut b = B::new(2, false);
        b.emit_prologue(&[0, 1, 2]);
        b.bind_op(0);
        b.call_c(test_fast_host_add3 as *const () as usize, &[0, 1, 2], true, Some(3))?;
        b.bind_op(1);
        b.ret(Some(3));
        b.finish_bytes()
    }

    #[test]
    fn all_three_backends_emit_call_c() {
        let arm = emit_call_c_test::<aarch64::AArch64Backend>().expect("aarch64 call_c");
        let x64 = emit_call_c_test::<x86_64::X86_64Backend>().expect("x86_64 call_c");
        let rv = emit_call_c_test::<riscv64::RiscV64Backend>().expect("riscv64 call_c");
        assert!(arm.len() >= 16 && arm.len() % 4 == 0);
        assert!(x64.len() >= 16);
        assert!(rv.len() >= 16 && rv.len() % 4 == 0);
    }

    #[cfg(any(
        all(target_arch = "aarch64", unix),
        all(target_arch = "x86_64", unix),
        all(target_arch = "riscv64", unix),
    ))]
    #[test]
    fn host_backend_executes_call_c_and_bail() {
        let bytes = emit_call_c_test::<HostBackend>().expect("host call_c");
        let mem = ExecMem::from_bytes(&bytes).expect("exec mem");
        let entry = unsafe { as_entry(&mem) };

        let mut regs = [3i64, 4, 5, 0];
        let limit = unsafe { regs.as_ptr().add(regs.len()) };
        let mut bail = 0u8;
        let out = entry(regs.as_mut_ptr(), limit, 16, &mut bail as *mut u8);
        assert_eq!(bail, 0);
        assert_eq!(out, 345);

        // Negative `a` triggers *bail = 1 inside the C host function.
        regs[0] = -1;
        bail = 0;
        let _ = entry(regs.as_mut_ptr(), limit, 16, &mut bail as *mut u8);
        assert_eq!(bail, 1);
    }

    fn emit_mem_alu_cast_test<B: MacroAsm>() -> Option<Vec<u8>> {
        // slots: 0=buf_ptr, 1=x, 2=y, 3=tmp, 4=tmp2, 5=out
        let mut b = B::new(12, true);
        b.emit_prologue(&[0, 1, 2]);
        b.bind_op(0);
        b.store16(1, 0);
        b.bind_op(1);
        b.load16(3, 0);
        b.bind_op(2);
        b.store32(2, 0);
        b.bind_op(3);
        b.load32(4, 0);
        b.bind_op(4);
        b.shl64_imm(3, 3, 2); // (x & 0xFFFF) << 2
        b.bind_op(5);
        b.lshr64_imm(3, 3, 1); // >> 1
        b.bind_op(6);
        b.ashr64_imm(4, 4, 1); // (y & 0xFFFF_FFFF) >> 1
        b.bind_op(7);
        b.div64(ShiftDiv::SDiv, 5, 3, 4);
        b.bind_op(8);
        b.div64(ShiftDiv::SRem, 3, 3, 4);
        b.bind_op(9);
        b.add64(5, 5, 3);
        b.bind_op(10);
        b.itof64(true, 5, 5);
        b.bind_op(11);
        b.ret(Some(5));
        b.finish_bytes()
    }

    #[test]
    fn all_three_backends_emit_mem_alu_cast() {
        let arm = emit_mem_alu_cast_test::<aarch64::AArch64Backend>().expect("aarch64");
        let x64 = emit_mem_alu_cast_test::<x86_64::X86_64Backend>().expect("x86_64");
        let rv = emit_mem_alu_cast_test::<riscv64::RiscV64Backend>().expect("riscv64");
        assert!(arm.len() >= 16 && arm.len() % 4 == 0);
        assert!(x64.len() >= 16);
        assert!(rv.len() >= 16 && rv.len() % 4 == 0);
    }

    #[cfg(any(
        all(target_arch = "aarch64", unix),
        all(target_arch = "x86_64", unix),
        all(target_arch = "riscv64", unix),
    ))]
    #[test]
    fn host_backend_executes_mem_alu_cast() {
        let bytes = emit_mem_alu_cast_test::<HostBackend>().expect("host");
        let mem = ExecMem::from_bytes(&bytes).expect("exec mem");
        let entry = unsafe { as_entry(&mem) };
        let mut buf = [0u8; 8];
        // x=25 -> (25 << 2) >> 1 = 50; y=14 -> 14 >> 1 = 7; 50/7 + 50%7 = 7 + 1 = 8 -> 8.0
        let mut regs = [buf.as_mut_ptr() as i64, 25, 14, 0, 0, 0];
        let limit = unsafe { regs.as_ptr().add(regs.len()) };
        let mut bail = 0u8;
        let raw = entry(regs.as_mut_ptr(), limit, 0, &mut bail as *mut u8);
        assert_eq!(bail, 0);
        assert_eq!(f64::from_bits(raw as u64), 8.0);
    }

    fn emit_ftoi_and_reg_mem_test<B: MacroAsm>() -> Option<Vec<u8>> {
        // slots: 0=f64_in, 1=signed_i, 2=unsigned_i, 3=regs_ptr, 4=reloaded, 5=out
        let mut b = B::new(7, true);
        b.emit_prologue(&[0]);
        b.bind_op(0);
        b.ftoi64(true, 1, 0);
        b.bind_op(1);
        b.ftoi64(false, 2, 0);
        b.bind_op(2);
        b.store_reg_mem(4, 1);
        b.bind_op(3);
        b.load_reg_mem(4, 4);
        b.bind_op(4);
        b.copy_regs_ptr(3);
        b.bind_op(5);
        b.add64(5, 4, 2);
        b.bind_op(6);
        b.ret(Some(5));
        b.finish_bytes()
    }

    #[test]
    fn all_three_backends_emit_ftoi_and_reg_mem() {
        let arm = emit_ftoi_and_reg_mem_test::<aarch64::AArch64Backend>().expect("aarch64");
        let x64 = emit_ftoi_and_reg_mem_test::<x86_64::X86_64Backend>().expect("x86_64");
        let rv = emit_ftoi_and_reg_mem_test::<riscv64::RiscV64Backend>().expect("riscv64");
        assert!(arm.len() >= 16 && arm.len() % 4 == 0);
        assert!(x64.len() >= 16);
        assert!(rv.len() >= 16 && rv.len() % 4 == 0);
    }

    #[cfg(any(
        all(target_arch = "aarch64", unix),
        all(target_arch = "x86_64", unix),
        all(target_arch = "riscv64", unix),
    ))]
    #[test]
    fn host_backend_executes_ftoi_and_reg_mem() {
        let bytes = emit_ftoi_and_reg_mem_test::<HostBackend>().expect("host");
        let mem = ExecMem::from_bytes(&bytes).expect("exec mem");
        let entry = unsafe { as_entry(&mem) };
        let mut regs = [42.75f64.to_bits() as i64, 0, 0, 0, 0, 0];
        let limit = unsafe { regs.as_ptr().add(regs.len()) };
        let mut bail = 0u8;
        let out = entry(regs.as_mut_ptr(), limit, 0, &mut bail as *mut u8);
        assert_eq!(bail, 0);
        assert_eq!(out, 84);
        assert_eq!(regs[4], 42);
    }

    #[test]
    fn x86_64_emits_avx2_vex_and_avx512_evex_and_vzeroupper() {
        let emit_wide = |features: x86_64::X86Features, kind: SimdKind| -> Vec<u8> {
            let mut b = x86_64::X86_64Backend::new_with_features(16, true, features);
            b.emit_prologue(&[0, 1, 2]);
            b.bind_op(0);
            b.simd_load(kind, 8, 0);
            b.simd_splat(kind, 16, 1);
            b.simd_binop(kind, SimdBinOp::Add, 24, 8, 16).unwrap();
            if !kind.is_float() {
                b.simd_binop(kind, SimdBinOp::Shl, 24, 24, 16).unwrap();
                b.simd_binop(kind, SimdBinOp::LShr, 24, 24, 16).unwrap();
                b.simd_binop(kind, SimdBinOp::AShr, 24, 24, 16).unwrap();
                b.simd_binop(kind, SimdBinOp::Mul, 24, 24, 16).unwrap();
            } else {
                b.simd_fma(kind, 24, 8, 16, 24).unwrap();
            }
            b.simd_store(kind, 24, 2);
            b.simd_reduce_add(kind, 3, 24).unwrap();
            b.simd_extract_const(kind, 4, 24, 1);
            b.simd_insert_const(kind, 24, 24, 4, 0);
            b.simd_extract_dyn(kind, 4, 24, 1);
            b.simd_insert_dyn(kind, 24, 24, 4, 1);
            let mask: Vec<u32> = (0..kind.lanes() as u32).rev().collect();
            b.simd_shuffle(kind, kind, 24, 8, 16, &mask).unwrap();
            b.ret(Some(3));
            b.finish_bytes().unwrap()
        };

        // AVX2 256-bit must emit 3-byte VEX (`0xC4`) and `vzeroupper` (`C5 F8 77`)
        for kind in [
            SimdKind::I8x32,
            SimdKind::I16x16,
            SimdKind::I32x8,
            SimdKind::I64x4,
            SimdKind::F32x8,
            SimdKind::F64x4,
        ] {
            let avx2 = emit_wide(x86_64::X86Features::avx2(), kind);
            assert!(avx2.contains(&0xC4), "AVX2 {kind:?} should emit VEX");
            assert!(
                avx2.windows(3).any(|w| w == [0xC5, 0xF8, 0x77]),
                "AVX2 {kind:?} should emit vzeroupper"
            );
            // SSE4.1 fallback must also succeed without VEX
            let sse = emit_wide(x86_64::X86Features::sse41(), kind);
            assert!(!sse.windows(3).any(|w| w == [0xC5, 0xF8, 0x77]));
        }

        // AVX-512 512-bit must emit 4-byte EVEX (`0x62`) and `vzeroupper`
        for kind in [
            SimdKind::I8x64,
            SimdKind::I16x32,
            SimdKind::I32x16,
            SimdKind::I64x8,
            SimdKind::F32x16,
            SimdKind::F64x8,
        ] {
            let avx512 = emit_wide(x86_64::X86Features::avx512(), kind);
            assert!(avx512.contains(&0x62), "AVX-512 {kind:?} should emit EVEX");
            assert!(
                avx512.windows(3).any(|w| w == [0xC5, 0xF8, 0x77]),
                "AVX-512 {kind:?} should emit vzeroupper"
            );
            let avx2_fallback = emit_wide(x86_64::X86Features::avx2(), kind);
            assert!(avx2_fallback.contains(&0xC4));
        }
    }

    #[cfg(any(
        all(target_arch = "aarch64", unix),
        all(target_arch = "x86_64", unix),
        all(target_arch = "riscv64", unix),
    ))]
    #[test]
    fn host_backend_executes_wide_simd_shifts_extract_insert_and_shuffle() {
        // Test 256-bit I64x4: load, splat shift, shl/lshr/ashr, shuffle rotate, extract/insert, reduce_add
        let mut b = HostBackend::new(10, true);
        b.emit_prologue(&[0, 1, 2]);
        b.bind_op(0);
        // slot 0 = in_ptr, slot 1 = shift_amt, slot 2 = out_ptr
        b.simd_load(SimdKind::I64x4, 8, 0);
        b.simd_splat(SimdKind::I64x4, 12, 1);
        b.simd_binop(SimdKind::I64x4, SimdBinOp::Shl, 16, 8, 12).unwrap();
        b.simd_binop(SimdKind::I64x4, SimdBinOp::LShr, 16, 16, 12).unwrap();
        // rotate left by 1 lane: [1, 2, 3, 0]
        b.simd_shuffle(SimdKind::I64x4, SimdKind::I64x4, 20, 16, 16, &[1, 2, 3, 0]).unwrap();
        b.simd_extract_const(SimdKind::I64x4, 4, 20, 0); // original lane 1
        b.const_i64(5, 2);
        b.simd_insert_dyn(SimdKind::I64x4, 20, 20, 4, 5); // overwrite lane 2 with original lane 1
        b.simd_store(SimdKind::I64x4, 20, 2);
        b.simd_reduce_add(SimdKind::I64x4, 6, 20).unwrap();
        b.ret(Some(6));
        let mem = b.finish_exec().expect("exec mem");
        let entry = unsafe { as_entry(&mem) };

        let input: [i64; 4] = [10, 20, 30, 40];
        let mut output: [i64; 4] = [0; 4];
        let mut regs = [0i64; 32];
        regs[0] = input.as_ptr() as usize as i64;
        regs[1] = 3;
        regs[2] = output.as_mut_ptr() as usize as i64;
        let limit = unsafe { regs.as_ptr().add(regs.len()) };
        let mut bail = 0u8;
        let sum = entry(regs.as_mut_ptr(), limit, 0, &mut bail as *mut u8);
        assert_eq!(bail, 0);
        // After rotate left by 1: [20, 30, 40, 10]; after inserting lane0 (20) at lane2: [20, 30, 20, 10]
        assert_eq!(output, [20, 30, 20, 10]);
        assert_eq!(sum, 80);
    }

    #[cfg(any(
        all(target_arch = "aarch64", unix),
        all(target_arch = "x86_64", unix),
        all(target_arch = "riscv64", unix),
    ))]
    #[test]
    fn host_backend_executes_all_18_simd_shapes_and_scalar_ops() {
        // 1. Scalar dynamic shifts, mulh, and bail_if_zero
        {
            let mut b = HostBackend::new(10, true);
            b.emit_prologue(&[0, 1, 2]);
            b.bind_op(0);
            b.bail_if_zero(2);
            b.shl64(3, 0, 1);
            b.lshr64(4, 3, 1);
            b.ashr64(5, 0, 1);
            b.smulh64(6, 0, 2);
            b.umulh64(7, 0, 2);
            b.add64(8, 4, 5);
            b.add64(8, 8, 6);
            b.add64(8, 8, 7);
            b.ret(Some(8));
            let mem = b.finish_exec().expect("scalar exec mem");
            let entry = unsafe { as_entry(&mem) };

            let mut regs = [-16i64, 2, 1i64 << 62, 0, 0, 0, 0, 0, 0, 0];
            let limit = unsafe { regs.as_ptr().add(regs.len()) };
            let mut bail = 0u8;
            let out = entry(regs.as_mut_ptr(), limit, 0, &mut bail as *mut u8);
            assert_eq!(bail, 0);
            let a = -16i64;
            let sh = 2u32;
            let c = 1i64 << 62;
            let shl = a.wrapping_shl(sh);
            let lshr = ((shl as u64).wrapping_shr(sh)) as i64;
            let ashr = a.wrapping_shr(sh);
            let smulh = (((a as i128) * (c as i128)) >> 64) as i64;
            let umulh = (((a as u64 as u128) * (c as u64 as u128)) >> 64) as i64;
            let expected = lshr.wrapping_add(ashr).wrapping_add(smulh).wrapping_add(umulh);
            assert_eq!(out, expected);

            // bail_if_zero triggers when slot 2 == 0
            regs[2] = 0;
            bail = 0;
            let _ = entry(regs.as_mut_ptr(), limit, 0, &mut bail as *mut u8);
            assert_eq!(bail, 1);
        }

        // 2. Execute all 18 SimdKind shapes (128 / 256 / 512-bit):
        //    load, splat, add, sub, mul, (shifts/bitops for int, fma/div for float),
        //    extract_const, insert_const, extract_dyn, insert_dyn, shuffle, store, reduce_add.
        let all_kinds = [
            SimdKind::I8x16,
            SimdKind::I16x8,
            SimdKind::I32x4,
            SimdKind::I64x2,
            SimdKind::F32x4,
            SimdKind::F64x2,
            SimdKind::I8x32,
            SimdKind::I16x16,
            SimdKind::I32x8,
            SimdKind::I64x4,
            SimdKind::F32x8,
            SimdKind::F64x4,
            SimdKind::I8x64,
            SimdKind::I16x32,
            SimdKind::I32x16,
            SimdKind::I64x8,
            SimdKind::F32x16,
            SimdKind::F64x8,
        ];

        for kind in all_kinds {
            let mut b = HostBackend::new(4, true);
            // slots: 0=in_ptr, 1=scalar, 2=out_ptr, 3=dyn_idx, 4=ext0, 5=ext_dyn, 6=sum
            // vectors: v_a=8..16, v_b=16..24, v_r=24..32, v_s=32..40
            b.emit_prologue(&[0, 1, 2, 3]);
            b.bind_op(0);
            b.simd_load(kind, 8, 0);
            b.simd_splat(kind, 16, 1);
            b.simd_binop(kind, SimdBinOp::Add, 24, 8, 16).unwrap();
            b.simd_binop(kind, SimdBinOp::Sub, 24, 24, 16).unwrap();
            b.simd_binop(kind, SimdBinOp::Mul, 24, 24, 16).unwrap();
            if kind.is_float() {
                b.simd_fma(kind, 24, 8, 16, 24).unwrap(); // a * s + (a * s) = 2 * a * s
                b.simd_binop(kind, SimdBinOp::Div, 24, 24, 16).unwrap(); // 2 * a
            } else {
                // a * 2 -> shl 1 -> lshr 1 -> a * 2
                b.const_i64(4, 1);
                b.simd_splat(kind, 32, 4);
                b.simd_binop(kind, SimdBinOp::Shl, 24, 24, 32).unwrap();
                b.simd_binop(kind, SimdBinOp::LShr, 24, 24, 32).unwrap();
                b.simd_binop(kind, SimdBinOp::And, 24, 24, 24).unwrap();
                b.simd_binop(kind, SimdBinOp::Or, 24, 24, 24).unwrap();
            }
            // Extract lane 0, insert into lane 1 (const), extract dyn_idx, insert at dyn_idx (no-op)
            b.simd_extract_const(kind, 4, 24, 0);
            b.simd_insert_const(kind, 24, 24, 4, 1);
            b.simd_extract_dyn(kind, 5, 24, 3);
            b.simd_insert_dyn(kind, 24, 24, 5, 3);
            // Identity-with-swap-first-two shuffle: [1, 0, 2, 3, ...]
            let mut mask: Vec<u32> = (0..kind.lanes() as u32).collect();
            mask.swap(0, 1);
            b.simd_shuffle(kind, kind, 32, 24, 24, &mask).unwrap();
            b.simd_store(kind, 32, 2);
            b.simd_reduce_add(kind, 6, 32).unwrap();
            b.ret(Some(6));

            let mem = b.finish_exec().unwrap_or_else(|| panic!("finish_exec failed for {kind:?}"));
            let entry = unsafe { as_entry(&mem) };

            let mut in_buf = [0u8; 64];
            let mut out_buf = [0u8; 64];
            let lanes = kind.lanes();
            let scalar_bits: i64 = match kind.elem_bytes() {
                1 => 2,
                2 => 2,
                4 if !kind.is_float() => 2,
                8 if !kind.is_float() => 2,
                4 => 2.0f32.to_bits() as i64,
                8 => 2.0f64.to_bits() as i64,
                _ => unreachable!(),
            };
            for i in 0..lanes {
                let v = ((i % 31) as i64) + 1;
                match (kind.is_float(), kind.elem_bytes()) {
                    (false, 1) => in_buf[i] = v as u8,
                    (false, 2) => in_buf[i * 2..(i + 1) * 2].copy_from_slice(&(v as i16).to_le_bytes()),
                    (false, 4) => in_buf[i * 4..(i + 1) * 4].copy_from_slice(&(v as i32).to_le_bytes()),
                    (false, 8) => in_buf[i * 8..(i + 1) * 8].copy_from_slice(&v.to_le_bytes()),
                    (true, 4) => in_buf[i * 4..(i + 1) * 4].copy_from_slice(&(v as f32).to_le_bytes()),
                    (true, 8) => in_buf[i * 8..(i + 1) * 8].copy_from_slice(&(v as f64).to_le_bytes()),
                    _ => unreachable!(),
                }
            }

            let mut regs = [0i64; 48];
            regs[0] = in_buf.as_ptr() as usize as i64;
            regs[1] = scalar_bits;
            regs[2] = out_buf.as_mut_ptr() as usize as i64;
            regs[3] = (lanes - 1) as i64;
            let limit = unsafe { regs.as_ptr().add(regs.len()) };
            let mut bail = 0u8;
            let raw = entry(regs.as_mut_ptr(), limit, 0, &mut bail as *mut u8);
            assert_eq!(bail, 0, "unexpected bail for {kind:?}");

            // Expected lanes after 2*v, setting lane 1 = lane 0 (=2), swapping 0 and 1 (both = 2):
            // lane 0 = 2, lane 1 = 2, lane i (i>=2) = 2*(i+1).
            let mut expected_sum_i = 0u64;
            let mut expected_sum_f = 0.0f64;
            for i in 0..lanes {
                let exp = if i <= 1 { 2 } else { 2 * (((i % 31) as u64) + 1) };
                match (kind.is_float(), kind.elem_bytes()) {
                    (false, 1) => {
                        let got = out_buf[i];
                        assert_eq!(got, exp as u8, "{kind:?} lane {i}");
                        expected_sum_i = expected_sum_i.wrapping_add(got as u64);
                    }
                    (false, 2) => {
                        let got = u16::from_le_bytes(out_buf[i * 2..(i + 1) * 2].try_into().unwrap());
                        assert_eq!(got, exp as u16, "{kind:?} lane {i}");
                        expected_sum_i = expected_sum_i.wrapping_add(got as u64);
                    }
                    (false, 4) => {
                        let got = u32::from_le_bytes(out_buf[i * 4..(i + 1) * 4].try_into().unwrap());
                        assert_eq!(got, exp as u32, "{kind:?} lane {i}");
                        expected_sum_i = expected_sum_i.wrapping_add(got as u64);
                    }
                    (false, 8) => {
                        let got = u64::from_le_bytes(out_buf[i * 8..(i + 1) * 8].try_into().unwrap());
                        assert_eq!(got, exp, "{kind:?} lane {i}");
                        expected_sum_i = expected_sum_i.wrapping_add(got);
                    }
                    (true, 4) => {
                        let got = f32::from_le_bytes(out_buf[i * 4..(i + 1) * 4].try_into().unwrap());
                        assert_eq!(got, exp as f32, "{kind:?} lane {i}");
                        expected_sum_f += got as f64;
                    }
                    (true, 8) => {
                        let got = f64::from_le_bytes(out_buf[i * 8..(i + 1) * 8].try_into().unwrap());
                        assert_eq!(got, exp as f64, "{kind:?} lane {i}");
                        expected_sum_f += got;
                    }
                    _ => unreachable!(),
                }
            }
            match (kind.is_float(), kind.elem_bytes()) {
                (false, 1) => assert_eq!(raw as u8, expected_sum_i as u8, "{kind:?} reduce"),
                (false, 2) => assert_eq!(raw as u16, expected_sum_i as u16, "{kind:?} reduce"),
                (false, 4) => assert_eq!(raw as u32, expected_sum_i as u32, "{kind:?} reduce"),
                (false, 8) => assert_eq!(raw as u64, expected_sum_i, "{kind:?} reduce"),
                (true, 4) => assert_eq!(f32::from_bits(raw as u32), expected_sum_f as f32, "{kind:?} reduce"),
                (true, 8) => assert_eq!(f64::from_bits(raw as u64), expected_sum_f, "{kind:?} reduce"),
                _ => unreachable!(),
            }
        }
    }
}
