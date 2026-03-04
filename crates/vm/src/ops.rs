/// Byte encoding of the calling convention for FFI call instructions.
/// Passed as `cc:u8` in CallFfi / CallFfiPtr / CallFfiVarargs / MakeCallback.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum CallingConv {
    /// Platform default C ABI (cdecl on x86, SysV64 on x86-64 Linux/macOS, Win64 on Windows).
    C = 0,
    /// System V AMD64 ABI (Linux, macOS, BSDs).
    SysV64 = 1,
    /// Microsoft x64 ABI (Windows).
    Win64 = 2,
    /// 32-bit Windows stdcall (callee cleans stack).
    Stdcall = 3,
    /// 32-bit Windows fastcall (first two args in ECX/EDX).
    Fastcall = 4,
    /// Microsoft vectorcall (passes vectors in XMM/YMM registers).
    Vectorcall = 5,
}

impl From<u8> for CallingConv {
    fn from(value: u8) -> Self {
        match value {
            0 => CallingConv::C,
            1 => CallingConv::SysV64,
            2 => CallingConv::Win64,
            3 => CallingConv::Stdcall,
            4 => CallingConv::Fastcall,
            5 => CallingConv::Vectorcall,
            // Fallback to C ABI for invalid values
            _ => CallingConv::C,
        }
    }
}

/// Byte encoding for atomic memory ordering.
/// Passed as `order:u8` in all atomic instructions and Fence.
/// Maps directly to the C++/Rust memory model orderings.
///
/// On x86: Relaxed/Acquire loads and Release stores compile to plain MOV.
/// On ARM: Acquire → LDAR, Release → STLR, SeqCst → DMB ISH barriers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum MemOrder {
    Relaxed = 0,
    Acquire = 1,
    Release = 2,
    AcqRel = 3,
    SeqCst = 4,
}

impl From<u8> for MemOrder {
    fn from(value: u8) -> Self {
        match value {
            0 => MemOrder::Relaxed,
            1 => MemOrder::Acquire,
            2 => MemOrder::Release,
            3 => MemOrder::AcqRel,
            4 => MemOrder::SeqCst,
            // Default to SeqCst for safety if an invalid value is passed
            _ => MemOrder::SeqCst,
        }
    }
}

// It's also very useful to provide a mapping to Rust's native Atomic Ordering
impl From<MemOrder> for std::sync::atomic::Ordering {
    fn from(order: MemOrder) -> Self {
        match order {
            MemOrder::Relaxed => std::sync::atomic::Ordering::Relaxed,
            MemOrder::Acquire => std::sync::atomic::Ordering::Acquire,
            MemOrder::Release => std::sync::atomic::Ordering::Release,
            MemOrder::AcqRel => std::sync::atomic::Ordering::AcqRel,
            MemOrder::SeqCst => std::sync::atomic::Ordering::SeqCst,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum TrapCode {
    /// Explicit user trap with no specific cause.
    Explicit = 0x00,
    /// Integer division or remainder by zero.
    DivByZero = 0x01,
    /// Signed division overflow (MIN / -1).
    DivOverflow = 0x02,
    /// Array / slice / pointer out-of-bounds access.
    OutOfBounds = 0x03,
    /// Null pointer dereference.
    NullDeref = 0x04,
    /// Stack overflow (call depth exceeded).
    StackOverflow = 0x05,
    /// Integer cast out of range (e.g. FPToSI with NaN or infinite input).
    CastOutOfRange = 0x06,
    /// Heap allocation failure treated as fatal (from HeapAlloc in CTFE mode).
    AllocFailed = 0x07,
    /// Use of an undef / poison value.
    UseOfUndef = 0x08,
    /// CtfeAssert condition was false.
    AssertFailed = 0x09,
    /// HeapFree was given a pointer with the wrong origin (e.g. an AllocStack pointer).
    BadFree = 0x0A,
    /// Arithmetic overflow in HeapAllocZeroed count*size.
    SizeOverflow = 0x0B,
    /// Memory was freed more than once.
    DoubleFree = 0x0C,
    /// Allocator metadata or canary bytes were overwritten (heap corruption).
    HeapCorruption = 0x0D,
    /// Memory was accessed after being freed.
    UseAfterFree = 0x0E,
    /// ThreadSpawn failed (OS resource limit reached or CTFE spawn limit exceeded).
    ThreadSpawnFailed = 0x10,
    /// ThreadJoin called on a handle that was already joined or detached.
    ThreadAlreadyDone = 0x11,
    /// A thread panicked (unhandled trap propagated across a thread boundary).
    ThreadPanic = 0x12,
    /// CoroResume called on a coroutine that is Running or Done.
    BadCoroState = 0x13,
    /// CoroYield called from outside any coroutine (e.g., from the root thread).
    CoroYieldOutside = 0x14,
    /// CoroDestroy called on a Running coroutine.
    CoroDestroyRunning = 0x15,
    /// Invalid atomic operation
    InvalidAtomic = 0x16,
    /// Bad reallocation
    BadRealloc = 0x17,
}

impl TrapCode {
    pub(crate) fn try_from(code: u8) -> Option<TrapCode> {
        match code {
            0x00 => Some(TrapCode::Explicit),
            0x01 => Some(TrapCode::DivByZero),
            0x02 => Some(TrapCode::DivOverflow),
            0x03 => Some(TrapCode::OutOfBounds),
            0x04 => Some(TrapCode::NullDeref),
            0x05 => Some(TrapCode::StackOverflow),
            0x06 => Some(TrapCode::CastOutOfRange),
            0x07 => Some(TrapCode::AllocFailed),
            0x08 => Some(TrapCode::UseOfUndef),
            0x09 => Some(TrapCode::AssertFailed),
            0x0A => Some(TrapCode::BadFree),
            0x0B => Some(TrapCode::SizeOverflow),
            0x0C => Some(TrapCode::DoubleFree),
            0x0D => Some(TrapCode::HeapCorruption),
            0x0E => Some(TrapCode::UseAfterFree),
            0x10 => Some(TrapCode::ThreadSpawnFailed),
            0x11 => Some(TrapCode::ThreadAlreadyDone),
            0x12 => Some(TrapCode::ThreadPanic),
            0x13 => Some(TrapCode::BadCoroState),
            0x14 => Some(TrapCode::CoroYieldOutside),
            0x15 => Some(TrapCode::CoroDestroyRunning),
            _ => None,
        }
    }
}

#[macro_export]
macro_rules! define_ops {
    (
        $(
            $(#[$attr:meta])*
            $variant:ident = $byte:literal, $encoding:literal
        ),* $(,)?
    ) => {
        #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
        #[repr(u8)]
        pub(crate) enum Op {
            $(
                $(#[$attr])*
                $variant = $byte,
            )*
        }

        impl Op {
            /// Decode one opcode byte. Returns None for unknown bytes.
            pub fn from_byte(b: u8) -> Option<Self> {
                match b {
                    $( $byte => Some(Self::$variant), )*
                    _ => None,
                }
            }

            /// Human-readable wire encoding description (for disassembly / docs).
            pub fn encoding(self) -> &'static str {
                match self {
                    $( Self::$variant => $encoding, )*
                }
            }
        }
    };
}

// =============================================================================
//
// TYPE SYSTEM REMINDER
//
// Every value in this VM is a vector type vec<N, ElemTy>.
// Scalars are vec<1, ElemTy> — there is no separate scalar kind.
//
// Consequences:
//   - All arithmetic ops are lane-wise. On vec<1> this is scalar arithmetic.
//   - Comparisons return bool<N> where N matches the operand lane count.
//   - Branch / Switch / BranchZero require vec<1> operands.
//     Use AllTrue or AnyTrue to reduce a wider bool<N> first.
//   - Reduce* ops return vec<1> (the horizontal reduction result).
//   - ExtractLane returns vec<1>, not a raw scalar.
//   - InsertLane expects a vec<1> for the scalar argument.
//   - Splat widens vec<1> → vec<N>. It is the only op that increases lane count.
//   - WidenLo / WidenHi widen element type, keeping or halving lane count.
//   - FFI call arguments and return values must all be vec<1>. The type checker
//     rejects vec<N> (N>1) at FFI boundaries because C has no lane abstraction.
//   - Overflow-checked ops (SAddOv etc.) write a bool<N> overflow mask to `ov`,
//     which for vec<1> operands is a bool<1> scalar flag.
//   - All pointer values are vec<1, ptr<T>>.
//
// =============================================================================

define_ops! {

    // =========================================================================
    // MARK: Constants
    //
    // All constant ops produce a vec<N> with every lane set to the given value.
    // N is encoded in the TypeId. For vec<1> types this is a scalar constant.
    // =========================================================================

    /// Every lane = sign_extend(imm64) to the element integer type.
    ConstInt        = 0x01, "TypeId dst:Reg imm:i64le",
    /// Every lane = reinterpret(imm_u64) as the element float type.
    ConstFloat      = 0x02, "TypeId dst:Reg imm:u64le",
    /// Every lane = val (must be 0 or 1).
    ConstBool       = 0x03, "TypeId dst:Reg val:u8",
    /// Every lane = Unicode scalar value cp.
    ConstChar       = 0x04, "TypeId dst:Reg cp:u32le",
    /// dst = undef (poison). Any lane read in CTFE traps with UseOfUndef.
    /// In release JIT mode the backend may treat uses as unreachable.
    Undef           = 0x05, "TypeId dst:Reg",
    /// dst = constant vector loaded verbatim from the module data segment.
    ConstData       = 0x06, "TypeId dst:Reg data_id:u32le",
    /// dst = typed null pointer. TypeId must be a pointer type. Always vec<1>.
    ConstNull       = 0x07, "TypeId dst:Reg",
    /// dst = address of a VM function as a callable function pointer. vec<1, fnptr>.
    FuncAddr        = 0x08, "dst:Reg fn:u32le",
    /// dst = address of a native symbol from the extern symbol table. vec<1, ptr>.
    NativeAddr      = 0x09, "dst:Reg is_static:u8 symbol_id:u32le",

    // =========================================================================
    // MARK: Integer arithmetic
    //
    // All ops are lane-wise over vec<N>. For vec<1> this is scalar arithmetic.
    // Type errors (wrong lane count, wrong element type) trap in CTFE and are
    // undefined behaviour in release JIT mode.
    // =========================================================================

    Add             = 0x10, "TypeId dst:Reg lhs:Reg rhs:Reg",
    Sub             = 0x11, "TypeId dst:Reg lhs:Reg rhs:Reg",
    Mul             = 0x12, "TypeId dst:Reg lhs:Reg rhs:Reg",
    /// Signed division. Traps DivByZero on rhs==0. Traps DivOverflow on MIN/-1.
    SDiv            = 0x13, "TypeId dst:Reg lhs:Reg rhs:Reg",
    /// Unsigned division. Traps DivByZero on rhs==0.
    UDiv            = 0x14, "TypeId dst:Reg lhs:Reg rhs:Reg",
    /// Signed remainder. Traps DivByZero on rhs==0.
    SRem            = 0x15, "TypeId dst:Reg lhs:Reg rhs:Reg",
    /// Unsigned remainder. Traps DivByZero on rhs==0.
    URem            = 0x16, "TypeId dst:Reg lhs:Reg rhs:Reg",
    /// Logical shift left. Shift amount is taken modulo element bit-width.
    Shl             = 0x17, "TypeId dst:Reg lhs:Reg rhs:Reg",
    /// Logical shift right (zero-fill). Shift amount modulo bit-width.
    LShr            = 0x18, "TypeId dst:Reg lhs:Reg rhs:Reg",
    /// Arithmetic shift right (sign-fill). Shift amount modulo bit-width.
    AShr            = 0x19, "TypeId dst:Reg lhs:Reg rhs:Reg",
    And             = 0x1A, "TypeId dst:Reg lhs:Reg rhs:Reg",
    Or              = 0x1B, "TypeId dst:Reg lhs:Reg rhs:Reg",
    Xor             = 0x1C, "TypeId dst:Reg lhs:Reg rhs:Reg",
    /// Two's complement negation (lane-wise).
    Neg             = 0x1D, "TypeId dst:Reg src:Reg",
    /// Bitwise NOT (lane-wise).
    Not             = 0x1E, "TypeId dst:Reg src:Reg",
    /// Count leading zeros (lane-wise). Result has same type as src.
    Clz             = 0x1F, "TypeId dst:Reg src:Reg",
    /// Count trailing zeros (lane-wise).
    Ctz             = 0x20, "TypeId dst:Reg src:Reg",
    /// Population count / Hamming weight (lane-wise).
    Popcnt          = 0x21, "TypeId dst:Reg src:Reg",
    /// Rotate left (lane-wise). Amount modulo bit-width.
    Rol             = 0x22, "TypeId dst:Reg lhs:Reg rhs:Reg",
    /// Rotate right (lane-wise). Amount modulo bit-width.
    Ror             = 0x23, "TypeId dst:Reg lhs:Reg rhs:Reg",
    /// Byte-swap (lane-wise). Reverses byte order within each lane.
    /// Useful for endian conversion. Element must be ≥ 16 bits.
    BSwap           = 0x24, "TypeId dst:Reg src:Reg",
    /// Signed absolute value (lane-wise). Traps on MIN (no positive representation).
    AbsI            = 0x25, "TypeId dst:Reg src:Reg",
    /// Signed minimum (lane-wise).
    SMin            = 0x26, "TypeId dst:Reg lhs:Reg rhs:Reg",
    /// Signed maximum (lane-wise).
    SMax            = 0x27, "TypeId dst:Reg lhs:Reg rhs:Reg",
    /// Unsigned minimum (lane-wise).
    UMin            = 0x28, "TypeId dst:Reg lhs:Reg rhs:Reg",
    /// Unsigned maximum (lane-wise).
    UMax            = 0x29, "TypeId dst:Reg lhs:Reg rhs:Reg",

    // Saturating arithmetic ---------------------------------------------------

    /// Signed saturating add. Clamps per lane to [INT_MIN, INT_MAX].
    SAddSat         = 0x2A, "TypeId dst:Reg lhs:Reg rhs:Reg",
    /// Unsigned saturating add. Clamps per lane to [0, UINT_MAX].
    UAddSat         = 0x2B, "TypeId dst:Reg lhs:Reg rhs:Reg",
    /// Signed saturating subtract.
    SSubSat         = 0x2C, "TypeId dst:Reg lhs:Reg rhs:Reg",
    /// Unsigned saturating subtract. Clamps per lane to 0.
    USubSat         = 0x2D, "TypeId dst:Reg lhs:Reg rhs:Reg",

    // Overflow-checked arithmetic ---------------------------------------------
    //
    // `dst` receives the wrapped mathematical result (same TypeId as operands).
    // `ov`  receives a bool<N> overflow/carry mask (true = overflow in that lane).
    // For vec<1> operands, ov is a bool<1> flag — equivalent to a CPU carry/
    // overflow flag. The JIT backend emits native overflow-flagged instructions
    // (e.g. x86 ADD + JO, ARM ADDS + BVS) and maps ov to the flag register.

    /// Signed addition with overflow detection.
    SAddOv          = 0x2E, "TypeId dst:Reg ov:Reg lhs:Reg rhs:Reg",
    /// Unsigned addition with carry detection.
    UAddOv          = 0x2F, "TypeId dst:Reg ov:Reg lhs:Reg rhs:Reg",
    /// Signed subtraction with overflow detection.
    SSubOv          = 0x30, "TypeId dst:Reg ov:Reg lhs:Reg rhs:Reg",
    /// Unsigned subtraction with borrow detection.
    USubOv          = 0x31, "TypeId dst:Reg ov:Reg lhs:Reg rhs:Reg",
    /// Signed multiplication with overflow detection.
    SMulOv          = 0x32, "TypeId dst:Reg ov:Reg lhs:Reg rhs:Reg",
    /// Unsigned multiplication with overflow detection.
    UMulOv          = 0x33, "TypeId dst:Reg ov:Reg lhs:Reg rhs:Reg",

    // =========================================================================
    // MARK: Float arithmetic
    //
    // Lane-wise over vec<N>. For vec<1> this is scalar float arithmetic.
    // All ops follow IEEE 754 unless noted otherwise.
    // =========================================================================

    FAdd            = 0x40, "TypeId dst:Reg lhs:Reg rhs:Reg",
    FSub            = 0x41, "TypeId dst:Reg lhs:Reg rhs:Reg",
    FMul            = 0x42, "TypeId dst:Reg lhs:Reg rhs:Reg",
    FDiv            = 0x43, "TypeId dst:Reg lhs:Reg rhs:Reg",
    /// IEEE 754 remainder (not the truncating C fmod).
    FRem            = 0x44, "TypeId dst:Reg lhs:Reg rhs:Reg",
    FNeg            = 0x45, "TypeId dst:Reg src:Reg",
    FAbs            = 0x46, "TypeId dst:Reg src:Reg",
    FSqrt           = 0x47, "TypeId dst:Reg src:Reg",
    FFloor          = 0x48, "TypeId dst:Reg src:Reg",
    FCeil           = 0x49, "TypeId dst:Reg src:Reg",
    /// Truncate toward zero (like C trunc, not the integer Trunc op).
    FTrunc          = 0x4A, "TypeId dst:Reg src:Reg",
    /// Round to nearest, ties to even.
    FRound          = 0x4B, "TypeId dst:Reg src:Reg",
    /// Fused multiply-add: dst = a*b + c with a single rounding (lane-wise).
    Fma             = 0x4C, "TypeId dst:Reg a:Reg b:Reg c:Reg",
    /// IEEE 754 minimum (NaN-propagating).
    FMin            = 0x4D, "TypeId dst:Reg lhs:Reg rhs:Reg",
    /// IEEE 754 maximum (NaN-propagating).
    FMax            = 0x4E, "TypeId dst:Reg lhs:Reg rhs:Reg",
    /// IEEE 754 copysign: dst = magnitude from mag, sign bit from sign.
    FCopySign       = 0x4F, "TypeId dst:Reg mag:Reg sign:Reg",

    // =========================================================================
    // MARK: Comparisons
    //
    // src_TypeId encodes the operand type (element type + lane count N).
    // Result type is always bool<N> (same N as operands).
    // For vec<1> operands the result is bool<1>, i.e. a scalar boolean.
    //
    // To use a comparison result as a branch condition, reduce with AllTrue
    // or AnyTrue first (both are identity on bool<1>).
    // =========================================================================

    CmpEq           = 0x50, "src_TypeId dst:Reg lhs:Reg rhs:Reg",
    CmpNe           = 0x51, "src_TypeId dst:Reg lhs:Reg rhs:Reg",
    CmpSLt          = 0x52, "src_TypeId dst:Reg lhs:Reg rhs:Reg",
    CmpSLe          = 0x53, "src_TypeId dst:Reg lhs:Reg rhs:Reg",
    CmpSGt          = 0x54, "src_TypeId dst:Reg lhs:Reg rhs:Reg",
    CmpSGe          = 0x55, "src_TypeId dst:Reg lhs:Reg rhs:Reg",
    CmpULt          = 0x56, "src_TypeId dst:Reg lhs:Reg rhs:Reg",
    CmpULe          = 0x57, "src_TypeId dst:Reg lhs:Reg rhs:Reg",
    CmpUGt          = 0x58, "src_TypeId dst:Reg lhs:Reg rhs:Reg",
    CmpUGe          = 0x59, "src_TypeId dst:Reg lhs:Reg rhs:Reg",
    /// Ordered float comparison: result is false if either operand is NaN.
    FCmpOEq         = 0x5A, "src_TypeId dst:Reg lhs:Reg rhs:Reg",
    FCmpONe         = 0x5B, "src_TypeId dst:Reg lhs:Reg rhs:Reg",
    FCmpOLt         = 0x5C, "src_TypeId dst:Reg lhs:Reg rhs:Reg",
    FCmpOLe         = 0x5D, "src_TypeId dst:Reg lhs:Reg rhs:Reg",
    FCmpOGt         = 0x5E, "src_TypeId dst:Reg lhs:Reg rhs:Reg",
    FCmpOGe         = 0x5F, "src_TypeId dst:Reg lhs:Reg rhs:Reg",
    /// Unordered float comparison: result is true if either operand is NaN.
    FCmpUEq         = 0x60, "src_TypeId dst:Reg lhs:Reg rhs:Reg",
    FCmpUNe         = 0x61, "src_TypeId dst:Reg lhs:Reg rhs:Reg",
    FCmpULt         = 0x62, "src_TypeId dst:Reg lhs:Reg rhs:Reg",
    FCmpULe         = 0x63, "src_TypeId dst:Reg lhs:Reg rhs:Reg",
    FCmpUGt         = 0x64, "src_TypeId dst:Reg lhs:Reg rhs:Reg",
    FCmpUGe         = 0x65, "src_TypeId dst:Reg lhs:Reg rhs:Reg",
    /// True per lane if the value is NaN.
    FIsNan          = 0x66, "src_TypeId dst:Reg src:Reg",
    /// True per lane if the value is positive or negative infinity.
    FIsInf          = 0x67, "src_TypeId dst:Reg src:Reg",
    /// True per lane if the value is neither NaN nor infinity.
    FIsFinite       = 0x68, "src_TypeId dst:Reg src:Reg",

    // =========================================================================
    // MARK: Type conversions
    //
    // These change the element type while preserving the lane count N.
    // To change lane count use Splat (vec<1>→vec<N>) or a Reduce op (vec<N>→vec<1>).
    // dst_TypeId and src_TypeId must have identical lane counts, or the
    // interpreter traps and the JIT has undefined behaviour.
    // =========================================================================

    /// Zero-extend integer element to wider integer type. Lane count preserved.
    ZExt            = 0x70, "dst_TypeId dst:Reg src_TypeId src:Reg",
    /// Sign-extend integer element to wider integer type. Lane count preserved.
    SExt            = 0x71, "dst_TypeId dst:Reg src_TypeId src:Reg",
    /// Truncate integer element to narrower type. Lane count preserved.
    Trunc           = 0x72, "dst_TypeId dst:Reg src_TypeId src:Reg",
    /// Signed integer element → float. Lane count preserved.
    SIToFP          = 0x73, "dst_TypeId dst:Reg src_TypeId src:Reg",
    /// Unsigned integer element → float. Lane count preserved.
    UIToFP          = 0x74, "dst_TypeId dst:Reg src_TypeId src:Reg",
    /// Float → signed integer, truncate toward zero. Traps CastOutOfRange on NaN or overflow.
    FPToSI          = 0x75, "dst_TypeId dst:Reg src_TypeId src:Reg",
    /// Float → unsigned integer. Traps CastOutOfRange on NaN or overflow.
    FPToUI          = 0x76, "dst_TypeId dst:Reg src_TypeId src:Reg",
    /// Float widening (f16→f32, f32→f64, bf16→f32, …). Lane count preserved.
    FPExt           = 0x77, "dst_TypeId dst:Reg src_TypeId src:Reg",
    /// Float narrowing (f64→f32, f32→f16, …). Lane count preserved.
    FPTrunc         = 0x78, "dst_TypeId dst:Reg src_TypeId src:Reg",
    /// Reinterpret bits without conversion.
    /// dst and src must have the same total bit-width (lanes × element bits).
    Bitcast         = 0x79, "dst_TypeId dst:Reg src_TypeId src:Reg",
    /// Pointer → integer (zero-extend to pointer width). Both must be vec<1>.
    PtrToInt        = 0x7A, "dst_TypeId dst:Reg src_TypeId src:Reg",
    /// Integer → pointer. Both must be vec<1>.
    IntToPtr        = 0x7B, "dst_TypeId dst:Reg src_TypeId src:Reg",
    /// Test whether a vec<1, ptr> is null. Result is bool<1>.
    IsNull          = 0x7C, "dst:Reg ptr:Reg",

    // =========================================================================
    // MARK: Vector / lane ops
    // =========================================================================

    /// Extract a single lane from src vec<N> into a vec<1>.
    /// dst TypeId must have lane count 1 and element type matching src.
    /// In the JIT, ExtractLane lane=0 from a vec<1> is a no-op.
    ExtractLane     = 0x80, "dst_TypeId dst:Reg src:Reg lane:u32le",

    /// Replace lane `lane` of `vec` with `scalar`, writing the result to dst.
    /// scalar must be vec<1> with element type matching vec.
    InsertLane      = 0x81, "dst_TypeId dst:Reg vec:Reg scalar:Reg lane:u32le",

    /// Splat: widen a vec<1> to vec<N> by copying the single lane to all N lanes.
    /// dst_TypeId encodes the target lane count N; element type must match src.
    /// This is the only op that increases lane count. For N=1 this is an identity.
    Splat           = 0x82, "dst_TypeId dst:Reg src:Reg",

    /// Permute lanes: dst[i] = src[idx[i]].
    /// idx must be an integer vec<N> of the same N as src and dst.
    /// Out-of-range index traps OutOfBounds in CTFE.
    Shuffle         = 0x83, "dst_TypeId dst:Reg src:Reg idx:Reg",

    /// Lane-wise select: dst[i] = cond[i] ? a[i] : b[i].
    /// cond must be bool<N>. a, b, and dst must share the same TypeId.
    Select          = 0x84, "TypeId dst:Reg cond:Reg a:Reg b:Reg",

    /// Horizontal sum: add all lanes, producing vec<1>.
    /// dst_TypeId must have lane count 1 and matching element type.
    ReduceAdd       = 0x85, "dst_TypeId dst:Reg src:Reg",
    ReduceMul       = 0x86, "dst_TypeId dst:Reg src:Reg",
    ReduceAnd       = 0x87, "dst_TypeId dst:Reg src:Reg",
    ReduceOr        = 0x88, "dst_TypeId dst:Reg src:Reg",
    ReduceXor       = 0x89, "dst_TypeId dst:Reg src:Reg",
    ReduceMin       = 0x8A, "dst_TypeId dst:Reg src:Reg",
    ReduceMax       = 0x8B, "dst_TypeId dst:Reg src:Reg",

    /// Reduce bool<N> → bool<1>: result is true iff every lane is true.
    /// For bool<1> this is an identity; the JIT folds it away.
    AllTrue         = 0x8C, "dst:Reg src:Reg lanes:u32le",

    /// Reduce bool<N> → bool<1>: result is true iff at least one lane is true.
    /// For bool<1> this is an identity; the JIT folds it away.
    AnyTrue         = 0x8D, "dst:Reg src:Reg lanes:u32le",

    /// Signed-saturating narrowing concatenation.
    /// Two vec<N, wide> inputs → one vec<2N, narrow>.
    /// Each wide lane is clamped to the range of narrow before truncation.
    /// Example: vec<4, i16> × 2 → vec<8, i8>  (maps to x86 PACKSSWB / ARM sqxtn)
    NarrowSat       = 0x8E, "dst_TypeId dst:Reg lo:Reg hi:Reg",

    /// Signed widen low half: vec<2N, narrow> → vec<N, wide> using sign-extension.
    /// Takes the lower N lanes of src and widens each element.
    /// Example: vec<8, i8> → vec<4, i16>  (maps to x86 PMOVSXBW / ARM sxtl)
    WidenLo         = 0x8F, "dst_TypeId dst:Reg src_TypeId src:Reg",

    /// Signed widen high half: vec<2N, narrow> → vec<N, wide> using sign-extension.
    /// Takes the upper N lanes of src and widens each element.
    /// Example: vec<8, i8> → vec<4, i16>  (maps to x86 PMOVSXBW+shift / ARM sxtl2)
    WidenHi         = 0x90, "dst_TypeId dst:Reg src_TypeId src:Reg",

    // =========================================================================
    // MARK: Memory – allocators
    //
    // There are two allocation domains. The distinction is about *lifetime and
    // ownership*, not about how memory is accessed. All memory ops (Load, Store,
    // BoundsCheck, etc.) work uniformly on pointers from either domain.
    //
    //   AllocStack – frame-scoped. Equivalent to alloca. The pointer is valid
    //                only for the lifetime of the current call frame. Do not
    //                store it into the heap or return it from a function.
    //                Primary use: staging by-value structs for FFI calls and
    //                holding CTFE scratch data.
    //
    //   HeapAlloc  – native heap. Manual lifetime. Must be paired with HeapFree.
    //                Appropriate for data that outlives the current frame or
    //                must be returned to / received from native code.
    //
    // Both return vec<1, ptr>. BoundsCheck can guard accesses to either.
    // =========================================================================

    /// Allocate `size` bytes on the current call frame's stack, aligned to `align`.
    /// Returns vec<1, ptr>. Pointer is invalidated when the function returns.
    /// Never pass to HeapFree. Safe to pass to FFI (pointer is in native memory).
    AllocStack      = 0x91, "dst:Reg size:u32le align:u32le",

    /// Allocate `size: usize` bytes on the native heap, aligned to `align: usize`.
    /// Returns null (vec<1, ptr> == 0) on allocation failure — always check.
    /// Must be freed with HeapFree or resized with HeapRealloc.
    HeapAlloc       = 0x92, "dst:Reg size:Reg align:Reg",

    /// Resize a HeapAlloc pointer to `size:usize` bytes aligned to `align:usize`.
    /// If ptr is null, behaves like HeapAlloc(size, align).
    /// If size is zero, behaves like HeapFree(ptr) and returns null.
    /// On failure returns null; the original allocation is left intact.
    HeapRealloc     = 0x93, "dst:Reg ptr:Reg size:Reg align:Reg leak:u8",

    /// Allocate `count:usize` elements of `size:usize` bytes each, zero-initialised.
    /// Traps SizeOverflow if count*size overflows usize.
    /// Returns null on allocation failure.
    /// count: Vec<usize, 1>
    HeapAllocZeroed = 0x94, "dst:Reg count:Reg size:Reg align:Reg",

    /// Free a pointer previously returned by HeapAlloc, HeapRealloc, or
    /// HeapAllocZeroed. Traps BadFree if given an AllocStack pointer or any
    /// other non-heap pointer.
    HeapFree        = 0x95, "ptr:Reg",

    // =========================================================================
    // MARK: Memory – bounds checking
    //
    // BoundsCheck is a pure guard with no side effects. It traps OutOfBounds
    // if the described access would fall outside the allocation.
    //
    // Place BoundsCheck immediately before the Load or Store it guards.
    // The JIT can hoist it out of loops, combine multiple checks, or elide it
    // entirely when it can prove statically that the access is in bounds.
    //
    // The interpreter runs BoundsCheck in CTFE mode and skips it in trusted
    // contexts (e.g., after a preceding guard has already proven safety).
    //
    // Typical pattern:
    //
    //   AllocStack  %buf, %total_size, %align
    //   ...
    //   BoundsCheck %buf, %total_size, %byte_offset, %access_size
    //   LoadOff     i32 %val, %buf, %byte_offset
    // =========================================================================

    /// Trap OutOfBounds if the access [offset .. offset+access_size) falls
    /// outside [0 .. region_size).
    ///
    ///   ptr         – base pointer of the allocation (not used in the check
    ///                 arithmetic, but kept for alias analysis and error reporting)
    ///   region_size – total byte size of the allocation
    ///   offset      – byte offset of the intended access
    ///   access_size – byte size of the intended access (sizeof the loaded type)
    ///
    /// All operands are vec<1, usize>.
    BoundsCheck     = 0x96, "ptr:Reg region_size:Reg offset:Reg access_size:Reg",

    // =========================================================================
    // MARK: Memory – operations (unified, pointer-origin-agnostic)
    //
    // These ops work on any pointer regardless of whether it came from
    // AllocStack, HeapAlloc, or NativeAddr. There is no separate "CTFE load"
    // vs "native load" — the distinction lives in the pointer's runtime origin,
    // not in the opcode. Insert BoundsCheck before accesses you want checked.
    // =========================================================================

    /// Load a value from *ptr. dst_TypeId determines the element type and lane
    /// count to read. For vec<N> loads, reads N consecutive elements from ptr.
    Load            = 0x97, "dst_TypeId dst:Reg ptr:Reg",

    /// Store val to *ptr. val_TypeId determines the element type and lane count.
    Store           = 0x98, "val_TypeId ptr:Reg val:Reg",

    /// Load from *(ptr + offset). offset is a byte offset encoded as a signed
    /// 32-bit immediate. Useful for struct field access with known layout.
    LoadOff         = 0x99, "dst_TypeId dst:Reg ptr:Reg offset:i32le",

    /// Store to *(ptr + offset).
    StoreOff        = 0x9A, "val_TypeId ptr:Reg offset:i32le val:Reg",

    /// Compute ptr + offset (byte pointer arithmetic). Both ptr and offset are
    /// vec<1>. offset is a i32.
    GetElemPtr      = 0x9B, "dst_TypeId dst:Reg ptr:Reg offset:Reg",

    /// Fill `size: u64` bytes starting at ptr with zero. Equivalent to memset(ptr, 0, size).
    MemZero         = 0x9C, "ptr:Reg size:Reg",

    /// Copy `size` bytes from src_ptr to dst_ptr. Regions must not overlap.
    /// Use MemMove for potentially-overlapping regions.
    MemCopy         = 0x9D, "dst_ptr:Reg src_ptr:Reg size:Reg",

    /// Set `size` bytes starting at ptr to the low byte of val. Equivalent to
    /// C memset(ptr, val & 0xFF, size).
    MemSet          = 0x9E, "ptr:Reg val:Reg size:Reg",

    /// Copy `size` bytes from src_ptr to dst_ptr. Handles overlapping regions
    /// correctly. Equivalent to C memmove.
    MemMove         = 0x9F, "dst_ptr:Reg src_ptr:Reg size:Reg",

    // =========================================================================
    // MARK: Atomics
    //
    // All atomic ops work on native pointers and always use vec<1> operands.
    // The ordering byte uses the MemOrder enum values above.
    //
    // In CTFE mode the interpreter serialises all atomic ops (effectively SeqCst)
    // since CTFE is single-threaded. The ordering field is still required for
    // correctness when the generated code is used by the JIT or in FFI callbacks.
    //
    // On x86: Relaxed/Acquire loads and Release stores compile to plain MOV.
    //         SeqCst uses MFENCE or XCHG.
    // On ARM: Acquire → LDAR, Release → STLR, SeqCst → DMB ISH.
    // =========================================================================

    AtomicLoad      = 0xA0, "dst_TypeId dst:Reg ptr:Reg order:u8",
    AtomicStore     = 0xA1, "val_TypeId ptr:Reg val:Reg order:u8",
    /// Atomically add val to *ptr; write old value to dst.
    AtomicAdd       = 0xA2, "TypeId dst:Reg ptr:Reg val:Reg order:u8",
    /// Atomically subtract val from *ptr; write old value to dst.
    AtomicSub       = 0xA3, "TypeId dst:Reg ptr:Reg val:Reg order:u8",
    AtomicAnd       = 0xA4, "TypeId dst:Reg ptr:Reg val:Reg order:u8",
    AtomicOr        = 0xA5, "TypeId dst:Reg ptr:Reg val:Reg order:u8",
    AtomicXor       = 0xA6, "TypeId dst:Reg ptr:Reg val:Reg order:u8",
    /// Atomic swap: atomically write val to *ptr and return the old value.
    AtomicSwap      = 0xA7, "TypeId dst:Reg ptr:Reg val:Reg order:u8",
    /// Compare-and-swap.
    /// Atomically: if *ptr == expected { *ptr = desired; ok = true }
    ///             else               { dst = *ptr;     ok = false }
    /// dst receives the old value in both branches.
    /// ok  receives bool<1> success flag.
    /// succ_order applies on success, fail_order on failure.
    /// fail_order must not be Release or AcqRel.
    AtomicCmpXchg   = 0xA8, "TypeId dst:Reg ok:Reg ptr:Reg expected:Reg desired:Reg succ_order:u8 fail_order:u8",
    /// Stand-alone memory fence with no associated data operation.
    Fence           = 0xA9, "order:u8",

    // =========================================================================
    // MARK: Control flow
    //
    // Branch and Switch require vec<1> operands. Use AllTrue / AnyTrue to
    // reduce a bool<N> to bool<1> before branching — both are no-ops on bool<1>
    // so there is no cost in the common scalar case.
    // =========================================================================

    /// Unconditional jump to a label in the same function.
    Jump            = 0xB0, "label:u32le",

    /// Conditional jump. cond must be bool<1>.
    Branch          = 0xB1, "cond:Reg then_label:u32le else_label:u32le",

    /// Jump if scalar integer cond == 0. cond must be an integer vec<usize, 1>.
    BranchZero      = 0xB2, "cond:Reg zero_label:u32le nonzero_label:u32le",

    /// Return void from the current function.
    RetVoid         = 0xB3, "",

    /// Return a value from the current function.
    Ret             = 0xB4, "TypeId val:Reg",

    /// Unconditional trap with a reason code (see TrapCode enum).
    Trap            = 0xB5, "reason:u8",

    /// Table switch. idx must be an integer vec<1>.
    /// Jumps to label_table[idx] or to default if idx >= n.
    Switch          = 0xB6, "idx:Reg default:u32le n:u32le [label:u32le x n]",

    // =========================================================================
    // MARK: JIT guards and deoptimisation
    //
    // In interpreter / CTFE mode: guards that fail trap immediately.
    // In JIT mode: a failing guard jumps to a deopt stub which reconstructs
    // the interpreter frame from JIT register state and resumes at resume_pc.
    //
    // OsrEntry and LoopBackedge are no-ops in the interpreter. In JIT mode,
    // LoopBackedge triggers compilation and OsrEntry marks the point where
    // the interpreter can enter compiled code mid-execution.
    // =========================================================================

    /// Deopt if bool<1> cond is false. resume_pc is the bytecode byte offset
    /// at which the interpreter resumes. msg is a string table index for
    /// debug output (0 = no message).
    Guard           = 0xB7, "cond:Reg resume_pc:u32le msg:u32le",

    /// Deopt if vec<1, ptr> is null. Compiles to a single null check + branch.
    GuardNonNull    = 0xB8, "ptr:Reg resume_pc:u32le",

    /// Deopt if val cannot be represented in dst_TypeId without truncation.
    /// Used to guard speculative integer-narrowing optimisations.
    GuardInRange    = 0xB9, "TypeId val:Reg resume_pc:u32le",

    /// Deopt / trap if ptr is null, treating null as a fatal allocation failure.
    /// Equivalent to GuardNonNull + Trap(AllocFailed) but expressed as a single
    /// instruction for common post-HeapAlloc null checks.
    GuardAlloc      = 0xBA, "ptr:Reg resume_pc:u32le",

    /// Mark an OSR entry point. osr_id is unique within the function.
    /// The JIT maps osr_id to a compiled entry point for mid-loop entry.
    OsrEntry        = 0xBB, "osr_id:u32le",

    /// Hot loop back-edge hint. No-op in interpreter.
    /// In JIT mode: triggers background compilation of the enclosing loop.
    /// osr_id must match the OsrEntry at the top of the loop.
    LoopBackedge    = 0xBC, "osr_id:u32le",

    // =========================================================================
    // MARK: Calls
    //
    // VM calls (Call, CallIndirect, CallTail) pass and return any TypeId.
    // FFI calls require all arguments and the return value to be vec<1>.
    // The type checker rejects vec<N> (N>1) at FFI boundaries because C has
    // no lane abstraction; passing vec<4, f32> to a C function would silently
    // miscompile on ABI boundaries.
    //
    // cc:u8 for FFI calls uses the CallingConv enum values above.
    // =========================================================================

    /// Call a VM function by FunctionId.
    Call            = 0xC0, "dst_TypeId dst:Reg fn:u32le n_args:u16le [arg:Reg x n]",

    /// Indirect call through a function pointer (from FuncAddr or NativeAddr).
    CallIndirect    = 0xC1, "dst_TypeId dst:Reg fn_ptr:Reg n_args:u16le [TypeId arg:Reg x n]",

    /// Tail call. Must be in tail position. Reuses the current call frame and
    /// resets the call depth counter. fn must be a VM FunctionId.
    CallTail        = 0xC2, "fn:u32le n_args:u16le [arg:Reg x n]",

    // FFI calls -------------------------------------------------------------------
    //
    // FFI calls are available unconditionally in both CTFE and JIT modes.
    //
    // In CTFE mode: the interpreter dispatches through libffi (or a built-in
    // trampoline table for known symbols). This is intentional and useful —
    // compile-time evaluation may legitimately need to call OS APIs, query
    // hardware capabilities, read files, allocate native memory, etc.
    //
    // In JIT mode: the backend emits a direct native CALL with the correct
    // ABI register layout for the specified calling convention.
    //
    // In both modes the VM is responsible for:
    //   - Issuing an implicit SeqCst fence before and after the call so that
    //     the optimised memory model does not reorder across the boundary.
    //   - Treating all caller-saved registers as clobbered after the call.
    //
    // Pointer origins at FFI boundaries:
    //   - AllocStack pointers are valid FFI arguments. The callee receives a
    //     real stack address. Do not let the callee store the pointer past the
    //     call since the frame is invalidated on return.
    //   - HeapAlloc and NativeAddr pointers are valid with no caveats.
    //   - The VM does not prevent any pointer from crossing the FFI boundary.
    //     Correctness at FFI call sites is the responsibility of the caller.

    /// Call a named foreign function by its extern symbol table entry.
    CallFfi         = 0xC3, "dst_TypeId dst:Reg symbol_id:u32le cc:u8 n_args:u16le [arg:Reg x n]",

    /// Variadic FFI call. n_fixed is the count of fixed-type arguments, which
    /// are followed by n_varargs variadic arguments each prefixed by a TypeId.
    /// The explicit TypeId per vararg lets the ABI layer decide register vs.
    /// stack placement for each argument (required by SysV64 and Win64 ABIs).
    CallFfiVarargs  = 0xC5, "dst_TypeId dst:Reg symbol_id:u32le cc:u8 n_fixed:u16le n_varargs:u16le [arg:Reg x n_fixed] [TypeId arg:Reg x n_varargs]",

    /// Create a native C-callable trampoline that, when called from native code,
    /// re-enters the VM to execute the VM function `fn`.
    /// Returns vec<1, ptr> pointing to the trampoline. The trampoline is
    /// allocated in executable native memory and must be released with
    /// DestroyCallback when no longer needed.
    MakeCallback    = 0xC6, "dst:Reg fn:u32le cc:u8",

    /// Release a callback trampoline created by MakeCallback. After this call
    /// the native function pointer is invalid and must not be called.
    DestroyCallback = 0xC7, "cb_ptr:Reg",

    // =========================================================================
    // MARK: Intrinsics
    // =========================================================================

    /// Compile-time assert. Traps AssertFailed (with message msg_str from the
    /// string table) if bool<1> cond is false. No-op at runtime in release mode.
    CtfeAssert      = 0xD0, "cond:Reg msg_str:u32le",

    /// sizeof(T) → vec<1, u64>. TypeId is encoded as an inline byte consistent
    /// with all other instructions (not a u32le as in earlier revisions).
    SizeOf          = 0xD1, "dst:Reg TypeId",

    /// alignof(T) → vec<1, u64>.
    AlignOf         = 0xD2, "dst:Reg TypeId",

    /// Lane count of vector type T → vec<1, u64>.
    /// For a vec<N, _> type this returns N. For vec<1> (scalar) types returns 1.
    LaneCount       = 0xD3, "dst:Reg TypeId",

    /// Byte offset of field `field_idx` within struct type T → vec<1, u64>.
    /// Equivalent to C offsetof(T, field). T must be a struct type.
    // TODO: should I support structs or not
    OffsetOf        = 0xD4, "dst:Reg TypeId field_idx:u32le",

    /// Current VM call depth → vec<1, u64>. Use to guard against unbounded
    /// recursion in CTFE. Depth 0 = top-level evaluation entry.
    CallDepth       = 0xD5, "dst:Reg",

    /// Prefetch hint. ptr is the address to prefetch.
    /// write:u8 — 0 = prefetch for read, 1 = prefetch for write.
    /// locality:u8 — 0 = non-temporal (NTA), 1–3 = L3→L1 (3 = L1 closest).
    /// No-op in the interpreter and in CTFE mode.
    Prefetch        = 0xD6, "ptr:Reg write:u8 locality:u8",

    /// Full sequential-consistency memory barrier. Equivalent to Fence(SeqCst)
    /// but available as an intrinsic for frontends that express it as a call.
    MemBarrier      = 0xD7, "",

    /// Spin-loop body hint (x86 PAUSE, ARM YIELD). Reduces power consumption
    /// and improves hyper-threading performance inside busy-wait loops.
    /// No-op in the interpreter.
    SpinHint        = 0xD8, "",

    /// Software breakpoint. In debug / CTFE mode: halts execution and dumps VM
    /// state. In release JIT builds: compiles to INT3 (x86) or BRK (ARM) if
    /// the `emit_breakpoints` codegen flag is set, otherwise a no-op.
    Breakpoint      = 0xD9, "",

    // =========================================================================
    // MARK: Threads
    //
    // Thread handles are vec<1, ptr>. The VM allocates a small header in native
    // heap memory for each thread and returns a pointer to it as the handle.
    //
    // In CTFE mode all ThreadSpawn calls are serialised — the spawned function
    // runs synchronously in the same interpreter before ThreadSpawn returns, and
    // the returned handle can only be joined (not detached). This makes CTFE
    // results deterministic regardless of the host scheduler.
    //
    // In JIT mode the backend maps to native OS threads (pthread on POSIX,
    // CreateThread on Windows).
    //
    // Thread-local storage (TLS):
    //   TlsCreate allocates a process-wide slot identified by a vec<1, u64> key.
    //   Each thread sees an independent vec<1, ptr> value for the same key,
    //   initialised to null. An optional destructor VM function (0 = none) is
    //   called with the slot's value when the thread exits and the value is
    //   non-null — this mirrors the POSIX pthread_key_create destructor contract.
    // =========================================================================

    /// Spawn a new OS thread executing VM function `fn` with the given arguments.
    /// Returns vec<1, ptr> thread handle. The handle must be passed to either
    /// ThreadJoin or ThreadDetach exactly once to avoid a resource leak.
    /// In CTFE mode the function runs synchronously before ThreadSpawn returns.
    ThreadSpawn     = 0xE0, "dst:Reg fn:u32le n_args:u16le [arg:Reg x n]",

    /// Block the current thread until the thread identified by `handle` exits,
    /// then write its return value to `dst`. The handle is invalidated.
    /// Traps if the thread was detached or if handle is null/invalid.
    ThreadJoin      = 0xE1, "dst_TypeId dst:Reg handle:Reg",

    /// Release the thread handle without waiting for the thread to exit.
    /// The thread continues running independently. The handle is invalidated.
    /// In CTFE mode, ThreadDetach is a no-op (the function already completed).
    ThreadDetach    = 0xE2, "handle:Reg",

    /// Current OS thread ID → vec<1, u64>. The value is opaque; it is only
    /// guaranteed to be unique among currently live threads on the same process.
    /// Equivalent to pthread_self() cast to u64 on POSIX.
    ThreadId        = 0xE3, "dst:Reg",

    /// Voluntarily yield the current thread's remaining time slice to the OS
    /// scheduler. Equivalent to sched_yield() / SwitchToThread().
    /// No-op in CTFE mode (single-threaded serialisation).
    ThreadYield     = 0xE4, "",

    /// Allocate a process-wide TLS key. `destructor_fn` is a VM function ID
    /// called with the slot value on thread exit (-1 = no destructor).
    /// Returns vec<1, u64> key. Keys are shared across all threads in the process.
    TlsCreate       = 0xE5, "dst:Reg destructor_fn:i32le",

    /// Release a TLS key allocated by TlsCreate. After this call the key is
    /// invalid. Does not call the destructor for any thread's current value.
    TlsDestroy      = 0xE6, "key:Reg",

    /// Read the calling thread's value for TLS key `key` → vec<1, ptr>.
    /// Returns null if the slot has never been written by this thread.
    TlsGet          = 0xE7, "dst:Reg key:Reg",

    /// Write `val` (vec<1, ptr>) to the calling thread's slot for TLS key `key`.
    TlsSet          = 0xE8, "key:Reg val:Reg",

    // =========================================================================
    // MARK: Coroutines
    //
    // Coroutine handles are vec<1, ptr>. The VM allocates a dedicated stack and
    // a small header in native heap memory for each coroutine.
    //
    // Lifecycle:
    //   1. CoroCreate   — allocate stack and header; coroutine is Suspended.
    //   2. CoroResume   — transfer control to the coroutine; it becomes Running.
    //                     The caller blocks until the coroutine yields or returns.
    //   3. CoroYield    — inside the coroutine: transfer control back to the
    //                     last CoroResume caller; coroutine becomes Suspended.
    //   4. Repeat 2–3 as needed. When the function returns the coroutine
    //      transitions to Done and the return value is delivered to CoroResume.
    //   5. CoroDestroy  — release the coroutine stack and header. Must be called
    //      exactly once after the coroutine reaches Done or when it is abandoned
    //      while Suspended.
    //
    // Value passing:
    //   CoroResume sends a value IN  to the coroutine (received as the result
    //              of the most recent CoroYield, or ignored on first resume).
    //   CoroYield  sends a value OUT to the resumer (received as CoroResume dst).
    //   On final return, the function's return value is delivered as CoroResume dst.
    //
    // In CTFE mode coroutines execute cooperatively on the interpreter thread
    // using setjmp/longjmp or a small fibre abstraction. No OS thread is created.
    //
    // In JIT mode the backend maps to native fibres (ucontext_t on POSIX,
    // Fibers on Windows) or to a compiler-generated stackless coroutine if the
    // function contains only CoroYield at its top level (async/await pattern).
    //
    // CoroStatus result codes use the CoroStatus enum below.
    // =========================================================================

    /// Allocate a coroutine backed by VM function `fn`.
    /// `stack_size` is the desired stack size in bytes (0 = implementation default,
    /// typically 64 KiB). Returns vec<1, ptr> coroutine handle; the coroutine
    /// starts in the Suspended state. The first CoroResume passes the initial
    /// arguments to `fn`.
    CoroCreate      = 0xF0, "dst:Reg fn:u32le stack_size:Reg",

    /// Resume a Suspended coroutine, optionally passing a value.
    /// `in_val` is sent into the coroutine as the result of its last CoroYield
    /// (ignored on first resume). Blocks until the coroutine yields or returns.
    /// `dst` receives the value passed to CoroYield, or the function return value
    /// if the coroutine reached Done.
    /// Traps if handle is null, Running, or Done.
    CoroResume      = 0xF1, "dst_TypeId dst:Reg handle:Reg in_TypeId in_val:Reg",

    /// Suspend the current coroutine and transfer control back to its resumer.
    /// `val` is delivered as the dst of the CoroResume call that woke this
    /// coroutine. Execution resumes here when CoroResume is called again.
    /// Must only be called from inside a running coroutine; traps otherwise.
    CoroYield       = 0xF2, "val_TypeId val:Reg",

    /// Query the current lifecycle state of a coroutine handle → vec<1, u8>.
    /// Result uses the CoroState enum: Suspended=0, Running=1, Done=2.
    /// Returns Running when queried from inside the coroutine itself.
    CoroGetState    = 0xF3, "dst:Reg handle:Reg",

    /// Destroy a coroutine handle and release its stack and header.
    /// The coroutine must be in the Suspended or Done state; traps if Running.
    /// After this call the handle is invalid.
    CoroDestroy     = 0xF4, "handle:Reg",

    // =========================================================================
    // MARK: Labels (pseudo-instruction — not executable, no runtime behaviour)
    //
    // Label marks a basic block entry point. label_id must be unique within
    // the function. The interpreter and JIT skip this instruction during
    // execution; it exists only to give branch targets a stable identity.
    //
    // All Phi instructions for this block must immediately follow the Label,
    // before any other instruction.
    // =========================================================================

    Label           = 0xFF, "label_id:u32le",
}
