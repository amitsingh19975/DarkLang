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
    /// MatTileGetSlice / MatTileSetSlice: slice_idx >= dimension of the tile.
    TileSliceOutOfBounds = 0x20,
    /// OuterProductAcc: col_vec lane count does not match tile row count, or
    /// row_vec lane count does not match tile column count.
    TileDimMismatch = 0x21,
    /// MatMulAcc: inner dimensions of a_tile and b_tile are incompatible
    /// (a_tile.cols != b_tile.rows).
    MatMulShapeMismatch = 0x22,
    /// (acc_TypeId, src_TypeId) combination is not supported by any backend
    /// instruction. E.g. (f64, i8) has no ARM SME counterpart.
    UnsupportedTypePair = 0x23,
    /// MatTileLoad / MatTileStore: stride_bytes is less than the tile's row
    /// byte width (would cause rows to overlap in memory).
    TileStrideUnderflow = 0x24,
    /// StreamingMode: attempted to use a ZA tile instruction while ZA was not
    /// enabled (flags did not include Za or Both).
    ZaNotEnabled = 0x25,
    /// MatTileFree called on a tile handle that was already freed or was never
    /// allocated with MatTileAlloc.
    BadTileFree = 0x26,
    // Not a mat tile pointer
    BadTilePtr = 0x27,
    // Invalid mat op
    InvalidMatOp = 0x28,
    // Invalid mat sign
    InvalidMatSign = 0x29,
}

impl TrapCode {
    pub(crate) fn try_from(code: u8) -> Option<TrapCode> {
        match code {
            // Standard / Arithmetic
            0x00 => Some(TrapCode::Explicit),
            0x01 => Some(TrapCode::DivByZero),
            0x02 => Some(TrapCode::DivOverflow),
            0x03 => Some(TrapCode::OutOfBounds),
            0x04 => Some(TrapCode::NullDeref),
            0x05 => Some(TrapCode::StackOverflow),
            0x06 => Some(TrapCode::CastOutOfRange),

            // Memory Lifecycle
            0x07 => Some(TrapCode::AllocFailed),
            0x08 => Some(TrapCode::UseOfUndef),
            0x09 => Some(TrapCode::AssertFailed),
            0x0A => Some(TrapCode::BadFree),
            0x0B => Some(TrapCode::SizeOverflow),
            0x0C => Some(TrapCode::DoubleFree),
            0x0D => Some(TrapCode::HeapCorruption),
            0x0E => Some(TrapCode::UseAfterFree),
            0x17 => Some(TrapCode::BadRealloc),

            // Concurrency / Coroutines
            0x10 => Some(TrapCode::ThreadSpawnFailed),
            0x11 => Some(TrapCode::ThreadAlreadyDone),
            0x12 => Some(TrapCode::ThreadPanic),
            0x13 => Some(TrapCode::BadCoroState),
            0x14 => Some(TrapCode::CoroYieldOutside),
            0x15 => Some(TrapCode::CoroDestroyRunning),
            0x16 => Some(TrapCode::InvalidAtomic),

            // SME / Matrix Instructions
            0x20 => Some(TrapCode::TileSliceOutOfBounds),
            0x21 => Some(TrapCode::TileDimMismatch),
            0x22 => Some(TrapCode::MatMulShapeMismatch),
            0x23 => Some(TrapCode::UnsupportedTypePair),
            0x24 => Some(TrapCode::TileStrideUnderflow),
            0x25 => Some(TrapCode::ZaNotEnabled),
            0x26 => Some(TrapCode::BadTileFree),
            0x27 => Some(TrapCode::BadTilePtr),
            0x28 => Some(TrapCode::InvalidMatOp),
            0x29 => Some(TrapCode::InvalidMatSign),

            _ => None,
        }
    }
}

/// Axis selector for MatTileGetSlice and MatTileSetSlice.
/// Controls whether the slice index addresses a row or a column.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum MatAxis {
    /// Horizontal slice: select row `slice_idx`. The resulting vector has
    /// `cols` elements -- one per column of the tile.
    Row = 0,
    /// Vertical slice: select column `slice_idx`. The resulting vector has
    /// `rows` elements -- one per row of the tile.
    Column = 1,
}

impl TryFrom<u8> for MatAxis {
    type Error = TrapCode;
    fn try_from(value: u8) -> Result<Self, Self::Error> {
        match value {
            0 => Ok(MatAxis::Row),
            1 => Ok(MatAxis::Column),
            _ => Err(TrapCode::OutOfBounds),
        }
    }
}

/// Outer product operation kind. Passed as `op:u8` in OuterProductAcc and MatMulAcc.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum MatOp {
    /// tile[r][c] += col_vec[r] * row_vec[c]  (maps to FMOPA / SMOPA / UMOPA / BFMOPA).
    Accumulate = 0,
    /// tile[r][c] -= col_vec[r] * row_vec[c]  (maps to FMOPS / SMOPS / UMOPS / BFMOPS).
    Subtract = 1,
}

impl TryFrom<u8> for MatOp {
    type Error = TrapCode;
    fn try_from(value: u8) -> Result<Self, Self::Error> {
        match value {
            0 => Ok(MatOp::Accumulate),
            1 => Ok(MatOp::Subtract),
            _ => Err(TrapCode::InvalidMatOp),
        }
    }
}

/// Signedness selector for integer outer product and matrix multiply ops.
/// Passed as `signed:u8`. Ignored when the source element type is a float or bf16.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum MatSign {
    /// Unsigned source elements (maps to UMOPA / UMOPS).
    Unsigned = 0,
    /// Signed source elements (maps to SMOPA / SMOPS).
    Signed = 1,
}

impl TryFrom<u8> for MatSign {
    type Error = TrapCode;
    fn try_from(value: u8) -> Result<Self, Self::Error> {
        match value {
            0 => Ok(MatSign::Unsigned),
            1 => Ok(MatSign::Signed),
            _ => Err(TrapCode::InvalidMatSign),
        }
    }
}

/// Streaming SVE / ZA mode control flags. Passed as `flags:u8` in StreamingMode.
///
/// SME introduces two independently-controllable state bits:
///
/// | Bit | Name              | SMSTART/SMSTOP mnemonic |
/// |-----|-------------------|-------------------------|
/// |  0  | Streaming SVE     | SMSTART SM / SMSTOP SM  |
/// |  1  | ZA tile array     | SMSTART ZA / SMSTOP ZA  |
///
/// Setting both bits simultaneously corresponds to bare `SMSTART` / `SMSTOP`
/// (no qualifier), which changes both streaming SVE mode and ZA in one instruction.
///
/// The interpreter ignores this instruction. The JIT must not reorder
/// StreamingMode across any SIMD or memory instruction.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum StreamingFlags {
    /// Affect streaming SVE mode only (SMSTART SM / SMSTOP SM).
    StreamingSve = 0b01,
    /// Affect ZA tile storage only (SMSTART ZA / SMSTOP ZA).
    Za = 0b10,
    /// Affect both streaming SVE mode and ZA storage (bare SMSTART / SMSTOP).
    Both = 0b11,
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
    ConstInt        = 0x01, "TypeId dst:Reg imm:i128le",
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
    /// Encoding:  TypeId  dst:Reg  [byte x (TypeId.lanes * TypeId.bit_width / 8)]
    ///
    /// This is the only variable-length constant instruction. The decoder reads
    /// exactly TypeId.size_bytes() bytes after dst.
    ConstInlineData = 0x0A, "TypeId dst:Reg [byte x TypeId.size_bytes()]",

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

    /// Unsigned addition with carry-in and carry-out.
    /// dst = lhs + rhs + cin. cout receives the carry-out mask.
    /// All operands share the same TypeId; cin/cout are bool<N>.
    UAddCarry       = 0x34, "TypeId dst:Reg cout:Reg lhs:Reg rhs:Reg cin:Reg",

    /// Unsigned subtraction with borrow-in and borrow-out.
    /// dst = lhs - rhs - cin. cout receives the borrow-out mask.
    /// Maps to ARM64 SBC or x86 SBB.
    USubBorrow      = 0x35, "TypeId dst:Reg cout:Reg lhs:Reg rhs:Reg cin:Reg",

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
    HeapRealloc     = 0x93, "dst:Reg ptr:Reg size:Reg align:Reg",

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
    // MARK: Matrix / SME-like operations  (0xF5 – 0xFE)
    //
    // These ops model ARM's Scalable Matrix Extension (SME) at the VM level.
    // The same ops lower to SME instructions on hardware that supports them and
    // to portable scalar or SIMD software emulation everywhere else.
    //
    // # Tile handles
    //
    // A tile is an opaque 2D array of elements stored in either:
    //   - Native ZA tile storage (on SME-capable hardware via the JIT), or
    //   - A heap-allocated row-major buffer (software emulation path).
    //
    // Tiles are allocated with MatTileAlloc and freed with MatTileFree. The
    // returned handle is vec<1, ptr>; treat it like a thread or coroutine handle.
    // Do not derive arithmetic from the pointer value or access the backing
    // memory directly — use MatTileLoad / MatTileStore and the slice ops.
    //
    // # Streaming SVE mode
    //
    // SME instructions that use ZA storage or scalable vectors in streaming mode
    // must execute while streaming SVE mode is active. Wrap such instruction
    // sequences with StreamingMode(Both, enable=1) ... StreamingMode(Both, enable=0).
    // The JIT emits SMSTART/SMSTOP and ensures the surrounding non-streaming code
    // uses non-streaming SVE or NEON as appropriate.
    //
    // The interpreter treats StreamingMode as a no-op (it emulates tiles in
    // software, which has no mode distinction).
    //
    // # Outer product types
    //
    // The (acc_TypeId, src_TypeId) pair in OuterProductAcc selects the backend
    // instruction. Supported combinations and their ARM counterparts:
    //
    //   acc_TypeId   src_TypeId   Backend instruction(s)         ISA gate
    //   -----------  -----------  -----------------------------  ---------
    //   f32          f32          FMOPA / FMOPS                  SME
    //   f64          f64          FMOPA / FMOPS  (double)        SME-F64F64
    //   f32          bf16         BFMOPA / BFMOPS                SME
    //   i32          i8           SMOPA/UMOPA / SMOPS/UMOPS      SME-I8I32
    //   i32          i16          SMOPA/UMOPA / SMOPS/UMOPS      SME-I16I32 (future)
    //   i64          i16          SMOPA / SMOPS  (64-bit accum)  SME-I16I64
    //
    // Any other combination traps UnsupportedTypePair in CTFE and is undefined
    // behaviour in JIT release mode.
    //
    // # Dimension conventions
    //
    // col_vec has `rows` lanes — one per tile row. It contributes the column
    // dimension of the outer product.
    //
    // row_vec has `cols` lanes — one per tile column. It contributes the row
    // dimension of the outer product.
    //
    // This matches ARM's FMOPA operand layout: Zn provides rows, Zm provides
    // columns (the ABI names are slightly counterintuitive but consistent with
    // the architectural specification).
    // =========================================================================

    /// Allocate a matrix tile of `rows` x `cols` elements of the given element type.
    ///
    /// TypeId encodes the *element* type only; its lane count is ignored (tiles
    /// are 2D, not vec<N>). Supported element types: f32, f64, bf16, i8, i16, i32, i64.
    ///
    /// `rows` and `cols` are vec<1, u32>. Returns vec<1, ptr> tile handle.
    ///
    /// On SME hardware the JIT may back this allocation with ZA tile storage
    /// when rows and cols match the SVL-derived tile dimensions. Otherwise the
    /// JIT falls back to a heap-allocated row-major buffer.
    ///
    /// Must be paired with exactly one MatTileFree.
    MatTileAlloc    = 0xF5, "TypeId dst:Reg rows:Reg cols:Reg",

    /// Free a tile allocated by MatTileAlloc. The handle is invalidated.
    /// Traps BadTileFree if the handle was already freed or was not allocated
    /// by MatTileAlloc. In JIT mode: releases ZA tile reservation or heap buffer.
    MatTileFree     = 0xF6, "tile:Reg",

    /// Zero all elements of a tile in-place.
    ///
    /// Maps to the ZA zeroing instructions (ZERO on SME) in the JIT.
    /// In the interpreter: fills the backing buffer with element-type zeros.
    MatTileZero     = 0xF7, "tile:Reg",

    /// Extract a row or column slice of a tile into a vector register.
    ///
    /// axis:u8 — 0 = row (MatAxis::Row), 1 = column (MatAxis::Column).
    /// slice_idx is vec<1, u32> indexing the row or column.
    ///
    /// dst_TypeId must have:
    ///   - Element type matching the tile's element type.
    ///   - Lane count equal to the slice length:
    ///       Row slice    → cols lanes.
    ///       Column slice → rows lanes.
    ///
    /// Traps TileSliceOutOfBounds if slice_idx >= dimension.
    ///
    /// Maps to LD1 from ZA row/column in the JIT (LDR Za[Rn] equivalents).
    MatTileGetSlice = 0xF8, "dst_TypeId dst:Reg tile:Reg axis:u8 slice_idx:Reg",

    /// Write a vector register into a row or column slice of a tile.
    ///
    /// axis:u8 — 0 = row (MatAxis::Row), 1 = column (MatAxis::Column).
    /// slice_idx is vec<1, u32>.
    ///
    /// val_TypeId must match the tile element type and the slice length,
    /// using the same convention as MatTileGetSlice.
    ///
    /// Traps TileSliceOutOfBounds if slice_idx >= dimension.
    ///
    /// Maps to ST1 into ZA row/column in the JIT (STR Za[Rn] equivalents).
    MatTileSetSlice = 0xF9, "val_TypeId tile:Reg axis:u8 slice_idx:Reg val:Reg",

    /// Load a full tile from row-major memory.
    ///
    /// Reads tile.rows × tile.cols elements of the tile's element type from ptr,
    /// row by row, with `stride_bytes` (vec<1, usize>) between the start of
    /// consecutive rows. stride_bytes >= tile.cols * sizeof(element) is required;
    /// traps TileStrideUnderflow if violated.
    ///
    /// On SME hardware the JIT emits a loop of LD1 instructions loading one
    /// ZA row per iteration, which can be predicated and pipelined efficiently.
    ///
    /// Use BoundsCheck before MatTileLoad to guard the pointer range.
    MatTileLoad     = 0xFA, "tile_TypeId tile:Reg ptr:Reg stride_bytes:Reg",

    /// Store a full tile to row-major memory.
    ///
    /// Writes tile.rows × tile.cols elements of the tile's element type to ptr,
    /// row by row, with `stride_bytes` between the start of consecutive rows.
    /// Traps TileStrideUnderflow if stride_bytes < tile.cols * sizeof(element).
    ///
    /// On SME hardware the JIT emits a loop of ST1 instructions storing one ZA
    /// row per iteration.
    ///
    /// Use BoundsCheck before MatTileStore to guard the destination range.
    MatTileStore    = 0xFB, "tile_TypeId tile:Reg ptr:Reg stride_bytes:Reg",

    /// Outer product accumulate / subtract: tile op= col_vec ⊗ row_vec.
    ///
    /// For each row r and column c:
    ///   tile[r][c] op= col_vec[r] * row_vec[c]    (op = Accumulate)
    ///   tile[r][c] op= col_vec[r] * row_vec[c]    (op = Subtract: -)
    ///
    /// acc_TypeId — element type of the tile (accumulator).
    /// src_TypeId — element type of col_vec and row_vec (source).
    ///
    /// col_vec must have vec<rows, src_type> (rows = tile.rows).
    /// row_vec must have vec<cols, src_type> (cols = tile.cols).
    ///
    /// op:u8    — 0 = Accumulate (+=), 1 = Subtract (-=). See MatOp.
    /// signed:u8 — 0 = Unsigned, 1 = Signed. See MatSign.
    ///            Ignored when src element type is f32, f64, or bf16.
    ///
    /// (acc_TypeId, src_TypeId) → backend instruction mapping:
    ///   (f32,  f32)  → FMOPA / FMOPS
    ///   (f64,  f64)  → FMOPA / FMOPS  (SME-F64F64)
    ///   (f32,  bf16) → BFMOPA / BFMOPS
    ///   (i32,  i8)   → SMOPA/UMOPA / SMOPS/UMOPS  (SME-I8I32)
    ///   (i32,  i16)  → SMOPA/UMOPA / SMOPS/UMOPS
    ///   (i64,  i16)  → SMOPA / SMOPS  (SME-I16I64)
    ///
    /// Any other combination traps UnsupportedTypePair.
    /// Traps TileDimMismatch if vector lane counts do not match tile dimensions.
    OuterProductAcc = 0xFC, "acc_TypeId src_TypeId tile:Reg col_vec:Reg row_vec:Reg op:u8 signed:u8",

    /// Matrix multiply-accumulate (GEMM-like): dst_tile op= a_tile * b_tile.
    ///
    /// Computes the full matrix product of a_tile (M×K) and b_tile (K×N),
    /// accumulating into or subtracting from dst_tile (M×N):
    ///
    ///   dst_tile[m][n] op= Σ_k  a_tile[m][k] * b_tile[k][n]
    ///
    /// acc_TypeId — element type of dst_tile (accumulator / result).
    /// src_TypeId — element type of a_tile and b_tile (source).
    ///
    /// The (acc_TypeId, src_TypeId) combination must be one of the supported
    /// pairs listed under OuterProductAcc.
    ///
    /// op:u8     — 0 = Accumulate (+=), 1 = Subtract (-=). See MatOp.
    /// signed:u8 — 0 = Unsigned, 1 = Signed. See MatSign.
    ///
    /// Shape requirements:
    ///   a_tile.rows == dst_tile.rows  (M)
    ///   b_tile.cols == dst_tile.cols  (N)
    ///   a_tile.cols == b_tile.rows    (K — shared/inner dimension)
    ///
    /// Traps MatMulShapeMismatch if K dimensions differ.
    ///
    /// The JIT lowers MatMulAcc to a K-deep loop of OuterProductAcc calls,
    /// iterating one slice pair per outer product step:
    ///
    ///   for k in 0..K:
    ///     col_vec = MatTileGetSlice(a_tile, Column, k)   // M lanes
    ///     row_vec = MatTileGetSlice(b_tile, Row,    k)   // N lanes
    ///     OuterProductAcc(dst_tile, col_vec, row_vec, op, signed)
    ///
    /// On SME hardware, if K, M, and N match a single ZA tile's dimensions,
    /// the JIT can emit a single outer product instruction with no loop.
    /// For larger matrices the JIT tiles the loop in ZA storage automatically.
    MatMulAcc       = 0xFD, "acc_TypeId src_TypeId dst_tile:Reg a_tile:Reg b_tile:Reg op:u8 signed:u8",

    /// Streaming SVE / ZA mode scope hint.
    ///
    /// flags:u8  — bitfield selecting which mode bits to change. See StreamingFlags:
    ///               0b01 = streaming SVE only   (SMSTART SM / SMSTOP SM)
    ///               0b10 = ZA array only         (SMSTART ZA / SMSTOP ZA)
    ///               0b11 = both                  (SMSTART    / SMSTOP)
    ///
    /// enable:u8 — 0 = disable (SMSTOP …), 1 = enable (SMSTART …).
    ///
    /// In CTFE / interpreter mode: no-op. Tile emulation never requires a mode
    /// switch because software tiles are always accessible.
    ///
    /// In JIT mode: emits SMSTART or SMSTOP with the appropriate qualifier.
    /// The JIT must not reorder StreamingMode across any instruction that reads
    /// or writes a SIMD register, a ZA tile, or memory. It is treated as a
    /// full compiler fence for the purpose of instruction scheduling.
    ///
    /// Streaming SVE changes the effective vector length (SVL replaces VL), so
    /// any SVE vector registers live across a streaming mode boundary must be
    /// saved and restored by the frontend or the JIT's register allocator.
    ///
    /// ZA state must also be preserved across calls to functions that do not
    /// share ZA (SMZA interface). The JIT is responsible for inserting SMSTOP ZA
    /// / SMSTART ZA save-restore sequences around such call sites when the ZA
    /// flag is active in the current scope.
    StreamingMode   = 0xFE, "flags:u8 enable:u8",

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
