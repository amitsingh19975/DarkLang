//! The `vm` dialect — the comptime execution ISA, expressed as dil ops.
//!
//! Functions reachable at compile time are specialized into `vm.*` clones (see
//! comptime marking); those clones are interpreted / JITed. The defining trait
//! of this dialect: **identity is an integer opcode ([`VmOp`], `repr(u16)`), not
//! a string.** The interned op-name (`"vm.addi"`) exists only so the IR
//! round-trips; every hot path — interpreter dispatch, bytecode encoding,
//! lowering match — reads the `u16` stored in `OpDetail::Vm(VmOp)`, never a
//! `strcmp`. The string→opcode map is paid once, at op creation.
//!
//! Opcode layout (LOCKED): categories are spaced `0x100` apart so each has 256
//! slots; ops grow into the gaps within a category, never renumber across builds.
//! `u16` discriminant (drops into the 16-byte bytecode word).
//!   0x000 int ALU · 0x100 float ALU · 0x200 const+cast · 0x300 control ·
//!   0x400 memory · 0x500 calls · 0x600 vector · 0x700 cmp/select ·
//!   0x800 ownership · 0x900 big-int · 0xA00 big-float · 0xC00 concurrency ·
//!   0xF00 trap/debug.

use crate::old_parser::op::{IrDialect, MatchRule, OpFlags};

/// Integer opcode — the canonical identity of a `vm.*` op.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u16)]
pub enum VmOp {
    // ── Integer fast ALU (fixed-width, native CPU) ──────────── 0x000..
    AddI = 0x000,
    SubI = 0x001,
    MulI = 0x002,
    DivSI = 0x003, // signed divide
    DivUI = 0x004, // unsigned divide
    RemSI = 0x005,
    RemUI = 0x006,
    AndI = 0x007,
    OrI = 0x008,
    XorI = 0x009,
    ShlI = 0x00A,
    ShrLI = 0x00B, // logical (unsigned) right shift
    ShrAI = 0x00C, // arithmetic (signed) right shift
    NegI = 0x00D,
    CeilDivSI = 0x00E,
    CeilDivUI = 0x00F,
    FloorDivSI = 0x010,
    MaxSI = 0x011,
    MaxUI = 0x012,
    MinSI = 0x013,
    MinUI = 0x014,
    AddUIExt = 0x015, // (sum, carry)        — arith.addui_extended
    MulUIExt = 0x016, // (low, high) unsigned — arith.muli_extended
    MulSIExt = 0x017, // (low, high) signed   — arith.mulsi_extended

    // ── Float fast ALU (f32/f64, native) ────────────────────── 0x100..
    AddF = 0x100,
    SubF = 0x101,
    MulF = 0x102,
    DivF = 0x103,
    RemF = 0x104,
    NegF = 0x105,
    MaximumF = 0x106, // IEEE maximum (NaN-propagating) — arith.maximumf
    MinimumF = 0x107,
    MaxNumF = 0x108, // returns the non-NaN operand — arith.maxnumf
    MinNumF = 0x109,

    // ── Constants + casts ───────────────────────────────────── 0x200..
    Const = 0x200,
    TruncI = 0x201,
    ExtSI = 0x202,
    ExtUI = 0x203,
    BitCast = 0x204,
    SIToF = 0x205,       // signed int → float    (arith.sitofp)
    UIToF = 0x206,       // unsigned int → float  (arith.uitofp)
    FToSI = 0x207,       // float → signed int    (arith.fptosi)
    FToUI = 0x208,       // float → unsigned int  (arith.fptoui)
    TruncF = 0x209,      // float → narrower float
    ExtF = 0x20A,        // float → wider float
    IndexCast = 0x20B,   // int ↔ index, signed
    IndexCastUI = 0x20C, // int ↔ index, unsigned
    ScalingExtF = 0x20D,
    ScalingTruncF = 0x20E,
    // Arbitrary-precision conversions (range-checked, trap on overflow).
    BigToI = 0x20F,
    BigToF = 0x210,
    IToBig = 0x211,
    FToBig = 0x212,

    // ── Control flow (terminators) ──────────────────────────── 0x300..
    Ret = 0x300,
    Br = 0x301,
    CondBr = 0x302,
    Switch = 0x303,

    // ── Memory access (bounds-checked via descriptor) ───────── 0x400..
    Load = 0x400,
    Store = 0x401,
    ArrayLoad = 0x402,
    ArrayStore = 0x403,
    FieldLoad = 0x404,
    FieldStore = 0x405,
    MemCpy = 0x406,  // bulk copy (memcpy) — bounds-checked via descriptors
    MemMove = 0x407, // bulk move (memmove, overlap-safe)

    // ── Calls / function handles ────────────────────────────── 0x500..
    Call = 0x500,
    CallIndirect = 0x501,
    Ref = 0x502,
    FfiCall = 0x503,
    /// Inline assembly executed as a native stub (`asm.block` lowers here as ONE
    /// op — the interp can't execute raw machine instructions). Host-arch only;
    /// cross-arch is the `CrossArchAsm` blocker, never reaches exec.
    Asm = 0x504,

    // ── Vector / SIMD ───────────────────────────────────────── 0x600..
    VAdd = 0x600,
    VSub = 0x601,
    VMul = 0x602,
    VDiv = 0x603,
    VLoad = 0x604,
    VStore = 0x605,
    Splat = 0x606,
    Shuffle = 0x607,
    Extract = 0x608, // extract one lane: vec + index → scalar
    Insert = 0x609,  // insert one lane: vec + scalar + index → vec

    // ── Compare / select ────────────────────────────────────── 0x700..
    CmpI = 0x700,
    CmpF = 0x701,
    CmpBig = 0x702,
    CmpBigF = 0x703,
    Select = 0x704,

    // ── Ownership / memory-safety (mirrors the `own` dialect) ── 0x800..
    Alloc = 0x800, // heap allocation (block allocator) — dynamic / escaping size
    Move = 0x801,
    Copy = 0x802,
    Borrow = 0x803,
    BorrowMut = 0x804,
    Reborrow = 0x805,
    EndBorrow = 0x806,
    Drop = 0x807,
    Consume = 0x808,
    /// Stack allocation — frame-scoped, freed on return. Requires a
    /// statically-known (constant) size. `own.alloca` lowers here when its size is
    /// known; otherwise to `vm.alloc` (heap).
    Alloca = 0x809,

    // ── Big integer ALU (arbitrary precision, rug/GMP) ──────── 0x900..
    AddBig = 0x900,
    SubBig = 0x901,
    MulBig = 0x902,
    DivBig = 0x903,
    RemBig = 0x904,
    AndBig = 0x905,
    OrBig = 0x906,
    XorBig = 0x907,
    ShlBig = 0x908,
    ShrBig = 0x909,
    NegBig = 0x90A,

    // ── Big float ALU (arbitrary precision, rug/MPFR) ───────── 0xA00..
    AddBigF = 0xA00,
    SubBigF = 0xA01,
    MulBigF = 0xA02,
    DivBigF = 0xA03,
    NegBigF = 0xA04,

    // ── Concurrency / atomics (VM-managed; multi-threaded VM = later phase) ─ 0xC00..
    ThreadSpawn = 0xC00,
    ThreadJoin = 0xC01,
    Yield = 0xC02,
    AtomicLoad = 0xC03,
    AtomicStore = 0xC04,
    AtomicRmw = 0xC05,
    Fence = 0xC06,
    MutexLock = 0xC07,
    MutexUnlock = 0xC08,
    /// Switch the active register-window stack to another coroutine (stackful
    /// `coro.transfer`/symmetric transfer).
    CoroSwitch = 0xC09,
    AtomicCas = 0xC0A, // compare-and-swap (mem.atomic.cas)

    // ── Math (transcendentals) ──────────────────────────────── 0xD00..
    /// All `math.*` ops collapse to this one opcode; the function (sin/cos/exp/
    /// fma/…) is a `#{ fn = "<name>" }` attr → an immediate selector at encode.
    /// The interp computes it natively (Rust std `f64::sin` etc., deterministic).
    Math = 0xD00,

    // ── Trap / debug ────────────────────────────────────────── 0xF00..
    Trap = 0xF00,
    Unreachable = 0xF01,
    DebugBreak = 0xF02,
}

impl VmOp {
    /// Map an op-name to its opcode (parse/convert boundary — cold path).
    pub fn parse(s: &str) -> Option<Self> {
        use VmOp::*;
        Some(match s {
            "vm.addi" => AddI,
            "vm.subi" => SubI,
            "vm.muli" => MulI,
            "vm.divsi" => DivSI,
            "vm.divui" => DivUI,
            "vm.remsi" => RemSI,
            "vm.remui" => RemUI,
            "vm.andi" => AndI,
            "vm.ori" => OrI,
            "vm.xori" => XorI,
            "vm.shli" => ShlI,
            "vm.shrli" => ShrLI,
            "vm.shrai" => ShrAI,
            "vm.negi" => NegI,
            "vm.ceildivsi" => CeilDivSI,
            "vm.ceildivui" => CeilDivUI,
            "vm.floordivsi" => FloorDivSI,
            "vm.maxsi" => MaxSI,
            "vm.maxui" => MaxUI,
            "vm.minsi" => MinSI,
            "vm.minui" => MinUI,
            "vm.addui_ext" => AddUIExt,
            "vm.mului_ext" => MulUIExt,
            "vm.mulsi_ext" => MulSIExt,

            "vm.addf" => AddF,
            "vm.subf" => SubF,
            "vm.mulf" => MulF,
            "vm.divf" => DivF,
            "vm.remf" => RemF,
            "vm.negf" => NegF,
            "vm.maximumf" => MaximumF,
            "vm.minimumf" => MinimumF,
            "vm.maxnumf" => MaxNumF,
            "vm.minnumf" => MinNumF,

            "vm.const" => Const,
            "vm.trunci" => TruncI,
            "vm.extsi" => ExtSI,
            "vm.extui" => ExtUI,
            "vm.bitcast" => BitCast,
            "vm.sitof" => SIToF,
            "vm.uitof" => UIToF,
            "vm.ftosi" => FToSI,
            "vm.ftoui" => FToUI,
            "vm.truncf" => TruncF,
            "vm.extf" => ExtF,
            "vm.index_cast" => IndexCast,
            "vm.index_castui" => IndexCastUI,
            "vm.scaling_extf" => ScalingExtF,
            "vm.scaling_truncf" => ScalingTruncF,
            "vm.bigtoi" => BigToI,
            "vm.bigtof" => BigToF,
            "vm.itobig" => IToBig,
            "vm.ftobig" => FToBig,

            "vm.ret" => Ret,
            "vm.br" => Br,
            "vm.cond_br" => CondBr,
            "vm.switch" => Switch,

            "vm.load" => Load,
            "vm.store" => Store,
            "vm.array_load" => ArrayLoad,
            "vm.array_store" => ArrayStore,
            "vm.field_load" => FieldLoad,
            "vm.field_store" => FieldStore,
            "vm.memcpy" => MemCpy,
            "vm.memmove" => MemMove,

            "vm.call" => Call,
            "vm.call_indirect" => CallIndirect,
            "vm.ref" => Ref,
            "vm.ffi_call" => FfiCall,
            "vm.asm" => Asm,

            "vm.vadd" => VAdd,
            "vm.vsub" => VSub,
            "vm.vmul" => VMul,
            "vm.vdiv" => VDiv,
            "vm.vload" => VLoad,
            "vm.vstore" => VStore,
            "vm.splat" => Splat,
            "vm.shuffle" => Shuffle,
            "vm.extract" => Extract,
            "vm.insert" => Insert,

            "vm.cmpi" => CmpI,
            "vm.cmpf" => CmpF,
            "vm.cmpbig" => CmpBig,
            "vm.cmpbigf" => CmpBigF,
            "vm.select" => Select,

            "vm.alloc" => Alloc,
            "vm.move" => Move,
            "vm.copy" => Copy,
            "vm.borrow" => Borrow,
            "vm.borrow_mut" => BorrowMut,
            "vm.reborrow" => Reborrow,
            "vm.end_borrow" => EndBorrow,
            "vm.drop" => Drop,
            "vm.consume" => Consume,
            "vm.alloca" => Alloca,

            "vm.addbig" => AddBig,
            "vm.subbig" => SubBig,
            "vm.mulbig" => MulBig,
            "vm.divbig" => DivBig,
            "vm.rembig" => RemBig,
            "vm.andbig" => AndBig,
            "vm.orbig" => OrBig,
            "vm.xorbig" => XorBig,
            "vm.shlbig" => ShlBig,
            "vm.shrbig" => ShrBig,
            "vm.negbig" => NegBig,

            "vm.addbigf" => AddBigF,
            "vm.subbigf" => SubBigF,
            "vm.mulbigf" => MulBigF,
            "vm.divbigf" => DivBigF,
            "vm.negbigf" => NegBigF,

            "vm.thread_spawn" => ThreadSpawn,
            "vm.thread_join" => ThreadJoin,
            "vm.yield" => Yield,
            "vm.atomic_load" => AtomicLoad,
            "vm.atomic_store" => AtomicStore,
            "vm.atomic_rmw" => AtomicRmw,
            "vm.fence" => Fence,
            "vm.mutex_lock" => MutexLock,
            "vm.mutex_unlock" => MutexUnlock,
            "vm.coro_switch" => CoroSwitch,
            "vm.atomic_cas" => AtomicCas,

            "vm.math" => Math,

            "vm.trap" => Trap,
            "vm.unreachable" => Unreachable,
            "vm.debug_break" => DebugBreak,
            _ => return None,
        })
    }

    /// Op-name for dumping (dump boundary — cold path).
    pub const fn as_str(self) -> &'static str {
        use VmOp::*;
        match self {
            AddI => "vm.addi",
            SubI => "vm.subi",
            MulI => "vm.muli",
            DivSI => "vm.divsi",
            DivUI => "vm.divui",
            RemSI => "vm.remsi",
            RemUI => "vm.remui",
            AndI => "vm.andi",
            OrI => "vm.ori",
            XorI => "vm.xori",
            ShlI => "vm.shli",
            ShrLI => "vm.shrli",
            ShrAI => "vm.shrai",
            NegI => "vm.negi",
            CeilDivSI => "vm.ceildivsi",
            CeilDivUI => "vm.ceildivui",
            FloorDivSI => "vm.floordivsi",
            MaxSI => "vm.maxsi",
            MaxUI => "vm.maxui",
            MinSI => "vm.minsi",
            MinUI => "vm.minui",
            AddUIExt => "vm.addui_ext",
            MulUIExt => "vm.mului_ext",
            MulSIExt => "vm.mulsi_ext",

            AddF => "vm.addf",
            SubF => "vm.subf",
            MulF => "vm.mulf",
            DivF => "vm.divf",
            RemF => "vm.remf",
            NegF => "vm.negf",
            MaximumF => "vm.maximumf",
            MinimumF => "vm.minimumf",
            MaxNumF => "vm.maxnumf",
            MinNumF => "vm.minnumf",

            Const => "vm.const",
            TruncI => "vm.trunci",
            ExtSI => "vm.extsi",
            ExtUI => "vm.extui",
            BitCast => "vm.bitcast",
            SIToF => "vm.sitof",
            UIToF => "vm.uitof",
            FToSI => "vm.ftosi",
            FToUI => "vm.ftoui",
            TruncF => "vm.truncf",
            ExtF => "vm.extf",
            IndexCast => "vm.index_cast",
            IndexCastUI => "vm.index_castui",
            ScalingExtF => "vm.scaling_extf",
            ScalingTruncF => "vm.scaling_truncf",
            BigToI => "vm.bigtoi",
            BigToF => "vm.bigtof",
            IToBig => "vm.itobig",
            FToBig => "vm.ftobig",

            Ret => "vm.ret",
            Br => "vm.br",
            CondBr => "vm.cond_br",
            Switch => "vm.switch",

            Load => "vm.load",
            Store => "vm.store",
            ArrayLoad => "vm.array_load",
            ArrayStore => "vm.array_store",
            FieldLoad => "vm.field_load",
            FieldStore => "vm.field_store",
            MemCpy => "vm.memcpy",
            MemMove => "vm.memmove",

            Call => "vm.call",
            CallIndirect => "vm.call_indirect",
            Ref => "vm.ref",
            FfiCall => "vm.ffi_call",
            Asm => "vm.asm",

            VAdd => "vm.vadd",
            VSub => "vm.vsub",
            VMul => "vm.vmul",
            VDiv => "vm.vdiv",
            VLoad => "vm.vload",
            VStore => "vm.vstore",
            Splat => "vm.splat",
            Shuffle => "vm.shuffle",
            Extract => "vm.extract",
            Insert => "vm.insert",

            CmpI => "vm.cmpi",
            CmpF => "vm.cmpf",
            CmpBig => "vm.cmpbig",
            CmpBigF => "vm.cmpbigf",
            Select => "vm.select",

            Alloc => "vm.alloc",
            Move => "vm.move",
            Copy => "vm.copy",
            Borrow => "vm.borrow",
            BorrowMut => "vm.borrow_mut",
            Reborrow => "vm.reborrow",
            EndBorrow => "vm.end_borrow",
            Drop => "vm.drop",
            Consume => "vm.consume",
            Alloca => "vm.alloca",

            AddBig => "vm.addbig",
            SubBig => "vm.subbig",
            MulBig => "vm.mulbig",
            DivBig => "vm.divbig",
            RemBig => "vm.rembig",
            AndBig => "vm.andbig",
            OrBig => "vm.orbig",
            XorBig => "vm.xorbig",
            ShlBig => "vm.shlbig",
            ShrBig => "vm.shrbig",
            NegBig => "vm.negbig",

            AddBigF => "vm.addbigf",
            SubBigF => "vm.subbigf",
            MulBigF => "vm.mulbigf",
            DivBigF => "vm.divbigf",
            NegBigF => "vm.negbigf",

            ThreadSpawn => "vm.thread_spawn",
            ThreadJoin => "vm.thread_join",
            Yield => "vm.yield",
            AtomicLoad => "vm.atomic_load",
            AtomicStore => "vm.atomic_store",
            AtomicRmw => "vm.atomic_rmw",
            Fence => "vm.fence",
            MutexLock => "vm.mutex_lock",
            MutexUnlock => "vm.mutex_unlock",
            CoroSwitch => "vm.coro_switch",
            AtomicCas => "vm.atomic_cas",

            Math => "vm.math",

            Trap => "vm.trap",
            Unreachable => "vm.unreachable",
            DebugBreak => "vm.debug_break",
        }
    }

    /// The raw bytecode opcode.
    pub const fn code(self) -> u16 {
        self as u16
    }

    /// Structural flags for this opcode — keeps DCE / verify / dominance working
    /// on vm ops uniformly with every other dialect.
    pub const fn flags(self) -> OpFlags {
        use VmOp::*;
        match self {
            // Pure value producers: arithmetic (fast + big, incl min/max/ceil/
            // floor-div/extended), casts, compares, const, select, ref, copy,
            // vector arithmetic, and alloc (unused allocation is dead → DCE-able).
            AddI | SubI | MulI | DivSI | DivUI | RemSI | RemUI | AndI | OrI | XorI | ShlI
            | ShrLI | ShrAI | NegI | CeilDivSI | CeilDivUI | FloorDivSI | MaxSI | MaxUI | MinSI
            | MinUI | AddUIExt | MulUIExt | MulSIExt | AddF | SubF | MulF | DivF | RemF | NegF
            | MaximumF | MinimumF | MaxNumF | MinNumF | Const | TruncI | ExtSI | ExtUI
            | BitCast | SIToF | UIToF | FToSI | FToUI | TruncF | ExtF | IndexCast | IndexCastUI
            | ScalingExtF | ScalingTruncF | BigToI | BigToF | IToBig | FToBig | CmpI | CmpF
            | CmpBig | CmpBigF | Select | Ref | Copy | VAdd | VSub | VMul | VDiv | Splat
            | Shuffle | Extract | Insert | AddBig | SubBig | MulBig | DivBig | RemBig | AndBig
            | OrBig | XorBig | ShlBig | ShrBig | NegBig | AddBigF | SubBigF | MulBigF | DivBigF
            | NegBigF | Alloc | Alloca | Math => OpFlags::PURE,

            Load | ArrayLoad | FieldLoad | VLoad => OpFlags::MAY_LOAD,
            Store | ArrayStore | FieldStore | VStore => OpFlags::MAY_STORE,
            // Bulk copy/move read src + write dst.
            MemCpy | MemMove => OpFlags::MAY_LOAD.union(OpFlags::MAY_STORE),

            // Ownership-state mutators: invalidate source / mutate borrow state /
            // free — must not be DCE'd. Modeled as a store effect.
            Move | Borrow | BorrowMut | Reborrow | EndBorrow | Drop | Consume => OpFlags::MAY_STORE,

            Ret => OpFlags::IS_TERMINATOR.union(OpFlags::IS_RETURN),
            Br => OpFlags::IS_TERMINATOR.union(OpFlags::IS_BRANCH),
            CondBr => OpFlags::IS_TERMINATOR.union(OpFlags::IS_BRANCH),
            Switch => OpFlags::IS_TERMINATOR.union(OpFlags::IS_BRANCH),
            Trap => OpFlags::IS_TERMINATOR
                .union(OpFlags::NORETURN)
                .union(OpFlags::IS_TRAP),
            Unreachable => OpFlags::IS_TERMINATOR.union(OpFlags::NORETURN),
            DebugBreak => OpFlags::MAY_STORE,

            Call | CallIndirect => OpFlags::IS_CALL,
            // Extern: unknown effects → conservatively load + store too.
            FfiCall => OpFlags::IS_CALL
                .union(OpFlags::MAY_LOAD)
                .union(OpFlags::MAY_STORE),
            // Inline asm: opaque effects (clobbers, memory), no symbol/cc.
            Asm => OpFlags::MAY_LOAD.union(OpFlags::MAY_STORE),

            // Concurrency/atomics — all effectful (never pure → never memoized).
            ThreadSpawn => OpFlags::IS_CALL
                .union(OpFlags::MAY_LOAD)
                .union(OpFlags::MAY_STORE),
            ThreadJoin | AtomicRmw | AtomicCas | MutexLock | CoroSwitch => {
                OpFlags::MAY_LOAD.union(OpFlags::MAY_STORE)
            }
            AtomicLoad => OpFlags::MAY_LOAD,
            AtomicStore | Yield | Fence | MutexUnlock => OpFlags::MAY_STORE,
        }
    }
}

/// The `vm` dialect. Owns the `vm.*` op namespace; ops carry a [`VmOp`] in
/// `OpDetail::Vm` for integer-based dispatch.
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct VmDialect;

impl IrDialect for VmDialect {
    fn name(&self) -> &'static str {
        "vm"
    }

    fn match_rules(&self) -> &'static [MatchRule] {
        &[MatchRule::Prefix("vm.")]
    }

    fn flags(&self, name: &str) -> OpFlags {
        VmOp::parse(name)
            .map(VmOp::flags)
            .unwrap_or(OpFlags::empty())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const ALL: &[VmOp] = &[
        VmOp::AddI,
        VmOp::SubI,
        VmOp::MulI,
        VmOp::DivSI,
        VmOp::DivUI,
        VmOp::RemSI,
        VmOp::RemUI,
        VmOp::AndI,
        VmOp::OrI,
        VmOp::XorI,
        VmOp::ShlI,
        VmOp::ShrLI,
        VmOp::ShrAI,
        VmOp::NegI,
        VmOp::CeilDivSI,
        VmOp::CeilDivUI,
        VmOp::FloorDivSI,
        VmOp::MaxSI,
        VmOp::MaxUI,
        VmOp::MinSI,
        VmOp::MinUI,
        VmOp::AddUIExt,
        VmOp::MulUIExt,
        VmOp::MulSIExt,
        VmOp::AddF,
        VmOp::SubF,
        VmOp::MulF,
        VmOp::DivF,
        VmOp::RemF,
        VmOp::NegF,
        VmOp::MaximumF,
        VmOp::MinimumF,
        VmOp::MaxNumF,
        VmOp::MinNumF,
        VmOp::Const,
        VmOp::TruncI,
        VmOp::ExtSI,
        VmOp::ExtUI,
        VmOp::BitCast,
        VmOp::SIToF,
        VmOp::UIToF,
        VmOp::FToSI,
        VmOp::FToUI,
        VmOp::TruncF,
        VmOp::ExtF,
        VmOp::IndexCast,
        VmOp::IndexCastUI,
        VmOp::ScalingExtF,
        VmOp::ScalingTruncF,
        VmOp::BigToI,
        VmOp::BigToF,
        VmOp::IToBig,
        VmOp::FToBig,
        VmOp::Ret,
        VmOp::Br,
        VmOp::CondBr,
        VmOp::Switch,
        VmOp::Load,
        VmOp::Store,
        VmOp::ArrayLoad,
        VmOp::ArrayStore,
        VmOp::FieldLoad,
        VmOp::FieldStore,
        VmOp::MemCpy,
        VmOp::MemMove,
        VmOp::Call,
        VmOp::CallIndirect,
        VmOp::Ref,
        VmOp::FfiCall,
        VmOp::Asm,
        VmOp::VAdd,
        VmOp::VSub,
        VmOp::VMul,
        VmOp::VDiv,
        VmOp::VLoad,
        VmOp::VStore,
        VmOp::Splat,
        VmOp::Shuffle,
        VmOp::Extract,
        VmOp::Insert,
        VmOp::CmpI,
        VmOp::CmpF,
        VmOp::CmpBig,
        VmOp::CmpBigF,
        VmOp::Select,
        VmOp::Alloc,
        VmOp::Move,
        VmOp::Copy,
        VmOp::Borrow,
        VmOp::BorrowMut,
        VmOp::Reborrow,
        VmOp::EndBorrow,
        VmOp::Drop,
        VmOp::Consume,
        VmOp::Alloca,
        VmOp::AddBig,
        VmOp::SubBig,
        VmOp::MulBig,
        VmOp::DivBig,
        VmOp::RemBig,
        VmOp::AndBig,
        VmOp::OrBig,
        VmOp::XorBig,
        VmOp::ShlBig,
        VmOp::ShrBig,
        VmOp::NegBig,
        VmOp::AddBigF,
        VmOp::SubBigF,
        VmOp::MulBigF,
        VmOp::DivBigF,
        VmOp::NegBigF,
        VmOp::ThreadSpawn,
        VmOp::ThreadJoin,
        VmOp::Yield,
        VmOp::AtomicLoad,
        VmOp::AtomicStore,
        VmOp::AtomicRmw,
        VmOp::Fence,
        VmOp::MutexLock,
        VmOp::MutexUnlock,
        VmOp::CoroSwitch,
        VmOp::AtomicCas,
        VmOp::Math,
        VmOp::Trap,
        VmOp::Unreachable,
        VmOp::DebugBreak,
    ];

    #[test]
    fn name_opcode_roundtrip() {
        for &op in ALL {
            assert_eq!(VmOp::parse(op.as_str()), Some(op), "{}", op.as_str());
        }
    }

    #[test]
    fn opcodes_are_distinct() {
        let mut codes: Vec<u16> = ALL.iter().map(|o| o.code()).collect();
        codes.sort();
        let n = codes.len();
        codes.dedup();
        assert_eq!(codes.len(), n, "duplicate opcode discriminant");
    }

    #[test]
    fn all_lists_every_variant() {
        assert_eq!(ALL.len(), 126, "update ALL when adding/removing opcodes");
    }

    #[test]
    fn flags_match_semantics() {
        assert!(VmOp::AddI.flags().contains(OpFlags::PURE));
        assert!(VmOp::DivSI.flags().contains(OpFlags::PURE));
        assert!(VmOp::MaxSI.flags().contains(OpFlags::PURE));
        assert!(VmOp::AddBig.flags().contains(OpFlags::PURE));
        assert!(
            VmOp::Ret
                .flags()
                .contains(OpFlags::IS_TERMINATOR | OpFlags::IS_RETURN)
        );
        assert!(VmOp::CondBr.flags().contains(OpFlags::IS_BRANCH));
        assert!(VmOp::Switch.flags().contains(OpFlags::IS_BRANCH));
        assert!(VmOp::Trap.flags().contains(OpFlags::IS_TERMINATOR));
        assert!(VmOp::Call.flags().contains(OpFlags::IS_CALL));
        assert!(VmOp::FfiCall.flags().contains(OpFlags::IS_CALL));
        assert!(VmOp::Store.flags().contains(OpFlags::MAY_STORE));
        assert!(VmOp::ArrayLoad.flags().contains(OpFlags::MAY_LOAD));
        assert!(VmOp::Drop.flags().contains(OpFlags::MAY_STORE));
        assert!(VmOp::ThreadSpawn.flags().contains(OpFlags::IS_CALL));
        assert!(VmOp::AtomicLoad.flags().contains(OpFlags::MAY_LOAD));
        assert!(VmOp::AtomicStore.flags().contains(OpFlags::MAY_STORE));
        // Pure ops must not be flagged side-effecting (DCE relies on this).
        assert!(!VmOp::AddI.flags().intersects(OpFlags::SIDE_EFFECTING));
        assert!(!VmOp::Alloc.flags().intersects(OpFlags::SIDE_EFFECTING));
        // Concurrency ops are never pure (no memo).
        assert!(
            VmOp::ThreadSpawn
                .flags()
                .intersects(OpFlags::SIDE_EFFECTING)
        );
        assert!(VmOp::Fence.flags().intersects(OpFlags::SIDE_EFFECTING));
    }
}
