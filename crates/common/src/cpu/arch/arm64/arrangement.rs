//! [`Arrangement`] — AArch64 SIMD vector arrangement specifier.
//!
//! Every AArch64 SIMD instruction that operates on a vector register carries
//! an arrangement suffix in the assembly mnemonic, such as `.16B`, `.4S`, or
//! `.2D`.  The suffix encodes two independent pieces of information:
//!
//! | Piece      | Meaning                                    | Instruction field |
//! |------------|--------------------------------------------|-------------------|
//! | element    | how the bits are carved into lanes         | `size` [23:22]    |
//! | register   | whether the whole register is used         | `Q` [30]          |
//!
//! `Arrangement` packs both into a single 3-bit value whose layout matches
//! the instruction word directly:
//!
//! ```text
//! bit 2  bit 1  bit 0
//! ──────────────────────
//! size[1] size[0]  Q
//! ```
//!
//! This means `arr.q()` and `arr.size()` are just bit extractions — no lookup
//! table, no match, no branch.

/// SIMD vector arrangement specifier.
///
/// Encodes the element type and register width of an AArch64 SIMD operation.
/// The 3-bit raw value packs `size[1:0]` in bits [2:1] and `Q` in bit [0],
/// matching the instruction word layout so no translation is needed.
///
/// # Naming convention
/// `<Count><ElementType>`:  `B` = byte, `H` = halfword, `S` = singleword,
/// `D` = doubleword.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum Arrangement {
    /// 8  × u8  / i8   — 64-bit register  (`.8B`)
    B8 = 0b000,
    /// 4  × u16 / i16 / f16 / bf16 — 64-bit register  (`.4H`)
    ///
    /// f16 arithmetic requires `FEAT_FP16`.
    /// bf16 arithmetic requires `FEAT_BF16` (encoding is shared with f16/i16).
    H4 = 0b010,
    /// 2  × u32 / i32 / f32 — 64-bit register  (`.2S`)
    S2 = 0b100,
    /// 1  × u64 / i64 / f64 — 64-bit register  (`.1D`)
    D1 = 0b110,
    /// 16 × u8  / i8   — 128-bit register (`.16B`)
    B16 = 0b001,
    /// 8  × u16 / i16 / f16 / bf16 — 128-bit register (`.8H`)
    ///
    /// f16 arithmetic requires `FEAT_FP16`.
    /// bf16 arithmetic requires `FEAT_BF16` (encoding is shared with f16/i16).
    H8 = 0b011,
    /// 4  × u32 / i32 / f32 — 128-bit register  (`.4S`)
    S4 = 0b101,
    /// 2  × u64 / i64 / f64 — 128-bit register (`.2D`)
    D2 = 0b111,
}

impl Arrangement {
    /// The `Q` bit for the instruction word (bit 30).
    ///
    /// `0` = 64-bit register (D-form), `1` = 128-bit register (Q-form).
    #[inline(always)]
    pub(super) const fn q(self) -> u32 {
        (self as u32) & 1
    }

    /// The `size` field for the instruction word (bits [23:22]).
    ///
    /// | value | element width |
    /// |-------|---------------|
    /// |   0   | 8-bit  (B)    |
    /// |   1   | 16-bit (H)    |
    /// |   2   | 32-bit (S)    |
    /// |   3   | 64-bit (D)    |
    #[inline(always)]
    pub(super) const fn size(self) -> u32 {
        (self as u32) >> 1
    }

    /// The `ftype` value for **scalar** float instructions (bits [23:22]).
    ///
    /// | ftype | width | register | extension      |
    /// |-------|-------|----------|----------------|
    /// |   0   |  32   | Sn       | base           |
    /// |   1   |  64   | Dn       | base           |
    /// |   3   |  16   | Hn       | FEAT_FP16      |
    ///
    /// Returns `None` for byte arrangements — no scalar float ops on B.
    /// Note: value `2` is reserved; bf16 scalar uses `ftype=3` with FEAT_BF16
    /// but a distinct instruction class, not a generic float op.
    #[inline(always)]
    pub const fn scalar_ftype(self) -> Option<u32> {
        match self {
            Self::S2 | Self::S4 => Some(0),
            Self::D1 | Self::D2 => Some(1),
            Self::H4 | Self::H8 => Some(3), // FEAT_FP16
            Self::B8 | Self::B16 => None,
        }
    }

    /// The size field value for **vector** float instructions.
    ///
    /// Unlike scalar ops (which use `ftype`), vector float ops encode the
    /// element width through the normal 2-bit `size` field.  The valid values
    /// differ by instruction class:
    ///
    /// - **Base float** (FADD, FMUL, ...): `size` = 0 (f32 / S) or 1 (f64 / D)
    ///   mapped from the arrangement via `sz` in bit [22].
    ///   Byte and halfword arrangements are invalid.
    ///
    /// - **FEAT_FP16 float** (FADD on `.4H`/`.8H`): `size` = 1 (the normal H
    ///   value from `self.size()`).  Use `self.size()` directly for this class.
    ///
    /// Returns the raw `size` value to put into the instruction word, or `None`
    /// if the arrangement has no vector float interpretation (B lanes).
    ///
    /// Callers that only support base float (no FEAT_FP16) should additionally
    /// reject `H4` / `H8` after calling this.
    #[inline(always)]
    pub const fn fp_vec_size(self) -> Option<u32> {
        match self {
            // Base ISA float vector: sz bit maps S→0, D→1 inside the size field.
            // Per ARM spec bit [22] = sz: 0 = single-precision, 1 = double.
            Self::S2 | Self::S4 => Some(0),
            Self::D1 | Self::D2 => Some(1),
            // FEAT_FP16: uses size=1 (H), same as the normal H encoding.
            Self::H4 | Self::H8 => Some(self.size()), // = 1
            // No float vector ops on byte lanes.
            Self::B8 | Self::B16 => None,
        }
    }
}

impl Arrangement {
    /// `true` if the register is used in its full 128-bit (Q) form.
    #[inline(always)]
    pub(super) const fn is_128bit(self) -> bool {
        self.q() == 1
    }

    /// `true` if the register is used in its 64-bit (D) form.
    #[inline(always)]
    pub(super) const fn is_64bit(self) -> bool {
        self.q() == 0
    }

    /// Width of each lane in **bits**.
    ///
    /// ```
    /// use dark_lang_common::cpu::arch::arm64::arrangement::Arrangement;
    /// assert_eq!(Arrangement::S4.lane_bits(), 32);
    /// assert_eq!(Arrangement::D2.lane_bits(), 64);
    /// ```
    #[inline(always)]
    pub const fn lane_bits(self) -> u32 {
        8u32 << self.size()
    }

    /// Width of each lane in **bytes**.
    #[inline(always)]
    pub const fn lane_bytes(self) -> u32 {
        self.lane_bits() / 8
    }

    /// Total width of the **register** in bits (64 or 128).
    #[inline(always)]
    pub const fn reg_bits(self) -> u32 {
        if self.is_128bit() { 128 } else { 64 }
    }

    /// Total width of the **register** in bytes (8 or 16).
    #[inline(always)]
    pub const fn reg_bytes(self) -> u32 {
        self.reg_bits() / 8
    }

    /// Number of lanes in the register.
    ///
    /// ```
    /// use dark_lang_common::cpu::arch::arm64::arrangement::Arrangement;
    /// assert_eq!(Arrangement::B16.lane_count(), 16);
    /// assert_eq!(Arrangement::S4.lane_count(),   4);
    /// assert_eq!(Arrangement::D2.lane_count(),   2);
    /// assert_eq!(Arrangement::D1.lane_count(),   1);
    /// ```
    #[inline(always)]
    pub const fn lane_count(self) -> u32 {
        self.reg_bits() / self.lane_bits()
    }

    /// `true` if each lane is f32 or f64 (always valid in base ISA).
    ///
    /// Does **not** include f16 (`H4`/`H8`) — those require `FEAT_FP16`.
    /// Does **not** include bf16 — use `is_bf16` for that.
    /// For a feature-inclusive check use `is_float_fp16`.
    #[inline(always)]
    pub const fn is_float(self) -> bool {
        matches!(self, Self::S2 | Self::S4 | Self::D1 | Self::D2)
    }

    /// `true` if lanes are floating-point under `FEAT_FP16`.
    ///
    /// Includes f16 (H), f32 (S), and f64 (D).
    #[inline(always)]
    pub const fn is_float_fp16(self) -> bool {
        matches!(
            self,
            Self::H4 | Self::H8 | Self::S2 | Self::S4 | Self::D1 | Self::D2
        )
    }

    /// `true` if this arrangement carries bf16 lanes (`.4H` or `.8H`).
    ///
    /// bf16 and f16 share the same `H` arrangements at the encoding level.
    /// The distinction is purely semantic — only `BFDOT`, `BFMMLA`, and
    /// related `FEAT_BF16` instructions interpret H lanes as bf16; all other
    /// instructions treat them as either integer or f16.
    #[inline(always)]
    pub const fn is_bf16(self) -> bool {
        matches!(self, Self::H4 | Self::H8)
    }

    /// `true` if this arrangement is an integer type in the base ISA.
    ///
    /// Equivalent to `!is_float()`.  H lanes are treated as integer here
    /// because f16 arithmetic requires `FEAT_FP16`.
    #[inline(always)]
    pub const fn is_integer(self) -> bool {
        !self.is_float()
    }

    /// `true` if two arrangements have the same element width (regardless of
    /// whether one is 64-bit and the other 128-bit).
    ///
    /// Useful for checking that a narrowing/widening instruction pair is valid.
    #[inline(always)]
    pub const fn same_element(self, other: Self) -> bool {
        self.size() == other.size()
    }

    /// `true` if two arrangements have the same element width AND the same
    /// register width — i.e. they are identical in all encoding fields.
    #[inline(always)]
    pub const fn compatible(self, other: Self) -> bool {
        self as u8 == other as u8
    }
}

impl Arrangement {
    /// Return the same element type in the **128-bit** (Q) register form.
    ///
    /// `B8 → B16`, `H4 → H8`, `S2 → S4`, `D1 → D2`.
    /// Already-128-bit arrangements return `self`.
    #[inline(always)]
    pub const fn as_128bit(self) -> Self {
        match self {
            Self::B8 => Self::B16,
            Self::H4 => Self::H8,
            Self::S2 => Self::S4,
            Self::D1 => Self::D2,
            already => already,
        }
    }

    /// Return the same element type in the **64-bit** (D) register form.
    ///
    /// `B16 → B8`, `H8 → H4`, `S4 → S2`, `D2 → D1`.
    /// Already-64-bit arrangements return `self`.
    #[inline(always)]
    pub const fn as_64bit(self) -> Self {
        match self {
            Self::B16 => Self::B8,
            Self::H8 => Self::H4,
            Self::S4 => Self::S2,
            Self::D2 => Self::D1,
            already => already,
        }
    }

    /// Widen the element type one step (B→H→S→D), keeping the register width.
    ///
    /// Returns `None` if already at the widest element (D).
    ///
    /// Useful for describing widening multiply / accumulate operations where
    /// the result arrangement has double-wide lanes.
    pub const fn wider(self) -> Option<Self> {
        Some(match self {
            Self::B8 => Self::H4,
            Self::H4 => Self::S2,
            Self::S2 => Self::D1,
            Self::B16 => Self::H8,
            Self::H8 => Self::S4,
            Self::S4 => Self::D2,
            Self::D1 | Self::D2 => return None,
        })
    }

    /// Narrow the element type one step (D→S→H→B), keeping the register width.
    ///
    /// Returns `None` if already at the narrowest element (B).
    pub const fn narrower(self) -> Option<Self> {
        Some(match self {
            Self::H4 => Self::B8,
            Self::S2 => Self::H4,
            Self::D1 => Self::S2,
            Self::H8 => Self::B16,
            Self::S4 => Self::H8,
            Self::D2 => Self::S4,
            Self::B8 | Self::B16 => return None,
        })
    }
}

impl Arrangement {
    /// Construct from raw encoding fields.
    ///
    /// `size`: 0=B, 1=H, 2=S, 3=D.  `q`: 0=64-bit, 1=128-bit.
    ///
    /// Returns `None` if `size > 3` or `q > 1`.
    pub const fn from_parts(size: u32, q: u32) -> Option<Self> {
        if size > 3 || q > 1 {
            return None;
        }
        Some(match (size, q) {
            (0, 0) => Self::B8,
            (1, 0) => Self::H4,
            (2, 0) => Self::S2,
            (3, 0) => Self::D1,
            (0, 1) => Self::B16,
            (1, 1) => Self::H8,
            (2, 1) => Self::S4,
            (3, 1) => Self::D2,
            _ => unreachable!(),
        })
    }

    /// Construct from an element width in bits and a register-width flag.
    ///
    /// ```
    /// use dark_lang_common::cpu::arch::arm64::arrangement::Arrangement;
    /// assert_eq!(Arrangement::from_lane_bits(32, true),  Some(Arrangement::S4));
    /// assert_eq!(Arrangement::from_lane_bits(64, false), Some(Arrangement::D1));
    /// assert_eq!(Arrangement::from_lane_bits(7,  true),  None);
    /// ```
    pub const fn from_lane_bits(lane_bits: u32, q: bool) -> Option<Self> {
        let size = match lane_bits {
            8 => 0,
            16 => 1,
            32 => 2,
            64 => 3,
            _ => return None,
        };
        Self::from_parts(size, q as u32)
    }

    /// Construct from an element width in bytes and a register-width flag.
    pub const fn from_lane_bytes(lane_bytes: u32, q: bool) -> Option<Self> {
        if lane_bytes == 0 || !lane_bytes.is_power_of_two() || lane_bytes > 8 {
            return None;
        }
        Self::from_lane_bits(lane_bytes * 8, q)
    }

    /// Parse from an ARM assembly arrangement suffix string (case-insensitive).
    ///
    /// Accepts both the dotted form (`.8B`) and the bare form (`8B`).
    ///
    /// ```
    /// use dark_lang_common::cpu::arch::arm64::arrangement::Arrangement;
    /// assert_eq!(Arrangement::from_suffix("16B"), Some(Arrangement::B16));
    /// assert_eq!(Arrangement::from_suffix(".4S"), Some(Arrangement::S4));
    /// assert_eq!(Arrangement::from_suffix(".2d"), Some(Arrangement::D2));
    /// assert_eq!(Arrangement::from_suffix("xyz"), None);
    /// ```
    pub fn from_suffix(s: &str) -> Option<Self> {
        let s = s.trim_start_matches('.');
        Some(match s.to_ascii_uppercase().as_str() {
            "8B" => Self::B8,
            "4H" => Self::H4,
            "2S" => Self::S2,
            "1D" => Self::D1,
            "16B" => Self::B16,
            "8H" => Self::H8,
            "4S" => Self::S4,
            "2D" => Self::D2,
            _ => return None,
        })
    }

    /// The ARM assembly arrangement suffix string (without leading dot).
    ///
    /// ```
    /// use dark_lang_common::cpu::arch::arm64::arrangement::Arrangement;
    /// assert_eq!(Arrangement::S4.suffix(), "4S");
    /// assert_eq!(Arrangement::D2.suffix(), "2D");
    /// ```
    pub const fn suffix(self) -> &'static str {
        match self {
            Self::B8 => "8B",
            Self::H4 => "4H",
            Self::S2 => "2S",
            Self::D1 => "1D",
            Self::B16 => "16B",
            Self::H8 => "8H",
            Self::S4 => "4S",
            Self::D2 => "2D",
        }
    }
}

impl std::fmt::Display for Arrangement {
    /// Formats as the ARM assembly suffix, e.g. `4S`, `16B`.
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.suffix())
    }
}
