//! Consumer for the ISA blob produced by `isa_gen/` (Python).
//!
//! Loads a committed `*.isa.blob` (via `include_bytes!`) into an [`Isa`] — the
//! LLVM-free replacement for the FFI `McContext`. Strings are borrowed directly
//! from the blob bytes (zero-copy); the blob is `'static` when it comes from
//! `include_bytes!`, so the borrowed data is `'static` too.
//!
//! Format is documented in `isa_gen/core/blob.py`. All integers little-endian.

use std::collections::{HashMap, HashSet};

use smallvec::SmallVec;

use crate::isa_gen::{flags, optype, role};

/// Inline storage for the small per-instruction collections — most ops have
/// <=4 operands and 0-1 implicit regs, so these avoid a heap allocation at load.
pub type OperandVec = SmallVec<[Operand; 4]>;
pub type RegVec<'a> = SmallVec<[&'a str; 1]>;
pub type FeatVec<'a> = SmallVec<[&'a str; 2]>;

// ── errors ────────────────────────────────────────────────────────────────────

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum BlobError {
    TooShort,
    BadMagic(u32),
    BadVersion(u16),
    Truncated(&'static str),
    BadUtf8,
    Inflate,
}

/// Inflate a zlib-compressed blob (the committed `.isa.blob.zz`) and load it.
/// The decompressed bytes are leaked to obtain a `'static` slice — intended for
/// load-once use behind a `OnceLock`, where the ISA data lives for the whole
/// process anyway.
pub fn load_zlib(zz: &[u8]) -> Result<Isa<'static>, BlobError> {
    let raw = miniz_oxide::inflate::decompress_to_vec_zlib(zz).map_err(|_| BlobError::Inflate)?;
    Isa::from_blob(Box::leak(raw.into_boxed_slice()))
}

const MAGIC: u32 = 0x4153_4944; // b"DISA" little-endian
const FORMAT_VERSION: u16 = 1;
const INSTR_STRIDE: usize = 40;
const OPERAND_STRIDE: usize = 8;
const CLASS_STRIDE: usize = 12;

// ── little-endian readers (bounds-checked) ─────────────────────────────────────

fn u16_at(b: &[u8], off: usize) -> Result<u16, BlobError> {
    b.get(off..off + 2)
        .map(|s| u16::from_le_bytes([s[0], s[1]]))
        .ok_or(BlobError::TooShort)
}
fn u32_at(b: &[u8], off: usize) -> Result<u32, BlobError> {
    b.get(off..off + 4)
        .map(|s| u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
        .ok_or(BlobError::TooShort)
}

// ── operand ────────────────────────────────────────────────────────────────────

/// What an immediate operand can hold: `bits` wide, a multiple of `1 << scale_log2`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ImmRange {
    pub bits: u8,
    pub scale_log2: u8,
    pub signed: bool,
}

impl ImmRange {
    /// The smallest and largest value, scale included.
    pub fn bounds(&self) -> (i128, i128) {
        let n = self.bits as u32;
        let (lo, hi) = if self.signed {
            (-(1i128 << (n - 1)), (1i128 << (n - 1)) - 1)
        } else {
            (0, (1i128 << n) - 1)
        };
        (lo << self.scale_log2, hi << self.scale_log2)
    }
    pub fn holds(&self, v: i128) -> bool {
        let (lo, hi) = self.bounds();
        (lo..=hi).contains(&v) && v & ((1i128 << self.scale_log2) - 1) == 0
    }
}

/// A decoded operand. `class_id` is the register-class index for register-ish
/// operands, or the value-class index for symbolic ones — dispatch on `ty`.
#[derive(Debug, Clone, Copy)]
pub struct Operand {
    pub ty: u8,
    pub role: u8,
    pub arrangement: u8,
    pub tied_to: i8,
    pub class_id: i16,
    pub list_min: u8,
    pub list_max: u8,
}

impl Operand {
    pub fn is_def(&self) -> bool {
        self.role == role::DEF || self.role == role::DEF_USE
    }
    pub fn is_target_specific(&self) -> bool {
        self.ty as u32 >= optype::FIRST_TARGET
    }
    /// Register-class index, for register-kind operands only.
    pub fn reg_class(&self) -> Option<usize> {
        matches!(
            self.ty,
            optype::REGISTER | optype::VECLIST | optype::PREDICATE
        )
        .then_some(())
        .and(usize::try_from(self.class_id).ok())
    }
    /// Value-class index, for symbolic operands only (CONDCODE/BARRIER/...).
    pub fn value_class(&self) -> Option<usize> {
        matches!(
            self.ty,
            optype::CONDCODE
                | optype::BARRIER
                | optype::SHIFT
                | optype::EXTEND
                | optype::SYSREG
                | optype::PREFETCH
                | optype::PATTERN
                | optype::ENUM
        )
        .then_some(())
        .and(usize::try_from(self.class_id).ok())
    }
    /// The range an IMMEDIATE operand holds, when the table knows it.
    pub fn imm_range(&self) -> Option<ImmRange> {
        if self.ty != optype::IMMEDIATE || self.class_id <= 0 {
            return None;
        }
        let c = self.class_id as u16;
        let signed = match c >> 10 {
            1 => false,
            2 => true,
            _ => return None,
        };
        Some(ImmRange {
            bits: (c & 0x7f) as u8,
            scale_log2: ((c >> 7) & 7) as u8,
            signed,
        })
    }
    pub fn has_arrangement(&self, a: u8) -> bool {
        self.arrangement & a != 0
    }
    pub fn list_len(&self) -> Option<(u8, u8)> {
        (self.list_min != 0).then_some((self.list_min, self.list_max))
    }
}

// ── instruction ────────────────────────────────────────────────────────────────

#[derive(Debug, Clone)]
pub struct Instr<'a> {
    pub mnemonic: &'a str,
    pub name: &'a str, // encoding-form key, e.g. "B_only_condbranch"
    pub flags: u32,
    pub num_defs: u8,
    pub operands: OperandVec,
    pub implicit_defs: RegVec<'a>,
    pub implicit_uses: RegVec<'a>,
    pub features: FeatVec<'a>, // required CPU features (e.g. "sve", "neon")
}

impl Instr<'_> {
    pub fn has(&self, flag: u32) -> bool {
        self.flags & flag != 0
    }
    pub fn is_terminator(&self) -> bool {
        self.has(flags::IS_TERM)
    }
    pub fn is_branch(&self) -> bool {
        self.has(flags::IS_BRANCH)
    }
    pub fn is_call(&self) -> bool {
        self.has(flags::IS_CALL)
    }
    pub fn may_load(&self) -> bool {
        self.has(flags::MAY_LOAD)
    }
    pub fn may_store(&self) -> bool {
        self.has(flags::MAY_STORE)
    }
    /// Writes a processor condition-flag register implicitly (NZCV, …).
    pub fn writes_flags(&self) -> bool {
        self.implicit_defs.iter().any(|r| {
            matches!(
                *r,
                "nzcv" | "fpsr" | "fpcr" | "NZCV" | "FPSR" | "FPCR" | "eflags" | "cpsr"
            )
        })
    }
    pub fn is_pure(&self) -> bool {
        !self.has(
            flags::MAY_LOAD
                | flags::MAY_STORE
                | flags::IS_CALL
                | flags::IS_TERM
                | flags::IS_BRANCH
                | flags::UNMODELED
                | flags::IS_COMPARE
                | flags::IS_TRAP
                | flags::MAY_RAISE_FP_EXC,
        ) && !self.writes_flags()
    }
}

// ── classes ────────────────────────────────────────────────────────────────────

#[derive(Debug, Clone)]
pub struct RegClass<'a> {
    pub name: &'a str,
    pub regs: Vec<&'a str>,
}

#[derive(Debug, Clone)]
pub struct ValueClass<'a> {
    pub name: &'a str,
    pub values: Vec<&'a str>,
}

// ── the database ───────────────────────────────────────────────────────────────

pub struct Isa<'a> {
    pub triple: &'a str,
    pub first_target: u32,
    pub instrs: Vec<Instr<'a>>,
    pub reg_classes: Vec<RegClass<'a>>,
    pub value_classes: Vec<ValueClass<'a>>,

    // derived lookups
    pub(crate) mnemonic_forms: HashMap<&'a str, Vec<usize>>,
    valid_reg: HashSet<String>,           // lowercased physical reg names
    reg_class_sets: Vec<HashSet<String>>, // per class, lowercased
    value_class_sets: Vec<HashSet<&'a str>>,
}

impl<'a> Isa<'a> {
    pub fn from_blob(b: &'a [u8]) -> Result<Self, BlobError> {
        if b.len() < 64 {
            return Err(BlobError::TooShort);
        }
        let magic = u32_at(b, 0)?;
        if magic != MAGIC {
            return Err(BlobError::BadMagic(magic));
        }
        let version = u16_at(b, 4)?;
        if version != FORMAT_VERSION {
            return Err(BlobError::BadVersion(version));
        }
        let first_target = u32_at(b, 8)?;
        let n_instrs = u32_at(b, 12)? as usize;

        // header section table (offset,len) pairs @28,36,44,52
        let (str_pool_off, _str_pool_len) = (u32_at(b, 28)? as usize, u32_at(b, 32)?);
        let str_off_off = u32_at(b, 36)? as usize;
        let instr_off = u32_at(b, 44)? as usize;
        let operand_off = u32_at(b, 52)? as usize;
        let triple_id = u32_at(b, 20)?;

        // ext table @64
        let regid_off = u32_at(b, 64)? as usize;
        let (regcls_off, regcls_len) = (u32_at(b, 72)? as usize, u32_at(b, 76)? as usize);
        let regname_off = u32_at(b, 80)? as usize;
        let (valcls_off, valcls_len) = (u32_at(b, 88)? as usize, u32_at(b, 92)? as usize);
        let valpool_off = u32_at(b, 96)? as usize;
        let featpool_off = u32_at(b, 104)? as usize; // ext[10]

        // string accessor: string i == pool[off[i]..off[i+1]]
        let get_str = |id: u32| -> Result<&'a str, BlobError> {
            let i = id as usize;
            let a = u32_at(b, str_off_off + 4 * i)? as usize;
            let c = u32_at(b, str_off_off + 4 * (i + 1))? as usize;
            let bytes = b
                .get(str_pool_off + a..str_pool_off + c)
                .ok_or(BlobError::Truncated("string"))?;
            std::str::from_utf8(bytes).map_err(|_| BlobError::BadUtf8)
        };

        // RegId -> reg name (via regname_table of u32 str_ids)
        let reg_name = |rid: u16| -> Result<&'a str, BlobError> {
            get_str(u32_at(b, regname_off + 4 * rid as usize)?)
        };

        // ── instructions + operands ───────────────────────────────────────────
        let mut instrs = Vec::with_capacity(n_instrs);
        for i in 0..n_instrs {
            let r = instr_off + INSTR_STRIDE * i;
            let mnemonic = get_str(u32_at(b, r)?)?;
            let name = get_str(u32_at(b, r + 4)?)?;
            let iflags = u32_at(b, r + 8)?;
            let num_defs = *b.get(r + 12).ok_or(BlobError::TooShort)?;
            let ops_len = u16_at(b, r + 14)? as usize;
            let ops_off = u32_at(b, r + 16)? as usize;
            let idefs_len = u16_at(b, r + 20)? as usize;
            let iuses_len = u16_at(b, r + 22)? as usize;
            let idefs_off = u32_at(b, r + 24)? as usize;
            let iuses_off = u32_at(b, r + 28)? as usize;
            let feat_len = u16_at(b, r + 32)? as usize;
            let feat_off = u32_at(b, r + 36)? as usize;

            let mut operands: OperandVec = SmallVec::with_capacity(ops_len);
            for k in 0..ops_len {
                let o = operand_off + OPERAND_STRIDE * (ops_off + k);
                let s = b.get(o..o + 8).ok_or(BlobError::Truncated("operand"))?;
                operands.push(Operand {
                    ty: s[0],
                    role: s[1],
                    arrangement: s[2],
                    tied_to: s[3] as i8,
                    class_id: i16::from_le_bytes([s[4], s[5]]),
                    list_min: s[6],
                    list_max: s[7],
                });
            }

            let read_regs = |off: usize, len: usize| -> Result<RegVec<'a>, BlobError> {
                (0..len)
                    .map(|j| reg_name(u16_at(b, regid_off + 2 * (off + j))?))
                    .collect()
            };

            let features: FeatVec<'a> = (0..feat_len)
                .map(|j| get_str(u32_at(b, featpool_off + 4 * (feat_off + j))?))
                .collect::<Result<_, _>>()?;

            instrs.push(Instr {
                mnemonic,
                name,
                flags: iflags,
                num_defs,
                operands,
                implicit_defs: read_regs(idefs_off, idefs_len)?,
                implicit_uses: read_regs(iuses_off, iuses_len)?,
                features,
            });
        }

        // ── register classes ──────────────────────────────────────────────────
        let n_regcls = regcls_len / CLASS_STRIDE;
        let mut reg_classes = Vec::with_capacity(n_regcls);
        for i in 0..n_regcls {
            let c = regcls_off + CLASS_STRIDE * i;
            let name = get_str(u32_at(b, c)?)?;
            let count = u16_at(b, c + 4)? as usize;
            let off = u32_at(b, c + 8)? as usize;
            let regs = (0..count)
                .map(|j| reg_name(u16_at(b, regid_off + 2 * (off + j))?))
                .collect::<Result<Vec<_>, _>>()?;
            reg_classes.push(RegClass { name, regs });
        }

        // ── value classes ─────────────────────────────────────────────────────
        let n_valcls = valcls_len / CLASS_STRIDE;
        let mut value_classes = Vec::with_capacity(n_valcls);
        for i in 0..n_valcls {
            let c = valcls_off + CLASS_STRIDE * i;
            let name = get_str(u32_at(b, c)?)?;
            let count = u16_at(b, c + 4)? as usize;
            let off = u32_at(b, c + 8)? as usize;
            let values = (0..count)
                .map(|j| get_str(u32_at(b, valpool_off + 4 * (off + j))?))
                .collect::<Result<Vec<_>, _>>()?;
            value_classes.push(ValueClass { name, values });
        }

        // ── derived lookups ───────────────────────────────────────────────────
        let mut mnemonic_forms: HashMap<&str, Vec<usize>> = HashMap::new();
        for (i, ins) in instrs.iter().enumerate() {
            mnemonic_forms.entry(ins.mnemonic).or_default().push(i);
        }
        let reg_class_sets: Vec<HashSet<String>> = reg_classes
            .iter()
            .map(|rc| rc.regs.iter().map(|r| r.to_ascii_lowercase()).collect())
            .collect();
        let valid_reg: HashSet<String> = reg_class_sets
            .iter()
            .flat_map(|s| s.iter().cloned())
            .collect();
        let value_class_sets: Vec<HashSet<&str>> = value_classes
            .iter()
            .map(|vc| vc.values.iter().copied().collect())
            .collect();

        Ok(Isa {
            triple: get_str(triple_id)?,
            first_target,
            instrs,
            reg_classes,
            value_classes,
            mnemonic_forms,
            valid_reg,
            reg_class_sets,
            value_class_sets,
        })
    }

    // ── queries (mirror the FFI McContext surface the validator uses) ──────────

    /// All encoding-form indices that share `mnemonic`.
    pub fn forms(&self, mnemonic: &str) -> &[usize] {
        self.mnemonic_forms
            .get(mnemonic)
            .map_or(&[], |v| v.as_slice())
    }

    /// Case-insensitive; strips a NEON arrangement suffix (`v0.2d` -> `v0`).
    /// A `v`-prefixed NEON name aliases the LLVM per-width names (`v3` accepts if
    /// any of `q3/d3/s3/h3/b3` exists) — asm uses `v`, LLVM stores `Q/D/S/H/B`.
    pub fn is_valid_reg(&self, name: &str) -> bool {
        let base = name.split('.').next().unwrap_or(name).to_ascii_lowercase();
        if self.valid_reg.contains(&base) {
            return true;
        }
        v_aliases(&base).any(|a| self.valid_reg.contains(&a))
    }

    pub fn is_reg_in_class(&self, reg: &str, class_idx: usize) -> bool {
        let base = reg.split('.').next().unwrap_or(reg).to_ascii_lowercase();
        let Some(set) = self.reg_class_sets.get(class_idx) else {
            return false;
        };
        set.contains(&base) || v_aliases(&base).any(|a| set.contains(&a))
    }

    /// Whether `token` (e.g. `"eq"`) is a member of value-class `class_idx`.
    pub fn is_value_in_class(&self, token: &str, class_idx: usize) -> bool {
        self.value_class_sets
            .get(class_idx)
            .is_some_and(|s| s.contains(token))
    }

    /// True if any form of `mnemonic` has exactly `count` explicit operands.
    pub fn accepts_operand_count(&self, mnemonic: &str, count: usize) -> bool {
        self.forms(mnemonic)
            .iter()
            .any(|&i| self.instrs[i].operands.len() == count)
    }
}

/// NEON `v<N>` -> the LLVM per-width names `q<N>/d<N>/s<N>/h<N>/b<N>`.
fn v_aliases(base: &str) -> impl Iterator<Item = String> + '_ {
    let n = base
        .strip_prefix('v')
        .filter(|n| n.bytes().all(|c| c.is_ascii_digit()));
    ["q", "d", "s", "h", "b"]
        .into_iter()
        .filter_map(move |p| n.map(|n| format!("{p}{n}")))
}

// ── tests ──────────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    static BLOB_ZZ: &[u8] = include_bytes!("../isa_gen/out/aarch64.isa.blob.zz");

    fn isa() -> Isa<'static> {
        load_zlib(BLOB_ZZ).expect("blob loads")
    }

    #[test]
    fn zlib_roundtrips() {
        let isa = load_zlib(BLOB_ZZ).expect("inflate + load");
        assert!(isa.instrs.len() > 3000);
    }

    #[test]
    fn header_and_counts() {
        let isa = isa();
        assert!(isa.triple.contains("aarch64"));
        assert_eq!(isa.first_target, 5);
        assert!(isa.instrs.len() > 3000);
        assert!(!isa.reg_classes.is_empty());
        assert!(!isa.value_classes.is_empty());
    }

    #[test]
    fn registers_validate() {
        let isa = isa();
        assert!(isa.is_valid_reg("x0"));
        assert!(isa.is_valid_reg("X0")); // case-insensitive
        assert!(isa.is_valid_reg("q3")); // NEON 128-bit (LLVM name)
        assert!(isa.is_valid_reg("v3.2d")); // v-alias + arrangement stripped
        assert!(!isa.is_valid_reg("notareg"));
    }

    #[test]
    fn cond_value_class_holds_eq() {
        let isa = isa();
        let (idx, vc) = isa
            .value_classes
            .iter()
            .enumerate()
            .find(|(_, v)| v.name == "cond")
            .expect("cond value class");
        assert!(vc.values.contains(&"eq"));
        assert!(isa.is_value_in_class("eq", idx));
        assert!(isa.is_value_in_class("ne", idx));
        assert!(!isa.is_value_in_class("xyz", idx));
    }

    #[test]
    fn b_cond_shape() {
        let isa = isa();
        let i = isa
            .instrs
            .iter()
            .find(|i| i.name == "Bcc")
            .expect("B.cond present");
        assert_eq!(i.mnemonic, "b");
        assert!(i.is_terminator() && i.is_branch());
        assert_eq!(i.num_defs, 0);
        assert_eq!(i.operands.len(), 2);
        // op0 = condition code -> resolves to the `cond` value class
        let vc = i.operands[0].value_class().expect("cond has value class");
        assert_eq!(isa.value_classes[vc].name, "cond");
        assert_eq!(i.operands[0].ty, optype::CONDCODE);
        assert_eq!(i.operands[1].ty, optype::LABEL);
    }

    #[test]
    fn adds_writes_flags_and_defs() {
        let isa = isa();
        let i = isa
            .instrs
            .iter()
            .find(|i| i.mnemonic == "adds")
            .expect("adds present");
        assert!(i.writes_flags()); // implicit nzcv
        assert!(i.num_defs >= 1);
        assert!(i.operands[0].is_def());
        // destination is a GPR
        let rc = i.operands[0].reg_class().expect("dst reg class");
        assert!(isa.reg_classes[rc].name.starts_with("GPR"));
    }
}

