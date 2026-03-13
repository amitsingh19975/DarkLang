use dark_lang_common::index::Index;
use dark_lang_features::simd::native;
use smallvec::{SmallVec, smallvec};

use crate::ids::TypeId;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum TypeKind {
    Signed,
    Unsigned,
    Float,
    BFloat,
    Char,
    #[default]
    Bool,
    Pointer(TypeId),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct TypeDescriptor {
    pub bit_width: u16,
    pub lanes: u16,
    pub kind: TypeKind,
}

impl TypeDescriptor {
    pub const VOID: Self = Self {
        kind: TypeKind::Bool,
        bit_width: 8,
        lanes: 0,
    };
    pub const OPAQUE_PTR: Self = Self::opaque_ptr();
    pub const BOOL: Self = Self::scalar(TypeKind::Bool, 8);
    pub const CHAR: Self = Self::scalar(TypeKind::Char, 32);
    pub const I8: Self = Self::scalar(TypeKind::Signed, 8);
    pub const I16: Self = Self::scalar(TypeKind::Signed, 16);
    pub const I32: Self = Self::scalar(TypeKind::Signed, 32);
    pub const I64: Self = Self::scalar(TypeKind::Signed, 64);
    pub const I128: Self = Self::scalar(TypeKind::Signed, 128);
    pub const U8: Self = Self::scalar(TypeKind::Unsigned, 8);
    pub const U16: Self = Self::scalar(TypeKind::Unsigned, 16);
    pub const U32: Self = Self::scalar(TypeKind::Unsigned, 32);
    pub const U64: Self = Self::scalar(TypeKind::Unsigned, 64);
    pub const U128: Self = Self::scalar(TypeKind::Unsigned, 128);
    pub const BF16: Self = Self::scalar(TypeKind::BFloat, 16);
    pub const F16: Self = Self::scalar(TypeKind::Float, 16);
    pub const F32: Self = Self::scalar(TypeKind::Float, 32);
    pub const F64: Self = Self::scalar(TypeKind::Float, 64);
    pub const USIZE: Self = Self::scalar(
        TypeKind::Unsigned,
        (std::mem::size_of::<usize>() * 8) as u32,
    );
    pub const ISIZE: Self =
        Self::scalar(TypeKind::Signed, (std::mem::size_of::<isize>() * 8) as u32);

    pub(crate) fn get_basic_types() -> SmallVec<[Self; 128]> {
        let mut tmp = smallvec![
            Self::VOID,
            Self::OPAQUE_PTR,
            Self::BOOL,
            Self::CHAR,
            Self::I8,
            Self::I16,
            Self::I32,
            Self::I64,
            Self::I128,
            Self::U8,
            Self::U16,
            Self::U32,
            Self::U64,
            Self::U128,
            Self::BF16,
            Self::F16,
            Self::F32,
            Self::F64,
            Self::USIZE,
            Self::ISIZE,
        ];
        tmp.reserve(TypeId::ISIZE.value() as usize + 1);

        for w in [1, 2, 4, 8, 16] {
            for (i, _) in (w..native::ALIGN).step_by(w).enumerate() {
                tmp.push(Self::new(w as u32 * 8, i as u32, TypeKind::Unsigned));
                tmp.push(Self::new(w as u32 * 8, i as u32, TypeKind::Signed));
            }
        }

        for w in [2, 4, 8] {
            for (i, _) in (w..native::ALIGN).step_by(w).enumerate() {
                tmp.push(Self::new(w as u32 * 8, i as u32, TypeKind::Float));
            }
        }

        for (i, _) in (2..native::ALIGN).step_by(2).enumerate() {
            tmp.push(Self::new(16, i as u32, TypeKind::BFloat));
        }

        for (i, _) in (4..native::ALIGN).step_by(4).enumerate() {
            tmp.push(Self::new(32, i as u32, TypeKind::Char));
        }

        for (i, _) in (1..native::ALIGN).step_by(1).enumerate() {
            tmp.push(Self::new(8, i as u32, TypeKind::Bool));
        }

        debug_assert_eq!(tmp[TypeId::VOID.value() as usize], Self::VOID);
        debug_assert_eq!(tmp[TypeId::OPAQUE_PTR.value() as usize], Self::OPAQUE_PTR);
        debug_assert_eq!(tmp[TypeId::BOOL.value() as usize], Self::BOOL);
        debug_assert_eq!(tmp[TypeId::CHAR.value() as usize], Self::CHAR);
        debug_assert_eq!(tmp[TypeId::I8.value() as usize], Self::I8);
        debug_assert_eq!(tmp[TypeId::I16.value() as usize], Self::I16);
        debug_assert_eq!(tmp[TypeId::I32.value() as usize], Self::I32);
        debug_assert_eq!(tmp[TypeId::I64.value() as usize], Self::I64);
        debug_assert_eq!(tmp[TypeId::I128.value() as usize], Self::I128);
        debug_assert_eq!(tmp[TypeId::U8.value() as usize], Self::U8);
        debug_assert_eq!(tmp[TypeId::U16.value() as usize], Self::U16);
        debug_assert_eq!(tmp[TypeId::U32.value() as usize], Self::U32);
        debug_assert_eq!(tmp[TypeId::U64.value() as usize], Self::U64);
        debug_assert_eq!(tmp[TypeId::U128.value() as usize], Self::U128);
        debug_assert_eq!(tmp[TypeId::BF16.value() as usize], Self::BF16);
        debug_assert_eq!(tmp[TypeId::F16.value() as usize], Self::F16);
        debug_assert_eq!(tmp[TypeId::F32.value() as usize], Self::F32);
        debug_assert_eq!(tmp[TypeId::F64.value() as usize], Self::F64);
        debug_assert_eq!(tmp[TypeId::USIZE.value() as usize], Self::USIZE);
        debug_assert_eq!(tmp[TypeId::ISIZE.value() as usize], Self::ISIZE);

        return tmp;
    }

    pub const fn opaque_ptr() -> Self {
        Self::pointer(TypeId::new(0))
    }

    #[inline]
    pub const fn new(bit_width: u32, lanes: u32, kind: TypeKind) -> Self {
        debug_assert!(bit_width >= 8, "bit_width must be at least 8");
        debug_assert!(bit_width <= 128, "bit_width must be at most 128"); // 64 → 128
        debug_assert!(
            bit_width.is_power_of_two(),
            "bit_width must be a power of two"
        );
        // 128-bit scalars are allowed; 128-bit vectors require native SIMD width.
        // For lanes > 1 the total still must fit in the native vector register.
        debug_assert!(
            lanes == 1 || (lanes * bit_width) as usize <= native::BITS,
            "vector type exceeds native SIMD width"
        );

        unsafe { core::hint::assert_unchecked(bit_width.is_power_of_two() && bit_width <= 128) };

        Self {
            bit_width: bit_width as u16,
            lanes: lanes as u16,
            kind,
        }
    }

    #[inline]
    pub const fn bool_n(lanes: u32) -> Self {
        Self::new(8, lanes, TypeKind::Bool)
    }

    #[inline]
    pub const fn scalar(kind: TypeKind, bit_width: u32) -> Self {
        Self::new(bit_width, 1, kind)
    }

    pub const fn pointer(pointee: TypeId) -> Self {
        Self::new(
            (std::mem::size_of::<usize>() * 8) as u32,
            1,
            TypeKind::Pointer(pointee),
        )
    }

    #[inline]
    pub fn is_128bit(&self) -> bool {
        self.bit_width == 128
    }

    #[inline]
    pub(crate) fn hint_bit_width_pow2(self) {
        unsafe { core::hint::assert_unchecked(self.bit_width.is_power_of_two()) };
    }

    pub fn is_scalar(&self) -> bool {
        self.lanes == 1
    }
    pub fn is_vector(&self) -> bool {
        self.lanes > 1
    }

    pub fn is_integer(&self) -> bool {
        matches!(self.kind, TypeKind::Signed | TypeKind::Unsigned)
    }

    pub fn is_float(&self) -> bool {
        matches!(self.kind, TypeKind::Float | TypeKind::BFloat)
    }

    pub fn is_bfloat(&self) -> bool {
        matches!(self.kind, TypeKind::BFloat)
    }

    pub fn is_pointer(&self) -> bool {
        matches!(self.kind, TypeKind::Pointer(_))
    }

    pub fn is_signed(&self) -> bool {
        matches!(self.kind, TypeKind::Signed)
    }

    pub fn is_unsigned(&self) -> bool {
        matches!(
            self.kind,
            TypeKind::Unsigned | TypeKind::Char | TypeKind::Bool
        )
    }

    pub fn is_void(&self) -> bool {
        self.lanes == 0
    }

    pub fn element(&self) -> Self {
        Self { lanes: 1, ..*self }
    }

    pub fn with_lanes(&self, lanes: u32) -> Self {
        Self {
            lanes: lanes as u16,
            ..*self
        }
    }

    pub fn size_bytes(&self) -> u32 {
        ((self.bit_width as u32 * self.lanes as u32) + 7) / 8
    }

    pub fn alignment(&self) -> u32 {
        let total_bits = self.bit_width as u32 * self.lanes as u32;
        let bytes = (total_bits + 7) / 8;
        // Cap alignment at 16 bytes — i128/u128 need 16-byte alignment,
        // but wider SIMD vectors should not exceed their natural alignment.
        bytes.next_power_of_two().min(16)
    }
}

impl std::fmt::Display for TypeDescriptor {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        if self.is_void() {
            return write!(f, "void");
        }
        let base = match self.kind {
            TypeKind::Signed => format!("i{}", self.bit_width),
            TypeKind::Unsigned => format!("u{}", self.bit_width),
            TypeKind::Float => format!("f{}", self.bit_width),
            TypeKind::BFloat => format!("bf{}", self.bit_width),
            TypeKind::Char => "char".into(),
            TypeKind::Bool => "bool".into(),
            TypeKind::Pointer(inner) => format!("*{}", inner),
        };
        if self.lanes == 1 {
            write!(f, "{base}")
        } else {
            write!(f, "{base}x{}", self.lanes)
        }
    }
}
