use dark_lang_features::simd::native;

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
    pub bit_width: u32,
    pub lanes: u32,
    pub kind: TypeKind,
}

impl TypeDescriptor {
    pub const VOID: Self = Self {
        kind: TypeKind::Bool,
        bit_width: 8,
        lanes: 0,
    };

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

    pub(crate) fn get_basic_types() -> [Self; 21] {
        [
            Self::VOID,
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
            Self::I128,
            Self::U128,
        ]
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
            bit_width,
            lanes,
            kind,
        }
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
        Self { lanes, ..*self }
    }

    pub fn size_bytes(&self) -> u32 {
        ((self.bit_width * self.lanes) + 7) / 8
    }

    pub fn alignment(&self) -> u32 {
        let total_bits = self.bit_width * self.lanes;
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
