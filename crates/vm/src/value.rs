use std::{
    mem::ManuallyDrop,
    sync::atomic::{AtomicU8, AtomicU16, AtomicU32, AtomicU64, Ordering},
};

use crate::{
    context::VMPtr,
    ops::TrapCode,
    types::{TypeDescriptor, TypeKind},
};

// =============================================================================
// MARK: Alignment macro
// =============================================================================

/// Emits `#[repr(align(N))]` with the correct literal for the current target.
/// Must stay in sync with the ALIGN constants in `crate::simd::native`.
macro_rules! native_align {
    ($item:item) => {
        #[cfg(all(any(target_arch = "x86", target_arch = "x86_64"), target_feature = "avx2"))]
        #[repr(align(32))]
        $item

        #[cfg(all(any(target_arch = "x86", target_arch = "x86_64"), not(target_feature = "avx2")))]
        #[repr(align(16))]
        $item

        #[cfg(any(target_arch = "arm", target_arch = "aarch64"))]
        #[repr(align(16))]
        $item

        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        #[repr(align(16))]
        $item

        #[cfg(any(target_arch = "riscv32", target_arch = "riscv64"))]
        #[repr(align(16))]
        $item

        #[cfg(not(any(
            target_arch = "x86",
            target_arch = "x86_64",
            target_arch = "arm",
            target_arch = "aarch64",
            target_arch = "riscv32",
            target_arch = "riscv64",
            all(target_arch = "wasm32", target_feature = "simd128"),
        )))]
        #[repr(align(16))]
        $item
    };
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct MatrixValue {
    pub(crate) ptr: *mut u8,
    pub(crate) rows: u16,
    pub(crate) cols: u16,
}

impl MatrixValue {
    pub(crate) fn size(&self) -> usize {
        (self.rows as usize) * (self.cols as usize)
    }
}

#[repr(C, align(16))]
union Inner {
    bytes: [u8; native::ALIGN],
    mat: ManuallyDrop<MatrixValue>,
}

const _: () = assert!(std::mem::size_of::<Inner>() == native::ALIGN);

impl Inner {
    /// Safety: The caller must ensure the union was initialized as a Matrix.
    pub unsafe fn as_matrix(&self) -> MatrixValue {
        *self.mat
    }

    /// Creates a new ValueInner containing a Matrix pointer and dimensions.
    pub fn from_matrix(ptr: *mut u8, rows: u16, cols: u16) -> Self {
        Self {
            mat: ManuallyDrop::new(MatrixValue { ptr, rows, cols }),
        }
    }
}

impl PartialEq for Inner {
    fn eq(&self, other: &Self) -> bool {
        unsafe { self.bytes == other.bytes }
    }
}

impl Eq for Inner {}

impl Clone for Inner {
    fn clone(&self) -> Self {
        *self
    }
}

impl Copy for Inner {}

impl std::fmt::Debug for Inner {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        unsafe {
            let mut debug_struct = f.debug_struct("ValueInner");

            debug_struct.field("bytes", &format_args!("{:02x?}", self.bytes));

            let m = self.mat;
            debug_struct.field(
                "as_mat",
                &format_args!(
                    "Matrix {{ ptr: {:p}, rows: {}, cols: {} }}",
                    m.ptr, m.rows, m.cols
                ),
            );

            debug_struct.finish()
        }
    }
}

native_align!(
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub struct Value {
        pub(crate) val: Inner,
    }
);

// =============================================================================
// MARK: Constructors
// =============================================================================

impl Value {
    #[inline(always)]
    pub fn bytes(&self) -> &[u8; native::ALIGN] {
        unsafe { &self.val.bytes }
    }

    #[inline(always)]
    pub fn bytes_mut(&mut self) -> &mut [u8; native::ALIGN] {
        unsafe { &mut self.val.bytes }
    }

    #[inline(always)]
    pub fn bytes_ptr(&self) -> *const u8 {
        self.bytes().as_ptr()
    }

    #[inline(always)]
    pub fn bytes_mut_ptr(&mut self) -> *mut u8 {
        self.bytes_mut().as_mut_ptr()
    }

    #[inline]
    pub fn as_slice(&self) -> &[u8] {
        &self.bytes()[..]
    }
    #[inline]
    pub fn as_slice_mut(&mut self) -> &mut [u8] {
        &mut self.bytes_mut()[..]
    }
    #[inline]
    pub fn byte_len(&self) -> usize {
        native::ALIGN
    }

    #[inline]
    const fn lane_bytes(ty: TypeDescriptor) -> usize {
        (ty.bit_width / 8) as usize
    }

    #[inline]
    pub fn zero(_ty: TypeDescriptor) -> Self {
        Self {
            val: Inner {
                bytes: [0u8; native::ALIGN],
            },
        }
    }

    #[inline]
    pub fn new_mat(ptr: *mut u8, rows: u16, cols: u16) -> Self {
        Self {
            val: Inner {
                mat: ManuallyDrop::new(MatrixValue { ptr, rows, cols }),
            },
        }
    }

    #[inline]
    pub fn as_mat(&self) -> MatrixValue {
        unsafe { self.val.as_matrix() }
    }

    /// Poison value — bytes are intentionally uninitialized.
    ///
    /// # Safety
    /// Must only be accessed through a `TypeDescriptor` that bounds reads to
    /// the live `ty.size_bytes()` bytes. The tail is never valid.
    #[inline]
    pub fn undef(_ty: TypeDescriptor) -> Self {
        // SAFETY: [u8; N] has no validity constraints.
        unsafe { core::mem::MaybeUninit::uninit().assume_init() }
    }

    pub fn splat_i128(ty: TypeDescriptor, v: i128) -> Self {
        debug_assert_eq!(ty.bit_width, 128);
        debug_assert_eq!(ty.lanes, 1, "128-bit SIMD vectors are not supported");
        let mut bytes = [0u8; native::ALIGN];
        bytes[..16].copy_from_slice(&v.to_le_bytes());
        Self {
            val: Inner { bytes },
        }
    }

    /// Splat an unsigned 128-bit integer. Only vec<1, u128> is supported.
    pub fn splat_u128(ty: TypeDescriptor, v: u128) -> Self {
        debug_assert_eq!(ty.bit_width, 128);
        debug_assert_eq!(ty.lanes, 1, "128-bit SIMD vectors are not supported");
        let mut bytes = [0u8; native::ALIGN];
        bytes[..16].copy_from_slice(&v.to_le_bytes());
        Self {
            val: Inner { bytes },
        }
    }

    #[inline]
    pub fn splat_int<T: SplatInt>(ty: TypeDescriptor, v: T) -> Self {
        debug_assert!(
            ty.size_bytes() as usize <= native::ALIGN,
            "type too wide for Value buffer"
        );
        let mut bytes = [0u8; native::ALIGN];
        let lane_bytes = (ty.bit_width / 8) as usize;
        let v = v.to_i128();
        let raw = v.to_le_bytes();
        match (ty.kind, ty.bit_width, ty.lanes) {
            (TypeKind::Signed, 8, 16) => {
                bytes[..16].copy_from_slice(bytemuck::bytes_of(&wide::i8x16::splat(v as i8)))
            }
            (TypeKind::Unsigned, 8, 16) => {
                bytes[..16].copy_from_slice(bytemuck::bytes_of(&wide::u8x16::splat(v as u8)))
            }
            (TypeKind::Signed, 8, 32) => {
                bytes[..32].copy_from_slice(bytemuck::bytes_of(&wide::i8x32::splat(v as i8)))
            }
            (TypeKind::Unsigned, 8, 32) => {
                bytes[..32].copy_from_slice(bytemuck::bytes_of(&wide::u8x32::splat(v as u8)))
            }
            (TypeKind::Signed, 16, 8) => {
                bytes[..16].copy_from_slice(bytemuck::bytes_of(&wide::i16x8::splat(v as i16)))
            }
            (TypeKind::Unsigned, 16, 8) => {
                bytes[..16].copy_from_slice(bytemuck::bytes_of(&wide::u16x8::splat(v as u16)))
            }
            (TypeKind::Signed, 16, 16) => {
                bytes[..32].copy_from_slice(bytemuck::bytes_of(&wide::i16x16::splat(v as i16)))
            }
            (TypeKind::Unsigned, 16, 16) => {
                bytes[..32].copy_from_slice(bytemuck::bytes_of(&wide::u16x16::splat(v as u16)))
            }
            (TypeKind::Signed, 32, 4) => {
                bytes[..16].copy_from_slice(bytemuck::bytes_of(&wide::i32x4::splat(v as i32)))
            }
            (TypeKind::Unsigned, 32, 4) => {
                bytes[..16].copy_from_slice(bytemuck::bytes_of(&wide::u32x4::splat(v as u32)))
            }
            (TypeKind::Signed, 32, 8) => {
                bytes[..32].copy_from_slice(bytemuck::bytes_of(&wide::i32x8::splat(v as i32)))
            }
            (TypeKind::Unsigned, 32, 8) => {
                bytes[..32].copy_from_slice(bytemuck::bytes_of(&wide::u32x8::splat(v as u32)))
            }
            (TypeKind::Signed, 64, 2) => {
                bytes[..16].copy_from_slice(bytemuck::bytes_of(&wide::i64x2::splat(v as i64)))
            }
            (TypeKind::Unsigned, 64, 2) => {
                bytes[..16].copy_from_slice(bytemuck::bytes_of(&wide::u64x2::splat(v as u64)))
            }
            (TypeKind::Signed, 64, 4) => {
                bytes[..32].copy_from_slice(bytemuck::bytes_of(&wide::i64x4::splat(v as i64)))
            }
            (TypeKind::Unsigned, 64, 4) => {
                bytes[..32].copy_from_slice(bytemuck::bytes_of(&wide::u64x4::splat(v as u64)))
            }
            (TypeKind::Signed, 128, 1) => bytes[..16].copy_from_slice(&(v as i128).to_le_bytes()),
            (TypeKind::Unsigned, 128, 1) => bytes[..16].copy_from_slice(&(v as u128).to_le_bytes()),
            (TypeKind::Signed, 128, 2) => {
                bytes[..16].copy_from_slice(&raw);
                bytes[16..32].copy_from_slice(&raw);
            }
            (TypeKind::Unsigned, 128, 2) => {
                bytes[..16].copy_from_slice(&raw);
                bytes[16..32].copy_from_slice(&raw);
            }
            _ => {
                for i in 0..ty.lanes as usize {
                    bytes[i * lane_bytes..(i + 1) * lane_bytes].copy_from_slice(&raw[..lane_bytes]);
                }
            }
        }
        Self {
            val: Inner { bytes },
        }
    }

    #[inline]
    pub fn splat_char(ty: TypeDescriptor, v: char) -> Self {
        debug_assert!(ty.size_bytes() as usize <= native::ALIGN);
        Self::splat_int(
            TypeDescriptor::new(32, ty.lanes as u32, TypeKind::Unsigned),
            v as i64,
        )
    }

    #[inline]
    pub fn splat_float(ty: TypeDescriptor, v: f64) -> Self {
        debug_assert!(ty.size_bytes() as usize <= native::ALIGN);
        debug_assert!(matches!(ty.kind, TypeKind::Float | TypeKind::BFloat));
        let mut bytes = [0u8; native::ALIGN];
        let lane_bytes = (ty.bit_width / 8) as usize;
        match (ty.kind, ty.bit_width, ty.lanes) {
            (TypeKind::Float, 64, 2) => {
                bytes[..16].copy_from_slice(bytemuck::bytes_of(&wide::f64x2::splat(v)))
            }
            (TypeKind::Float, 64, 4) => {
                bytes[..32].copy_from_slice(bytemuck::bytes_of(&wide::f64x4::splat(v)))
            }
            (TypeKind::Float, 32, 4) => {
                bytes[..16].copy_from_slice(bytemuck::bytes_of(&wide::f32x4::splat(v as f32)))
            }
            (TypeKind::Float, 32, 8) => {
                bytes[..32].copy_from_slice(bytemuck::bytes_of(&wide::f32x8::splat(v as f32)))
            }
            (TypeKind::Float, 16, 8) => {
                let h = half::f16::from_f64(v);
                bytes[..16].copy_from_slice(bytemuck::cast_slice(&[h; 8]));
            }
            (TypeKind::Float, 16, 16) => {
                let h = half::f16::from_f64(v);
                bytes[..32].copy_from_slice(bytemuck::cast_slice(&[h; 16]));
            }
            (TypeKind::BFloat, 16, 8) => {
                let h = half::bf16::from_f64(v);
                bytes[..16].copy_from_slice(bytemuck::cast_slice(&[h; 8]));
            }
            (TypeKind::BFloat, 16, 16) => {
                let h = half::bf16::from_f64(v);
                bytes[..32].copy_from_slice(bytemuck::cast_slice(&[h; 16]));
            }
            _ => {
                let raw: u64 = match (ty.kind, lane_bytes) {
                    (TypeKind::Float, 8) => v.to_bits(),
                    (TypeKind::Float, 4) => (v as f32).to_bits() as u64,
                    (TypeKind::Float, 2) => half::f16::from_f64(v).to_bits() as u64,
                    (TypeKind::BFloat, 2) => half::bf16::from_f64(v).to_bits() as u64,
                    _ => v.to_bits(),
                };
                let raw = raw.to_le_bytes();
                for i in 0..ty.lanes as usize {
                    bytes[i * lane_bytes..(i + 1) * lane_bytes].copy_from_slice(&raw[..lane_bytes]);
                }
            }
        }
        Self {
            val: Inner { bytes },
        }
    }

    #[inline]
    pub fn splat_bool(ty: TypeDescriptor, v: bool) -> Self {
        debug_assert!(matches!(ty.kind, TypeKind::Bool));
        debug_assert!(ty.size_bytes() as usize <= native::ALIGN);
        // Use 0xFF for true so the representation is consistent with write_bool.
        let fill = if v { 0xFF_u8 } else { 0x00 };
        let bytes = [fill as u8; native::ALIGN];
        Self {
            val: Inner { bytes },
        }
    }

    #[inline]
    pub fn from_bytes(ty: TypeDescriptor, src: &[u8]) -> Self {
        debug_assert!(ty.size_bytes() as usize <= native::ALIGN);
        let mut bytes = [0u8; native::ALIGN];
        let len = (ty.size_bytes() as usize).min(src.len());
        bytes[..len].copy_from_slice(src);
        Self {
            val: Inner { bytes },
        }
    }
}

// =============================================================================
// MARK: Lane read / write
// =============================================================================

impl Value {
    pub fn read_u64(&self, lane: usize, ty: TypeDescriptor) -> u64 {
        let lb = Self::lane_bytes(ty);
        read_le_u64(&self.bytes()[lane * lb..][..lb])
    }
    pub fn read_i64(&self, lane: usize, ty: TypeDescriptor) -> i64 {
        sign_extend(self.read_u64(lane, ty), ty.bit_width)
    }

    pub fn read_f64(&self, lane: usize, ty: TypeDescriptor) -> f64 {
        let lb = Self::lane_bytes(ty);
        read_f64_lane(&self.as_slice(), lane * lb, lb, ty.kind)
    }
    pub fn read_bool(&self, lane: usize) -> bool {
        self.bytes()[lane] != 0
    }

    pub fn write_u64(&mut self, lane: usize, ty: TypeDescriptor, v: u64) {
        let lb = Self::lane_bytes(ty);
        write_le_u64(self.as_slice_mut(), lane * lb, lb, v);
    }
    pub fn write_i64(&mut self, lane: usize, ty: TypeDescriptor, v: i64) {
        self.write_u64(lane, ty, v as u64);
    }
    pub fn write_f64(&mut self, lane: usize, ty: TypeDescriptor, v: f64) {
        let lb = Self::lane_bytes(ty);
        write_f64_lane(self.as_slice_mut(), lane * lb, lb, ty.kind, v);
    }
    pub fn write_bool(&mut self, lane: usize, v: bool) {
        self.bytes_mut()[lane] = if v { 0xFF } else { 0x00 };
    }
}

// =============================================================================
// MARK: Aggregate queries
// =============================================================================

impl Value {
    pub fn all_zero(&self) -> bool {
        self.bytes().iter().all(|&b| b == 0)
    }
    pub fn all_true(&self, lanes: usize) -> bool {
        self.bytes()[..lanes].iter().all(|&b| b != 0)
    }
}

// =============================================================================
// MARK: Lane / vector manipulation
// =============================================================================

impl Value {
    pub fn extract_lane(&self, lane: usize, ty: TypeDescriptor) -> Self {
        let lb = Self::lane_bytes(ty);
        let mut out = Self::zero(ty);
        out.as_slice_mut()[..lb].copy_from_slice(&self.bytes()[lane * lb..(lane + 1) * lb]);
        out
    }

    pub fn insert_lane(&self, lane: usize, src: &Value, ty: TypeDescriptor) -> Self {
        let lb = Self::lane_bytes(ty);
        let mut out = *self;
        out.as_slice_mut()[lane * lb..(lane + 1) * lb].copy_from_slice(&src.bytes()[..lb]);
        out
    }

    pub fn splat(src: &Value, dst_ty: TypeDescriptor) -> Self {
        let lb = Self::lane_bytes(dst_ty);
        let mut out = Self::zero(dst_ty);
        let ob = out.as_slice_mut();
        match (dst_ty.kind, dst_ty.bit_width, dst_ty.lanes) {
            (TypeKind::Float, 64, 2) => {
                let v = f64::from_bits(u64::from_le_bytes(src.bytes()[..8].try_into().unwrap()));
                ob[..16].copy_from_slice(bytemuck::bytes_of(&wide::f64x2::splat(v)));
            }
            (TypeKind::Float, 64, 4) => {
                let v = f64::from_bits(u64::from_le_bytes(src.bytes()[..8].try_into().unwrap()));
                ob[..32].copy_from_slice(bytemuck::bytes_of(&wide::f64x4::splat(v)));
            }
            (TypeKind::Float, 32, 4) => {
                let v = f32::from_bits(u32::from_le_bytes(src.bytes()[..4].try_into().unwrap()));
                ob[..16].copy_from_slice(bytemuck::bytes_of(&wide::f32x4::splat(v)));
            }
            (TypeKind::Float, 32, 8) => {
                let v = f32::from_bits(u32::from_le_bytes(src.bytes()[..4].try_into().unwrap()));
                ob[..32].copy_from_slice(bytemuck::bytes_of(&wide::f32x8::splat(v)));
            }
            // f16 and bf16 have identical bit widths; splat the 16-bit pattern without conversion.
            (TypeKind::Float | TypeKind::BFloat, 16, 8) => {
                let v = i16::from_le_bytes(src.bytes()[..2].try_into().unwrap());
                ob[..16].copy_from_slice(bytemuck::bytes_of(&wide::i16x8::splat(v)));
            }
            (TypeKind::Float | TypeKind::BFloat, 16, 16) => {
                let v = i16::from_le_bytes(src.bytes()[..2].try_into().unwrap());
                ob[..32].copy_from_slice(bytemuck::bytes_of(&wide::i16x16::splat(v)));
            }
            (TypeKind::Signed | TypeKind::Unsigned, 64, 2) => {
                let v = u64::from_le_bytes(src.bytes()[..8].try_into().unwrap());
                ob[..16].copy_from_slice(bytemuck::bytes_of(&wide::i64x2::splat(v as i64)));
            }
            (TypeKind::Signed | TypeKind::Unsigned, 64, 4) => {
                let v = u64::from_le_bytes(src.bytes()[..8].try_into().unwrap());
                ob[..32].copy_from_slice(bytemuck::bytes_of(&wide::i64x4::splat(v as i64)));
            }
            (TypeKind::Signed | TypeKind::Unsigned, 32, 4) => {
                let v = u32::from_le_bytes(src.bytes()[..4].try_into().unwrap());
                ob[..16].copy_from_slice(bytemuck::bytes_of(&wide::i32x4::splat(v as i32)));
            }
            (TypeKind::Signed | TypeKind::Unsigned, 32, 8) => {
                let v = u32::from_le_bytes(src.bytes()[..4].try_into().unwrap());
                ob[..32].copy_from_slice(bytemuck::bytes_of(&wide::i32x8::splat(v as i32)));
            }
            (TypeKind::Signed | TypeKind::Unsigned, 16, 8) => {
                let v = u16::from_le_bytes(src.bytes()[..2].try_into().unwrap());
                ob[..16].copy_from_slice(bytemuck::bytes_of(&wide::i16x8::splat(v as i16)));
            }
            (TypeKind::Signed | TypeKind::Unsigned, 16, 16) => {
                let v = u16::from_le_bytes(src.bytes()[..2].try_into().unwrap());
                ob[..32].copy_from_slice(bytemuck::bytes_of(&wide::i16x16::splat(v as i16)));
            }
            (TypeKind::Signed | TypeKind::Unsigned | TypeKind::Bool, 8, 16) => {
                ob[..16].copy_from_slice(bytemuck::bytes_of(&wide::i8x16::splat(
                    src.bytes()[0] as i8,
                )));
            }
            (TypeKind::Signed | TypeKind::Unsigned | TypeKind::Bool, 8, 32) => {
                ob[..32].copy_from_slice(bytemuck::bytes_of(&wide::i8x32::splat(
                    src.bytes()[0] as i8,
                )));
            }
            _ => {
                for i in 0..dst_ty.lanes as usize {
                    ob[i * lb..(i + 1) * lb].copy_from_slice(&src.bytes()[..lb]);
                }
            }
        }
        out
    }

    pub fn shuffle(&self, idx: &Value, src_ty: TypeDescriptor, dst_ty: TypeDescriptor) -> Self {
        let mut out = Self::zero(dst_ty);
        for i in 0..dst_ty.lanes as usize {
            let lane = idx.read_u64(i, TypeDescriptor::U64) as usize % src_ty.lanes as usize;
            out = out.insert_lane(i, &self.extract_lane(lane, src_ty), dst_ty);
        }
        out
    }

    pub fn select(cond: &Value, a: &Value, b: &Value, ty: TypeDescriptor) -> Self {
        let mut out = Self::zero(ty);
        for i in 0..ty.lanes as usize {
            let el = if cond.read_bool(i) {
                a.extract_lane(i, ty)
            } else {
                b.extract_lane(i, ty)
            };
            out = out.insert_lane(i, &el, ty);
        }
        out
    }
}

// =============================================================================
// MARK: Cast and Write
// =============================================================================

impl Value {
    pub fn as_bool(&self) -> bool {
        self.as_u8() != 0
    }
    pub fn as_char(&self) -> char {
        char::from_u32(self.as_u32()).unwrap_or('\u{FFFD}')
    }
    pub fn as_i8(&self) -> i8 {
        i8::from_le_bytes(self.bytes()[..1].try_into().unwrap())
    }
    pub fn as_i16(&self) -> i16 {
        i16::from_le_bytes(self.bytes()[..2].try_into().unwrap())
    }
    pub fn as_i32(&self) -> i32 {
        i32::from_le_bytes(self.bytes()[..4].try_into().unwrap())
    }
    pub fn as_i64(&self) -> i64 {
        i64::from_le_bytes(self.bytes()[..8].try_into().unwrap())
    }
    pub fn as_u8(&self) -> u8 {
        u8::from_le_bytes(self.bytes()[..1].try_into().unwrap())
    }
    pub fn as_u16(&self) -> u16 {
        u16::from_le_bytes(self.bytes()[..2].try_into().unwrap())
    }
    pub fn as_u32(&self) -> u32 {
        u32::from_le_bytes(self.bytes()[..4].try_into().unwrap())
    }
    pub fn as_u64(&self) -> u64 {
        u64::from_le_bytes(self.bytes()[..8].try_into().unwrap())
    }
    pub fn as_f32(&self) -> f32 {
        f32::from_le_bytes(self.bytes()[..4].try_into().unwrap())
    }
    pub fn as_f64(&self) -> f64 {
        f64::from_le_bytes(self.bytes()[..8].try_into().unwrap())
    }
    pub fn as_f16(&self) -> half::f16 {
        half::f16::from_le_bytes(self.bytes()[..2].try_into().unwrap())
    }
    pub fn as_bf16(&self) -> half::bf16 {
        half::bf16::from_le_bytes(self.bytes()[..2].try_into().unwrap())
    }

    pub fn as_usize(&self) -> usize {
        let bytes = &self.bytes()[..std::mem::size_of::<usize>()];
        usize::from_le_bytes(bytes.try_into().unwrap())
    }

    pub fn as_isize(&self) -> isize {
        let bytes = &self.bytes()[..std::mem::size_of::<isize>()];
        isize::from_le_bytes(bytes.try_into().unwrap())
    }

    pub fn write_usize(&mut self, v: usize) {
        self.write_bytes(&v.to_le_bytes());
    }

    pub fn write_isize(&mut self, v: isize) {
        self.write_bytes(&v.to_le_bytes());
    }

    pub fn write_bytes(&mut self, v: &[u8]) {
        self.bytes_mut()[..v.len()].copy_from_slice(v);
    }

    pub fn as_i128(&self) -> i128 {
        i128::from_le_bytes(self.bytes()[..16].try_into().unwrap())
    }
    pub fn as_u128(&self) -> u128 {
        u128::from_le_bytes(self.bytes()[..16].try_into().unwrap())
    }

    pub fn read_u128(&self, lane: usize, _ty: TypeDescriptor) -> u128 {
        let off = lane * 16;
        read_le_u128(&self.bytes()[off..off + 16])
    }
    pub fn read_i128(&self, lane: usize, ty: TypeDescriptor) -> i128 {
        self.read_u128(lane, ty) as i128
    }
    pub fn write_u128(&mut self, lane: usize, _ty: TypeDescriptor, v: u128) {
        write_le_u128(self.as_slice_mut(), lane * 16, v);
    }
    pub fn write_i128(&mut self, lane: usize, ty: TypeDescriptor, v: i128) {
        self.write_u128(lane, ty, v as u128);
    }
}

macro_rules! to_le_bytes {
    ($v:expr) => {
        &$v.to_le_bytes()
    };
}

// =============================================================================
// MARK: Integer arithmetic
// =============================================================================

impl Value {
    #[inline]
    pub fn add(&self, rhs: &Value, ty: TypeDescriptor) -> Self {
        if ty.bit_width == 128 {
            return int_binop_u128(self, rhs, ty, |a, b| a.wrapping_add(b));
        }
        int_binop_simd!(self, rhs, ty, +)
    }
    #[inline]
    pub fn sub(&self, rhs: &Value, ty: TypeDescriptor) -> Self {
        if ty.bit_width == 128 {
            return int_binop_u128(self, rhs, ty, |a, b| a.wrapping_sub(b));
        }
        int_binop_simd!(self, rhs, ty, -)
    }
    #[inline]
    pub fn mul(&self, rhs: &Value, ty: TypeDescriptor) -> Self {
        if ty.bit_width == 128 {
            return int_binop_u128(self, rhs, ty, |a, b| a.wrapping_mul(b));
        }
        int_binop_simd!(self, rhs, ty, *)
    }
    #[inline]
    pub fn and(&self, rhs: &Value, ty: TypeDescriptor) -> Self {
        if ty.bit_width == 128 {
            return int_binop_u128(self, rhs, ty, |a, b| a & b);
        }
        int_binop_simd!(self, rhs, ty, &)
    }
    #[inline]
    pub fn or(&self, rhs: &Value, ty: TypeDescriptor) -> Self {
        if ty.bit_width == 128 {
            return int_binop_u128(self, rhs, ty, |a, b| a | b);
        }
        int_binop_simd!(self, rhs, ty, |)
    }
    #[inline]
    pub fn xor(&self, rhs: &Value, ty: TypeDescriptor) -> Self {
        if ty.bit_width == 128 {
            return int_binop_u128(self, rhs, ty, |a, b| a ^ b);
        }
        int_binop_simd!(self, rhs, ty, ^)
    }

    pub fn sdiv(&self, rhs: &Value, ty: TypeDescriptor) -> Self {
        if ty.bit_width == 128 {
            return int_binop_i128(
                self,
                rhs,
                ty,
                |a, b| if b == 0 { 0 } else { a.wrapping_div(b) },
            );
        }
        int_binop_signed(
            self,
            rhs,
            ty,
            |a, b| if b == 0 { 0 } else { a.wrapping_div(b) },
        )
    }
    pub fn udiv(&self, rhs: &Value, ty: TypeDescriptor) -> Self {
        if ty.bit_width == 128 {
            return int_binop_u128(
                self,
                rhs,
                ty,
                |a, b| if b == 0 { 0 } else { a.wrapping_div(b) },
            );
        }
        int_binop_scalar(
            self,
            rhs,
            ty,
            |a, b| if b == 0 { 0 } else { a.wrapping_div(b) },
        )
    }
    pub fn srem(&self, rhs: &Value, ty: TypeDescriptor) -> Self {
        if ty.bit_width == 128 {
            return int_binop_i128(
                self,
                rhs,
                ty,
                |a, b| if b == 0 { 0 } else { a.wrapping_rem(b) },
            );
        }
        int_binop_signed(
            self,
            rhs,
            ty,
            |a, b| if b == 0 { 0 } else { a.wrapping_rem(b) },
        )
    }
    pub fn urem(&self, rhs: &Value, ty: TypeDescriptor) -> Self {
        if ty.bit_width == 128 {
            return int_binop_u128(
                self,
                rhs,
                ty,
                |a, b| if b == 0 { 0 } else { a.wrapping_rem(b) },
            );
        }
        int_binop_scalar(
            self,
            rhs,
            ty,
            |a, b| if b == 0 { 0 } else { a.wrapping_rem(b) },
        )
    }

    pub fn shl(&self, rhs: &Value, ty: TypeDescriptor) -> Self {
        let mask = (ty.bit_width - 1) as u128;
        if ty.bit_width == 128 {
            return int_binop_u128(self, rhs, ty, move |a, b| a.wrapping_shl((b & mask) as u32));
        }
        let mask = mask as u64;
        int_binop_scalar(self, rhs, ty, move |a, b| a.wrapping_shl((b & mask) as u32))
    }
    pub fn lshr(&self, rhs: &Value, ty: TypeDescriptor) -> Self {
        let mask = (ty.bit_width - 1) as u128;
        if ty.bit_width == 128 {
            return int_binop_u128(self, rhs, ty, move |a, b| a.wrapping_shr((b & mask) as u32));
        }
        let mask = mask as u64;
        int_binop_scalar(self, rhs, ty, move |a, b| a.wrapping_shr((b & mask) as u32))
    }
    pub fn ashr(&self, rhs: &Value, ty: TypeDescriptor) -> Self {
        let mask = (ty.bit_width - 1) as u128;
        if ty.bit_width == 128 {
            return int_binop_i128(self, rhs, ty, move |a, b| {
                a.wrapping_shr((b as u128 & mask) as u32)
            });
        }
        let mask = mask as u64;
        int_binop_signed(self, rhs, ty, move |a, b| {
            a.wrapping_shr((b as u64 & mask) as u32)
        })
    }

    pub fn smin(&self, rhs: &Value, ty: TypeDescriptor) -> Self {
        if ty.bit_width == 128 {
            return int_binop_i128(self, rhs, ty, i128::min);
        }
        int_binop_signed(self, rhs, ty, i64::min)
    }
    pub fn smax(&self, rhs: &Value, ty: TypeDescriptor) -> Self {
        if ty.bit_width == 128 {
            return int_binop_i128(self, rhs, ty, i128::max);
        }
        int_binop_signed(self, rhs, ty, i64::max)
    }
    pub fn umin(&self, rhs: &Value, ty: TypeDescriptor) -> Self {
        if ty.bit_width == 128 {
            return int_binop_u128(self, rhs, ty, u128::min);
        }
        int_binop_scalar(self, rhs, ty, u64::min)
    }
    pub fn umax(&self, rhs: &Value, ty: TypeDescriptor) -> Self {
        if ty.bit_width == 128 {
            return int_binop_u128(self, rhs, ty, u128::max);
        }
        int_binop_scalar(self, rhs, ty, u64::max)
    }

    // Saturating
    pub fn sadd_sat(&self, rhs: &Value, ty: TypeDescriptor) -> Self {
        if ty.bit_width == 128 {
            return int_binop_i128(self, rhs, ty, |a, b| {
                a.saturating_add(b).clamp(i128::MIN, i128::MAX)
            });
        }
        let (lo, hi) = signed_range(ty.bit_width);
        int_binop_signed(self, rhs, ty, move |a, b| a.saturating_add(b).clamp(lo, hi))
    }
    pub fn ssub_sat(&self, rhs: &Value, ty: TypeDescriptor) -> Self {
        if ty.bit_width == 128 {
            return int_binop_i128(self, rhs, ty, |a, b| {
                a.saturating_sub(b).clamp(i128::MIN, i128::MAX)
            });
        }
        let (lo, hi) = signed_range(ty.bit_width);
        int_binop_signed(self, rhs, ty, move |a, b| a.saturating_sub(b).clamp(lo, hi))
    }
    pub fn uadd_sat(&self, rhs: &Value, ty: TypeDescriptor) -> Self {
        if ty.bit_width == 128 {
            return int_binop_u128(self, rhs, ty, |a, b| a.saturating_add(b));
        }
        let max = unsigned_max(ty.bit_width);
        int_binop_scalar(self, rhs, ty, move |a, b| a.saturating_add(b).min(max))
    }
    pub fn usub_sat(&self, rhs: &Value, ty: TypeDescriptor) -> Self {
        if ty.bit_width == 128 {
            return int_binop_u128(self, rhs, ty, |a, b| a.saturating_sub(b));
        }
        int_binop_scalar(self, rhs, ty, |a, b| a.saturating_sub(b))
    }

    // Overflow-checked — use 256-bit integers via two u128s isn't feasible,
    // so for 128-bit we detect overflow via checked_* methods directly.
    pub fn sadd_ov(&self, rhs: &Value, ty: TypeDescriptor) -> (Self, Self) {
        if ty.bit_width == 128 {
            return ov_i128_binop(self, rhs, ty, i128::checked_add);
        }
        let (lo, hi) = signed_range_i128(ty.bit_width);
        int_binop_ov_signed(self, rhs, ty, |a, b| a + b, lo, hi)
    }
    pub fn ssub_ov(&self, rhs: &Value, ty: TypeDescriptor) -> (Self, Self) {
        if ty.bit_width == 128 {
            return ov_i128_binop(self, rhs, ty, i128::checked_sub);
        }
        let (lo, hi) = signed_range_i128(ty.bit_width);
        int_binop_ov_signed(self, rhs, ty, |a, b| a - b, lo, hi)
    }
    pub fn smul_ov(&self, rhs: &Value, ty: TypeDescriptor) -> (Self, Self) {
        if ty.bit_width == 128 {
            return ov_i128_binop(self, rhs, ty, i128::checked_mul);
        }
        let (lo, hi) = signed_range_i128(ty.bit_width);
        int_binop_ov_signed(self, rhs, ty, |a, b| a * b, lo, hi)
    }
    pub fn uadd_ov(&self, rhs: &Value, ty: TypeDescriptor) -> (Self, Self) {
        if ty.bit_width == 128 {
            return ov_u128_binop(self, rhs, ty, u128::checked_add);
        }
        let max = unsigned_max_u128(ty.bit_width);
        int_binop_ov_unsigned(self, rhs, ty, |a, b| a + b, max)
    }
    pub fn usub_ov(&self, rhs: &Value, ty: TypeDescriptor) -> (Self, Self) {
        if ty.bit_width == 128 {
            return ov_u128_binop(self, rhs, ty, u128::checked_sub);
        }
        let max = unsigned_max_u128(ty.bit_width);
        int_binop_ov_unsigned(self, rhs, ty, |a, b| a.wrapping_sub(b), max)
    }
    pub fn umul_ov(&self, rhs: &Value, ty: TypeDescriptor) -> (Self, Self) {
        if ty.bit_width == 128 {
            return ov_u128_binop(self, rhs, ty, u128::checked_mul);
        }
        let max = unsigned_max_u128(ty.bit_width);
        int_binop_ov_unsigned(self, rhs, ty, |a, b| a * b, max)
    }
}

// =============================================================================
// MARK: Integer unary
// =============================================================================

impl Value {
    pub fn neg(&self, ty: TypeDescriptor) -> Self {
        if ty.bit_width == 128 {
            return int_unop_u128(self, ty, |a| (!a).wrapping_add(1));
        }
        int_unop(self, ty, |a| (!a).wrapping_add(1))
    }
    pub fn not(&self, ty: TypeDescriptor) -> Self {
        if ty.bit_width == 128 {
            return int_unop_u128(self, ty, |a| !a);
        }
        int_unop(self, ty, |a| !a)
    }
    pub fn popcnt(&self, ty: TypeDescriptor) -> Self {
        if ty.bit_width == 128 {
            return int_unop_u128(self, ty, |a| a.count_ones() as u128);
        }
        int_unop(self, ty, |a| a.count_ones() as u64)
    }
    pub fn clz(&self, ty: TypeDescriptor) -> Self {
        let bw = ty.bit_width as u32;
        if bw == 128 {
            return int_unop_u128(self, ty, move |a| {
                (a << (128 - bw)).leading_zeros().min(bw) as u128
            });
        }
        int_unop(self, ty, move |a| {
            (a << (64 - bw)).leading_zeros().min(bw) as u64
        })
    }
    pub fn ctz(&self, ty: TypeDescriptor) -> Self {
        let bw = ty.bit_width;
        if bw == 128 {
            return int_unop_u128(self, ty, move |a| {
                let fill: u128 = if bw < 128 { u128::MAX << bw } else { 0 };
                (a | fill).trailing_zeros() as u128
            });
        }
        let fill = if bw < 64 { u64::MAX << bw } else { 0 };
        int_unop(self, ty, move |a| (a | fill).trailing_zeros() as u64)
    }
    pub fn bswap(&self, ty: TypeDescriptor) -> Self {
        debug_assert!(ty.bit_width >= 16, "bswap: element must be ≥ 16 bits");
        if ty.bit_width == 128 {
            return int_unop_u128(self, ty, |a| a.swap_bytes());
        }
        let lb = Self::lane_bytes(ty);
        int_unop(self, ty, move |a| {
            let src = a.to_le_bytes();
            let mut dst = [0u8; 8];
            for i in 0..lb {
                dst[i] = src[lb - 1 - i];
            }
            u64::from_le_bytes(dst)
        })
    }
    pub fn absi(&self, ty: TypeDescriptor) -> Self {
        if ty.bit_width == 128 {
            return int_unop_i128(self, ty, |a| a.wrapping_abs());
        }
        int_unop_signed(self, ty, |a| a.wrapping_abs())
    }

    pub fn rol(&self, rhs: &Value, ty: TypeDescriptor) -> Self {
        let bw = ty.bit_width;
        if bw == 128 {
            return int_binop_u128(self, rhs, ty, move |a, b| {
                let sh = (b % 128) as u32;
                if sh == 0 { a } else { a.rotate_left(sh) }
            });
        }
        int_binop_scalar(self, rhs, ty, move |a, b| {
            let sh = (b % bw as u64) as u32;
            if sh == 0 {
                return a;
            }
            let lane_mask = unsigned_max(bw);
            let bw = bw as u32;
            ((a << sh) | ((a & lane_mask) >> (bw - sh))) & lane_mask
        })
    }

    pub fn ror(&self, rhs: &Value, ty: TypeDescriptor) -> Self {
        let bw = ty.bit_width;
        if bw == 128 {
            return int_binop_u128(self, rhs, ty, move |a, b| {
                let sh = (b % 128) as u32;
                if sh == 0 { a } else { a.rotate_right(sh) }
            });
        }
        int_binop_scalar(self, rhs, ty, move |a, b| {
            let sh = (b % bw as u64) as u32;
            if sh == 0 {
                return a;
            }
            let lane_mask = unsigned_max(bw);
            let bw = bw as u32;
            (((a & lane_mask) >> sh) | (a << (bw - sh))) & lane_mask
        })
    }
}

// =============================================================================
// MARK: Float arithmetic
// =============================================================================

impl Value {
    pub fn fadd(&self, rhs: &Value, ty: TypeDescriptor) -> Self {
        float_binop(self, rhs, ty, |a, b| a + b)
    }
    pub fn fsub(&self, rhs: &Value, ty: TypeDescriptor) -> Self {
        float_binop(self, rhs, ty, |a, b| a - b)
    }
    pub fn fmul(&self, rhs: &Value, ty: TypeDescriptor) -> Self {
        float_binop(self, rhs, ty, |a, b| a * b)
    }
    pub fn fdiv(&self, rhs: &Value, ty: TypeDescriptor) -> Self {
        float_binop(self, rhs, ty, |a, b| a / b)
    }
    pub fn frem(&self, rhs: &Value, ty: TypeDescriptor) -> Self {
        float_binop(self, rhs, ty, |a, b| a % b)
    }
    pub fn fmin(&self, rhs: &Value, ty: TypeDescriptor) -> Self {
        float_binop(self, rhs, ty, f64::min)
    }
    pub fn fmax(&self, rhs: &Value, ty: TypeDescriptor) -> Self {
        float_binop(self, rhs, ty, f64::max)
    }
    pub fn fcopysign(&self, rhs: &Value, ty: TypeDescriptor) -> Self {
        float_binop(self, rhs, ty, f64::copysign)
    }

    pub fn fneg(&self, ty: TypeDescriptor) -> Self {
        float_unop(self, ty, |a| -a)
    }
    pub fn fabs(&self, ty: TypeDescriptor) -> Self {
        float_unop(self, ty, f64::abs)
    }
    pub fn fsqrt(&self, ty: TypeDescriptor) -> Self {
        float_unop(self, ty, f64::sqrt)
    }
    pub fn ffloor(&self, ty: TypeDescriptor) -> Self {
        float_unop(self, ty, f64::floor)
    }
    pub fn fceil(&self, ty: TypeDescriptor) -> Self {
        float_unop(self, ty, f64::ceil)
    }
    pub fn ftrunc(&self, ty: TypeDescriptor) -> Self {
        float_unop(self, ty, f64::trunc)
    }
    pub fn fround(&self, ty: TypeDescriptor) -> Self {
        float_unop(self, ty, f64::round)
    }

    pub fn fma(&self, b: &Value, c: &Value, ty: TypeDescriptor) -> Self {
        let mut out = Self::zero(ty);
        if ty.is_scalar() {
            match (ty.kind, ty.bit_width) {
                (TypeKind::Float, 16) => out.write_bytes(to_le_bytes!(half::f16::from_f32(
                    self.as_f16()
                        .to_f32()
                        .mul_add(b.as_f16().to_f32(), c.as_f16().to_f32())
                ))),
                (TypeKind::BFloat, 16) => out.write_bytes(to_le_bytes!(half::bf16::from_f32(
                    self.as_bf16()
                        .to_f32()
                        .mul_add(b.as_bf16().to_f32(), c.as_bf16().to_f32())
                ))),
                (TypeKind::Float, 32) => {
                    out.write_bytes(to_le_bytes!(self.as_f32().mul_add(b.as_f32(), c.as_f32())))
                }
                (TypeKind::Float, 64) => {
                    out.write_bytes(to_le_bytes!(self.as_f64().mul_add(b.as_f64(), c.as_f64())))
                }
                _ => unreachable!("fma: unexpected type {ty:?}"),
            }
            return out;
        }
        let total = ty.size_bytes() as usize;
        let lb = Self::lane_bytes(ty);
        let ob = out.as_slice_mut();
        let mut i = 0;
        while i < total {
            match (ty.kind, ty.bit_width) {
                (TypeKind::Float, 64) => {
                    let av = f64::from_bits(u64::from_le_bytes(
                        self.bytes()[i..i + 8].try_into().unwrap(),
                    ));
                    let bv =
                        f64::from_bits(u64::from_le_bytes(b.bytes()[i..i + 8].try_into().unwrap()));
                    let cv =
                        f64::from_bits(u64::from_le_bytes(c.bytes()[i..i + 8].try_into().unwrap()));
                    ob[i..i + 8].copy_from_slice(&av.mul_add(bv, cv).to_bits().to_le_bytes());
                }
                (TypeKind::Float, 32) => {
                    let av = f32::from_bits(u32::from_le_bytes(
                        self.bytes()[i..i + 4].try_into().unwrap(),
                    ));
                    let bv =
                        f32::from_bits(u32::from_le_bytes(b.bytes()[i..i + 4].try_into().unwrap()));
                    let cv =
                        f32::from_bits(u32::from_le_bytes(c.bytes()[i..i + 4].try_into().unwrap()));
                    ob[i..i + 4].copy_from_slice(&av.mul_add(bv, cv).to_bits().to_le_bytes());
                }
                (TypeKind::Float, 16) => {
                    let av = half::f16::from_bits(u16::from_le_bytes(
                        self.bytes()[i..i + 2].try_into().unwrap(),
                    ))
                    .to_f32();
                    let bv = half::f16::from_bits(u16::from_le_bytes(
                        b.bytes()[i..i + 2].try_into().unwrap(),
                    ))
                    .to_f32();
                    let cv = half::f16::from_bits(u16::from_le_bytes(
                        c.bytes()[i..i + 2].try_into().unwrap(),
                    ))
                    .to_f32();
                    ob[i..i + 2].copy_from_slice(
                        &half::f16::from_f32(av.mul_add(bv, cv))
                            .to_bits()
                            .to_le_bytes(),
                    );
                }
                (TypeKind::BFloat, 16) => {
                    let av = half::bf16::from_bits(u16::from_le_bytes(
                        self.bytes()[i..i + 2].try_into().unwrap(),
                    ))
                    .to_f32();
                    let bv = half::bf16::from_bits(u16::from_le_bytes(
                        b.bytes()[i..i + 2].try_into().unwrap(),
                    ))
                    .to_f32();
                    let cv = half::bf16::from_bits(u16::from_le_bytes(
                        c.bytes()[i..i + 2].try_into().unwrap(),
                    ))
                    .to_f32();
                    ob[i..i + 2].copy_from_slice(
                        &half::bf16::from_f32(av.mul_add(bv, cv))
                            .to_bits()
                            .to_le_bytes(),
                    );
                }
                _ => {
                    let av = read_f64_lane(self.as_slice(), i, lb, ty.kind);
                    let bv = read_f64_lane(b.as_slice(), i, lb, ty.kind);
                    let cv = read_f64_lane(c.as_slice(), i, lb, ty.kind);
                    write_f64_lane(ob, i, lb, ty.kind, av.mul_add(bv, cv));
                }
            }
            i += lb;
        }
        out
    }
}

// =============================================================================
// MARK: Comparisons
// =============================================================================

impl Value {
    pub fn cmp_eq(&self, rhs: &Value, ty: TypeDescriptor) -> Self {
        if ty.bit_width == 128 {
            return cmp_uint_128(self, rhs, ty, |a, b| a == b);
        }
        cmp_uint(self, rhs, ty, |a, b| a == b)
    }
    pub fn cmp_ne(&self, rhs: &Value, ty: TypeDescriptor) -> Self {
        if ty.bit_width == 128 {
            return cmp_uint_128(self, rhs, ty, |a, b| a != b);
        }
        cmp_uint(self, rhs, ty, |a, b| a != b)
    }
    pub fn cmp_ult(&self, rhs: &Value, ty: TypeDescriptor) -> Self {
        if ty.bit_width == 128 {
            return cmp_uint_128(self, rhs, ty, |a, b| a < b);
        }
        cmp_uint(self, rhs, ty, |a, b| a < b)
    }
    pub fn cmp_ule(&self, rhs: &Value, ty: TypeDescriptor) -> Self {
        if ty.bit_width == 128 {
            return cmp_uint_128(self, rhs, ty, |a, b| a <= b);
        }
        cmp_uint(self, rhs, ty, |a, b| a <= b)
    }
    pub fn cmp_ugt(&self, rhs: &Value, ty: TypeDescriptor) -> Self {
        if ty.bit_width == 128 {
            return cmp_uint_128(self, rhs, ty, |a, b| a > b);
        }
        cmp_uint(self, rhs, ty, |a, b| a > b)
    }
    pub fn cmp_uge(&self, rhs: &Value, ty: TypeDescriptor) -> Self {
        if ty.bit_width == 128 {
            return cmp_uint_128(self, rhs, ty, |a, b| a >= b);
        }
        cmp_uint(self, rhs, ty, |a, b| a >= b)
    }
    pub fn cmp_slt(&self, rhs: &Value, ty: TypeDescriptor) -> Self {
        if ty.bit_width == 128 {
            return cmp_sint_128(self, rhs, ty, |a, b| a < b);
        }
        cmp_sint(self, rhs, ty, |a, b| a < b)
    }
    pub fn cmp_sle(&self, rhs: &Value, ty: TypeDescriptor) -> Self {
        if ty.bit_width == 128 {
            return cmp_sint_128(self, rhs, ty, |a, b| a <= b);
        }
        cmp_sint(self, rhs, ty, |a, b| a <= b)
    }
    pub fn cmp_sgt(&self, rhs: &Value, ty: TypeDescriptor) -> Self {
        if ty.bit_width == 128 {
            return cmp_sint_128(self, rhs, ty, |a, b| a > b);
        }
        cmp_sint(self, rhs, ty, |a, b| a > b)
    }
    pub fn cmp_sge(&self, rhs: &Value, ty: TypeDescriptor) -> Self {
        if ty.bit_width == 128 {
            return cmp_sint_128(self, rhs, ty, |a, b| a >= b);
        }
        cmp_sint(self, rhs, ty, |a, b| a >= b)
    }

    pub fn fcmp_oeq(&self, rhs: &Value, ty: TypeDescriptor) -> Self {
        cmp_float(self, rhs, ty, |a, b| !a.is_nan() && !b.is_nan() && a == b)
    }
    pub fn fcmp_one(&self, rhs: &Value, ty: TypeDescriptor) -> Self {
        cmp_float(self, rhs, ty, |a, b| !a.is_nan() && !b.is_nan() && a != b)
    }
    pub fn fcmp_olt(&self, rhs: &Value, ty: TypeDescriptor) -> Self {
        cmp_float(self, rhs, ty, |a, b| !a.is_nan() && !b.is_nan() && a < b)
    }
    pub fn fcmp_ole(&self, rhs: &Value, ty: TypeDescriptor) -> Self {
        cmp_float(self, rhs, ty, |a, b| !a.is_nan() && !b.is_nan() && a <= b)
    }
    pub fn fcmp_ogt(&self, rhs: &Value, ty: TypeDescriptor) -> Self {
        cmp_float(self, rhs, ty, |a, b| !a.is_nan() && !b.is_nan() && a > b)
    }
    pub fn fcmp_oge(&self, rhs: &Value, ty: TypeDescriptor) -> Self {
        cmp_float(self, rhs, ty, |a, b| !a.is_nan() && !b.is_nan() && a >= b)
    }
    pub fn fcmp_ueq(&self, rhs: &Value, ty: TypeDescriptor) -> Self {
        cmp_float(self, rhs, ty, |a, b| a.is_nan() || b.is_nan() || a == b)
    }
    pub fn fcmp_une(&self, rhs: &Value, ty: TypeDescriptor) -> Self {
        cmp_float(self, rhs, ty, |a, b| a.is_nan() || b.is_nan() || a != b)
    }
    pub fn fcmp_ult(&self, rhs: &Value, ty: TypeDescriptor) -> Self {
        cmp_float(self, rhs, ty, |a, b| a.is_nan() || b.is_nan() || a < b)
    }
    pub fn fcmp_ule(&self, rhs: &Value, ty: TypeDescriptor) -> Self {
        cmp_float(self, rhs, ty, |a, b| a.is_nan() || b.is_nan() || a <= b)
    }
    pub fn fcmp_ugt(&self, rhs: &Value, ty: TypeDescriptor) -> Self {
        cmp_float(self, rhs, ty, |a, b| a.is_nan() || b.is_nan() || a > b)
    }
    pub fn fcmp_uge(&self, rhs: &Value, ty: TypeDescriptor) -> Self {
        cmp_float(self, rhs, ty, |a, b| a.is_nan() || b.is_nan() || a >= b)
    }

    /// Result is bool<N>. 0xFF per true lane, 0x00 per false lane.
    pub fn fisnan(&self, ty: TypeDescriptor) -> Self {
        bool_unary_float(self, ty, f64::is_nan)
    }
    pub fn fisinf(&self, ty: TypeDescriptor) -> Self {
        bool_unary_float(self, ty, f64::is_infinite)
    }
    pub fn fisfinite(&self, ty: TypeDescriptor) -> Self {
        bool_unary_float(self, ty, f64::is_finite)
    }
}

// =============================================================================
// MARK: Reductions
// =============================================================================

impl Value {
    pub fn reduce_add(&self, ty: TypeDescriptor) -> Self {
        reduce_uint(self, ty, u64::wrapping_add, 0)
    }
    pub fn reduce_mul(&self, ty: TypeDescriptor) -> Self {
        reduce_uint(self, ty, u64::wrapping_mul, 1)
    }
    pub fn reduce_and(&self, ty: TypeDescriptor) -> Self {
        reduce_uint(self, ty, |a, b| a & b, !0u64)
    }
    pub fn reduce_or(&self, ty: TypeDescriptor) -> Self {
        reduce_uint(self, ty, |a, b| a | b, 0)
    }
    pub fn reduce_xor(&self, ty: TypeDescriptor) -> Self {
        reduce_uint(self, ty, |a, b| a ^ b, 0)
    }

    /// Lane-wise min reduction. Signed for Signed element kind, unsigned otherwise.
    pub fn reduce_min(&self, ty: TypeDescriptor) -> Self {
        if matches!(ty.kind, TypeKind::Signed) {
            reduce_sint(self, ty, i64::min, i64::MAX)
        } else {
            reduce_uint(self, ty, u64::min, u64::MAX)
        }
    }

    /// Lane-wise max reduction. Signed for Signed element kind, unsigned otherwise.
    pub fn reduce_max(&self, ty: TypeDescriptor) -> Self {
        if matches!(ty.kind, TypeKind::Signed) {
            reduce_sint(self, ty, i64::max, i64::MIN)
        } else {
            reduce_uint(self, ty, u64::max, 0)
        }
    }

    /// AllTrue: reduce bool<N> → bool<1>. True iff every lane is non-zero.
    pub fn all_true_reduce(&self, ty: TypeDescriptor) -> Self {
        let result = self.bytes()[..ty.lanes as usize].iter().all(|&b| b != 0);
        let mut out = Self::zero(TypeDescriptor::BOOL);
        out.bytes_mut()[0] = if result { 0xFF } else { 0x00 };
        out
    }

    /// AnyTrue: reduce bool<N> → bool<1>. True iff any lane is non-zero.
    pub fn any_true_reduce(&self, ty: TypeDescriptor) -> Self {
        let result = self.bytes()[..ty.lanes as usize].iter().any(|&b| b != 0);
        let mut out = Self::zero(TypeDescriptor::BOOL);
        out.bytes_mut()[0] = if result { 0xFF } else { 0x00 };
        out
    }
}

// =============================================================================
// MARK: Vector narrowing / widening
// =============================================================================

impl Value {
    /// Signed-saturating narrowing concatenation.
    ///
    /// `lo` and `hi` are each vec<N, wide>. The output is vec<2N, narrow> where
    /// each wide lane is clamped to the signed range of narrow before truncation.
    ///
    /// The caller must ensure `dst_ty.lanes == 2 * src_lanes` and
    /// `dst_ty.bit_width == src_bit_width / 2`.
    pub fn narrow_sat(lo: &Value, hi: &Value, dst_ty: TypeDescriptor) -> Self {
        let n = dst_ty.lanes as usize;
        let half = n / 2;
        let src_bw = dst_ty.bit_width * 2;
        // Construct the source-element type (same lane count per half).
        let src_ty = TypeDescriptor::new(src_bw as u32, half as u32, TypeKind::Signed);
        let (lo_bound, hi_bound) = signed_range(dst_ty.bit_width);
        let mut out = Self::zero(dst_ty);
        for i in 0..half {
            out.write_i64(i, dst_ty, lo.read_i64(i, src_ty).clamp(lo_bound, hi_bound));
            out.write_i64(
                i + half,
                dst_ty,
                hi.read_i64(i, src_ty).clamp(lo_bound, hi_bound),
            );
        }
        out
    }

    /// Sign-extend the low `dst_ty.lanes` lanes of `self` (which is vec<2N, narrow>)
    /// into `dst_ty` (vec<N, wide>).
    pub fn widen_lo(&self, src_ty: TypeDescriptor, dst_ty: TypeDescriptor) -> Self {
        let mut out = Self::zero(dst_ty);
        for i in 0..dst_ty.lanes as usize {
            out.write_i64(i, dst_ty, self.read_i64(i, src_ty));
        }
        out
    }

    /// Sign-extend the high `dst_ty.lanes` lanes of `self` (which is vec<2N, narrow>)
    /// into `dst_ty` (vec<N, wide>).
    pub fn widen_hi(&self, src_ty: TypeDescriptor, dst_ty: TypeDescriptor) -> Self {
        let half = dst_ty.lanes as usize;
        let mut out = Self::zero(dst_ty);
        for i in 0..half {
            out.write_i64(i, dst_ty, self.read_i64(i + half, src_ty));
        }
        out
    }
}

// =============================================================================
// MARK: Type conversions
// =============================================================================

impl Value {
    pub fn zext(&self, src_ty: TypeDescriptor, dst_ty: TypeDescriptor) -> Self {
        let mut out = Self::zero(dst_ty);
        for i in 0..dst_ty.lanes as usize {
            if src_ty.bit_width == 128 || dst_ty.bit_width == 128 {
                // u128 → u128 or u64 → u128
                out.write_u128(i, dst_ty, self.read_u128(i, src_ty));
            } else {
                out.write_u64(i, dst_ty, self.read_u64(i, src_ty));
            }
        }
        out
    }

    pub fn sext(&self, src_ty: TypeDescriptor, dst_ty: TypeDescriptor) -> Self {
        let mut out = Self::zero(dst_ty);
        for i in 0..dst_ty.lanes as usize {
            if src_ty.bit_width == 128 || dst_ty.bit_width == 128 {
                out.write_i128(i, dst_ty, self.read_i128(i, src_ty));
            } else {
                out.write_i64(i, dst_ty, self.read_i64(i, src_ty));
            }
        }
        out
    }

    pub fn trunc_int(&self, src_ty: TypeDescriptor, dst_ty: TypeDescriptor) -> Self {
        // Truncation is the same as zext at the byte level — write the low bytes.
        let mut out = Self::zero(dst_ty);
        for i in 0..dst_ty.lanes as usize {
            if src_ty.bit_width == 128 {
                out.write_u64(i, dst_ty, self.read_u128(i, src_ty) as u64);
            } else {
                out.write_u64(i, dst_ty, self.read_u64(i, src_ty));
            }
        }
        out
    }

    pub fn si_to_fp(&self, src_ty: TypeDescriptor, dst_ty: TypeDescriptor) -> Self {
        let mut out = Self::zero(dst_ty);
        for i in 0..dst_ty.lanes as usize {
            out.write_f64(i, dst_ty, self.read_i64(i, src_ty) as f64);
        }
        out
    }
    pub fn ui_to_fp(&self, src_ty: TypeDescriptor, dst_ty: TypeDescriptor) -> Self {
        let mut out = Self::zero(dst_ty);
        for i in 0..dst_ty.lanes as usize {
            out.write_f64(i, dst_ty, self.read_u64(i, src_ty) as f64);
        }
        out
    }
    pub fn fp_to_si(&self, src_ty: TypeDescriptor, dst_ty: TypeDescriptor) -> Self {
        let mut out = Self::zero(dst_ty);
        for i in 0..dst_ty.lanes as usize {
            out.write_i64(i, dst_ty, self.read_f64(i, src_ty) as i64);
        }
        out
    }
    pub fn fp_to_ui(&self, src_ty: TypeDescriptor, dst_ty: TypeDescriptor) -> Self {
        let mut out = Self::zero(dst_ty);
        for i in 0..dst_ty.lanes as usize {
            out.write_u64(i, dst_ty, self.read_f64(i, src_ty) as u64);
        }
        out
    }
    /// FPExt / FPTrunc: float-to-float conversion with precision change.
    pub fn fp_cast(&self, src_ty: TypeDescriptor, dst_ty: TypeDescriptor) -> Self {
        let mut out = Self::zero(dst_ty);
        for i in 0..dst_ty.lanes as usize {
            out.write_f64(i, dst_ty, self.read_f64(i, src_ty));
        }
        out
    }
    /// Bitcast: reinterpret bits without conversion. Total byte sizes must match.
    pub fn bitcast(&self, src_ty: TypeDescriptor, dst_ty: TypeDescriptor) -> Self {
        debug_assert_eq!(
            Self::lane_bytes(src_ty) * src_ty.lanes as usize,
            Self::lane_bytes(dst_ty) * dst_ty.lanes as usize,
            "bitcast: total size mismatch"
        );
        *self
    }
    pub fn ptr_to_int(&self, dst_ty: TypeDescriptor) -> Self {
        self.zext(TypeDescriptor::U64, dst_ty)
    }
    pub fn int_to_ptr(&self, src_ty: TypeDescriptor) -> Self {
        self.zext(src_ty, TypeDescriptor::U64)
    }
}

// =============================================================================
// MARK: Pointer helpers
// =============================================================================

impl Value {
    pub fn ptr(addr: VMPtr) -> Self {
        let addr = addr.0 as u64;
        let mut out = Self::zero(TypeDescriptor::U64);
        out.as_slice_mut()[..8].copy_from_slice(&addr.to_le_bytes());
        out
    }

    pub fn as_ptr(&self) -> VMPtr {
        let p = read_le_u64(&self.bytes()[..8]);
        VMPtr(p as usize)
    }
}

// =============================================================================
// MARK: Integer kernels
// =============================================================================

/// Handles 8-bit multiplication for `apply_op!`. The `wide` crate does not
/// support i8 multiplication directly; we fall back to a scalar loop.
macro_rules! apply_op {
    // 8×16 multiplication fallback
    (*, wide::i8x16, $a:expr, $b:expr, $lhs:expr, $rhs:expr, $ty:expr) => {{
        let mut out = [0u8; 16];
        for i in 0..16 {
            out[i] = ($lhs.read_u64(i, $ty) as i8).wrapping_mul($rhs.read_u64(i, $ty) as i8) as u8;
        }
        out
    }};
    // 8×32 multiplication fallback
    (*, wide::i8x32, $a:expr, $b:expr, $lhs:expr, $rhs:expr, $ty:expr) => {{
        let mut out = [0u8; 32];
        for i in 0..32 {
            out[i] = ($lhs.read_u64(i, $ty) as i8).wrapping_mul($rhs.read_u64(i, $ty) as i8) as u8;
        }
        out
    }};
    // Generic SIMD branch
    ($op:tt, $wide_ty:ty, $a:expr, $b:expr, $lhs:expr, $rhs:expr, $ty:expr) => {{
        let res = (bytemuck::cast::<[u8; std::mem::size_of::<$wide_ty>()], $wide_ty>($a)
                  $op
                  bytemuck::cast::<[u8; std::mem::size_of::<$wide_ty>()], $wide_ty>($b)).to_array();
        // Cast the i8 array (or other types) back to a u8 array of the same size
        bytemuck::cast::<_, [u8; std::mem::size_of::<$wide_ty>()]>(res)
    }};
}
use apply_op;

macro_rules! int_binop_simd {
    ($lhs:expr, $rhs:expr, $ty:expr, $op:tt) => {{
        if $ty.is_scalar() {
            let mut out = Value::zero($ty);
            match ($ty.kind, $ty.bit_width) {
                // Bool: normalize to 0/1 so the operator behaves like bitwise logic.
                (TypeKind::Bool, _) => {
                    let a = ($lhs.as_u8() != 0) as u8;
                    let b = ($rhs.as_u8() != 0) as u8;
                    out.write_bytes(to_le_bytes!(a $op b));
                }
                (TypeKind::Char, _) =>      out.write_bytes(to_le_bytes!(($lhs.as_char() as u32 $op $rhs.as_char() as u32))),
                (TypeKind::Signed,   8) =>  out.write_bytes(to_le_bytes!(($lhs.as_i8()  $op $rhs.as_i8()))),
                (TypeKind::Signed,   16) => out.write_bytes(to_le_bytes!(($lhs.as_i16() $op $rhs.as_i16()))),
                (TypeKind::Signed,   32) => out.write_bytes(to_le_bytes!(($lhs.as_i32() $op $rhs.as_i32()))),
                (TypeKind::Signed,   64) => out.write_bytes(to_le_bytes!(($lhs.as_i64() $op $rhs.as_i64()))),
                (TypeKind::Unsigned, 8) =>  out.write_bytes(to_le_bytes!(($lhs.as_u8()  $op $rhs.as_u8()))),
                (TypeKind::Unsigned, 16) => out.write_bytes(to_le_bytes!(($lhs.as_u16() $op $rhs.as_u16()))),
                (TypeKind::Unsigned, 32) => out.write_bytes(to_le_bytes!(($lhs.as_u32() $op $rhs.as_u32()))),
                (TypeKind::Unsigned, 64) => out.write_bytes(to_le_bytes!(($lhs.as_u64() $op $rhs.as_u64()))),
                (TypeKind::Signed,   128) => out.write_bytes(&($lhs.as_i128() $op $rhs.as_i128()).to_le_bytes()),
                (TypeKind::Unsigned, 128) => out.write_bytes(&($lhs.as_u128() $op $rhs.as_u128()).to_le_bytes()),
                _ => {}
            }
            return out;
        }

        let mut out_bytes = [0u8; native::ALIGN];
        let a = &$lhs.bytes();
        let b = &$rhs.bytes();

        match ($ty.bit_width, $ty.lanes) {
            (64, 4) => {
                let res = bytemuck::cast::<[u8;32], wide::i64x4>(a[..32].try_into().unwrap())
                          $op bytemuck::cast::<[u8;32], wide::i64x4>(b[..32].try_into().unwrap());
                out_bytes[..32].copy_from_slice(bytemuck::bytes_of(&res));
            }
            (32, 8) => {
                let res = bytemuck::cast::<[u8;32], wide::i32x8>(a[..32].try_into().unwrap())
                          $op bytemuck::cast::<[u8;32], wide::i32x8>(b[..32].try_into().unwrap());
                out_bytes[..32].copy_from_slice(bytemuck::bytes_of(&res));
            }
            (16, 16) => {
                let res = bytemuck::cast::<[u8;32], wide::i16x16>(a[..32].try_into().unwrap())
                          $op bytemuck::cast::<[u8;32], wide::i16x16>(b[..32].try_into().unwrap());
                out_bytes[..32].copy_from_slice(bytemuck::bytes_of(&res));
            }
            (64, 2) => {
                let res = bytemuck::cast::<[u8;16], wide::i64x2>(a[..16].try_into().unwrap())
                          $op bytemuck::cast::<[u8;16], wide::i64x2>(b[..16].try_into().unwrap());
                out_bytes[..16].copy_from_slice(bytemuck::bytes_of(&res));
            }
            (32, 4) => {
                let res = bytemuck::cast::<[u8;16], wide::i32x4>(a[..16].try_into().unwrap())
                          $op bytemuck::cast::<[u8;16], wide::i32x4>(b[..16].try_into().unwrap());
                out_bytes[..16].copy_from_slice(bytemuck::bytes_of(&res));
            }
            (16, 8) => {
                let res = bytemuck::cast::<[u8;16], wide::i16x8>(a[..16].try_into().unwrap())
                          $op bytemuck::cast::<[u8;16], wide::i16x8>(b[..16].try_into().unwrap());
                out_bytes[..16].copy_from_slice(bytemuck::bytes_of(&res));
            }
            (8, 16) => {
                let res = apply_op!($op, wide::i8x16, a[..16].try_into().unwrap(), b[..16].try_into().unwrap(), $lhs, $rhs, $ty);
                out_bytes[..16].copy_from_slice(&res);
            }
            (8, 32) => {
                // Fixed: was [..16] / [..16], must be [..32] / [..32]
                let res = apply_op!($op, wide::i8x32, a[..32].try_into().unwrap(), b[..32].try_into().unwrap(), $lhs, $rhs, $ty);
                out_bytes[..32].copy_from_slice(&res);
            }
            _ => return int_binop_scalar($lhs, $rhs, $ty, |a, b| a $op b),
        }
        Value { val: Inner { bytes: out_bytes } }
    }};
}
use dark_lang_features::simd::native;
use int_binop_simd;

pub fn int_binop_scalar(
    lhs: &Value,
    rhs: &Value,
    ty: TypeDescriptor,
    f: impl Fn(u64, u64) -> u64,
) -> Value {
    let mut out = Value::zero(ty);
    let total = ty.size_bytes() as usize;
    let lb = Value::lane_bytes(ty);
    let ob = out.as_slice_mut();
    let mut i = 0;
    while i < total {
        write_le_u64(
            ob,
            i,
            lb,
            f(
                read_le_u64(&lhs.bytes()[i..i + lb]),
                read_le_u64(&rhs.bytes()[i..i + lb]),
            ),
        );
        i += lb;
    }
    out
}

pub fn int_binop_signed(
    lhs: &Value,
    rhs: &Value,
    ty: TypeDescriptor,
    f: impl Fn(i64, i64) -> i64,
) -> Value {
    let mut out = Value::zero(ty);
    let total = ty.size_bytes() as usize;
    let lb = Value::lane_bytes(ty);
    let ob = out.as_slice_mut();
    let mut i = 0;
    while i < total {
        let a = sign_extend(read_le_u64(&lhs.bytes()[i..i + lb]), ty.bit_width);
        let b = sign_extend(read_le_u64(&rhs.bytes()[i..i + lb]), ty.bit_width);
        write_le_u64(ob, i, lb, f(a, b) as u64);
        i += lb;
    }
    out
}

pub fn int_unop(src: &Value, ty: TypeDescriptor, f: impl Fn(u64) -> u64) -> Value {
    let mut out = Value::zero(ty);
    let total = ty.size_bytes() as usize;
    let lb = Value::lane_bytes(ty);
    let ob = out.as_slice_mut();
    let sb = src.as_slice();
    let mut i = 0;
    while i < total {
        write_le_u64(ob, i, lb, f(read_le_u64(&sb[i..i + lb])));
        i += lb;
    }
    out
}

pub fn int_unop_signed(src: &Value, ty: TypeDescriptor, f: impl Fn(i64) -> i64) -> Value {
    let mut out = Value::zero(ty);
    let total = ty.size_bytes() as usize;
    let lb = Value::lane_bytes(ty);
    let ob = out.as_slice_mut();
    let mut i = 0;
    while i < total {
        let v = sign_extend(read_le_u64(&src.bytes()[i..i + lb]), ty.bit_width);
        write_le_u64(ob, i, lb, f(v) as u64);
        i += lb;
    }
    out
}

pub fn int_binop_u128(
    lhs: &Value,
    rhs: &Value,
    ty: TypeDescriptor,
    f: impl Fn(u128, u128) -> u128,
) -> Value {
    let mut out = Value::zero(ty);
    for i in 0..ty.lanes as usize {
        let a = read_le_u128(&lhs.bytes()[i * 16..(i + 1) * 16]);
        let b = read_le_u128(&rhs.bytes()[i * 16..(i + 1) * 16]);
        write_le_u128(out.as_slice_mut(), i * 16, f(a, b));
    }
    out
}

pub fn int_binop_i128(
    lhs: &Value,
    rhs: &Value,
    ty: TypeDescriptor,
    f: impl Fn(i128, i128) -> i128,
) -> Value {
    let mut out = Value::zero(ty);
    for i in 0..ty.lanes as usize {
        let a = read_le_u128(&lhs.bytes()[i * 16..(i + 1) * 16]) as i128;
        let b = read_le_u128(&rhs.bytes()[i * 16..(i + 1) * 16]) as i128;
        write_le_u128(out.as_slice_mut(), i * 16, f(a, b) as u128);
    }
    out
}

pub fn int_unop_u128(src: &Value, ty: TypeDescriptor, f: impl Fn(u128) -> u128) -> Value {
    let mut out = Value::zero(ty);
    for i in 0..ty.lanes as usize {
        let v = read_le_u128(&src.bytes()[i * 16..(i + 1) * 16]);
        write_le_u128(out.as_slice_mut(), i * 16, f(v));
    }
    out
}

pub fn int_unop_i128(src: &Value, ty: TypeDescriptor, f: impl Fn(i128) -> i128) -> Value {
    let mut out = Value::zero(ty);
    for i in 0..ty.lanes as usize {
        let v = read_le_u128(&src.bytes()[i * 16..(i + 1) * 16]) as i128;
        write_le_u128(out.as_slice_mut(), i * 16, f(v) as u128);
    }
    out
}

// -------------------------------------------------------------------------
// Overflow-checked helpers
// -------------------------------------------------------------------------

/// Compute an operation in i128, detect signed overflow, produce (result, bool<N>).
fn int_binop_ov_signed(
    lhs: &Value,
    rhs: &Value,
    ty: TypeDescriptor,
    f: impl Fn(i128, i128) -> i128,
    lo: i128,
    hi: i128,
) -> (Value, Value) {
    let bool_ty = TypeDescriptor::bool_n(ty.lanes as u32);
    let mut result = Value::zero(ty);
    let mut ov = Value::zero(bool_ty);
    for i in 0..ty.lanes as usize {
        let a = lhs.read_i64(i, ty) as i128;
        let b = rhs.read_i64(i, ty) as i128;
        let full = f(a, b);
        result.write_i64(i, ty, full as i64); // truncated to lane width
        ov.bytes_mut()[i] = if full < lo || full > hi { 0xFF } else { 0x00 };
    }
    (result, ov)
}

/// Compute an operation in u128, detect unsigned overflow, produce (result, bool<N>).
fn int_binop_ov_unsigned(
    lhs: &Value,
    rhs: &Value,
    ty: TypeDescriptor,
    f: impl Fn(u128, u128) -> u128,
    max: u128,
) -> (Value, Value) {
    let bool_ty = TypeDescriptor::bool_n(ty.lanes as u32);
    let mut result = Value::zero(ty);
    let mut ov = Value::zero(bool_ty);
    for i in 0..ty.lanes as usize {
        let a = lhs.read_u64(i, ty) as u128;
        let b = rhs.read_u64(i, ty) as u128;
        let full = f(a, b);
        result.write_u64(i, ty, full as u64); // truncated to lane width
        ov.bytes_mut()[i] = if full > max { 0xFF } else { 0x00 };
    }
    (result, ov)
}

fn ov_i128_binop(
    lhs: &Value,
    rhs: &Value,
    ty: TypeDescriptor,
    f: impl Fn(i128, i128) -> Option<i128>,
) -> (Value, Value) {
    let bool_ty = TypeDescriptor::bool_n(ty.lanes as u32);
    let mut result = Value::zero(ty);
    let mut ov = Value::zero(bool_ty);
    for i in 0..ty.lanes as usize {
        let a = lhs.read_i128(i, ty);
        let b = rhs.read_i128(i, ty);
        match f(a, b) {
            Some(v) => {
                result.write_i128(i, ty, v);
                ov.bytes_mut()[i] = 0x00;
            }
            None => {
                result.write_i128(i, ty, a.wrapping_add(b));
                ov.bytes_mut()[i] = 0xFF;
            }
        }
    }
    (result, ov)
}

/// Overflow-checked 128-bit unsigned op via checked_*. Returns (result, bool<1>).
fn ov_u128_binop(
    lhs: &Value,
    rhs: &Value,
    ty: TypeDescriptor,
    f: impl Fn(u128, u128) -> Option<u128>,
) -> (Value, Value) {
    let bool_ty = TypeDescriptor::bool_n(ty.lanes as u32);
    let mut result = Value::zero(ty);
    let mut ov = Value::zero(bool_ty);
    for i in 0..ty.lanes as usize {
        let a = lhs.read_u128(i, ty);
        let b = rhs.read_u128(i, ty);
        match f(a, b) {
            Some(v) => {
                result.write_u128(i, ty, v);
                ov.bytes_mut()[i] = 0x00;
            }
            None => {
                result.write_u128(i, ty, a.wrapping_add(b));
                ov.bytes_mut()[i] = 0xFF;
            }
        }
    }
    (result, ov)
}

// -------------------------------------------------------------------------
// Range helpers
// -------------------------------------------------------------------------

#[inline]
pub fn signed_range(bw: u16) -> (i64, i64) {
    if bw >= 64 {
        (i64::MIN, i64::MAX)
    } else {
        (-(1i64 << (bw - 1)), (1i64 << (bw - 1)) - 1)
    }
}

#[inline]
pub fn unsigned_max(bw: u16) -> u64 {
    if bw >= 64 { u64::MAX } else { (1u64 << bw) - 1 }
}

#[inline]
pub fn signed_range_i128(bw: u16) -> (i128, i128) {
    match bw {
        128 => (i128::MIN, i128::MAX),
        64 => (i64::MIN as i128, i64::MAX as i128),
        _ => (-(1i128 << (bw - 1)), (1i128 << (bw - 1)) - 1),
    }
}

#[inline]
pub fn unsigned_max_u128(bw: u16) -> u128 {
    match bw {
        128 => u128::MAX,
        64 => u64::MAX as u128,
        _ => (1u128 << bw) - 1,
    }
}

// =============================================================================
// MARK: Float kernels
// =============================================================================

pub fn float_binop(
    lhs: &Value,
    rhs: &Value,
    ty: TypeDescriptor,
    f: impl Fn(f64, f64) -> f64,
) -> Value {
    let mut out = Value::zero(ty);

    if ty.is_scalar() {
        match (ty.kind, ty.bit_width) {
            (TypeKind::Float, 16) => out.write_bytes(to_le_bytes!(half::f16::from_f64(f(
                lhs.as_f16().to_f64(),
                rhs.as_f16().to_f64()
            )))),
            (TypeKind::BFloat, 16) => out.write_bytes(to_le_bytes!(half::bf16::from_f64(f(
                lhs.as_bf16().to_f64(),
                rhs.as_bf16().to_f64()
            )))),
            (TypeKind::Float, 32) => out
                .write_bytes(to_le_bytes!(
                    f(lhs.as_f32() as f64, rhs.as_f32() as f64) as f32
                )),
            (TypeKind::Float, 64) => out.write_bytes(to_le_bytes!(f(lhs.as_f64(), rhs.as_f64()))),
            _ => {}
        }
        return out;
    }

    let total = ty.size_bytes() as usize;
    let lb = Value::lane_bytes(ty);
    let ob = out.as_slice_mut();
    let lb_ = lhs.as_slice();
    let rb_ = rhs.as_slice();
    let mut i = 0;

    // Fast 256-bit paths for f32 and f64 via `wide`.
    while i + 32 <= total {
        match ty.bit_width {
            32 => {
                let av = bytemuck::from_bytes::<[f32; 8]>(&lb_[i..i + 32]);
                let bv = bytemuck::from_bytes::<[f32; 8]>(&rb_[i..i + 32]);
                let mut tmp = [0f32; 8];
                for k in 0..8 {
                    tmp[k] = f(av[k] as f64, bv[k] as f64) as f32;
                }
                ob[i..i + 32].copy_from_slice(bytemuck::cast_slice(&tmp));
            }
            64 => {
                let av = bytemuck::from_bytes::<[f64; 4]>(&lb_[i..i + 32]);
                let bv = bytemuck::from_bytes::<[f64; 4]>(&rb_[i..i + 32]);
                let mut tmp = [0f64; 4];
                for k in 0..4 {
                    tmp[k] = f(av[k], bv[k]);
                }
                ob[i..i + 32].copy_from_slice(bytemuck::cast_slice(&tmp));
            }
            _ => break, // f16 / bf16 handled by scalar tail below
        }
        i += 32;
    }

    // Scalar tail (also handles f16, bf16, and sub-256-bit vectors).
    while i < total {
        write_f64_lane(
            ob,
            i,
            lb,
            ty.kind,
            f(
                read_f64_lane(lb_, i, lb, ty.kind),
                read_f64_lane(rb_, i, lb, ty.kind),
            ),
        );
        i += lb;
    }
    out
}

pub fn float_unop(src: &Value, ty: TypeDescriptor, f: impl Fn(f64) -> f64) -> Value {
    let mut out = Value::zero(ty);
    if ty.is_scalar() {
        match (ty.kind, ty.bit_width) {
            (TypeKind::Float, 16) => {
                out.write_bytes(to_le_bytes!(half::f16::from_f64(f(src.as_f16().to_f64()))))
            }
            (TypeKind::BFloat, 16) => out.write_bytes(to_le_bytes!(half::bf16::from_f64(f(src
                .as_bf16()
                .to_f64())))),
            (TypeKind::Float, 32) => out.write_bytes(to_le_bytes!(f(src.as_f32() as f64) as f32)),
            (TypeKind::Float, 64) => out.write_bytes(to_le_bytes!(f(src.as_f64()))),
            _ => {}
        }
        return out;
    }
    let total = ty.size_bytes() as usize;
    let lb = Value::lane_bytes(ty);
    let ob = out.as_slice_mut();
    let sb = src.as_slice();
    let mut i = 0;
    while i < total {
        write_f64_lane(ob, i, lb, ty.kind, f(read_f64_lane(sb, i, lb, ty.kind)));
        i += lb;
    }
    out
}

// =============================================================================
// MARK: Comparison kernels
// =============================================================================

/// Unsigned integer comparison. Result is bool<N> with 0xFF = true, 0x00 = false.
pub fn cmp_uint(
    lhs: &Value,
    rhs: &Value,
    ty: TypeDescriptor,
    f: impl Fn(u64, u64) -> bool,
) -> Value {
    let lb = Value::lane_bytes(ty);
    let mut out = Value::zero(ty);
    for i in 0..ty.lanes as usize {
        out.bytes_mut()[i] = if f(
            read_le_u64(&lhs.bytes()[i * lb..(i + 1) * lb]),
            read_le_u64(&rhs.bytes()[i * lb..(i + 1) * lb]),
        ) {
            0xFF
        } else {
            0x00
        };
    }
    out
}

/// Signed integer comparison. Result is bool<N> with 0xFF = true, 0x00 = false.
pub fn cmp_sint(
    lhs: &Value,
    rhs: &Value,
    ty: TypeDescriptor,
    f: impl Fn(i64, i64) -> bool,
) -> Value {
    let lb = Value::lane_bytes(ty);
    let mut out = Value::zero(ty);
    for i in 0..ty.lanes as usize {
        out.bytes_mut()[i] = if f(
            sign_extend(
                read_le_u64(&lhs.bytes()[i * lb..(i + 1) * lb]),
                ty.bit_width,
            ),
            sign_extend(
                read_le_u64(&rhs.bytes()[i * lb..(i + 1) * lb]),
                ty.bit_width,
            ),
        ) {
            0xFF
        } else {
            0x00
        };
    }
    out
}

/// Float comparison. Result is bool<N> with 0xFF = true, 0x00 = false.
pub fn cmp_float(
    lhs: &Value,
    rhs: &Value,
    ty: TypeDescriptor,
    f: impl Fn(f64, f64) -> bool,
) -> Value {
    let lb = Value::lane_bytes(ty);
    let mut out = Value::zero(ty);
    for i in 0..ty.lanes as usize {
        out.bytes_mut()[i] = if f(
            read_f64_lane(lhs.as_slice(), i * lb, lb, ty.kind),
            read_f64_lane(rhs.as_slice(), i * lb, lb, ty.kind),
        ) {
            0xFF
        } else {
            0x00
        };
    }
    out
}

/// Produce bool<N> from a float unary predicate (FIsNan, FIsInf, FIsFinite).
/// Returns 0xFF per true lane, 0x00 per false lane.
fn bool_unary_float(src: &Value, ty: TypeDescriptor, f: impl Fn(f64) -> bool) -> Value {
    let lb = Value::lane_bytes(ty);
    let bool_ty = TypeDescriptor::bool_n(ty.lanes as u32);
    let mut out = Value::zero(bool_ty);
    for i in 0..ty.lanes as usize {
        out.bytes_mut()[i] = if f(read_f64_lane(src.as_slice(), i * lb, lb, ty.kind)) {
            0xFF
        } else {
            0x00
        };
    }
    out
}

pub fn cmp_uint_128(
    lhs: &Value,
    rhs: &Value,
    ty: TypeDescriptor,
    f: impl Fn(u128, u128) -> bool,
) -> Value {
    let mut out = Value::zero(ty);
    for i in 0..ty.lanes as usize {
        out.bytes_mut()[i] = if f(lhs.read_u128(i, ty), rhs.read_u128(i, ty)) {
            0xFF
        } else {
            0x00
        };
    }
    out
}

pub fn cmp_sint_128(
    lhs: &Value,
    rhs: &Value,
    ty: TypeDescriptor,
    f: impl Fn(i128, i128) -> bool,
) -> Value {
    let mut out = Value::zero(ty);
    for i in 0..ty.lanes as usize {
        out.bytes_mut()[i] = if f(lhs.read_i128(i, ty), rhs.read_i128(i, ty)) {
            0xFF
        } else {
            0x00
        };
    }
    out
}

// =============================================================================
// MARK: Reduction kernels
// =============================================================================

pub fn reduce_uint(src: &Value, ty: TypeDescriptor, f: impl Fn(u64, u64) -> u64, id: u64) -> Value {
    let lb = Value::lane_bytes(ty);
    let res = (0..ty.lanes as usize).fold(id, |acc, i| {
        f(acc, read_le_u64(&src.bytes()[i * lb..(i + 1) * lb]))
    });
    let mut out = Value::zero(ty);
    write_le_u64(out.as_slice_mut(), 0, lb, res);
    out
}

pub fn reduce_sint(src: &Value, ty: TypeDescriptor, f: impl Fn(i64, i64) -> i64, id: i64) -> Value {
    let lb = Value::lane_bytes(ty);
    let res = (0..ty.lanes as usize).fold(id, |acc, i| {
        f(
            acc,
            sign_extend(
                read_le_u64(&src.bytes()[i * lb..(i + 1) * lb]),
                ty.bit_width,
            ),
        )
    });
    let mut out = Value::zero(ty);
    write_le_u64(out.as_slice_mut(), 0, lb, res as u64);
    out
}

// =============================================================================
// MARK: Byte-level helpers
// =============================================================================

#[inline(always)]
fn read_le_u64(s: &[u8]) -> u64 {
    debug_assert!(s.len() <= 8);
    let mut buf = [0u8; 8];
    buf[..s.len()].copy_from_slice(s);
    u64::from_le_bytes(buf)
}

#[inline(always)]
fn write_le_u64(out: &mut [u8], off: usize, lb: usize, v: u64) {
    out[off..off + lb].copy_from_slice(&v.to_le_bytes()[..lb]);
}

#[inline(always)]
fn read_le_u128(s: &[u8]) -> u128 {
    debug_assert_eq!(s.len(), 16);
    u128::from_le_bytes(s.try_into().unwrap())
}

#[inline(always)]
fn write_le_u128(out: &mut [u8], off: usize, v: u128) {
    out[off..off + 16].copy_from_slice(&v.to_le_bytes());
}

#[inline(always)]
fn read_f64_lane(s: &[u8], off: usize, lb: usize, kind: TypeKind) -> f64 {
    match lb {
        8 => f64::from_bits(u64::from_le_bytes(s[off..off + 8].try_into().unwrap())),
        4 => f32::from_bits(u32::from_le_bytes(s[off..off + 4].try_into().unwrap())) as f64,
        2 => {
            let bits = u16::from_le_bytes(s[off..off + 2].try_into().unwrap());
            match kind {
                TypeKind::Float => half::f16::from_bits(bits).to_f64(),
                _ => half::bf16::from_bits(bits).to_f64(),
            }
        }
        _ => 0.0,
    }
}

#[inline(always)]
fn write_f64_lane(out: &mut [u8], off: usize, lb: usize, kind: TypeKind, v: f64) {
    match lb {
        8 => out[off..off + 8].copy_from_slice(&v.to_bits().to_le_bytes()),
        4 => out[off..off + 4].copy_from_slice(&(v as f32).to_bits().to_le_bytes()),
        2 => {
            let bits = match kind {
                TypeKind::Float => half::f16::from_f64(v).to_bits(),
                _ => half::bf16::from_f64(v).to_bits(),
            };
            out[off..off + 2].copy_from_slice(&bits.to_le_bytes());
        }
        _ => {}
    }
}

#[inline(always)]
fn sign_extend(v: u64, bit_width: u16) -> i64 {
    let shift = 64 - bit_width;
    ((v as i64) << shift) >> shift
}

impl Value {
    pub fn atomic_load(
        host_ptr: *mut u8,
        ty: TypeDescriptor,
        ord: Ordering,
    ) -> Result<Value, TrapCode> {
        use TypeKind::*;

        unsafe {
            match (ty.kind, ty.bit_width) {
                (Bool | Unsigned, 8) | (Signed, 8) => {
                    let v = (*(host_ptr as *const AtomicU8)).load(ord);
                    Ok(Value::splat_int(ty, v as i64))
                }
                (Unsigned, 16) | (Signed, 16) => {
                    let v = (*(host_ptr as *const AtomicU16)).load(ord);
                    Ok(Value::splat_int(ty, v as i64))
                }
                (Unsigned, 32) | (Signed, 32) => {
                    let v = (*(host_ptr as *const AtomicU32)).load(ord);
                    Ok(Value::splat_int(ty, v as i64))
                }
                #[cfg(target_has_atomic = "64")]
                (Unsigned, 64) | (Signed, 64) => {
                    let v = (*(host_ptr as *const AtomicU64)).load(ord);
                    Ok(Value::splat_int(ty, v as i64))
                }
                (Float, 32) => {
                    let bits = (*(host_ptr as *const AtomicU32)).load(ord);
                    Ok(Value::splat_float(ty, f32::from_bits(bits) as f64))
                }
                (Float, 64) => {
                    #[cfg(target_has_atomic = "64")]
                    {
                        let bits = (*(host_ptr as *const AtomicU64)).load(ord);
                        Ok(Value::splat_float(ty, f64::from_bits(bits)))
                    }
                    #[cfg(not(target_has_atomic = "64"))]
                    Err(TrapCode::InvalidAtomic)
                }
                (Float, 16) | (BFloat, 16) => {
                    let bits = (*(host_ptr as *const AtomicU16)).load(ord);
                    let f = match ty.kind {
                        TypeKind::BFloat => half::bf16::from_bits(bits).to_f64(),
                        _ => half::f16::from_bits(bits).to_f64(),
                    };
                    Ok(Value::splat_float(ty, f))
                }
                _ => Err(TrapCode::InvalidAtomic),
            }
        }
    }

    pub fn atomic_store(
        host_ptr: *mut u8,
        val: &Value,
        ty: TypeDescriptor,
        ord: Ordering,
    ) -> Result<(), TrapCode> {
        use TypeKind::*;
        unsafe {
            match (ty.kind, ty.bit_width) {
                (Bool | Unsigned, 8) | (Signed, 8) => {
                    (*(host_ptr as *const AtomicU8)).store(val.as_u64() as u8, ord);
                    Ok(())
                }
                (Unsigned, 16) | (Signed, 16) => {
                    (*(host_ptr as *const AtomicU16)).store(val.as_u64() as u16, ord);
                    Ok(())
                }
                (Unsigned, 32) | (Signed, 32) => {
                    (*(host_ptr as *const AtomicU32)).store(val.as_u64() as u32, ord);
                    Ok(())
                }
                #[cfg(target_has_atomic = "64")]
                (Unsigned, 64) | (Signed, 64) => {
                    (*(host_ptr as *const AtomicU64)).store(val.as_u64(), ord);
                    Ok(())
                }
                (Float, 32) => {
                    let bits = (val.read_f64(0, ty) as f32).to_bits();
                    (*(host_ptr as *const AtomicU32)).store(bits, ord);
                    Ok(())
                }
                (Float, 64) => {
                    #[cfg(target_has_atomic = "64")]
                    {
                        let bits = val.read_f64(0, ty).to_bits();
                        (*(host_ptr as *const AtomicU64)).store(bits, ord);
                        Ok(())
                    }
                    #[cfg(not(target_has_atomic = "64"))]
                    Err(TrapCode::InvalidAtomic)
                }
                (Float | BFloat, 16) => {
                    let bits = if ty.kind == BFloat {
                        half::bf16::from_f64(val.read_f64(0, ty)).to_bits()
                    } else {
                        half::f16::from_f64(val.read_f64(0, ty)).to_bits()
                    };
                    (*(host_ptr as *const AtomicU16)).store(bits, ord);
                    Ok(())
                }
                _ => Err(TrapCode::InvalidAtomic),
            }
        }
    }

    pub fn atomic_rmw(
        host_ptr: *mut u8,
        val: &Value,
        ty: TypeDescriptor,
        op: AtomicRmwOp,
        ord: Ordering,
    ) -> Result<Value, TrapCode> {
        use AtomicRmwOp::*;
        use TypeKind::*;

        macro_rules! do_rmw {
            ($atomic:ty, $width:ty) => {{
                let a = &*(host_ptr as *const $atomic);
                let v = val.as_u64() as $width;
                let old = match op {
                    Add => a.fetch_add(v, ord),
                    Sub => a.fetch_sub(v, ord),
                    And => a.fetch_and(v, ord),
                    Or => a.fetch_or(v, ord),
                    Xor => a.fetch_xor(v, ord),
                    Swap => a.swap(v, ord),
                };
                Ok(Value::splat_int(ty, old as i64))
            }};
        }

        macro_rules! float_rmw_cas {
            ($atomic:ty, $float:ty) => {{
                let a = &*(host_ptr as *const $atomic);

                if let Swap = op {
                    let new_bits = (<$float>::from(val.read_f64(0, ty) as $float)).to_bits();
                    let old_bits = a.swap(new_bits, ord);
                    return Ok(Value::splat_float(ty, <$float>::from_bits(old_bits) as f64));
                }

                loop {
                    let old_bits = a.load(Ordering::Relaxed);
                    let old_f = <$float>::from_bits(old_bits);
                    let rhs = val.read_f64(0, ty) as $float;

                    let new_f: $float = match op {
                        Add => old_f + rhs,
                        Sub => old_f - rhs,
                        And => <$float>::from_bits(old_bits & rhs.to_bits()),
                        Or => <$float>::from_bits(old_bits | rhs.to_bits()),
                        Xor => <$float>::from_bits(old_bits ^ rhs.to_bits()),
                        Swap => return Err(TrapCode::InvalidAtomic),
                    };

                    match a.compare_exchange_weak(old_bits, new_f.to_bits(), ord, Ordering::Relaxed)
                    {
                        Ok(_) => return Ok(Value::splat_float(ty, old_f as f64)),
                        Err(_) => continue,
                    }
                }
            }};
        }

        unsafe {
            match (ty.kind, ty.bit_width) {
                (Bool | Unsigned, 8) | (Signed, 8) => do_rmw!(AtomicU8, u8),
                (Unsigned, 16) | (Signed, 16) => do_rmw!(AtomicU16, u16),
                (Unsigned, 32) | (Signed, 32) => do_rmw!(AtomicU32, u32),
                #[cfg(target_has_atomic = "64")]
                (Unsigned, 64) | (Signed, 64) => do_rmw!(AtomicU64, u64),
                (Float, 32) => float_rmw_cas!(AtomicU32, f32),
                #[cfg(target_has_atomic = "64")]
                (Float, 64) => float_rmw_cas!(AtomicU64, f64),
                (Float | BFloat, 16) => {
                    let a = &*(host_ptr as *const AtomicU16);
                    let is_bf16 = ty.kind == BFloat;

                    let to_bits = |v: f64| -> u16 {
                        if is_bf16 {
                            half::bf16::from_f64(v).to_bits()
                        } else {
                            half::f16::from_f64(v).to_bits()
                        }
                    };
                    let from_bits = |b: u16| -> f64 {
                        if is_bf16 {
                            half::bf16::from_bits(b).to_f64()
                        } else {
                            half::f16::from_bits(b).to_f64()
                        }
                    };
                    let compute = |old_bits: u16, rhs: f64| -> Result<u16, TrapCode> {
                        let old_f = from_bits(old_bits);
                        let new_f = match op {
                            Add => old_f + rhs,
                            Sub => old_f - rhs,
                            And => from_bits(old_bits & to_bits(rhs)),
                            Or => from_bits(old_bits | to_bits(rhs)),
                            Xor => from_bits(old_bits ^ to_bits(rhs)),
                            Swap => return Err(TrapCode::InvalidAtomic),
                        };
                        Ok(to_bits(new_f))
                    };

                    let rhs = val.read_f64(0, ty);

                    // Swap bypasses the CAS loop.
                    if let Swap = op {
                        let old_bits = a.swap(to_bits(rhs), ord);
                        return Ok(Value::splat_float(ty, from_bits(old_bits)));
                    }

                    loop {
                        let old_bits = a.load(Ordering::Relaxed);
                        let new_bits = compute(old_bits, rhs)?;
                        match a.compare_exchange_weak(old_bits, new_bits, ord, Ordering::Relaxed) {
                            Ok(_) => return Ok(Value::splat_float(ty, from_bits(old_bits))),
                            Err(_) => continue,
                        }
                    }
                }
                _ => Err(TrapCode::InvalidAtomic),
            }
        }
    }

    pub fn atomic_cas(
        host_ptr: *mut u8,
        expected: &Value,
        desired: &Value,
        ty: TypeDescriptor,
        success: Ordering,
        failure: Ordering,
    ) -> Result<(Value, Value), TrapCode> {
        use TypeKind::*;
        let bool_ty = TypeDescriptor::BOOL;

        macro_rules! do_cas {
            ($atomic:ty, $width:ty) => {{
                let a = &*(host_ptr as *const $atomic);
                let exp = expected.as_u64() as $width;
                let des = desired.as_u64() as $width;
                let (old, ok) = match a.compare_exchange(exp, des, success, failure) {
                    Ok(v) => (v, true),
                    Err(v) => (v, false),
                };
                Ok((
                    Value::splat_int(ty, old as i64),
                    Value::splat_bool(bool_ty, ok),
                ))
            }};
        }

        unsafe {
            match (ty.kind, ty.bit_width) {
                (Bool | Unsigned, 8) | (Signed, 8) => do_cas!(AtomicU8, u8),
                (Unsigned, 16) | (Signed, 16) => do_cas!(AtomicU16, u16),
                (Unsigned, 32) | (Signed, 32) => do_cas!(AtomicU32, u32),
                #[cfg(target_has_atomic = "64")]
                (Unsigned, 64) | (Signed, 64) => do_cas!(AtomicU64, u64),
                (Float, 32) => {
                    let exp = (expected.read_f64(0, ty) as f32).to_bits();
                    let des = (desired.read_f64(0, ty) as f32).to_bits();
                    let a = &*(host_ptr as *const AtomicU32);
                    let (old_bits, ok) = match a.compare_exchange(exp, des, success, failure) {
                        Ok(v) => (v, true),
                        Err(v) => (v, false),
                    };
                    Ok((
                        Value::splat_float(ty, f32::from_bits(old_bits) as f64),
                        Value::splat_bool(bool_ty, ok),
                    ))
                }
                #[cfg(target_has_atomic = "64")]
                (Float, 64) => {
                    let exp = expected.read_f64(0, ty).to_bits();
                    let des = desired.read_f64(0, ty).to_bits();
                    let a = &*(host_ptr as *const AtomicU64);
                    let (old_bits, ok) = match a.compare_exchange(exp, des, success, failure) {
                        Ok(v) => (v, true),
                        Err(v) => (v, false),
                    };
                    Ok((
                        Value::splat_float(ty, f64::from_bits(old_bits)),
                        Value::splat_bool(bool_ty, ok),
                    ))
                }
                (Float | BFloat, 16) => {
                    let is_bf16 = ty.kind == BFloat;
                    let to_bits = |v: f64| -> u16 {
                        if is_bf16 {
                            half::bf16::from_f64(v).to_bits()
                        } else {
                            half::f16::from_f64(v).to_bits()
                        }
                    };
                    let from_bits = |b: u16| -> f64 {
                        if is_bf16 {
                            half::bf16::from_bits(b).to_f64()
                        } else {
                            half::f16::from_bits(b).to_f64()
                        }
                    };
                    let exp = to_bits(expected.read_f64(0, ty));
                    let des = to_bits(desired.read_f64(0, ty));
                    let a = &*(host_ptr as *const AtomicU16);
                    let (old_bits, ok) = match a.compare_exchange(exp, des, success, failure) {
                        Ok(v) => (v, true),
                        Err(v) => (v, false),
                    };
                    Ok((
                        Value::splat_float(ty, from_bits(old_bits)),
                        Value::splat_bool(bool_ty, ok),
                    ))
                }
                _ => Err(TrapCode::InvalidAtomic),
            }
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
#[repr(u8)]
pub enum AtomicRmwOp {
    Add,
    Sub,
    And,
    Or,
    Xor,
    Swap,
}

// Marker trait for integer types that can be used with [`Value::splat_int`].
/// Implemented for all primitive integer types via `as i128` widening.
pub trait SplatInt: Copy + sealed::Sealed {
    fn to_i128(self) -> i128;
}

mod sealed {
    pub trait Sealed {}
}

macro_rules! impl_splat_int {
    ($($t:ty),*) => {
        $(
            impl sealed::Sealed for $t {}
            impl SplatInt for $t {
                #[inline(always)]
                fn to_i128(self) -> i128 { self as i128 }
            }
        )*
    }
}
impl_splat_int!(
    i8, i16, i32, i64, i128, u8, u16, u32, u64, u128, isize, usize
);
