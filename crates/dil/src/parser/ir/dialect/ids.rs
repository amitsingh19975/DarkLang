#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[repr(C)]
pub struct DialectPayload(u64);

impl DialectPayload {
    pub const INVALID: DialectPayload = DialectPayload(u64::MAX);

    pub fn new() -> Self {
        Self(0)
    }

    pub fn is_valid(&self) -> bool {
        self.0 != u64::MAX
    }

    pub fn from_i32s(a: i32, b: i32) -> Self {
        Self(u64::from_ne_bytes(
            [a.to_ne_bytes(), b.to_ne_bytes()]
                .concat()
                .try_into()
                .expect("two i32 values occupy eight bytes"),
        ))
    }

    pub fn to_i32s(self) -> (i32, i32) {
        let bytes = self.0.to_ne_bytes();
        (
            i32::from_ne_bytes(bytes[..4].try_into().unwrap()),
            i32::from_ne_bytes(bytes[4..].try_into().unwrap()),
        )
    }

    pub fn from_u32s(a: u32, b: u32) -> Self {
        Self(u64::from_ne_bytes(
            [a.to_ne_bytes(), b.to_ne_bytes()]
                .concat()
                .try_into()
                .expect("two u32 values occupy eight bytes"),
        ))
    }

    pub fn to_u32s(self) -> (u32, u32) {
        let bytes = self.0.to_ne_bytes();
        (
            u32::from_ne_bytes(bytes[..4].try_into().unwrap()),
            u32::from_ne_bytes(bytes[4..].try_into().unwrap()),
        )
    }

    /// The raw 8-byte payload.
    pub fn bits(self) -> u64 {
        self.0
    }

    /// Wrap a raw 8-byte payload.
    pub fn from_bits(bits: u64) -> Self {
        Self(bits)
    }
}
