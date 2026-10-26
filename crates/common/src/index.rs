pub type IndexType = i32;

/// Converts a position to an [`IndexType`], failing loudly instead of wrapping into
/// a negative (invalid) id when an arena or store outgrows 32-bit indices.
#[inline]
#[track_caller]
pub fn checked_index(n: usize) -> IndexType {
    match IndexType::try_from(n) {
        Ok(v) => v,
        Err(_) => index_overflow(n),
    }
}

#[cold]
#[track_caller]
fn index_overflow(n: usize) -> ! {
    panic!(
        "module too large: {n} entries exceed the {} entry limit of 32-bit indices",
        IndexType::MAX
    )
}

pub trait Index: std::fmt::Debug + PartialEq + Eq + Clone + Default {
    const INVALID: Self;

    fn is_valid(&self) -> bool {
        self.value() != Self::INVALID.value()
    }

    fn as_unsigned(&self) -> u32 {
        assert!(self.is_valid());
        return self.value() as u32;
    }

    fn value(&self) -> IndexType;

    fn from_raw(value: IndexType) -> Self;

    fn index(&self) -> usize {
        self.value() as usize
    }
}

#[macro_export]
macro_rules! define_index {
    (
        $(#[$meta:meta])*
        $name:ident {
            $(const $const_name:ident = $const_val:expr;)*
        }
    ) => {
        $(#[$meta])*
        #[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
        pub struct $name($crate::index::IndexType);
        impl $crate::index::Index for $name {
            const INVALID: Self = $name::new(-1);
            fn value(&self) -> $crate::index::IndexType { self.0 }
            fn from_raw(value: $crate::index::IndexType) -> Self { Self::new(value) }
        }

        impl $name {
            pub const INVALID: $name = $name::new(-1);
            $(pub const $const_name: $name = $name::new($const_val);)*
            pub const fn new(id: $crate::index::IndexType) -> Self { Self(id) }
        }

        impl std::fmt::Display for $name {
            fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                use $crate::index::Index;
                let type_name = stringify!($name)
                    .trim_end_matches("Index")
                    .trim_end_matches("Id")
                    .to_ascii_lowercase();
                if self.is_valid() {
                    write!(f, "{}({})", type_name, self.value())
                } else {
                    write!(f, "{}(<invalid>)", type_name)
                }
            }
        }
        impl Default for $name {
            fn default() -> Self { Self::INVALID }
        }
    };
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn checked_index_accepts_in_range() {
        assert_eq!(checked_index(0), 0);
        assert_eq!(checked_index(IndexType::MAX as usize), IndexType::MAX);
    }

    #[test]
    #[should_panic(expected = "module too large")]
    fn checked_index_rejects_overflow() {
        checked_index(IndexType::MAX as usize + 1);
    }
}
