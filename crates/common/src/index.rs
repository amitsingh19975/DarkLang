pub type IndexType = i32;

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
