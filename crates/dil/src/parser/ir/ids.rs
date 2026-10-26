use dark_lang_adt::new_arena_key;
use dark_lang_common::define_index;

define_index!(TypeId {
    const PENDING = 0;
    const POISON = 1;
});

impl TypeId {
    /// The sign bit marks a `!const`-qualified type. `!const` is a transparent
    /// comptime qualifier, so it rides on the base type's id rather than
    /// interning a distinct `Type`; [`Self::base`] recovers the underlying id.
    /// The pool never sees a const id — [`Context::get_type`] strips it first.
    const CONST_BIT: i32 = i32::MIN;

    /// This id with the `const` qualifier set. Idempotent (`const(const(x))`
    /// interns as `const(x)`); `INVALID` is left untouched.
    pub const fn with_const(self) -> Self {
        if self.0 == Self::INVALID.0 {
            return self;
        }
        Self(self.0 | Self::CONST_BIT)
    }

    /// Whether this id carries the `const` qualifier. `INVALID` is never const.
    pub const fn is_const(self) -> bool {
        self.0 < 0 && self.0 != Self::INVALID.0
    }

    /// The underlying (non-const) type id — the pool index.
    pub const fn base(self) -> Self {
        if self.0 == Self::INVALID.0 {
            return self;
        }
        Self(self.0 & !Self::CONST_BIT)
    }
}

define_index!(AttrId {});

// Handle to one asm instruction's operand list in `Module::asm_operands`.
define_index!(AsmOperandsId {});

// Handle to an uniqued byte blob in `Context::blobs`.
define_index!(BlobId {});

new_arena_key!(
    /// Handle into `Module::ops`.
    pub struct OpId;
);
new_arena_key!(
    /// Handle into `Module::regions`.
    pub struct RegionId;
);
new_arena_key!(
    /// Handle into `Module::blocks`.
    pub struct BlockId;
);
new_arena_key!(
    /// Handle into `Module::values`.
    pub struct ValueId;
);

new_arena_key!(
    /// Handle into `Module::values`.
    pub struct FuncId;
);
