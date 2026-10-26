use dark_lang_adt::new_arena_key;
use dark_lang_common::define_index;

new_arena_key!(
    /// Handle into `IrModule::ops`.
    pub struct OpId;
);
new_arena_key!(
    /// Handle into `IrModule::regions`.
    pub struct RegionId;
);
new_arena_key!(
    /// Handle into `IrModule::blocks`.
    pub struct BlockId;
);
new_arena_key!(
    /// Handle into `IrModule::values`.
    pub struct ValueId;
);

define_index!(FuncId {});
define_index!(AggregateId {});
define_index!(TypeId {
    const PENDING = 0;
    const POISON = 1;
});
define_index!(AttrId {});
define_index!(VmFunctionIndex {});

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
