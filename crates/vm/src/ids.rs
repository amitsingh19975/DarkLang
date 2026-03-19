use dark_lang_common::{define_index, index::Index};

define_index!(AllocId {});
define_index!(DataId {});
define_index!(StaticId {});
define_index!(LabelId {});
define_index!(RegId {
    const ZERO = 0;
});
/// Index into the canonical TypeStore (maps to a TypeDescriptor).
define_index!(TypeId {
    const ZERO_REG = -3;
    const HOLE = -2;
    const VOID = 0;
    const OPAQUE_PTR = 1;
    const BOOL = 2;
    const CHAR = 3;
    const I8 = 4;
    const I16 = 5;
    const I32 = 6;
    const I64 = 7;
    const I128 = 8;
    const U8 = 9;
    const U16 = 10;
    const U32 = 11;
    const U64 = 12;
    const U128 = 13;
    const BF16 = 14;
    const F16 = 15;
    const F32 = 16;
    const F64 = 17;
    const USIZE = 18;
    const ISIZE = 19;
});

/// Index into FunctionStore.
define_index!(FunctionId {});

impl TypeId {
    pub fn is_hole(&self) -> bool {
        self.value() == -2
    }
}
