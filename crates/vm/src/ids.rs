use dark_lang_common::define_index;

define_index!(AllocId {});
define_index!(DataId {});
define_index!(StaticId {});
define_index!(LabelId {});
define_index!(RegId {
    const ZERO = 0;
});
/// Index into the canonical TypeStore (maps to a TypeDescriptor).
define_index!(TypeId {});
/// Index into FunctionStore.
define_index!(FunctionId {});
