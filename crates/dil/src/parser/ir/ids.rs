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
define_index!(TypeId {});
define_index!(AttrId {});
define_index!(VmFunctionIndex {});
