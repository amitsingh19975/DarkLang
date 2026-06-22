use dark_lang_adt::new_arena_key;
use dark_lang_common::define_index;

// IR-graph nodes live in generational `Arena`s (insert/remove/reuse for the
// rewriter). Their handles carry a generation, so a stale id after a removal
// resolves to nothing instead of aliasing a reused slot.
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

// Append-only interned tables (never deleted) keep the dense `Index` model.
define_index!(FunctionId {});
define_index!(FuncId {});
define_index!(AggregateId {});
define_index!(TypeId {});
define_index!(AttrId {});
define_index!(VmFunctionIndex {});
