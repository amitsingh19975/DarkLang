//! The attribute keys everyone uses, interned once per module.
//!
//! Reading `value` off a constant or `function_type` off a function means turning the key's text
//! into a [`StringLiteralId`]; a pass does it for every op it looks at, and each is a hash and a
//! table lookup in the shared string store. The keys below are looked up when the module is made
//! and kept in `Module::keys`, so the hot paths read a field, and `Module::attr_key` answers any
//! other spelling the old way. The list is what MLIR's builtin and standard dialects put on ops,
//! plus the keys this crate's dialects use.

use dark_lang_common::value_store::StringLiteralId;

macro_rules! keys {
    ($($field:ident = $text:literal,)*) => {
        /// Interned attribute keys; see the module docs.
        #[derive(Debug, Clone, Copy)]
        pub struct Keys {
            $(pub $field: StringLiteralId,)*
        }

        impl Keys {
            pub(super) fn intern(mut intern: impl FnMut(&str) -> StringLiteralId) -> Self {
                Keys { $($field: intern($text),)* }
            }

            /// The key spelled `text`, if it is one of the known ones. A `match` on a string
            /// compares lengths and bytes: no hashing, no shared table.
            pub fn get(&self, text: &str) -> Option<StringLiteralId> {
                match text {
                    $($text => Some(self.$field),)*
                    _ => None,
                }
            }

            /// The spellings, for tests and docs.
            pub const NAMES: &'static [&'static str] = &[$($text,)*];
        }
    };
}

keys! {
    // symbols and functions (MLIR builtin / func)
    sym_name = "sym_name",
    sym_visibility = "sym_visibility",
    function_type = "function_type",
    arg_attrs = "arg_attrs",
    res_attrs = "res_attrs",
    callee = "callee",
    generics = "generics",
    // what the ownership and allocator checks read off every function and call
    semantics = "semantics",
    env_drop = "env_drop",
    loans = "loans",
    global_name = "global_name",
    constant = "constant",
    coro_resume = "coro.resume",
    vtable_trait = "vtable_trait",
    // constants and comparisons (arith)
    value = "value",
    predicate = "predicate",
    fastmath = "fastmath",
    overflow_flags = "overflowFlags",
    // memory access (memref / ptr / llvm)
    elem = "elem",
    alignment = "alignment",
    volatile = "volatile",
    nontemporal = "nontemporal",
    ordering = "ordering",
    syncscope = "syncscope",
    inbounds = "inbounds",
    // shapes and strides (memref / tensor / vector)
    static_offsets = "static_offsets",
    static_sizes = "static_sizes",
    static_strides = "static_strides",
    permutation_map = "permutation_map",
    // regions and segments
    operand_segment_sizes = "operandSegmentSizes",
    result_segment_sizes = "resultSegmentSizes",
    // loops and affine
    lower_bound = "lower_bound",
    upper_bound = "upper_bound",
    step = "step",
    map = "map",
    // control flow
    case_values = "case_values",
    // function attributes
    noinline = "noinline",
    alwaysinline = "alwaysinline",
    inline = "inline",
    cold = "cold",
    nounwind = "nounwind",
    noreturn = "noreturn",
    pure = "pure",
    readonly = "readonly",
    memory = "memory",
    runtime = "runtime",
    passthrough = "passthrough",
    invariant = "invariant",
    // aggregates and generics
    field = "field",
    ty = "type",
    name = "name",
    constraint = "constraint",
    arms = "arms",
    bindings = "bindings",
    // targets and asm
    target = "target",
    arch = "arch",
    mnemonic = "mnemonic",
    inputs = "inputs",
    outputs = "outputs",
    clobbers = "clobbers",
    exact_clobbers = "exact_clobbers",
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `cargo test --release -p dark-lang-dil keys_are_faster -- --ignored --nocapture`
    #[test]
    #[ignore]
    fn keys_are_faster_than_interning() {
        let c = crate::testing::convert::run("");
        let m = &c.module;
        let rounds = 20_000_000u32;
        let time = |f: &dyn Fn(&str) -> StringLiteralId| {
            let start = std::time::Instant::now();
            for i in 0..rounds {
                let key = ["value", "predicate", "callee", "function_type"][(i % 4) as usize];
                std::hint::black_box(f(std::hint::black_box(key)));
            }
            start.elapsed()
        };
        let (known, hashed) = (time(&|k| m.attr_key(k)), time(&|k| m.intern_string(k)));
        eprintln!("{rounds} lookups: known keys {known:?}, interning {hashed:?}");
        assert!(known < hashed);
    }

    #[test]
    fn every_name_is_distinct() {
        let mut names = Keys::NAMES.to_vec();
        names.sort_unstable();
        let total = names.len();
        names.dedup();
        assert_eq!(names.len(), total, "a key is listed twice");
    }
}
