//! Attributes a front end gives every op of an IR section that takes them and doesn't write its own: what its build says
//! (fast-math flags), or what the section's header spreads.

use crate::parser::ir::{attr::AttrValue, ids::OpId, walk::ops_under};

use super::{Attr, Builder};

/// The attributes that can be given by default.
pub const DEFAULTABLE: [&str; 5] = ["fastmath", "overflowFlags", "alignment", "nontemporal", "volatile_"];

/// Whether the op `name` takes `attr`. `math.isnan` and its like take no fast-math flags: they look for the very values
/// the flags say there are none of.
fn takes(name: &str, attr: &str) -> bool {
    let memory = matches!(name, "llvm.load" | "llvm.store" | "memref.load" | "memref.store");
    match attr {
        "fastmath" => match name.split_once('.') {
            Some(("arith", op)) => matches!(
                op,
                "addf" | "subf" | "mulf" | "divf" | "remf" | "negf" | "cmpf" | "maximumf" | "minimumf" | "maxnumf" | "minnumf"
            ),
            Some(("math", op)) => !matches!(
                op,
                "absi" | "ipowi" | "ctlz" | "cttz" | "ctpop" | "bswap" | "isnan" | "isinf" | "isfinite" | "isnormal"
            ),
            _ => false,
        },
        "overflowFlags" => matches!(name, "arith.addi" | "arith.subi" | "arith.muli" | "arith.shli" | "arith.trunci"),
        "alignment" | "nontemporal" => memory,
        "volatile_" => matches!(name, "llvm.load" | "llvm.store"),
        _ => false,
    }
}

impl Builder {
    /// Gives each of `attrs` to the ops under the last op of the current block (an IR section just made) that take it and
    /// have none of that name.
    #[track_caller]
    pub fn default_attrs(&mut self, attrs: &[(&str, Attr)]) {
        let section = self.module.block(self.block).tail;
        if attrs.is_empty() || !section.is_valid() {
            return;
        }
        let inside: Vec<OpId> = ops_under(&self.module, section);
        for (name, attr) in attrs {
            let key = self.attr_key_id(name);
            let value = self.attr_id(attr, std::panic::Location::caller());
            for &op in &inside {
                if !takes(self.module.get_string(self.module.op(op).name), name) {
                    continue;
                }
                let written = matches!(
                    self.ctx.get_attr(self.module.op(op).attrs),
                    Some(AttrValue::Dict(items, _)) if items.iter().any(|(k, _)| *k == key)
                );
                if !written {
                    self.set_attrs_batch(op, &[(key, value)]);
                }
            }
        }
    }
}
