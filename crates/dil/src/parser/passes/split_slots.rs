//! `split-slots`: a stack slot of a struct that is only used a field at a time is a slot for each field.
//!
//! ```text
//! %s = memref.alloca() : memref<struct<a: i32, b: f32>>          %a = memref.alloca() : memref<i32>
//! %x = memref.field %s, a      memref.store %v, %x[]       =>    memref.store %v, %a[]
//! %y = memref.field %s, b      %w = memref.load %y[]             %b = memref.alloca() : memref<f32>   …
//! ```
//!
//! Each field slot is a one element slot of a scalar, which `mem2reg` then keeps in a register: the struct costs no memory
//! at all. A struct whose slot is also read or written whole, copied or passed on is left as it is. A union slot that is
//! only used through one field is a slot of that field (the fields of one type share nothing else); one used through
//! several is left, as the same bytes are read as more than one type.

use ahash::AHashMap;

use crate::parser::{
    ir::{
        attr::AttrValue,
        ids::{AttrId, OpId, ValueId},
        types::{AggKind, Type},
    },
    rewrite::{GreedyConfig, OpSpec, PatternPass, PatternSet},
};

pub fn split_slots() -> PatternPass {
    let mut set = PatternSet::new();
    set.on("memref.alloca").named("split-slot").run(|rw, op| {
        let [slot] = rw.results(op)[..] else {
            return None;
        };
        let slot_ty = rw.module().value(slot).ty;
        let Some(Type::Memref { elem, dims, .. }) = rw.ctx().get_type(slot_ty.base()).cloned()
        else {
            return None;
        };
        if !dims.is_empty() || !rw.module().op(op).operands.is_empty() {
            return None;
        }
        let Some(Type::Aggregate { kind, fields, .. }) = rw.ctx().get_type(elem.base()).cloned()
        else {
            return None;
        };
        // every use is a view of one field
        let users = rw.user_ops(slot);
        if users.is_empty() {
            return None;
        }
        let mut views: Vec<(OpId, String)> = Vec::new();
        for &u in &users {
            if rw.m().name(u) != "memref.field" || rw.m().operand(u, 0) != Some(slot) {
                return None;
            }
            let name = match rw.m().attr(u, "field")? {
                AttrValue::Str(id, _) => rw.module().get_string(*id).to_owned(),
                _ => return None,
            };
            views.push((u, name));
        }
        let mut used: Vec<String> = Vec::new();
        for (_, name) in &views {
            if !used.contains(name) {
                used.push(name.clone());
            }
        }
        // a union read as more than one field is the same bytes as more than one type
        if kind == AggKind::Union && used.len() > 1 {
            return None;
        }
        let mut made: AHashMap<String, ValueId> = AHashMap::new();
        for name in &used {
            let id = rw.module().intern_string(name);
            let field = fields.iter().find(|f| f.name == id)?;
            let ty = rw.ctx().intern_type(Type::Memref {
                elem: field.ty,
                dims: Default::default(),
                attrs: AttrId::INVALID,
            });
            let alloca = rw.create_before(op, OpSpec::new("memref.alloca").result(ty));
            made.insert(name.clone(), rw.results(alloca)[0]);
        }
        for (view, name) in views {
            let to = *made.get(&name)?;
            let result = rw.results(view)[0];
            rw.replace_all_uses(result, to);
            rw.erase(view)?;
        }
        rw.erase(op)
    });
    PatternPass::new("split-slots", set).with_config(GreedyConfig {
        reseed: false,
        ..GreedyConfig::default()
    })
}
