//! IR for the `ptr` ops.

use dark_lang_diagnostics::errors::diganostic_error::{NotLoadable, OperandTypeMismatch, TypeMismatch, UnexpectedOperandCount};

use crate::parser::{
    convert::dialect::{ConvertResult, IrConverter, OpConv},
    cst::node::NodeKind,
    dialects::shaped::{op_uses, uses_of},
    ir::{
        ids::TypeId,
        types::{Dim, Type},
    },
};

use super::PtrDialect;

/// A type an address can lead to: anything with a size, so not a function type, and not a type that
/// is not resolved.
pub(super) fn sized(ty: Option<&Type>) -> bool {
    !matches!(ty, Some(Type::Func(_) | Type::Pending | Type::Poison))
}

impl IrConverter for PtrDialect {
    fn convert_op(&self, cx: &mut OpConv<'_, '_>, name: &str) -> ConvertResult {
        if !super::OPS.contains(&name) {
            return ConvertResult::Skip;
        }
        let ptr = cx.intern_type(Type::Ptr);
        let index = cx.intern_type(Type::Index);
        let at = cx.at();
        if let Some(dict) = cx.find(NodeKind::AttrDict) {
            cx.attrs_from(dict);
        }

        // the operands, each with the type it must have; a wrong count is one error
        let uses = match cx.find(NodeKind::OperandList) {
            Some(list) => uses_of(cx, list),
            None => op_uses(cx),
        };
        let elem = cx.colon_type();
        let accessed = |cx: &mut OpConv, ty: Option<TypeId>| -> Option<TypeId> {
            let ty = ty?;
            if !sized(cx.type_of(ty).as_ref()) {
                let (at, shown) = (cx.at(), cx.type_string(ty));
                cx.error(at, NotLoadable::diag(&shown));
            }
            Some(ty)
        };
        let want = |cx: &mut OpConv, n: usize| {
            if uses.len() != n {
                cx.error(at, UnexpectedOperandCount::diag(name, &n.to_string(), uses.len()));
                false
            } else {
                true
            }
        };
        match name {
            "ptr.null" => {
                want(cx, 0);
                cx.results(&[ptr]);
            }
            "ptr.load" => {
                let ty = accessed(cx, elem);
                if want(cx, 1) {
                    cx.operand(uses[0], Some(ptr));
                }
                cx.results(&[ty.unwrap_or(TypeId::POISON)]);
            }
            "ptr.store" => {
                let ty = accessed(cx, elem);
                if want(cx, 2) {
                    cx.operand(uses[0], ty);
                    cx.operand(uses[1], Some(ptr));
                }
                cx.results(&[]);
            }
            "ptr.offset" => {
                let ty = accessed(cx, elem);
                if let Some(ty) = ty {
                    let attr = cx.type_attr(ty);
                    cx.set_attr("elem", attr);
                }
                if want(cx, 2) {
                    cx.operand(uses[0], Some(ptr));
                    cx.operand(uses[1], Some(index));
                }
                cx.results(&[ptr]);
            }
            "ptr.alloca" | "ptr.alloc" => {
                let ty = accessed(cx, elem);
                if let Some(ty) = ty {
                    let attr = cx.type_attr(ty);
                    cx.set_attr("elem", attr);
                }
                // the count is optional: one value
                if uses.len() > 1 {
                    cx.error(at, UnexpectedOperandCount::diag(name, "0 or 1", uses.len()));
                }
                if let Some(&count) = uses.first() {
                    cx.operand(count, Some(index));
                }
                cx.results(&[ptr]);
            }
            "ptr.free" => {
                if want(cx, 1) {
                    cx.operand(uses[0], Some(ptr));
                }
                cx.results(&[]);
            }
            // casts: `ptr to <integer>`, `<integer> to ptr`, and the bridges to `memref`
            _ => {
                let Some(sign) = cx.find(NodeKind::CastTypeSig) else { return ConvertResult::Success };
                let tys: Vec<TypeId> = cx.children(sign).into_iter().map(|n| cx.ty(n)).collect();
                let [src, dst] = tys.as_slice() else { return ConvertResult::Success };
                let (src, dst) = (*src, *dst);
                let int = |cx: &OpConv, ty| matches!(cx.type_of(ty), Some(Type::Integer(_) | Type::Index));
                let memref = |cx: &OpConv, ty| matches!(cx.type_of(ty), Some(Type::Memref { .. }));
                let is_ptr = |cx: &OpConv, ty| matches!(cx.type_of(ty), Some(Type::Ptr));
                // what each side must be, and how it is said
                let (from_ok, to_ok, from_word, to_word) = match name {
                    "ptr.to_int" => (is_ptr(cx, src), int(cx, dst), "ptr", "an integer type"),
                    "ptr.from_int" => (int(cx, src), is_ptr(cx, dst), "an integer type", "ptr"),
                    "ptr.from_memref" => (memref(cx, src), is_ptr(cx, dst), "a memref", "ptr"),
                    _ => (is_ptr(cx, src), memref(cx, dst), "ptr", "a memref"),
                };
                if name == "ptr.to_memref" {
                    // the address, then one index per dynamic dimension
                    let dynamic = match cx.type_of(dst) {
                        Some(Type::Memref { dims, .. }) => dims.iter().filter(|d| matches!(d, Dim::Dynamic)).count(),
                        _ => 0,
                    };
                    if uses.len() != 1 + dynamic {
                        cx.error(at, UnexpectedOperandCount::diag(name, &format!("{} (the address and one index per `?`)", 1 + dynamic), uses.len()));
                    } else {
                        cx.operand(uses[0], Some(src));
                        for &u in &uses[1..] {
                            cx.operand(u, Some(index));
                        }
                    }
                } else if want(cx, 1) {
                    cx.operand(uses[0], Some(src));
                }
                if !from_ok {
                    let (at, found) = (cx.at(), cx.type_string(src));
                    cx.error(at, OperandTypeMismatch::diag("the operand", name, from_word, &found));
                }
                if !to_ok {
                    let (at, found) = (cx.at(), cx.type_string(dst));
                    cx.error(at, TypeMismatch::diag("the result", name, &found, to_word));
                }
                cx.results(&[dst]);
            }
        }
        ConvertResult::Success
    }
}
