//! `check-accesses`: before each `ptr.load` and `ptr.store`, a call of `@dark_check(address, bytes, write)` that asks the runtime whether the access is
//! to memory the program has (see [`CHECK`]), and answers the address to use: the same, or, for an access it refuses, a scratch buffer of its own, so
//! that a store that is wrong writes nowhere that matters (the code goes on: it cannot be stopped from there) and a load reads zeros. It is for the code the JIT builds when memory checking is on, where the interpreter's own check
//! (`vm::heap::check_access`) does not run:
//!
//! ```text
//! %v = ptr.load %p : i64                 %n = arith.constant 8 : i64
//!                                  =>    %w = arith.constant 0 : i64
//!                                        %q = func.call @dark_check(%p, %n, %w) : (ptr, i64, i64) -> ptr
//!                                        %v = ptr.load %q : i64
//! ```
//!
//! The program must declare `func.func private @dark_check(ptr, i64, i64) -> ptr` (the JIT's front end adds it). Accesses of a `memref` are not
//! checked: MLIR builds them from the buffer, and no address of theirs is at hand.

use crate::parser::{
    ir::{attr::AttrValue, ids::OpId, loc::TokenSpanIndex, types::Type},
    rewrite::{GreedyConfig, OpSpec, PatternPass, PatternSet},
};
use smallvec::smallvec;

/// The function the accesses are asked of.
pub const CHECK: &str = "dark_check";

/// The attribute that says a load or store has its check.
const DONE: &str = "checked";

pub fn check_accesses() -> PatternPass {
    let mut set = PatternSet::new();
    for name in ["ptr.load", "ptr.store"] {
        set.on(name).named("check-access").run(move |rw, op: OpId| {
            if rw.m().attr(op, DONE).is_some() {
                return None;
            }
            let write = name == "ptr.store";
            let operands: Vec<_> = rw.module().op(op).operands.iter().map(|o| o.value).collect();
            // the address is the first operand of a load, the second of a store (after the value)
            let (address, value_ty) = if write {
                (*operands.get(1)?, rw.module().value(*operands.first()?).ty)
            } else {
                (*operands.first()?, rw.module().value(*rw.results(op).first()?).ty)
            };
            let bytes = crate::vm::memory::size_of(rw.module(), rw.ctx(), value_ty).ok()? as i128;
            let i64t = rw.ctx().intern_type(Type::Integer(64));
            let constant = |rw: &mut crate::parser::rewrite::Rewriter<'_, '_>, n: i128| {
                let id = rw.module().intern_int(n);
                let inner = rw.ctx().intern_attr(AttrValue::Int(id, TokenSpanIndex::INVALID));
                let attr = rw.ctx().intern_attr(AttrValue::Typed { value: inner, ty: i64t, span: TokenSpanIndex::INVALID });
                rw.constant(op, attr, i64t)
            };
            let len = constant(rw, bytes);
            let flag = constant(rw, i128::from(write));
            let callee = rw.module().intern_ident(CHECK);
            let sym = rw.ctx().intern_attr(AttrValue::SymbolRef(smallvec![callee], TokenSpanIndex::INVALID));
            let ptr = rw.module().value(address).ty;
            let call = rw.create_before(op, OpSpec::new("func.call").operands(&[address, len, flag]).result(ptr).attr("callee", sym));
            // it stands where the access was written, so a report points at it
            rw.editor.copy_name_span(call, op);
            let checked = rw.results(call)[0];
            let unit = rw.ctx().intern_attr(AttrValue::Unit(TokenSpanIndex::INVALID));
            let slot = usize::from(write);
            rw.modify(op, |m| {
                m.set_operand(slot, checked);
                m.set_attr(DONE, unit);
            });
            Some(())
        });
    }
    PatternPass::new("check-accesses", set).with_config(GreedyConfig { reseed: false, erase_trivially_dead: false, ..GreedyConfig::default() })
}
