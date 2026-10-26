//! Read-only helpers that make a pattern's conditions one line each.
//!
//! All of them take `Option` returns so a pattern can use `?`: a failed condition is "no match".

use crate::parser::ir::{
    ids::{OpId, ValueId},
    module::Module,
};
use crate::parser::rewrite::use_index::UseIndex;

pub struct Matchers<'a> {
    pub(crate) module: &'a Module,
    pub(crate) uses: &'a UseIndex,
}

impl<'a> Matchers<'a> {
    /// The op that defines `v`, if `v` is a result (not a block argument).
    pub fn defining_op(&self, _v: ValueId) -> Option<OpId> {
        todo!("Value.def is ValueDef::OpResult {{ op }}")
    }

    /// `v` is defined by an op named `name`.
    pub fn defined_by(&self, v: ValueId, name: &str) -> Option<OpId> {
        let op = self.defining_op(v)?;
        (self.module.get_string(self.module.op(op).name) == name).then_some(op)
    }

    /// The value of an integer constant (`arith.constant`, or any op with the `IS_CONST` flag
    /// that carries an integer `value`).
    pub fn const_integer(&self, _v: ValueId) -> Option<&'a rug::Integer> {
        todo!("through the dialect's `constant_value` hook once constant folding exists; until then match arith.constant's `value` attribute")
    }

    pub fn const_int(&self, v: ValueId) -> Option<i128> {
        self.const_integer(v)?.to_i128()
    }

    pub fn const_float(&self, _v: ValueId) -> Option<f64> {
        todo!()
    }

    pub fn has_one_use(&self, v: ValueId) -> bool {
        self.uses.uses_of(v).len() == 1
    }

    /// Whether operand `index` of `op` is a constant (for `Pattern::filter`, which has no
    /// `Matchers`: build one with `Matchers::of(module)` there, constants do not need the index).
    pub fn operand_is_const(&self, _op: OpId, _index: usize) -> bool {
        todo!()
    }
}
