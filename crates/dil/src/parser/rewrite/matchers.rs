//! Read-only helpers that make a pattern's conditions one line each.
//!
//! Everything returns an `Option` or a `bool`, so inside a pattern `?` is "no match".

use dark_lang_common::value_store::Real;
use rug::Integer;
use smallvec::SmallVec;

use crate::parser::{
    ir::{
        attr::AttrValue,
        context::Context,
        flags::OpFlags,
        ids::{OpId, ValueId},
        module::Module,
        value::ValueDef,
    },
    pass::UseIndex,
};

pub struct Matchers<'a> {
    pub(crate) module: &'a Module,
    pub(crate) ctx: &'a Context,
    /// Present while rewriting (it knows the uses); absent in a `Pattern::filter`.
    pub(crate) uses: Option<&'a UseIndex>,
}

impl<'a> Matchers<'a> {
    pub fn new(module: &'a Module, ctx: &'a Context) -> Self {
        Matchers {
            module,
            ctx,
            uses: None,
        }
    }

    pub fn with_uses(mut self, uses: &'a UseIndex) -> Self {
        self.uses = Some(uses);
        self
    }

    pub fn module(&self) -> &'a Module {
        self.module
    }

    /// The op's name, `"arith.addi"`.
    pub fn name(&self, op: OpId) -> &'static str {
        self.module.get_string(self.module.op(op).name)
    }

    /// The operands of `op` as a fixed-size array, or `None` when the count differs.
    pub fn operands<const N: usize>(&self, op: OpId) -> Option<[ValueId; N]> {
        let operands = &self.module.op(op).operands;
        if operands.len() != N {
            return None;
        }
        Some(std::array::from_fn(|i| operands[i].value))
    }

    pub fn operand(&self, op: OpId, index: usize) -> Option<ValueId> {
        self.module.op(op).operands.get(index).map(|u| u.value)
    }

    pub fn results(&self, op: OpId) -> SmallVec<[ValueId; 2]> {
        self.module.op(op).results.iter().map(|(v, _)| *v).collect()
    }

    /// The op that defines `v`, if `v` is a result (not a block argument or a parameter).
    pub fn defining_op(&self, v: ValueId) -> Option<OpId> {
        match self.module.value(v).def {
            ValueDef::OpResult { op } => Some(op),
            _ => None,
        }
    }

    /// `v` is defined by an op named `name`.
    pub fn defined_by(&self, v: ValueId, name: &str) -> Option<OpId> {
        let op = self.defining_op(v)?;
        (self.name(op) == name).then_some(op)
    }

    /// The attribute `key` of `op`.
    pub fn attr(&self, op: OpId, key: &str) -> Option<&'a AttrValue> {
        let key = self.module.attr_key(key);
        match self.ctx.get_attr(self.module.op(op).attrs)? {
            AttrValue::Dict(items, _) => {
                let (_, value) = items.iter().find(|(k, _)| *k == key)?;
                self.ctx.get_attr(*value)
            }
            _ => None,
        }
    }

    /// The integer attribute `key` of `op`, typed or not.
    pub fn int_attr(&self, op: OpId, key: &str) -> Option<&'a Integer> {
        self.integer_of(self.attr(op, key)?)
    }

    fn integer_of(&self, value: &'a AttrValue) -> Option<&'a Integer> {
        match value {
            AttrValue::Int(id, _) => self.module.integer(*id),
            AttrValue::Typed { value, .. } => self.integer_of(self.ctx.get_attr(*value)?),
            _ => None,
        }
    }

    /// The float attribute `key` of `op`, typed or not.
    pub fn real_attr(&self, op: OpId, key: &str) -> Option<&'a Real> {
        self.real_of(self.attr(op, key)?)
    }

    fn real_of(&self, value: &'a AttrValue) -> Option<&'a Real> {
        match value {
            AttrValue::Real(id, _) => self.module.real(*id),
            AttrValue::Typed { value, .. } => self.real_of(self.ctx.get_attr(*value)?),
            _ => None,
        }
    }

    /// The value of an integer constant: an op with the `IS_CONST` flag (`arith.constant`) whose
    /// `value` attribute is an integer.
    pub fn const_integer(&self, v: ValueId) -> Option<&'a Integer> {
        let op = self.defining_op(v)?;
        if !self.module.op(op).flags.contains(OpFlags::IS_CONST) {
            return None;
        }
        self.int_attr(op, "value")
    }

    /// The value of an integer or boolean constant, as an integer (`true` is 1): `42 : i32`,
    /// `true`, `false : i1`.
    pub fn const_value(&self, v: ValueId) -> Option<Integer> {
        let op = self.defining_op(v)?;
        if !self.module.op(op).flags.contains(OpFlags::IS_CONST) {
            return None;
        }
        let mut value = self.attr(op, "value")?;
        loop {
            match value {
                AttrValue::Int(id, _) => return self.module.integer(*id).cloned(),
                AttrValue::Bool(b, _) => return Some(Integer::from(*b as u8)),
                AttrValue::Typed { value: inner, .. } => value = self.ctx.get_attr(*inner)?,
                _ => return None,
            }
        }
    }

    /// [`const_value`](Self::const_value) as an `i128`, without making an `Integer` of it: `None`
    /// when `v` is not an integer or boolean constant, or does not fit.
    pub fn const_i128(&self, v: ValueId) -> Option<i128> {
        let op = self.defining_op(v)?;
        if !self.module.op(op).flags.contains(OpFlags::IS_CONST) {
            return None;
        }
        let mut value = self.attr(op, "value")?;
        loop {
            match value {
                AttrValue::Int(id, _) => return self.module.integer(*id)?.to_i128(),
                AttrValue::Bool(b, _) => return Some(*b as i128),
                AttrValue::Typed { value: inner, .. } => value = self.ctx.get_attr(*inner)?,
                _ => return None,
            }
        }
    }

    /// The value of a boolean constant (`true`, `false : i1`, or an `i1` written `0` or `1`).
    pub fn const_bool(&self, v: ValueId) -> Option<bool> {
        let value = self.const_value(v)?;
        match value.to_u8()? {
            0 => Some(false),
            1 => Some(true),
            _ => None,
        }
    }

    /// The same as an `i128`, when it fits. A boolean constant is 0 or 1.
    pub fn const_int(&self, v: ValueId) -> Option<i128> {
        self.const_value(v)?.to_i128()
    }

    /// The literal of a float constant (`arith.constant 1.5 : f32`), as written.
    pub fn const_real(&self, v: ValueId) -> Option<&'a Real> {
        let op = self.defining_op(v)?;
        if !self.module.op(op).flags.contains(OpFlags::IS_CONST) {
            return None;
        }
        self.real_attr(op, "value")
    }

    /// The value of a float constant as an `f64`. A literal that needs more than 64 bits (`f128`)
    /// is rounded; compare with [`const_real`](Self::const_real) when exactness matters.
    pub fn const_float(&self, v: ValueId) -> Option<f64> {
        self.const_real(v)
            .map(crate::parser::convert::attrs::real_to_f64)
    }

    /// Whether operand `index` of `op` is a float constant.
    pub fn operand_is_const_float(&self, op: OpId, index: usize) -> bool {
        self.operand(op, index)
            .is_some_and(|v| self.const_real(v).is_some())
    }

    /// Whether operand `index` of `op` is an integer constant.
    pub fn operand_is_const(&self, op: OpId, index: usize) -> bool {
        self.operand(op, index)
            .is_some_and(|v| self.const_integer(v).is_some())
    }

    /// Whether `v` has exactly one use (always false in a `filter`, which does not know the uses).
    pub fn has_one_use(&self, v: ValueId) -> bool {
        self.uses.is_some_and(|u| u.use_count(v) == 1)
    }

    /// Whether `v` has no use (false in a `filter`).
    pub fn is_unused(&self, v: ValueId) -> bool {
        self.uses.is_some_and(|u| !u.has_uses(v))
    }

    /// Whether erasing `op` loses nothing: no side effects, not a terminator or symbol, not inside
    /// an `asm` region (where instructions/labels mutate machine state), and every result unused.
    pub fn is_trivially_dead(&self, op: OpId) -> bool {
        let o = self.module.op(op);
        if o.parent.is_valid() {
            let reg = self.module.block(o.parent).parent;
            if self.module.region(reg).kind == crate::parser::ir::op::RegionKind::Asm {
                return false;
            }
        }
        if o.results.is_empty() && self.module.get_string(o.name) == "asm.block" {
            return false;
        }
        !o.flags.has_side_effects()
            && !o
                .flags
                .intersects(OpFlags::TERMINATOR | OpFlags::SYMBOL | OpFlags::SYMBOL_TABLE)
            && o.results.iter().all(|(r, _)| self.is_unused(*r))
    }
}
