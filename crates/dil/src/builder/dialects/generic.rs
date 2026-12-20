//! Typed builders for the `gen` dialect (`crates/dil/src/doc/generics.md`).

use std::panic::Location;

use super::super::{Attr, Builder, OpBuilder, Ty, Value};
use crate::parser::dialects::generic::{TARGET_TYPE, UNSIGNED};

/// `gen` dialect ops on [`Builder`].
pub trait GenOps {
    fn gen_add(&mut self, lhs: Value, rhs: Value) -> Value;
    fn gen_sub(&mut self, lhs: Value, rhs: Value) -> Value;
    fn gen_mul(&mut self, lhs: Value, rhs: Value) -> Value;
    fn gen_div(&mut self, lhs: Value, rhs: Value, unsigned: bool) -> Value;
    fn gen_rem(&mut self, lhs: Value, rhs: Value, unsigned: bool) -> Value;
    fn gen_neg(&mut self, operand: Value) -> Value;
    fn gen_and(&mut self, lhs: Value, rhs: Value) -> Value;
    fn gen_or(&mut self, lhs: Value, rhs: Value) -> Value;
    fn gen_xor(&mut self, lhs: Value, rhs: Value) -> Value;
    fn gen_shl(&mut self, lhs: Value, rhs: Value) -> Value;
    fn gen_shr(&mut self, lhs: Value, rhs: Value, unsigned: bool) -> Value;
    fn gen_eq(&mut self, lhs: Value, rhs: Value) -> Value;
    fn gen_ne(&mut self, lhs: Value, rhs: Value) -> Value;
    fn gen_lt(&mut self, lhs: Value, rhs: Value, unsigned: bool) -> Value;
    fn gen_le(&mut self, lhs: Value, rhs: Value, unsigned: bool) -> Value;
    fn gen_gt(&mut self, lhs: Value, rhs: Value, unsigned: bool) -> Value;
    fn gen_ge(&mut self, lhs: Value, rhs: Value, unsigned: bool) -> Value;
    fn gen_zero(&mut self, ty: Ty) -> Value;
    fn gen_one(&mut self, ty: Ty) -> Value;
    fn gen_cast(&mut self, operand: Value, to: Ty, unsigned: bool) -> Value;
    fn gen_sizeof(&mut self, ty: Ty) -> Value;
    fn gen_alignof(&mut self, ty: Ty) -> Value;
}

impl Builder {
    fn gen_binary(&mut self, op: &str, lhs: Value, rhs: Value, unsigned: bool, at: &'static Location<'static>) -> Value {
        if lhs.is_poison() || rhs.is_poison() {
            return Value::POISON;
        }
        let mut b = OpBuilder::start(self, op, at).operand(lhs).operand(rhs).result(lhs.ty);
        if unsigned {
            b = b.attr(UNSIGNED, Attr::Unit);
        }
        b.build().one()
    }

    fn gen_cmp(&mut self, op: &str, lhs: Value, rhs: Value, unsigned: bool, at: &'static Location<'static>) -> Value {
        if lhs.is_poison() || rhs.is_poison() {
            return Value::POISON;
        }
        let res = self.bool_like(lhs.ty);
        let mut b = OpBuilder::start(self, op, at).operand(lhs).operand(rhs).result(res);
        if unsigned {
            b = b.attr(UNSIGNED, Attr::Unit);
        }
        b.build().one()
    }

    fn bool_like(&mut self, ty: Ty) -> Ty {
        let i1 = self.i1();
        match self.kind(ty) {
            super::super::TyKind::Vector { dims, .. } => self.vector(&dims, i1),
            super::super::TyKind::Tensor { dims, .. } => self.tensor(&dims, i1),
            _ => i1,
        }
    }
}

impl GenOps for Builder {
    #[track_caller]
    fn gen_add(&mut self, lhs: Value, rhs: Value) -> Value {
        self.gen_binary("gen.add", lhs, rhs, false, Location::caller())
    }

    #[track_caller]
    fn gen_sub(&mut self, lhs: Value, rhs: Value) -> Value {
        self.gen_binary("gen.sub", lhs, rhs, false, Location::caller())
    }

    #[track_caller]
    fn gen_mul(&mut self, lhs: Value, rhs: Value) -> Value {
        self.gen_binary("gen.mul", lhs, rhs, false, Location::caller())
    }

    #[track_caller]
    fn gen_div(&mut self, lhs: Value, rhs: Value, unsigned: bool) -> Value {
        self.gen_binary("gen.div", lhs, rhs, unsigned, Location::caller())
    }

    #[track_caller]
    fn gen_rem(&mut self, lhs: Value, rhs: Value, unsigned: bool) -> Value {
        self.gen_binary("gen.rem", lhs, rhs, unsigned, Location::caller())
    }

    #[track_caller]
    fn gen_neg(&mut self, operand: Value) -> Value {
        if operand.is_poison() {
            return Value::POISON;
        }
        OpBuilder::start(self, "gen.neg", Location::caller())
            .operand(operand)
            .result(operand.ty)
            .build()
            .one()
    }

    #[track_caller]
    fn gen_and(&mut self, lhs: Value, rhs: Value) -> Value {
        self.gen_binary("gen.and", lhs, rhs, false, Location::caller())
    }

    #[track_caller]
    fn gen_or(&mut self, lhs: Value, rhs: Value) -> Value {
        self.gen_binary("gen.or", lhs, rhs, false, Location::caller())
    }

    #[track_caller]
    fn gen_xor(&mut self, lhs: Value, rhs: Value) -> Value {
        self.gen_binary("gen.xor", lhs, rhs, false, Location::caller())
    }

    #[track_caller]
    fn gen_shl(&mut self, lhs: Value, rhs: Value) -> Value {
        self.gen_binary("gen.shl", lhs, rhs, false, Location::caller())
    }

    #[track_caller]
    fn gen_shr(&mut self, lhs: Value, rhs: Value, unsigned: bool) -> Value {
        self.gen_binary("gen.shr", lhs, rhs, unsigned, Location::caller())
    }

    #[track_caller]
    fn gen_eq(&mut self, lhs: Value, rhs: Value) -> Value {
        self.gen_cmp("gen.eq", lhs, rhs, false, Location::caller())
    }

    #[track_caller]
    fn gen_ne(&mut self, lhs: Value, rhs: Value) -> Value {
        self.gen_cmp("gen.ne", lhs, rhs, false, Location::caller())
    }

    #[track_caller]
    fn gen_lt(&mut self, lhs: Value, rhs: Value, unsigned: bool) -> Value {
        self.gen_cmp("gen.lt", lhs, rhs, unsigned, Location::caller())
    }

    #[track_caller]
    fn gen_le(&mut self, lhs: Value, rhs: Value, unsigned: bool) -> Value {
        self.gen_cmp("gen.le", lhs, rhs, unsigned, Location::caller())
    }

    #[track_caller]
    fn gen_gt(&mut self, lhs: Value, rhs: Value, unsigned: bool) -> Value {
        self.gen_cmp("gen.gt", lhs, rhs, unsigned, Location::caller())
    }

    #[track_caller]
    fn gen_ge(&mut self, lhs: Value, rhs: Value, unsigned: bool) -> Value {
        self.gen_cmp("gen.ge", lhs, rhs, unsigned, Location::caller())
    }

    #[track_caller]
    fn gen_zero(&mut self, ty: Ty) -> Value {
        OpBuilder::start(self, "gen.zero", Location::caller()).result(ty).build().one()
    }

    #[track_caller]
    fn gen_one(&mut self, ty: Ty) -> Value {
        OpBuilder::start(self, "gen.one", Location::caller()).result(ty).build().one()
    }

    #[track_caller]
    fn gen_cast(&mut self, operand: Value, to: Ty, unsigned: bool) -> Value {
        if operand.is_poison() {
            return Value::POISON;
        }
        let mut b = OpBuilder::start(self, "gen.cast", Location::caller()).operand(operand).result(to);
        if unsigned {
            b = b.attr(UNSIGNED, Attr::Unit);
        }
        b.build().one()
    }

    #[track_caller]
    fn gen_sizeof(&mut self, ty: Ty) -> Value {
        let idx = self.index();
        OpBuilder::start(self, "gen.sizeof", Location::caller())
            .attr(TARGET_TYPE, Attr::Type(ty))
            .result(idx)
            .build()
            .one()
    }

    #[track_caller]
    fn gen_alignof(&mut self, ty: Ty) -> Value {
        let idx = self.index();
        OpBuilder::start(self, "gen.alignof", Location::caller())
            .attr(TARGET_TYPE, Attr::Type(ty))
            .result(idx)
            .build()
            .one()
    }
}
