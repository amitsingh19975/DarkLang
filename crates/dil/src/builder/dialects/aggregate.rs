//! `struct` and `union`: values with named fields.

use std::panic::Location;

use super::super::{Attr, Builder, OpBuilder, Ty, TyKind, Value};

impl Builder {
    /// The fields of a struct (or union) type, or an error.
    fn fields_of(
        &mut self,
        op: &str,
        ty: Ty,
        union: bool,
        at: &'static Location<'static>,
    ) -> Option<Vec<(String, Ty)>> {
        match (self.kind(ty), union) {
            (TyKind::Struct(fields), false) | (TyKind::Union(fields), true) => Some(fields),
            _ => {
                let found = self.type_string(ty);
                self.fail(
                    Some(op),
                    format!(
                        "expected a {} type, found {found}",
                        if union { "union" } else { "struct" }
                    ),
                    at,
                );
                None
            }
        }
    }

    /// The type of field `name`, or an error.
    fn field_type(
        &mut self,
        op: &str,
        ty: Ty,
        fields: &[(String, Ty)],
        name: &str,
        at: &'static Location<'static>,
    ) -> Option<Ty> {
        let found = fields.iter().find(|(n, _)| n == name).map(|(_, t)| *t);
        if found.is_none() {
            let agg = self.type_string(ty);
            self.fail(Some(op), format!("`{name}` is not a field of {agg}"), at);
        }
        found
    }
}

/// The `struct` and `union` dialects. The types are made with
/// [`Builder::struct_type`] and [`Builder::union_type`].
///
/// ```
/// # use dark_lang_dil::builder::prelude::*;
/// let mut b = Builder::new();
/// let f32 = b.f32();
/// let point = b.struct_type(&[("x", f32), ("y", f32)]);
/// b.func("flip").arg("p", point).returns(&[point]).define(|b, a| {
///     let (x, y) = (b.struct_extract(a[0], "x"), b.struct_extract(a[0], "y"));
///     b.struct_make(point, &[y, x])
/// });
/// ```
pub trait AggregateOps {
    /// `struct.make %a, %b : T`: one value per field, in order.
    fn struct_make(&mut self, ty: Ty, fields: &[Value]) -> Value;
    /// `struct.extract %s, name`
    fn struct_extract(&mut self, s: Value, field: &str) -> Value;
    /// `struct.insert %v into %s, name`: the struct with that field replaced.
    fn struct_insert(&mut self, v: Value, s: Value, field: &str) -> Value;
    /// `union.make %v, name : T`: a union holding that field.
    fn union_make(&mut self, ty: Ty, field: &str, v: Value) -> Value;
    /// `union.extract %u, name`: reads the storage as that field.
    fn union_extract(&mut self, u: Value, field: &str) -> Value;
}

impl AggregateOps for Builder {
    #[track_caller]
    fn struct_make(&mut self, ty: Ty, fields: &[Value]) -> Value {
        let at = Location::caller();
        if fields.iter().any(|f| f.is_poison()) {
            return Value::POISON;
        }
        let Some(declared) = self.fields_of("struct.make", ty, false, at) else {
            return Value::POISON;
        };
        if declared.len() != fields.len() {
            self.fail(
                Some("struct.make"),
                format!(
                    "the struct has {} field(s), {} value(s) given",
                    declared.len(),
                    fields.len()
                ),
                at,
            );
            return Value::POISON;
        }
        for ((name, want), v) in declared.iter().zip(fields) {
            if v.ty != *want {
                let (have, want) = (self.type_string(v.ty), self.type_string(*want));
                self.fail(
                    Some("struct.make"),
                    format!("field `{name}` is {want}, the value is {have}"),
                    at,
                );
                return Value::POISON;
            }
        }
        OpBuilder::start(self, "struct.make", at)
            .operands(fields)
            .result(ty)
            .build()
            .one()
    }

    #[track_caller]
    fn struct_extract(&mut self, s: Value, field: &str) -> Value {
        let at = Location::caller();
        if s.is_poison() {
            return Value::POISON;
        }
        let Some(declared) = self.fields_of("struct.extract", s.ty, false, at) else {
            return Value::POISON;
        };
        let Some(ty) = self.field_type("struct.extract", s.ty, &declared, field, at) else {
            return Value::POISON;
        };
        OpBuilder::start(self, "struct.extract", at)
            .operand(s)
            .result(ty)
            .attr("field", Attr::str(field))
            .build()
            .one()
    }

    #[track_caller]
    fn struct_insert(&mut self, v: Value, s: Value, field: &str) -> Value {
        let at = Location::caller();
        if v.is_poison() || s.is_poison() {
            return Value::POISON;
        }
        let Some(declared) = self.fields_of("struct.insert", s.ty, false, at) else {
            return Value::POISON;
        };
        let Some(want) = self.field_type("struct.insert", s.ty, &declared, field, at) else {
            return Value::POISON;
        };
        if v.ty != want {
            let (have, want) = (self.type_string(v.ty), self.type_string(want));
            self.fail(
                Some("struct.insert"),
                format!("field `{field}` is {want}, the value is {have}"),
                at,
            );
            return Value::POISON;
        }
        OpBuilder::start(self, "struct.insert", at)
            .operand(v)
            .operand(s)
            .result(s.ty)
            .attr("field", Attr::str(field))
            .build()
            .one()
    }

    #[track_caller]
    fn union_make(&mut self, ty: Ty, field: &str, v: Value) -> Value {
        let at = Location::caller();
        if v.is_poison() {
            return Value::POISON;
        }
        let Some(declared) = self.fields_of("union.make", ty, true, at) else {
            return Value::POISON;
        };
        let Some(want) = self.field_type("union.make", ty, &declared, field, at) else {
            return Value::POISON;
        };
        if v.ty != want {
            let (have, want) = (self.type_string(v.ty), self.type_string(want));
            self.fail(
                Some("union.make"),
                format!("field `{field}` is {want}, the value is {have}"),
                at,
            );
            return Value::POISON;
        }
        OpBuilder::start(self, "union.make", at)
            .operand(v)
            .result(ty)
            .attr("field", Attr::str(field))
            .build()
            .one()
    }

    #[track_caller]
    fn union_extract(&mut self, u: Value, field: &str) -> Value {
        let at = Location::caller();
        if u.is_poison() {
            return Value::POISON;
        }
        let Some(declared) = self.fields_of("union.extract", u.ty, true, at) else {
            return Value::POISON;
        };
        let Some(ty) = self.field_type("union.extract", u.ty, &declared, field, at) else {
            return Value::POISON;
        };
        OpBuilder::start(self, "union.extract", at)
            .operand(u)
            .result(ty)
            .attr("field", Attr::str(field))
            .build()
            .one()
    }
}
