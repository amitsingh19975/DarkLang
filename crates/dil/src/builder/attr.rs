//! Attributes, as you write them.

use std::panic::Location;

use dark_lang_common::{index::Index, value_store::Real};
use rug::Integer;

use super::{Builder, Ty};
use crate::parser::ir::{
    attr::{AttrValue, DenseData},
    dense,
    ids::AttrId,
    loc::TokenSpanIndex,
};

const NO_SPAN: TokenSpanIndex = TokenSpanIndex::INVALID;

/// The value of an attribute of an op: `{k = 1 : i32}`.
#[derive(Debug, Clone, PartialEq)]
pub enum Attr {
    /// `{flag}`
    Unit,
    Bool(bool),
    /// An integer without a type: `1`.
    Int(IntValue),
    /// An integer with a type: `1 : i32`.
    TypedInt(IntValue, Ty),
    /// A float with a type: `2.5 : f32`.
    Float(f64, Ty),
    Str(String),
    /// A bare name: `exact`.
    Id(String),
    /// A type used as a value: `i32`, `tensor<4xf32>`.
    Type(Ty),
    /// A symbol, `@f` or `@m::@f`.
    Symbol(Vec<String>),
    List(Vec<Attr>),
    Dict(Vec<(String, Attr)>),
    /// `dense<[1, 2, 3]> : tensor<3xi32>`
    DenseInts(Ty, Vec<i64>),
    /// `dense<[1.0, 2.0]> : tensor<2xf32>`
    DenseFloats(Ty, Vec<f64>),
    /// `dense<0> : tensor<1000000xi32>`: one value everywhere.
    SplatInt(Ty, IntValue),
    SplatFloat(Ty, f64),
    /// `#affine.map<…>`, from [`AffineOps::affine_map`](super::AffineOps::affine_map).
    AffineMap(crate::parser::dialects::affine::AffineMapId),
    AffineSet(crate::parser::dialects::affine::AffineSetId),
}

/// An integer of any size, for constants wider than `i128`. Made from any primitive integer,
/// from a `rug::Integer`, or from text (`IntValue::parse("0xFFFF_FFFF_FFFF_FFFF_FFFF")`).
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct IntValue(pub(crate) Integer);

impl IntValue {
    /// Reads `123`, `-5`, `0x1F`, `0b101`, `0o7`; `_` may separate digits.
    pub fn parse(text: &str) -> Result<IntValue, String> {
        let clean: String = text.trim().chars().filter(|c| *c != '_').collect();
        let (neg, digits) = match clean.strip_prefix('-') {
            Some(rest) => (true, rest),
            None => (false, clean.strip_prefix('+').unwrap_or(&clean)),
        };
        let lower = digits.to_ascii_lowercase();
        let (radix, body) = if let Some(r) = lower.strip_prefix("0x") {
            (16, r.to_owned())
        } else if let Some(r) = lower.strip_prefix("0b") {
            (2, r.to_owned())
        } else if let Some(r) = lower.strip_prefix("0o") {
            (8, r.to_owned())
        } else {
            (10, lower)
        };
        let value = Integer::from_str_radix(&body, radix)
            .map_err(|_| format!("`{text}` is not an integer"))?;
        Ok(IntValue(if neg { -value } else { value }))
    }

    /// Whether the value fits `bits` bits read as signed or as unsigned (the types are signless).
    pub fn fits_bits(&self, bits: u32) -> bool {
        if bits == 0 {
            return self.0 == 0;
        }
        let low = -(Integer::from(1) << (bits - 1));
        let high = (Integer::from(1) << bits) - 1;
        self.0 >= low && self.0 <= high
    }

    pub fn as_integer(&self) -> &Integer {
        &self.0
    }

    /// Reads a VM wide integer (`rug::Integer`) as a `bits`-bit signed or unsigned `IntValue`.
    pub fn from_vm_wide(w: &Integer, bits: u32, signed: bool) -> IntValue {
        let mut pattern = w.clone().keep_bits(bits);
        if signed && bits > 0 && pattern.get_bit(bits - 1) {
            pattern -= Integer::from(1) << bits;
        }
        IntValue(pattern)
    }

    /// Encodes this `IntValue` into a DIL VM `Value` for a `bits`-bit integer.
    pub fn to_vm_wide(&self, bits: u32) -> crate::vm::Value {
        let pattern = self.0.clone().keep_bits(bits);
        if bits <= 64 {
            crate::vm::Value::Int(pattern.to_u64_wrapping() as i64)
        } else {
            crate::vm::Value::Wide(std::sync::Arc::new(pattern))
        }
    }

    /// Encodes this `IntValue`'s `bits`-bit two's-complement bit pattern into target memory bytes of length `size`.
    pub fn to_target_bytes(&self, bits: u32, size: usize) -> Result<Vec<u8>, String> {
        let pattern = self.0.clone().keep_bits(bits);
        crate::vm::memory::wide_to_bytes(&pattern, bits, size)
    }
}

impl std::fmt::Display for IntValue {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        self.0.fmt(f)
    }
}

macro_rules! int_value_from {
    ($($t:ty),*) => {$(
        impl From<$t> for IntValue {
            fn from(v: $t) -> IntValue {
                IntValue(Integer::from(v))
            }
        }
    )*};
}
int_value_from!(
    i8, i16, i32, i64, i128, isize, u8, u16, u32, u64, u128, usize
);

impl From<Integer> for IntValue {
    fn from(v: Integer) -> IntValue {
        IntValue(v)
    }
}

impl From<&Integer> for IntValue {
    fn from(v: &Integer) -> IntValue {
        IntValue(v.clone())
    }
}

impl Attr {
    pub fn unit() -> Attr {
        Attr::Unit
    }

    pub fn bool(v: bool) -> Attr {
        Attr::Bool(v)
    }

    pub fn int(v: impl Into<IntValue>) -> Attr {
        Attr::Int(v.into())
    }

    /// `v : ty`
    pub fn int_of(ty: Ty, v: impl Into<IntValue>) -> Attr {
        Attr::TypedInt(v.into(), ty)
    }

    /// `v : ty`
    pub fn float(ty: Ty, v: f64) -> Attr {
        Attr::Float(v, ty)
    }

    pub fn str(v: impl Into<String>) -> Attr {
        Attr::Str(v.into())
    }

    pub fn id(v: impl Into<String>) -> Attr {
        Attr::Id(v.into())
    }

    pub fn ty(ty: Ty) -> Attr {
        Attr::Type(ty)
    }

    /// `@name`
    pub fn sym(name: impl Into<String>) -> Attr {
        Attr::Symbol(vec![name.into()])
    }

    /// `@a::@b`
    pub fn path<S: Into<String>>(names: impl IntoIterator<Item = S>) -> Attr {
        Attr::Symbol(names.into_iter().map(Into::into).collect())
    }

    pub fn list(items: impl IntoIterator<Item = Attr>) -> Attr {
        Attr::List(items.into_iter().collect())
    }

    pub fn dict<K: Into<String>>(items: impl IntoIterator<Item = (K, Attr)>) -> Attr {
        Attr::Dict(items.into_iter().map(|(k, v)| (k.into(), v)).collect())
    }
}

impl From<bool> for Attr {
    fn from(v: bool) -> Attr {
        Attr::Bool(v)
    }
}

impl From<i64> for Attr {
    fn from(v: i64) -> Attr {
        Attr::Int(v.into())
    }
}

impl From<&str> for Attr {
    fn from(v: &str) -> Attr {
        Attr::Str(v.to_owned())
    }
}

impl From<String> for Attr {
    fn from(v: String) -> Attr {
        Attr::Str(v)
    }
}

impl From<Ty> for Attr {
    fn from(v: Ty) -> Attr {
        Attr::Type(v)
    }
}

/// `v` as the mantissa and exponent the converter keeps for a decimal literal.
pub(crate) fn real_from_f64(v: f64) -> Option<Real> {
    if !v.is_finite() {
        return None;
    }
    let text = format!("{v:e}");
    let (mantissa, exponent) = text.split_once('e')?;
    let exponent: i64 = exponent.parse().ok()?;
    let fraction = mantissa.split_once('.').map_or(0, |(_, f)| f.len() as i64);
    let digits: String = mantissa.chars().filter(|c| *c != '.').collect();
    let mut m: Integer = digits.parse().ok()?;
    // trailing zeros of the mantissa carry no information
    let mut exp = exponent - fraction;
    while m != 0 && m.is_divisible_u(10) {
        m /= 10;
        exp += 1;
    }
    Some(Real::new(m, Integer::from(exp), true))
}

impl Builder {
    /// The attribute in the context, or poison (with an error) if it cannot be made.
    pub(crate) fn attr_id(&mut self, attr: &Attr, at: &'static Location<'static>) -> AttrId {
        match attr {
            Attr::Unit => self.ctx.intern_attr(AttrValue::Unit(NO_SPAN)),
            Attr::Bool(v) => self.ctx.intern_attr(AttrValue::Bool(*v, NO_SPAN)),
            Attr::Int(v) => self.int_attr(v),
            Attr::TypedInt(v, ty) => {
                let value = self.int_attr(v);
                self.ctx.intern_attr(AttrValue::Typed {
                    value,
                    ty: ty.0,
                    span: NO_SPAN,
                })
            }
            Attr::Float(v, ty) => match real_from_f64(*v) {
                Some(real) => {
                    let id = self.module.buf.value_store.intern_real(real);
                    let value = self.ctx.intern_attr(AttrValue::Real(id, NO_SPAN));
                    self.ctx.intern_attr(AttrValue::Typed {
                        value,
                        ty: ty.0,
                        span: NO_SPAN,
                    })
                }
                None => {
                    self.fail(
                        None,
                        format!("{v} cannot be an attribute (it is not a finite number)"),
                        at,
                    );
                    AttrId::INVALID
                }
            },
            Attr::Str(s) => {
                let id = self.module.intern_string(s);
                self.ctx.intern_attr(AttrValue::Str(id, NO_SPAN))
            }
            Attr::Id(s) => {
                let id = self.module.intern_ident(s);
                self.ctx.intern_attr(AttrValue::Id(id, NO_SPAN))
            }
            Attr::Type(ty) => self.ctx.intern_attr(AttrValue::Type(ty.0, NO_SPAN)),
            Attr::Symbol(path) => {
                let path = path.iter().map(|s| self.module.intern_ident(s)).collect();
                self.ctx.intern_attr(AttrValue::SymbolRef(path, NO_SPAN))
            }
            Attr::List(items) => {
                let items = items.iter().map(|a| self.attr_value(a, at)).collect();
                self.ctx.intern_attr(AttrValue::List(items, NO_SPAN))
            }
            Attr::Dict(items) => {
                let items = items
                    .iter()
                    .map(|(k, v)| (self.module.intern_string(k), self.attr_id(v, at)))
                    .collect();
                self.ctx.intern_attr(AttrValue::Dict(items, NO_SPAN))
            }
            Attr::DenseInts(ty, values) => {
                let Some(bits) = self.element_bits_of(*ty) else {
                    self.fail(
                        None,
                        "dense integers need a tensor or vector of integers",
                        at,
                    );
                    return AttrId::INVALID;
                };
                let data = dense::pack_ints(&self.ctx, bits, values.iter().copied());
                dense::dense(&self.ctx, ty.0, data)
            }
            Attr::DenseFloats(ty, values) => {
                let Some(bits) = self.element_bits_of(*ty) else {
                    self.fail(None, "dense floats need a tensor or vector of floats", at);
                    return AttrId::INVALID;
                };
                let data = dense::pack_floats(&self.ctx, bits, values.iter().copied());
                dense::dense(&self.ctx, ty.0, data)
            }
            Attr::AffineMap(id) => self.affine_attr("#affine.map", 0, id.value() as u32),
            Attr::AffineSet(id) => self.affine_attr("#affine.set", 1, id.value() as u32),
            Attr::SplatInt(ty, v) => {
                let inner =
                    AttrValue::Int(self.module.buf.value_store.intern_int(v.0.clone()), NO_SPAN);
                dense::dense(&self.ctx, ty.0, DenseData::Splat(Box::new(inner)))
            }
            Attr::SplatFloat(ty, v) => match real_from_f64(*v) {
                Some(real) => {
                    let inner =
                        AttrValue::Real(self.module.buf.value_store.intern_real(real), NO_SPAN);
                    dense::dense(&self.ctx, ty.0, DenseData::Splat(Box::new(inner)))
                }
                None => {
                    self.fail(
                        None,
                        format!("{v} cannot be an attribute (it is not a finite number)"),
                        at,
                    );
                    AttrId::INVALID
                }
            },
        }
    }

    /// The value of an attribute that sits in a list (lists hold values, not ids).
    fn attr_value(&mut self, attr: &Attr, at: &'static Location<'static>) -> AttrValue {
        let id = self.attr_id(attr, at);
        self.ctx.get_attr(id).cloned().unwrap_or_default()
    }

    /// The width of the elements of a tensor or vector type, if it has a numeric element.
    fn element_bits_of(&self, ty: Ty) -> Option<u32> {
        use super::TyKind;
        match self.kind(self.element(ty)) {
            TyKind::Int(bits) => Some(bits),
            TyKind::Index => Some(64),
            TyKind::Float(kind) => Some(match kind {
                crate::parser::ir::types::FloatKind::F16
                | crate::parser::ir::types::FloatKind::BF16 => 16,
                crate::parser::ir::types::FloatKind::F32 => 32,
                crate::parser::ir::types::FloatKind::F64 => 64,
                crate::parser::ir::types::FloatKind::F80 => 80,
                _ => 128,
            }),
            _ => None,
        }
    }

    fn affine_attr(&mut self, name: &str, kind: u32, id: u32) -> AttrId {
        use crate::parser::dialects::affine::AffineStore;
        let _ = self.ctx.extension::<AffineStore>();
        let dialect = self.registry.lookup(
            "affine.map",
            crate::parser::ir::dialect::dialect::ParseContext::OpBody,
        );
        let name = self.module.intern_ident(name);
        self.ctx.intern_attr(AttrValue::Dialect {
            name,
            id: dialect,
            body: AttrId::INVALID,
            payload: crate::parser::ir::dialect::ids::DialectPayload::from_u32s(kind, id),
        })
    }

    fn int_attr(&mut self, v: &IntValue) -> AttrId {
        let id = self.module.buf.value_store.intern_int(v.0.clone());
        self.ctx.intern_attr(AttrValue::Int(id, NO_SPAN))
    }
}
