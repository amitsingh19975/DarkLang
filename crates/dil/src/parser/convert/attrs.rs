//! Attributes: literals, dictionaries, lists, symbols, types, aliases, dialect attributes and
//! `dense` data (packed into blobs, see `ir::dense`).

use dark_lang_common::value_store::Real;
use dark_lang_diagnostics::errors::diganostic_error::{
    DenseElementCount, IntegerLiteralOutOfRange, InvalidConstantLiteral, InvalidShape,
};
use rug::Integer;
use smallvec::SmallVec;

use super::*;
use crate::parser::ir::{
    attr::{AttrKey, AttrValue, DenseData},
    dense::{pack_floats, pack_ints},
    dialect::dialect::ParseContext,
    ids::TypeId,
    loc::TokenSpanIndex,
    types::{Dim, FloatKind, Type},
};

const NO_SPAN: TokenSpanIndex = TokenSpanIndex::INVALID;

/// A scalar element of a `dense` attribute.
#[derive(Clone)]
enum Scalar {
    Int(Integer),
    Real(Real),
    Bool(bool),
    Str(dark_lang_common::value_store::StringLiteralId),
}

impl Converter<'_> {
    pub(super) fn poison_attr(&self) -> AttrId {
        self.ctx.intern_attr(AttrValue::Unit(NO_SPAN))
    }

    fn intern_attr(&self, value: AttrValue) -> AttrId {
        self.ctx.intern_attr(value)
    }

    /// Nested positions (list elements) hold values, not ids.
    fn attr_as_value(&mut self, node: NodeId) -> AttrValue {
        let id = self.attr_node(node);
        self.ctx.get_attr(id).cloned().unwrap_or_default()
    }

    pub(super) fn attr_node(&mut self, node: NodeId) -> AttrId {
        match self.kind(node) {
            NodeKind::AttrValue => self.attr_value(node),
            NodeKind::SymboldRef => self.symbol_ref(node),
            NodeKind::AttrDict => self.dict(node),
            NodeKind::AttrList => self.list(node),
            // `key = value` in the body of a dialect attribute: a map of one entry
            NodeKind::Field => {
                let parts = self.child_nodes(node);
                let [key, value] = parts.as_slice() else {
                    return self.poison_attr();
                };
                let key_attr = self.attr_node(*key);
                let text = match self.ctx.get_attr(key_attr) {
                    Some(AttrValue::Str(id, _)) => self.module.get_string(*id).to_owned(),
                    _ => self.node_spelling(*key),
                };
                let key = self.module.intern_string(&text);
                let value = self.attr_node(*value);
                self.intern_attr(AttrValue::Dict(vec![(key, value)], NO_SPAN))
            }
            // a shape run in a dialect type or attribute (`16x64xi8`): kept as the word it is
            NodeKind::ShapeDims => {
                let text = self.node_spelling(node);
                let id = self.module.intern_ident(&text);
                self.intern_attr(AttrValue::Id(id, NO_SPAN))
            }
            // values joined by colons in a dialect type or attribute: a list
            NodeKind::ParamItem => {
                let items: Vec<AttrValue> = self.child_nodes(node).into_iter().map(|n| self.attr_as_value(n)).collect();
                self.intern_attr(AttrValue::List(items, NO_SPAN))
            }
            NodeKind::AttrRef => {
                let at = self.loc(node);
                match self.find(node, NodeKind::Name) {
                    Some(name) => {
                        let name = self.name_text(name);
                        self.attr_alias(&name, at)
                    }
                    None => self.poison_attr(),
                }
            }
            NodeKind::Literal => match self.literal(node) {
                Some(value) => self.intern_attr(value),
                None => self.poison_attr(),
            },
            // `affine_map<…>` is spelled like a builtin type but is an attribute
            NodeKind::BuiltinType if self.find(node, NodeKind::AttrDialect).is_some() => {
                let name = match self.find(node, NodeKind::Name) {
                    Some(n) => self.name_text(n),
                    None => return self.poison_attr(),
                };
                // a dialect may read its own attribute (`strided<…>`)
                if let Some(attr) = self.dialect_convert_attr(&name, node) {
                    return attr;
                }
                self.dialect_attr(&name, self.find(node, NodeKind::AttrDialect))
            }
            // a bare word that is no type is an enumerator: `add` in `#linalg.elementwise_kind<add>`
            NodeKind::BuiltinType
                if self.find(node, NodeKind::TypeParams).is_none()
                    && self
                        .find(node, NodeKind::Name)
                        .is_some_and(|n| {
                            let text = self.name_text(n);
                            !self.is_type_word(&text)
                                && !matches!(
                                    text.as_str(),
                                    "tensor" | "memref" | "vector" | "array" | "complex" | "tuple" | "struct" | "union" | "none" | "token" | "mxi8" | "opaque"
                                )
                        }) =>
            {
                let text = self.find(node, NodeKind::Name).map(|n| self.name_text(n)).unwrap_or_default();
                let id = self.module.intern_ident(&text);
                self.intern_attr(AttrValue::Id(id, NO_SPAN))
            }
            NodeKind::BuiltinType
            | NodeKind::Type
            | NodeKind::TypeRef
            | NodeKind::FuncType
            | NodeKind::SymbolType => {
                let ty = self.type_node(node);
                self.intern_attr(AttrValue::Type(ty, NO_SPAN))
            }
            // reported by the parser
            _ => self.poison_attr(),
        }
    }

    fn attr_value(&mut self, node: NodeId) -> AttrId {
        let tokens = self.child_tokens(node);
        let nodes = self.child_nodes(node);
        let at = self.loc(node);

        // `#alias` or `#ns.name<…>`
        if tokens
            .first()
            .is_some_and(|&t| self.token_kind(t) == IrTokenKind::Hash)
        {
            let Some(name) = nodes.first().filter(|&&n| self.kind(n) == NodeKind::Name) else {
                return self.poison_attr();
            };
            let name = self.name_text(*name);
            let body = self.find(node, NodeKind::AttrDialect);
            if body.is_none() && self.has_attr_alias(&name) {
                return self.attr_alias(&name, at);
            }
            // a dialect that interprets its attributes gets the first say
            if body.is_some() {
                if let Some(done) = self.dialect_convert_attr(&name, node) {
                    return done;
                }
            }
            return self.dialect_attr(&format!("#{name}"), body);
        }

        let Some(&first) = nodes.first() else {
            return self.poison_attr();
        };

        match self.kind(first) {
            NodeKind::Literal => {
                let Some(value) = self.literal(first) else {
                    return self.poison_attr();
                };
                // `: type` after a literal
                let Some(&ty_node) = nodes.get(1) else {
                    return self.intern_attr(value);
                };
                let ty = self.type_node(ty_node);
                self.check_literal_range(&value, ty, at);
                let value = self.intern_attr(value);
                self.intern_attr(AttrValue::Typed {
                    value,
                    ty,
                    span: NO_SPAN,
                })
            }
            NodeKind::Name => {
                let name = self.name_text(first);
                match name.as_str() {
                    "unit" => self.intern_attr(AttrValue::Unit(NO_SPAN)),
                    "dense" => self.dense(node, &nodes),
                    "dense_resource" => self.dense_resource(&nodes),
                    "sparse" => self.sparse(&nodes, at),
                    "array" => self.dense_array(&nodes, at),
                    "distinct" => self.distinct(&nodes, at),
                    "opaque" => self.opaque_attr(&nodes, at),
                    _ => {
                        // a name with `<…>` after it may be an attribute its dialect reads
                        let has_body = nodes.iter().any(|&n| self.kind(n) == NodeKind::AttrDialect);
                        if has_body {
                            if let Some(done) = self.dialect_convert_attr(&name, node) {
                                return done;
                            }
                        }
                        let id = self.module.intern_ident(&name);
                        self.intern_attr(AttrValue::Id(id, NO_SPAN))
                    }
                }
            }
            _ => self.attr_node(first),
        }
    }

    // MARK: Literals

    /// The literal's value, with its sign. Characters are not supported yet.
    fn literal(&mut self, node: NodeId) -> Option<AttrValue> {
        let tokens = self.child_tokens(node);
        let (neg, tok) = match tokens.as_slice() {
            [sign, tok] => (self.token_kind(*sign) == IrTokenKind::Minus, *tok),
            [tok] => (false, *tok),
            _ => return None,
        };
        let store = &self.buf.value_store;
        Some(match self.token_kind(tok) {
            IrTokenKind::IntLiteral => {
                let id = self.buf.get_int_literal(tok);
                if neg {
                    let negated = -store.get_int(&id).clone();
                    AttrValue::Int(store.intern_int(negated), NO_SPAN)
                } else {
                    AttrValue::Int(id, NO_SPAN)
                }
            }
            IrTokenKind::FloatLiteral => {
                let id = self.buf.get_real_literal(tok);
                if neg {
                    let mut real = store.get_real(&id).clone();
                    real.mantissa = -real.mantissa;
                    AttrValue::Real(store.intern_real(real), NO_SPAN)
                } else {
                    AttrValue::Real(id, NO_SPAN)
                }
            }
            IrTokenKind::StringLiteral => AttrValue::Str(self.buf.get_string_literal(tok), NO_SPAN),
            IrTokenKind::TrueBoolLiteral => AttrValue::Bool(true, NO_SPAN),
            IrTokenKind::FalseBoolLiteral => AttrValue::Bool(false, NO_SPAN),
            // a character is its code point, an integer
            IrTokenKind::CharLiteral => {
                let text = self.tok_str(tok);
                let inner = text
                    .strip_prefix('\'')
                    .and_then(|t| t.strip_suffix('\''))
                    .unwrap_or(&text);
                match inner.chars().next() {
                    Some(c) if inner.chars().count() == 1 => {
                        let value = Integer::from(c as u32);
                        let value = if neg { -value } else { value };
                        AttrValue::Int(store.intern_int(value), NO_SPAN)
                    }
                    _ => {
                        self.unsupported(tok, "this character literal");
                        return None;
                    }
                }
            }
            _ => {
                self.unsupported(tok, "this literal");
                return None;
            }
        })
    }

    pub(super) fn check_literal_range(&mut self, value: &AttrValue, ty: TypeId, at: Where) {
        let AttrValue::Int(id, _) = value else {
            return;
        };
        let bits = match self.ctx.get_type(ty.base()) {
            Some(Type::Integer(bits)) => *bits,
            Some(Type::Index) => 64,
            _ => return,
        };
        let int = self.buf.value_store.get_int(id).clone();
        if !int_fits(&int, bits) {
            self.error(
                at,
                IntegerLiteralOutOfRange::diag(&int.to_string(), &format!("i{bits}")),
            );
        }
    }

    // MARK: Containers

    fn dict(&mut self, node: NodeId) -> AttrId {
        let mut entries: Vec<(AttrKey, AttrId)> = Vec::new();
        for entry in self.child_nodes(node) {
            if self.kind(entry) != NodeKind::AttrEntry {
                continue;
            }
            let Some(key_node) = self.find(entry, NodeKind::AttrKey) else {
                continue;
            };
            let key = self.key_text(key_node);
            let key = self.module.intern_string(&key);
            // the value is whatever node follows the key (`AttrValue`, a symbol, a type, ...)
            let value = match self.child_nodes(entry).into_iter().find(|&n| n != key_node) {
                Some(v) => self.attr_node(v),
                None => self.intern_attr(AttrValue::Unit(NO_SPAN)),
            };
            // a repeated key keeps the last value
            match entries.iter_mut().find(|(k, _)| *k == key) {
                Some(slot) => slot.1 = value,
                None => entries.push((key, value)),
            }
        }
        self.intern_attr(AttrValue::Dict(entries, NO_SPAN))
    }

    /// The tokens under `node`, source order, run together.
    pub(super) fn node_spelling(&self, node: NodeId) -> String {
        let mut out = String::new();
        for c in self.children(node) {
            match c {
                crate::parser::cst::CstChild::Token(t) => out.push_str(&self.tok_str(t)),
                crate::parser::cst::CstChild::Node(n) => out.push_str(&self.node_spelling(n)),
            }
        }
        out
    }

    /// An `AttrKey`: an identifier path or a string.
    fn key_text(&self, key: NodeId) -> String {
        let mut out = String::new();
        for t in self.child_tokens(key) {
            if self.token_kind(t) == IrTokenKind::StringLiteral {
                out.push_str(self.string_content(t));
            } else {
                out.push_str(&self.tok_str(t));
            }
        }
        out
    }

    fn list(&mut self, node: NodeId) -> AttrId {
        let items: Vec<AttrValue> = self
            .child_nodes(node)
            .into_iter()
            .map(|n| self.attr_as_value(n))
            .collect();
        self.intern_attr(AttrValue::List(items, NO_SPAN))
    }

    /// The `< a, b >` body of a dialect type or attribute, as one list attribute.
    pub(super) fn attr_params(&mut self, body: NodeId) -> AttrId {
        self.list(body)
    }

    fn symbol_ref(&mut self, node: NodeId) -> AttrId {
        let path: SmallVec<[_; 1]> = self
            .child_nodes(node)
            .into_iter()
            .filter(|&n| self.kind(n) == NodeKind::Name)
            .map(|n| {
                let text = self.name_text(n);
                self.module.intern_ident(&text)
            })
            .collect();
        let at = self.loc(node);
        let ends: smallvec::SmallVec<[TokenIndex; 2]> = self
            .child_nodes(node)
            .into_iter()
            .filter(|&n| self.kind(n) == NodeKind::Name)
            .map(|n| self.loc(n).last)
            .collect();
        self.record_symbol_use(path.iter().copied().collect(), at, ends.clone());
        // where it was written, so what the passes find wrong with it is marked under it
        let last = ends.last().copied().unwrap_or(at.last);
        let count = (last.value() - at.first.value()).max(0) as usize;
        let span = if at.first.is_valid() {
            self.module
                .intern_token_span(crate::parser::ir::loc::TokenSpan::new(at.first, count))
        } else {
            NO_SPAN
        };
        self.intern_attr(AttrValue::SymbolRef(path, span))
    }

    /// `#ns.name<…>` / `affine_map<…>`: kept generically, owned by the dialect that matches.
    fn dialect_attr(&mut self, name: &str, body: Option<NodeId>) -> AttrId {
        let dialect = self.lookup_dialect(name, ParseContext::AttrValue);
        let body = match body {
            Some(body) => self.attr_params(body),
            None => AttrId::INVALID,
        };
        let name = self.module.intern_ident(name);
        self.intern_attr(AttrValue::Dialect {
            name,
            id: dialect,
            body,
            payload: crate::parser::ir::dialect::ids::DialectPayload::INVALID,
        })
    }

    // MARK: Dense

    /// `array<i32: 1, 2>`: the element type, then the elements.
    fn dense_array(&mut self, nodes: &[NodeId], at: Where) -> AttrId {
        let Some(body) = nodes.iter().copied().find(|&n| self.kind(n) == NodeKind::AttrDialect) else {
            self.unsupported(at, "`array` without `<type: elements>`");
            return self.poison_attr();
        };
        let parts = self.child_nodes(body);
        let Some((&ty_node, rest)) = parts.split_first() else {
            return self.poison_attr();
        };
        let elem = self.type_node(ty_node);
        let numeric = matches!(
            self.ctx.get_type(elem.base()),
            Some(Type::Integer(_) | Type::Index | Type::Float(_))
        );
        if !numeric {
            if elem != TypeId::POISON {
                self.error(at, InvalidShape::diag("array<T: …> of an integer, index or float type"));
            }
            return self.poison_attr();
        }
        let values = rest.iter().map(|&n| self.attr_as_value(n)).collect();
        self.intern_attr(AttrValue::DenseArray { elem, values, span: NO_SPAN })
    }

    /// `distinct[0]<attr>`.
    fn distinct(&mut self, nodes: &[NodeId], at: Where) -> AttrId {
        let id = nodes
            .iter()
            .copied()
            .find(|&n| self.kind(n) == NodeKind::Literal)
            .and_then(|n| match self.literal(n) {
                Some(AttrValue::Int(id, _)) => self.buf.value_store.get_int(&id).to_u32(),
                _ => None,
            });
        let body = nodes.iter().copied().find(|&n| self.kind(n) == NodeKind::AttrDialect);
        let (Some(id), Some(body)) = (id, body) else {
            self.unsupported(at, "`distinct[N]<attr>`");
            return self.poison_attr();
        };
        let value = match self.child_nodes(body).first() {
            Some(&n) => self.attr_node(n),
            None => return self.poison_attr(),
        };
        self.intern_attr(AttrValue::Distinct { id, value, span: NO_SPAN })
    }

    /// `opaque<"dialect", "text">`.
    fn opaque_attr(&mut self, nodes: &[NodeId], at: Where) -> AttrId {
        let strings: Vec<_> = nodes
            .iter()
            .copied()
            .find(|&n| self.kind(n) == NodeKind::AttrDialect)
            .map(|b| {
                self.child_nodes(b)
                    .into_iter()
                    .filter_map(|n| match self.attr_as_value(n) {
                        AttrValue::Str(s, _) => Some(s),
                        _ => None,
                    })
                    .collect()
            })
            .unwrap_or_default();
        match strings.as_slice() {
            [dialect, text] => self.intern_attr(AttrValue::Opaque { dialect: *dialect, text: *text, span: NO_SPAN }),
            _ => {
                self.unsupported(at, "`opaque<\"dialect\", \"text\">`");
                self.poison_attr()
            }
        }
    }

    fn dense_resource(&mut self, nodes: &[NodeId]) -> AttrId {
        let (Some(body), Some(ty)) = (
            nodes
                .iter()
                .copied()
                .find(|&n| self.kind(n) == NodeKind::AttrDialect),
            nodes.iter().copied().find(|&n| is_type_kind(self.kind(n))),
        ) else {
            return self.poison_attr();
        };
        let ty = self.type_node(ty);
        let name = self
            .child_nodes(body)
            .into_iter()
            .find_map(|n| self.find(n, NodeKind::Literal))
            .and_then(|lit| self.child_tokens(lit).first().copied())
            .filter(|&t| self.token_kind(t) == IrTokenKind::StringLiteral)
            .map(|t| self.buf.get_string_literal(t));
        match name {
            Some(name) => self.intern_attr(AttrValue::DenseResource {
                name,
                ty,
                span: NO_SPAN,
            }),
            None => self.poison_attr(),
        }
    }

    /// `sparse<[[0, 0], [1, 2]], [1.5, 2.5]> : tensor<2x3xf32>`: the indices of the elements that
    /// are not zero, and their values.
    fn sparse(&mut self, nodes: &[NodeId], at: Where) -> AttrId {
        let (Some(body), Some(ty_node)) = (
            nodes
                .iter()
                .copied()
                .find(|&n| self.kind(n) == NodeKind::AttrDialect),
            nodes.iter().copied().find(|&n| is_type_kind(self.kind(n))),
        ) else {
            self.unsupported(at, "`sparse` without a type");
            return self.poison_attr();
        };
        let ty = self.type_node(ty_node);
        let rank = match self.ctx.get_type(ty.base()) {
            Some(Type::Tensor { dims, .. }) | Some(Type::Memref { dims, .. }) => dims.len(),
            Some(Type::Vector { dims, .. }) => dims.len(),
            _ => {
                if ty != TypeId::POISON {
                    self.error(
                        at,
                        InvalidShape::diag("sparse needs a tensor, memref or vector type"),
                    );
                }
                return self.poison_attr();
            }
        };
        let parts = self.child_nodes(body);
        let [indices_node, values_node] = parts.as_slice() else {
            self.error(at, InvalidShape::diag("sparse<indices, values>"));
            return self.poison_attr();
        };
        let (indices, values) = (self.attr_node(*indices_node), self.attr_node(*values_node));

        // one index tuple per value, each as long as the rank
        let tuples = match self.ctx.get_attr(indices) {
            Some(AttrValue::List(items, _)) => items.clone(),
            _ => Vec::new(),
        };
        for t in &tuples {
            let len = match t {
                AttrValue::List(inner, _) => inner.len(),
                _ => 1,
            };
            if len != rank {
                self.error(
                    at,
                    InvalidShape::diag(&format!(
                        "an index with {len} coordinate(s) for rank {rank}"
                    )),
                );
                return self.poison_attr();
            }
        }
        let count = match self.ctx.get_attr(values) {
            Some(AttrValue::List(items, _)) => items.len(),
            _ => 1,
        };
        if count != tuples.len() {
            self.error(at, DenseElementCount::diag(count, tuples.len()));
            return self.poison_attr();
        }
        self.intern_attr(AttrValue::Sparse {
            ty,
            indices,
            values,
            span: NO_SPAN,
        })
    }

    /// `dense<[1, 2, 3]> : tensor<3xi32>`, `dense<0.0> : vector<4xf32>` (a splat).
    fn dense(&mut self, node: NodeId, nodes: &[NodeId]) -> AttrId {
        let at = self.loc(node);
        let (Some(body), Some(ty_node)) = (
            nodes
                .iter()
                .copied()
                .find(|&n| self.kind(n) == NodeKind::AttrDialect),
            nodes.iter().copied().find(|&n| is_type_kind(self.kind(n))),
        ) else {
            self.unsupported(at, "`dense` without a type");
            return self.poison_attr();
        };
        let ty = self.type_node(ty_node);

        let (elem, dims) = match self.ctx.get_type(ty.base()) {
            Some(Type::Tensor { elem, dims, .. }) | Some(Type::Memref { elem, dims, .. }) => {
                (*elem, dims.iter().map(|d| *d).collect::<Vec<Dim>>())
            }
            Some(Type::Vector { elem, dims }) => (
                *elem,
                dims.iter()
                    .map(|d| match d {
                        crate::parser::ir::types::VecDim::Fixed(n) => Dim::Fixed(*n as u64),
                        _ => Dim::Dynamic,
                    })
                    .collect(),
            ),
            _ => {
                if ty != TypeId::POISON {
                    self.error(
                        at,
                        InvalidShape::diag("dense needs a tensor, memref or vector type"),
                    );
                }
                return self.poison_attr();
            }
        };
        let mut count: usize = 1;
        for d in &dims {
            match d {
                Dim::Fixed(n) => count = count.saturating_mul(*n as usize),
                _ => {
                    self.error(at, InvalidShape::diag("dense needs static dimensions"));
                    return self.poison_attr();
                }
            }
        }

        let mut scalars = Vec::new();
        let mut was_list = false;
        for item in self.child_nodes(body) {
            if !self.flatten(item, &mut scalars, &mut was_list) {
                return self.poison_attr();
            }
        }
        if scalars.is_empty() && count != 0 {
            self.error(at, DenseElementCount::diag(0, count));
            return self.poison_attr();
        }

        let elem_ty = self.ctx.get_type(elem.base()).cloned();
        let data = match elem_ty {
            Some(Type::Integer(bits)) if bits <= 64 => {
                self.dense_ints(&scalars, bits, count, was_list, at)
            }
            Some(Type::Index) => self.dense_ints(&scalars, 64, count, was_list, at),
            Some(Type::Float(kind @ (FloatKind::F32 | FloatKind::F64))) => {
                let bits = if kind == FloatKind::F32 { 32 } else { 64 };
                self.dense_floats(&scalars, bits, count, was_list, at)
            }
            // the floats the packed form has no width for: rounded to the type
            Some(Type::Float(kind)) if !matches!(kind, FloatKind::F32 | FloatKind::F64) => {
                if !self.element_count_ok(scalars.len(), count, was_list, at) {
                    return self.poison_attr();
                }
                let mut bits = Vec::with_capacity(count);
                for s in &scalars {
                    bits.push(match s {
                        Scalar::Real(r) => crate::vm::num::round(kind, real_to_f64(r)).to_bits(),
                        Scalar::Int(i) => crate::vm::num::round(kind, i.to_f64()).to_bits(),
                        _ => {
                            self.error(at, InvalidConstantLiteral::diag("a non-number", kind.name()));
                            return self.poison_attr();
                        }
                    });
                }
                if bits.len() == 1 && count > 1 {
                    bits = vec![bits[0]; count];
                }
                Some(DenseData::Floats(bits))
            }
            // integers wider than 64 bits and the signed and unsigned ones
            Some(Type::Integer(bits) | Type::Signed(bits) | Type::Unsigned(bits)) if (1..=128).contains(&bits) => {
                if !self.element_count_ok(scalars.len(), count, was_list, at) {
                    return self.poison_attr();
                }
                let unsigned = matches!(elem_ty, Some(Type::Unsigned(_)));
                let mut values = Vec::with_capacity(count);
                for s in &scalars {
                    let v = match s {
                        Scalar::Int(i) => i.clone(),
                        Scalar::Bool(b) => Integer::from(*b as i32),
                        _ => {
                            self.error(at, InvalidConstantLiteral::diag("a non-integer", &format!("i{bits}")));
                            return self.poison_attr();
                        }
                    };
                    if !int_fits(&v, bits) {
                        self.error(at, IntegerLiteralOutOfRange::diag(&v.to_string(), &format!("i{bits}")));
                        return self.poison_attr();
                    }
                    let raw = v.to_i128().unwrap_or(0);
                    values.push(if bits >= 128 {
                        raw
                    } else if unsigned {
                        raw & ((1i128 << bits) - 1)
                    } else {
                        (raw << (128 - bits)) >> (128 - bits)
                    });
                }
                if values.len() == 1 && count > 1 {
                    values = vec![values[0]; count];
                }
                Some(DenseData::Ints(values))
            }
            _ if !scalars.is_empty() && scalars.iter().all(|s| matches!(s, Scalar::Str(_))) => {
                if !self.element_count_ok(scalars.len(), count, was_list, at) {
                    return self.poison_attr();
                }
                let mut texts: Vec<_> = scalars
                    .iter()
                    .filter_map(|s| match s {
                        Scalar::Str(id) => Some(*id),
                        _ => None,
                    })
                    .collect();
                // a lone string is a splat of the whole shape
                if texts.len() == 1 && count > 1 {
                    texts = vec![texts[0]; count];
                }
                Some(DenseData::Strings(texts))
            }
            _ => {
                self.unsupported(at, "`dense` of this element type");
                None
            }
        };
        match data {
            Some(data) => self.intern_attr(AttrValue::Dense {
                ty,
                data,
                span: NO_SPAN,
            }),
            None => self.poison_attr(),
        }
    }

    /// Collects the scalars of a possibly nested list. `was_list` is whether any list was seen.
    fn flatten(&mut self, node: NodeId, out: &mut Vec<Scalar>, was_list: &mut bool) -> bool {
        let inner = if self.kind(node) == NodeKind::AttrValue {
            match self.child_nodes(node).first().copied() {
                Some(n) => n,
                None => return false,
            }
        } else {
            node
        };
        match self.kind(inner) {
            NodeKind::AttrList => {
                *was_list = true;
                for item in self.child_nodes(inner) {
                    if !self.flatten(item, out, was_list) {
                        return false;
                    }
                }
                true
            }
            NodeKind::Literal => match self.literal(inner) {
                Some(AttrValue::Int(id, _)) => {
                    out.push(Scalar::Int(self.buf.value_store.get_int(&id).clone()));
                    true
                }
                Some(AttrValue::Real(id, _)) => {
                    out.push(Scalar::Real(self.buf.value_store.get_real(&id).clone()));
                    true
                }
                Some(AttrValue::Bool(b, _)) => {
                    out.push(Scalar::Bool(b));
                    true
                }
                Some(AttrValue::Str(s, _)) => {
                    out.push(Scalar::Str(s));
                    true
                }
                Some(_) => {
                    let at = self.at(inner);
                    self.unsupported(at, "this element in `dense`");
                    false
                }
                None => false,
            },
            _ => {
                let at = self.at(inner);
                self.unsupported(at, "this element in `dense`");
                false
            }
        }
    }

    fn element_count_ok(&mut self, got: usize, count: usize, was_list: bool, at: Where) -> bool {
        // a lone scalar is a splat of the whole shape
        if (!was_list && got == 1) || got == count {
            return true;
        }
        self.error(at, DenseElementCount::diag(got, count));
        false
    }

    fn dense_ints(
        &mut self,
        scalars: &[Scalar],
        bits: u32,
        count: usize,
        was_list: bool,
        at: Where,
    ) -> Option<DenseData> {
        if !self.element_count_ok(scalars.len(), count, was_list, at) {
            return None;
        }
        let mut values = Vec::with_capacity(scalars.len());
        for s in scalars {
            let v = match s {
                Scalar::Int(i) => i.clone(),
                Scalar::Bool(b) => Integer::from(*b as i32),
                Scalar::Str(_) => {
                    self.error(at, InvalidConstantLiteral::diag("a string", &format!("i{bits}")));
                    return None;
                }
                Scalar::Real(r) => {
                    self.error(
                        at,
                        InvalidConstantLiteral::diag(&r.to_string(), &format!("i{bits}")),
                    );
                    return None;
                }
            };
            if !int_fits(&v, bits) {
                self.error(
                    at,
                    IntegerLiteralOutOfRange::diag(&v.to_string(), &format!("i{bits}")),
                );
                return None;
            }
            // canonical form: sign extended from the element width, so `255` and `-1` are one
            // value in an `i8`
            let raw = v.to_i128().unwrap_or(0) as i64;
            let shift = 64 - bits;
            values.push((raw << shift) >> shift);
        }
        Some(self.finish_dense(
            values,
            count,
            |me, v| pack_ints(me.ctx, bits, v.into_iter()),
            |v| AttrValue::Int(v, NO_SPAN),
            bits,
        ))
    }

    fn dense_floats(
        &mut self,
        scalars: &[Scalar],
        bits: u32,
        count: usize,
        was_list: bool,
        at: Where,
    ) -> Option<DenseData> {
        if !self.element_count_ok(scalars.len(), count, was_list, at) {
            return None;
        }
        let mut values = Vec::with_capacity(scalars.len());
        for s in scalars {
            values.push(match s {
                Scalar::Real(r) => real_to_f64(r),
                Scalar::Int(i) => i.to_f64(),
                Scalar::Str(_) => {
                    self.error(at, InvalidConstantLiteral::diag("a string", &format!("f{bits}")));
                    return None;
                }
                Scalar::Bool(_) => {
                    self.error(
                        at,
                        InvalidConstantLiteral::diag("bool", &format!("f{bits}")),
                    );
                    return None;
                }
            });
        }
        let same = values.windows(2).all(|w| w[0].to_bits() == w[1].to_bits());
        if same && (values.len() > 1 || count > 1) {
            // identical elements are stored once, whatever the spelling
            let splat = match scalars.first() {
                Some(Scalar::Real(r)) => {
                    AttrValue::Real(self.buf.value_store.intern_real(r.clone()), NO_SPAN)
                }
                Some(Scalar::Int(i)) => AttrValue::Real(
                    self.buf
                        .value_store
                        .intern_real(Real::new(i.clone(), Integer::from(0), true)),
                    NO_SPAN,
                ),
                _ => return None,
            };
            return Some(DenseData::Splat(Box::new(splat)));
        }
        Some(pack_floats(self.ctx, bits, values.into_iter()))
    }

    /// Splat when every element is equal, else packed.
    fn finish_dense(
        &mut self,
        values: Vec<i64>,
        count: usize,
        pack: impl FnOnce(&Self, Vec<i64>) -> DenseData,
        scalar: impl Fn(dark_lang_common::value_store::IntId) -> AttrValue,
        _bits: u32,
    ) -> DenseData {
        let same = values.windows(2).all(|w| w[0] == w[1]);
        if !values.is_empty() && same && (values.len() > 1 || count > 1) {
            let id = self.module.intern_int(values[0] as i128);
            return DenseData::Splat(Box::new(scalar(id)));
        }
        pack(self, values)
    }
}

fn is_type_kind(kind: NodeKind) -> bool {
    matches!(
        kind,
        NodeKind::BuiltinType
            | NodeKind::Type
            | NodeKind::TypeRef
            | NodeKind::FuncType
            | NodeKind::SymbolType
    )
}

/// Whether `v` is representable in `bits` bits, as signed or unsigned.
fn int_fits(v: &Integer, bits: u32) -> bool {
    if bits >= 128 {
        return true;
    }
    match v.to_i128() {
        Some(x) => x >= -(1i128 << (bits - 1).min(126)) && x < (1i128 << bits.min(126)),
        None => false,
    }
}

pub(crate) fn real_to_f64(r: &Real) -> f64 {
    if r.is_decimal {
        r.to_string().parse().unwrap_or(f64::NAN)
    } else {
        let exp = r.exponent.to_i32().unwrap_or(0);
        r.mantissa.to_f64() * 2f64.powi(exp)
    }
}
