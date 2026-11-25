//! Types: builtin (`i32`, `tensor<4x?xf32>`, `(i32) -> i32`), dialect (`!ns.name<…>`) and alias
//! references.

use dark_lang_diagnostics::errors::diganostic_error::{DuplicateField, InvalidShape, UnknownType};
use smallvec::SmallVec;

use super::*;
use crate::parser::ir::{
    dialect::{dialect::ParseContext, ids::DialectPayload, reg::DialectId},
    types::{AggKind, Dim, Field, FloatKind, Type, TypeSig, VecDim},
};

/// One dimension as written, before it is checked against the type it belongs to.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum RawDim {
    /// `*`: the rank is unknown (the only entry of such a shape).
    Unranked,
    Param(crate::parser::ir::types::GenericVar),
    Fixed(u64),
    Dynamic,
    Scalable(u32),
}

impl Converter<'_> {
    pub(super) fn intern(&self, ty: Type) -> TypeId {
        self.ctx.intern_type(ty)
    }

    /// Converts any node that can stand in type position.
    pub(super) fn type_node(&mut self, node: NodeId) -> TypeId {
        match self.kind(node) {
            NodeKind::BuiltinType => self.builtin_type(node),
            NodeKind::Type => self.dialect_type(node),
            NodeKind::TypeRef => {
                let at = self.loc(node);
                match self.find(node, NodeKind::Name) {
                    Some(name) => {
                        let name = self.name_text(name);
                        self.type_alias(&name, at)
                    }
                    None => TypeId::POISON,
                }
            }
            NodeKind::FuncType => self.func_type(node),
            NodeKind::SymbolType => self.apply_type_def(node),
            // an attribute value that is a type: `AttrValue(BuiltinType …)`
            NodeKind::AttrValue => match self.child_nodes(node).first().copied() {
                Some(inner) => self.type_node(inner),
                None => TypeId::POISON,
            },
            // reported by the parser
            _ => TypeId::POISON,
        }
    }

    fn builtin_type(&mut self, node: NodeId) -> TypeId {
        let at = self.loc(node);
        let Some(name) = self.find(node, NodeKind::Name) else {
            return TypeId::POISON;
        };
        let name = self.name_text(name);
        let params = self.find(node, NodeKind::TypeParams);
        self.builtin_named(&name, params, at)
    }

    /// Whether the bare word `name` names a type here (`i32`, `index`, a local alias, a generic parameter); a word that does not is an enumerator
    /// in an attribute (`#linalg.elementwise_kind<add>`).
    pub(super) fn is_type_word(&self, name: &str) -> bool {
        scalar_type(name).is_some() || self.local_type(name).is_some() || self.type_param(name).is_some()
    }

    fn builtin_named(&mut self, name: &str, params: Option<NodeId>, at: Where) -> TypeId {
        match name {
            "tensor" | "memref" | "vector" => self.shaped(name, params, at),
            "array" => self.array(params, at),
            "complex" => {
                let types = self.param_types(params);
                match types.as_slice() {
                    [inner] => self.intern(Type::Complex(*inner)),
                    _ => {
                        self.unsupported(at, "`complex` with other than one element type");
                        TypeId::POISON
                    }
                }
            }
            "token" => self.intern(Type::Token),
            "mxi8" => self.intern(Type::Mxi8),
            "opaque" => {
                let texts: Vec<String> = match params {
                    Some(p) => self
                        .child_nodes(p)
                        .into_iter()
                        .map(|n| self.name_text(n))
                        .collect(),
                    None => Vec::new(),
                };
                match texts.as_slice() {
                    [dialect, text] => {
                        let (dialect, text) =
                            (self.module.intern_string(dialect), self.module.intern_string(text));
                        self.intern(Type::Opaque { dialect, text })
                    }
                    _ => {
                        self.unsupported(at, "`opaque` with other than a dialect and a text");
                        TypeId::POISON
                    }
                }
            }
            // the unit type: a struct with no fields
            "none" => self.intern(Type::Aggregate {
                kind: AggKind::Struct,
                fields: SmallVec::new(),
                repr: crate::parser::ir::types::Repr::default(),
            }),
            "tuple" => {
                // a tuple is a struct whose fields are named by position, and is laid out as any struct is (`tuple<A, B>` is `struct<0: A, 1: B>`);
                // C's is the tuple of `!llvm.struct<(A, B)>`, which is `struct<c, 0: A, 1: B>` and is written `tuple<c, A, B>` (a layout word first, as a struct has it)
                let mut repr = crate::parser::ir::types::Repr::default();
                let mut elements = Vec::new();
                if let Some(params) = params {
                    for (at, n) in self.child_nodes(params).into_iter().enumerate() {
                        // a bare word first is the layout, as in a struct (so a type alias called `c`, `reorder` or `packed` cannot be the first element)
                        if at == 0 && self.kind(n) == NodeKind::Name {
                            let word = match self.name_text(n).as_str() {
                                "c" => Some(crate::parser::ir::types::Repr::C),
                                "reorder" => Some(crate::parser::ir::types::Repr::Reorder),
                                "packed" => Some(crate::parser::ir::types::Repr::Packed),
                                _ => None,
                            };
                            if let Some(word) = word {
                                repr = word;
                                continue;
                            }
                        }
                        elements.push(self.type_node(n));
                    }
                }
                let fields = elements
                    .into_iter()
                    .enumerate()
                    .map(|(i, ty)| Field {
                        name: self.module.intern_string(&i.to_string()),
                        ty,
                    })
                    .collect();
                self.intern(Type::Aggregate { kind: AggKind::Struct, fields, repr })
            }
            "struct" | "union" => {
                let kind = if name == "struct" {
                    AggKind::Struct
                } else {
                    AggKind::Union
                };
                self.aggregate(kind, params)
            }
            _ if self.local_type(name).is_some() => self.local_type(name).unwrap_or(TypeId::POISON),
            _ => match self
                .type_param(name)
                .map(Type::Generic)
                .or_else(|| scalar_type(name))
            {
                Some(ty) => self.intern(ty),
                None => {
                    self.error(at, UnknownType::diag(name));
                    TypeId::POISON
                }
            },
        }
    }

    /// `struct<x: f32, y: T>`: the `Field` children of a `TypeParams` node. A bare word among them says how it is laid
    /// out: `struct<packed, a: i8, b: i32>`, `struct<c, …>` for C's layout, or none (the language's, which is `reorder`).
    fn aggregate(&mut self, kind: AggKind, params: Option<NodeId>) -> TypeId {
        use crate::parser::ir::types::Repr;
        let mut fields: SmallVec<[Field; 3]> = SmallVec::new();
        let mut repr = Repr::default();
        let Some(params) = params else {
            return self.intern(Type::Aggregate { kind, fields, repr });
        };
        for f in self.child_nodes(params) {
            if self.kind(f) != NodeKind::Field {
                // a word that is not a field: the layout
                match self.name_text(f).as_str() {
                    "c" => repr = Repr::C,
                    "reorder" => repr = Repr::Reorder,
                    "packed" => repr = Repr::Packed,
                    other => {
                        let at = self.loc(f);
                        self.unsupported(
                            at,
                            &format!(
                                "`{other}` in a {}: the layout is `c`, `reorder` or `packed`",
                                kind.name()
                            ),
                        );
                    }
                }
                continue;
            }
            let parts = self.child_nodes(f);
            let (Some(&n), Some(&t)) = (parts.first(), parts.get(1)) else {
                continue;
            };
            let at = self.loc(n);
            let text = self.name_text(n);
            let name = self.module.intern_string(&text);
            let ty = self.type_node(t);
            if fields.iter().any(|g| g.name == name) {
                self.error(at, DuplicateField::diag(&text));
                continue;
            }
            fields.push(Field { name, ty });
        }
        if repr == Repr::Packed {
            for f in fields.iter().filter(|f| {
                !crate::parser::ir::layout::packable(self.ctx, f.ty) && f.ty != TypeId::POISON
            }) {
                let at = self.loc(params);
                self.unsupported(at, &format!("field `{}` in a packed {}: it holds integers, floats, pointers and packed aggregates only", self.module.get_string(f.name), kind.name()));
            }
        }
        let made = self.intern(Type::Aggregate { kind, fields, repr });
        if repr == Repr::Packed
            && crate::parser::ir::layout::bit_size(&self.module, self.ctx, made)
                .is_some_and(|bits| bits > 128)
        {
            let at = self.loc(params);
            self.unsupported(
                at,
                &format!("a packed {} of more than 128 bits", kind.name()),
            );
        }
        made
    }

    /// The type children of a `TypeParams` node.
    fn param_types(&mut self, params: Option<NodeId>) -> Vec<TypeId> {
        let Some(params) = params else {
            return Vec::new();
        };
        self.child_nodes(params)
            .into_iter()
            .map(|n| self.type_node(n))
            .collect()
    }

    /// `array<4xf32>`: one fixed dimension and an element.
    fn array(&mut self, params: Option<NodeId>, at: Where) -> TypeId {
        match self.shaped("memref", params, at) {
            t if t == TypeId::POISON => t,
            t => match self.ctx.get_type(t).cloned() {
                Some(Type::Memref { elem, dims, .. })
                    if matches!(dims.as_slice(), [Dim::Fixed(_) | Dim::Param(_)]) =>
                {
                    self.intern(Type::Array { elem, len: dims[0] })
                }
                _ => {
                    self.error(at, InvalidShape::diag("array<NxT> (one fixed length or a parameter)"));
                    TypeId::POISON
                }
            },
        }
    }

    fn shaped(&mut self, kind: &str, params: Option<NodeId>, at: Where) -> TypeId {
        let Some(params) = params else {
            self.error(at, InvalidShape::diag(""));
            return TypeId::POISON;
        };
        let items = self.child_nodes(params);
        let Some((&first, rest)) = items.split_first() else {
            self.error(at, InvalidShape::diag(""));
            return TypeId::POISON;
        };

        // `tensor<NxT>`: a dimension run that starts with a constant parameter lexes as one
        // identifier, so it arrives as a type
        let param_run = (self.kind(first) == NodeKind::BuiltinType
            && self.find(first, NodeKind::TypeParams).is_none())
        .then(|| self.find(first, NodeKind::Name))
        .flatten()
        .map(|n| self.name_text(n))
        .filter(|text| self.const_dim_param(text).is_some());

        let (dims, elem) = if let Some(text) = param_run {
            let at = self.loc(first);
            match self.shape_from_text(text, Vec::new(), at) {
                Some(parsed) => parsed,
                None => return TypeId::POISON,
            }
        } else if self.kind(first) == NodeKind::ShapeDims {
            match self.shape_dims(first) {
                Some(parsed) => parsed,
                None => return TypeId::POISON,
            }
        } else {
            // `tensor<f32>`: no dimensions
            (Vec::new(), self.type_node(first))
        };

        let attrs = match rest {
            [] => AttrId::INVALID,
            [one] => self.attr_node(*one),
            many => {
                let values: Vec<_> = many
                    .iter()
                    .map(|&n| {
                        let id = self.attr_node(n);
                        self.ctx.get_attr(id).cloned().unwrap_or_default()
                    })
                    .collect();
                self.ctx
                    .intern_attr(crate::parser::ir::attr::AttrValue::List(
                        values,
                        crate::parser::ir::loc::TokenSpanIndex::INVALID,
                    ))
            }
        };

        if matches!(dims.as_slice(), [RawDim::Unranked]) {
            if kind == "vector" {
                self.error(
                    at,
                    InvalidShape::diag("*x (only tensors and memrefs can be unranked)"),
                );
                return TypeId::POISON;
            }
            return self.intern(Type::Unranked {
                memref: kind == "memref",
                elem,
            });
        }

        if kind == "vector" {
            let mut out: SmallVec<[VecDim; 2]> = SmallVec::new();
            for d in dims {
                match d {
                    RawDim::Fixed(n) if n <= u32::MAX as u64 => out.push(VecDim::Fixed(n as u32)),
                    RawDim::Param(var) => out.push(VecDim::Param(var)),
                    RawDim::Scalable(n) => out.push(VecDim::Scalable(n)),
                    other => {
                        self.error(at, InvalidShape::diag(&format!("{other:?}")));
                        return TypeId::POISON;
                    }
                }
            }
            return self.intern(Type::Vector { elem, dims: out });
        }

        let mut out: SmallVec<[Dim; 2]> = SmallVec::new();
        for d in dims {
            match d {
                RawDim::Fixed(n) => out.push(Dim::Fixed(n)),
                RawDim::Param(var) => out.push(Dim::Param(var)),
                RawDim::Dynamic => out.push(Dim::Dynamic),
                RawDim::Scalable(_) | RawDim::Unranked => {
                    self.error(
                        at,
                        InvalidShape::diag("[n] (scalable dimensions are for vectors)"),
                    );
                    return TypeId::POISON;
                }
            }
        }
        if kind == "tensor" {
            self.intern(Type::Tensor {
                elem,
                dims: out,
                attrs,
            })
        } else {
            self.intern(Type::Memref {
                elem,
                dims: out,
                attrs,
            })
        }
    }

    /// `4x?xf32`, `2x[4]xf32`, `2xvector<4xf32>`, `2x!ns.t<1>`: the glued tokens of a
    /// `ShapeDims` node, split into dimensions and the element type.
    fn shape_dims(&mut self, node: NodeId) -> Option<(Vec<RawDim>, TypeId)> {
        let at = self.loc(node);
        let text: String = self
            .child_tokens(node)
            .iter()
            .map(|&t| self.tok_str(t).into_owned())
            .collect();
        let nested = self.child_nodes(node);
        self.shape_from_text(text, nested, at)
    }

    /// The dimension run `text` (`4x?xf32`, `NxT`) and the nodes that follow it inside the
    /// `ShapeDims` (the element's own parameters, or a dialect element type).
    fn shape_from_text(
        &mut self,
        text: String,
        nested: impl AsRef<[NodeId]>,
        at: Where,
    ) -> Option<(Vec<RawDim>, TypeId)> {
        let nested = nested.as_ref();
        let bytes = text.as_bytes();
        let mut i = 0;
        let mut dims = Vec::new();
        // `*xT`: the rank is not known
        if text.starts_with("*x") {
            dims.push(RawDim::Unranked);
            i = 2;
        }
        while i < bytes.len() && !matches!(dims.first(), Some(RawDim::Unranked)) {
            let dim = match bytes[i] {
                b'0'..=b'9' => {
                    let start = i;
                    while i < bytes.len() && bytes[i].is_ascii_digit() {
                        i += 1;
                    }
                    match text[start..i].parse::<u64>() {
                        Ok(n) => RawDim::Fixed(n),
                        Err(_) => {
                            self.error(at, InvalidShape::diag(&text));
                            return None;
                        }
                    }
                }
                b'?' => {
                    i += 1;
                    RawDim::Dynamic
                }
                b'[' => {
                    let start = i + 1;
                    let Some(close) = text[start..].find(']') else {
                        self.error(at, InvalidShape::diag(&text));
                        return None;
                    };
                    let digits = &text[start..start + close];
                    i = start + close + 1;
                    match digits.parse::<u32>() {
                        Ok(n) => RawDim::Scalable(n),
                        Err(_) => {
                            self.error(at, InvalidShape::diag(&text));
                            return None;
                        }
                    }
                }
                _ => match self.const_dim_param(&text[i..]) {
                    // `NxT`: a constant parameter used as a dimension
                    Some((len, var)) => {
                        i += len;
                        RawDim::Param(var)
                    }
                    None => break,
                },
            };
            dims.push(dim);
            if i < bytes.len() && bytes[i] == b'x' {
                i += 1;
            } else {
                self.error(at, InvalidShape::diag(&text));
                return None;
            }
        }

        let elem_name = &text[i..];
        let elem = if elem_name.is_empty() {
            // the element type is the dialect type that ends the run
            match nested
                .iter()
                .find(|&&n| self.kind(n) != NodeKind::TypeParams)
            {
                Some(&ty) => self.type_node(ty),
                None => {
                    self.error(at, InvalidShape::diag(&text));
                    return None;
                }
            }
        } else {
            let params = nested
                .iter()
                .copied()
                .find(|&n| self.kind(n) == NodeKind::TypeParams);
            self.builtin_named(elem_name, params, at)
        };
        Some((dims, elem))
    }

    fn func_type(&mut self, node: NodeId) -> TypeId {
        let items = self.child_nodes(node);
        let mut lists = items.into_iter();
        let inputs = match lists.next() {
            Some(list) => self.type_list(list),
            None => SmallVec::new(),
        };
        let outputs = match lists.next() {
            Some(list) => self.type_list(list),
            None => SmallVec::new(),
        };
        self.intern(Type::Func(TypeSig { inputs, outputs }))
    }

    /// An `ExprList` of types, or a single type node.
    pub(super) fn type_list(&mut self, node: NodeId) -> SmallVec<[TypeId; 1]> {
        if self.kind(node) == NodeKind::ExprList {
            self.child_nodes(node)
                .into_iter()
                .map(|n| self.type_node(n))
                .collect()
        } else {
            SmallVec::from_elem(self.type_node(node), 1)
        }
    }

    /// `!name`, `!ns.name<…>`: an alias (alias first, as in MLIR) or a dialect type.
    fn dialect_type(&mut self, node: NodeId) -> TypeId {
        let at = self.loc(node);
        let Some(name) = self.find(node, NodeKind::Name) else {
            return TypeId::POISON;
        };
        let name = self.name_text(name);
        let body = self.find(node, NodeKind::AttrDialect);

        if body.is_none() && self.has_type_alias(&name) {
            return self.type_alias(&name, at);
        }

        let dialect = self.lookup_dialect(&name, ParseContext::TypeInner);
        if let Some(d) = self.module.resolve_dialect(self.ctx, dialect).filter(|d| d.builtin_types().contains(&name.as_str())) {
            let params: Vec<TypeId> = match body {
                Some(b) => {
                    let nodes: Vec<NodeId> = self
                        .child_nodes(b)
                        .into_iter()
                        // a parameter is an attribute value; a type written there is its first child
                        .map(|n| if self.kind(n) == NodeKind::AttrValue { self.child_nodes(n).first().copied().unwrap_or(n) } else { n })
                        .filter(|&n| matches!(self.kind(n), NodeKind::BuiltinType | NodeKind::Type | NodeKind::TypeRef | NodeKind::FuncType))
                        .collect();
                    nodes.into_iter().map(|n| self.type_node(n)).collect()
                }
                None => Vec::new(),
            };
            let text = body.map(|b| self.node_spelling(b)).unwrap_or_default();
            match d.builtin_type(&name, &params, &text) {
                Some(crate::parser::ir::dialect::dialect::Builtin::Of(ty)) => return ty,
                Some(crate::parser::ir::dialect::dialect::Builtin::New(ty)) => return self.intern(ty),
                Some(crate::parser::ir::dialect::dialect::Builtin::Tuple(fields)) => {
                    let fields = fields
                        .into_iter()
                        .enumerate()
                        .map(|(i, ty)| Field { name: self.module.intern_string(&i.to_string()), ty })
                        .collect();
                    return self.intern(Type::Aggregate { kind: AggKind::Struct, fields, repr: crate::parser::ir::types::Repr::C });
                }
                Some(crate::parser::ir::dialect::dialect::Builtin::Array(elem, len)) => {
                    return self.intern(Type::Array { elem, len: Dim::Fixed(len) });
                }
                Some(crate::parser::ir::dialect::dialect::Builtin::Shaped(elem, dims)) => {
                    let elem = self.intern(elem);
                    return self.intern(Type::Memref { elem, dims: dims.into_iter().map(Dim::Fixed).collect(), attrs: AttrId::INVALID });
                }
                Some(crate::parser::ir::dialect::dialect::Builtin::IndexTensor(n)) => {
                    let elem = self.intern(Type::Index);
                    return self.intern(Type::Tensor { elem, dims: smallvec::smallvec![Dim::Fixed(n)], attrs: AttrId::INVALID });
                }
                Some(crate::parser::ir::dialect::dialect::Builtin::Extents) => {
                    let elem = self.intern(Type::Index);
                    return self.intern(Type::Tensor { elem, dims: smallvec::smallvec![Dim::Dynamic], attrs: AttrId::INVALID });
                }
                Some(crate::parser::ir::dialect::dialect::Builtin::Cell(elem)) => {
                    let elem = self.intern(elem);
                    return self.intern(Type::Memref { elem, dims: SmallVec::new(), attrs: AttrId::INVALID });
                }
                None => {}
            }
        }
        let payload = match body {
            Some(body) => {
                let params = self.attr_params(body);
                DialectPayload::from_i32s(params.value(), 0)
            }
            None => DialectPayload::INVALID,
        };
        let kind = self.module.intern_string(&name);
        self.intern(Type::Dialect {
            kind,
            dialect,
            payload,
        })
    }

    /// A name a `where` clause gave to a type.
    fn local_type(&self, name: &str) -> Option<TypeId> {
        self.local_types
            .iter()
            .rev()
            .find_map(|s| s.get(name).copied())
    }

    /// The type parameter `name` of an enclosing generic symbol.
    fn type_param(&self, name: &str) -> Option<crate::parser::ir::types::GenericVar> {
        self.generics
            .iter()
            .rev()
            .find_map(|scope| scope.get(name))
            .and_then(|g| (!g.is_const).then_some(g.var))
    }

    /// If `rest` starts with the name of a constant parameter followed by `x`, its length and
    /// the parameter (the longest such name).
    fn const_dim_param(&self, rest: &str) -> Option<(usize, crate::parser::ir::types::GenericVar)> {
        self.generics
            .iter()
            .flat_map(|scope| scope.iter())
            .filter(|(name, g)| {
                g.is_const && rest.starts_with(name.as_str()) && rest[name.len()..].starts_with('x')
            })
            .max_by_key(|(name, _)| name.len())
            .map(|(name, g)| (name.len(), g.var))
    }

    pub(super) fn lookup_dialect(&self, name: &str, ctx: ParseContext) -> DialectId {
        let slot = &self.dialect_lookups[match ctx {
            ParseContext::OpBody => 0,
            ParseContext::AttrAlias => 1,
            ParseContext::AttrValue => 2,
            ParseContext::TypeInner => 3,
        }];
        if let Some(&id) = slot.borrow().get(name) {
            return id;
        }
        let local = self.module.loc_reg.lookup(name, ctx);
        let id = if local.is_valid() {
            local
        } else {
            self.ctx.registry.read().lookup(name, ctx)
        };
        slot.borrow_mut().insert(name.to_owned(), id);
        id
    }
}

/// `iN`, `f32`, `index`, ...
fn scalar_type(name: &str) -> Option<Type> {
    if name == "index" {
        return Some(Type::Index);
    }
    if let Some(kind) = FloatKind::parse(name) {
        return Some(Type::Float(kind));
    }
    let (digits, make): (&str, fn(u32) -> Type) = if let Some(d) = name.strip_prefix("si") {
        (d, Type::Signed)
    } else if let Some(d) = name.strip_prefix("ui") {
        (d, Type::Unsigned)
    } else {
        (name.strip_prefix('i')?, Type::Integer)
    };
    if digits.is_empty() || !digits.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    match digits.parse::<u32>() {
        Ok(bits) if bits > 0 => Some(make(bits)),
        _ => None,
    }
}
