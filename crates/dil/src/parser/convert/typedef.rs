//! `type.def` symbols and their applications in types: `@matrix<i32, 4, 4>`.
//!
//! A definition is a symbol that names a type with parameters:
//!
//! ```text
//! type.def @matrix = tensor<#gen.v<1>x#gen.v<2>x!gen.t<0>>
//! type.def @list = tuple<!gen.t<0>, @list<!gen.t<0>>>        recursive
//! ```
//!
//! Its parameters are the ones its body uses (`doc/generics.md`).
//!
//! An application is replaced by the definition's body with the arguments substituted, so the
//! module only ever holds the expanded type. A definition that mentions itself cannot be
//! expanded: it stays as `Type::Apply`, a nominal type with the definition's identity.
//!
//! Definitions may be used before they are written, at any depth of `module`s, so they are
//! collected before anything else is converted. Each gets a placeholder op, which converting the
//! real `type.def` op later reuses.

use dark_lang_diagnostics::errors::diganostic_error::{
    ConstraintNotSatisfied, GenericArgCount, UnresolvedSymbol,
};
use smallvec::SmallVec;

use super::*;
use crate::parser::ir::{
    attr::AttrValue,
    ids::OpId,
    op::Op,
    types::{Binding, Bindings, Bound, GenericArg, GenericVar, Type, subst},
};

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum DefState {
    Pending,
    /// being converted: an application of it from its own body is a recursion
    Active,
    Done,
}

#[derive(Clone)]
pub(super) struct TypeDef {
    pub node: NodeId,
    pub op: OpId,
    pub state: DefState,
    pub params: Vec<GenericVar>,
    pub body: TypeId,
    pub recursive: bool,
}

/// What `type.def` conversion needs to know about a definition.
pub struct TypeDefInfo {
    pub params: Vec<GenericVar>,
    pub body: TypeId,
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

impl Converter<'_> {
    // MARK: Collecting

    /// The children of `container` that collecting looks at: the ones that can hold more ops, and
    /// ops that are a `type.def`, a `type.trait` or a `module`. Most ops
    /// are none of these, so a pass over many is split across threads and keeps only the few.
    fn relevant_children(&self, container: NodeId) -> Vec<NodeId> {
        use rayon::prelude::*;
        let (cst, buf) = (self.cst, &*self.buf);
        let children = cst.children_of(container);
        let pick = |c: CstChild| match c {
            CstChild::Node(n) if is_relevant(cst, buf, n) => Some(n),
            _ => None,
        };
        if self.par && children.len() >= 16 * 1024 {
            children.par_iter().filter_map(pick).collect()
        } else {
            children.iter().filter_map(pick).collect()
        }
    }

    /// Finds every `type.def` (inside `module`s too) and gives it a placeholder op.
    pub(super) fn collect_type_defs(&mut self, container: NodeId, table: &mut Vec<String>) {
        for item in self.relevant_children(container) {
            match self.kind(item) {
                NodeKind::Op => {}
                // a block or region around more ops
                NodeKind::Region | NodeKind::Block => {
                    self.collect_type_defs(item, table);
                    continue;
                }
                _ => continue,
            }
            let Some(name_node) = self.find(item, NodeKind::Name) else {
                continue;
            };
            let written_as_string = self
                .child_tokens(name_node)
                .first()
                .is_some_and(|&t| self.token_kind(t) == Tok::StringLiteral);
            if written_as_string {
                continue;
            }
            let op_name = self.name_text(name_node);
            match op_name.as_str() {
                "type.def" => {
                    let Some(sym) = self.symbol_name_of(item) else {
                        continue;
                    };
                    let mut key = table.clone();
                    key.push(sym);
                    if self.type_defs.contains_key(&key) {
                        continue; // the symbol pass reports the duplicate
                    }
                    let mut td_op = Op::new(self.module.intern_string("type.def"));
                    td_op.op_id = crate::parser::ir::dialect::op_id::TypeOp::DEF;
                    let op = self.module.add_op(td_op);
                    self.predeclared.insert(item, op);
                    self.type_defs.insert(
                        key.clone(),
                        TypeDef {
                            node: item,
                            op,
                            state: DefState::Pending,
                            params: Vec::new(),
                            body: TypeId::POISON,
                            recursive: false,
                        },
                    );
                    self.type_def_keys.insert(item, key);
                }
                // traits are defined up front too, so a bound can name one written later
                "type.trait" => {
                    if let Some(sym) = self.symbol_name_of(item) {
                        let members: Vec<String> = self
                            .child_nodes(item)
                            .into_iter()
                            .filter(|&n| self.kind(n) == NodeKind::Name)
                            .skip(1)
                            .map(|n| self.name_text(n))
                            .collect();
                        self.ctx
                            .extension::<crate::parser::ir::traits::TraitTable>()
                            .define(&sym, members);
                    }
                }
                "module" => {
                    table.push(self.symbol_name_of(item).unwrap_or_default());
                    self.collect_type_defs(item, table);
                    table.pop();
                }
                _ => {}
            }
        }
    }

    /// `@name` written right after an op's name.
    fn symbol_name_of(&self, op_node: NodeId) -> Option<String> {
        let sym = self.find(op_node, NodeKind::SymboldRef)?;
        let name = self.find(sym, NodeKind::Name)?;
        Some(self.name_text(name))
    }

    /// The names of the modules around `block`, outermost first: where a bare `@name` is looked
    /// up.
    fn table_path(&self, block: BlockId) -> Vec<String> {
        let mut path = Vec::new();
        let mut at = block;
        while let Some(table) = self.module.enclosing_table(at) {
            if table == self.module.root {
                break;
            }
            let op = self.module.op(table);
            path.push(if op.sym_name.is_valid() {
                self.module.get_ident(op.sym_name).to_owned()
            } else {
                String::new()
            });
            at = op.parent;
        }
        path.reverse();
        path
    }

    // MARK: Converting a definition

    /// Converts the definition `key` (once): its parameters and its body.
    pub(super) fn complete_type_def(&mut self, key: &[String]) {
        let Some(def) = self.type_defs.get_mut(key) else {
            return;
        };
        if def.state != DefState::Pending {
            return;
        }
        def.state = DefState::Active;
        let node = def.node;

        // the parameters are the ones the body uses
        let body = self
            .child_nodes(node)
            .into_iter()
            .find(|&n| is_type_kind(self.kind(n)))
            .map(|n| self.type_node(n))
            .unwrap_or(TypeId::POISON);
        let params = self.params_used(&[body], |conv| conv.loc(node));

        if let Some(def) = self.type_defs.get_mut(key) {
            def.params = params;
            def.body = body;
            def.state = DefState::Done;
        }
    }

    /// For the `type.def` op under conversion: its parameters and body.
    pub(super) fn type_def_info(&mut self, node: NodeId) -> Option<TypeDefInfo> {
        let key = self.type_def_keys.get(&node)?.clone();
        self.complete_type_def(&key);
        let def = self.type_defs.get(&key)?;
        Some(TypeDefInfo {
            params: def.params.clone(),
            body: def.body,
        })
    }

    // MARK: Applying

    /// `@name<args>` in type position.
    pub(super) fn apply_type_def(&mut self, node: NodeId) -> TypeId {
        let at = self.loc(node);
        let Some(sym) = self.find(node, NodeKind::SymboldRef) else {
            return TypeId::POISON;
        };
        let segments: Vec<String> = self
            .child_nodes(sym)
            .into_iter()
            .filter(|&n| self.kind(n) == NodeKind::Name)
            .map(|n| self.name_text(n))
            .collect();
        let display = segments
            .iter()
            .map(|s| format!("@{s}"))
            .collect::<Vec<_>>()
            .join("::");

        let mut key = self.table_path(self.cur_block);
        key.extend(segments);
        if !self.type_defs.contains_key(&key) {
            self.error(at, UnresolvedSymbol::diag(&display));
            return TypeId::POISON;
        }
        self.complete_type_def(&key);

        // arguments, in the scope of the application
        let args: Vec<GenericArg> = match self.find(node, NodeKind::GenericArgs) {
            Some(list) => self
                .child_nodes(list)
                .into_iter()
                .map(|n| self.generic_arg(n))
                .collect(),
            None => Vec::new(),
        };

        let (op, params, body, state, recursive) = {
            let d = &self.type_defs[&key];
            (d.op, d.params.clone(), d.body, d.state, d.recursive)
        };
        // while a definition is being converted its parameters are not known yet: an application
        // of itself from its own body takes whatever it is given
        if state != DefState::Active {
            if args.len() != params.len() {
                self.error(at, GenericArgCount::diag(&display, params.len(), args.len()));
                return TypeId::POISON;
            }
            if !self.check_args(&params, &args, at) {
                return TypeId::POISON;
            }
        }

        if state == DefState::Active {
            if let Some(d) = self.type_defs.get_mut(&key) {
                d.recursive = true;
            }
            return self.intern(Type::Apply {
                def: op,
                args: args.into_iter().collect::<SmallVec<_>>(),
            });
        }
        if recursive {
            return self.intern(Type::Apply {
                def: op,
                args: args.into_iter().collect::<SmallVec<_>>(),
            });
        }

        let mut bindings = Bindings::new();
        for (i, arg) in args.iter().enumerate() {
            bindings.insert_at(
                i as u32,
                match *arg {
                    GenericArg::Type(t) => Binding::Type(t),
                    GenericArg::Param(p) => Binding::Param(p),
                    GenericArg::Const(c) => match self.ctx.get_attr(c) {
                        Some(AttrValue::Int(id, _)) => self
                            .module
                            .integer(*id)
                            .and_then(|n| n.to_u64())
                            .map_or(Binding::Const(c), Binding::Extent),
                        _ => Binding::Const(c),
                    },
                },
            );
        }
        subst(self.ctx, body, &bindings)
    }

    /// One argument of an application: a type, a constant, or a parameter passed through.
    fn generic_arg(&mut self, node: NodeId) -> GenericArg {
        let inner = if self.kind(node) == NodeKind::AttrValue {
            match self.child_nodes(node).first().copied() {
                Some(first) if is_type_kind(self.kind(first)) => first,
                _ => node,
            }
        } else {
            node
        };
        if is_type_kind(self.kind(inner)) {
            return GenericArg::Type(self.type_node(inner));
        }
        // `#gen.v<1>`: a value parameter of the symbol around the application, passed on
        let text = self.node_spelling(inner);
        if let Some(body) = text.strip_prefix(&format!("#{}", crate::parser::dialects::generic::VALUE_PARAM)) {
            let at = self.loc(inner);
            if let Some(var) = self.value_param(body, at) {
                return GenericArg::Param(var);
            }
        }
        GenericArg::Const(self.attr_node(inner))
    }

    /// Each argument must be the kind its parameter is, and satisfy its constraint.
    fn check_args(&mut self, params: &[GenericVar], args: &[GenericArg], at: Where) -> bool {
        let mut ok = true;
        for (param, arg) in params.iter().zip(args) {
            let shown = match arg {
                GenericArg::Type(t) => self.type_str(*t),
                GenericArg::Const(_) => "a constant".to_owned(),
                GenericArg::Param(_) => "a constant parameter".to_owned(),
            };
            let good = match (param.bound, arg) {
                (Bound::Trait(_), GenericArg::Type(t)) => {
                    let c = param.trait_name(self.ctx).unwrap_or("type");
                    self.satisfies(c, *t)
                }
                (Bound::Value(_), GenericArg::Const(_) | GenericArg::Param(_)) => true,
                _ => false,
            };
            if !good {
                let wanted = match param.bound {
                    Bound::Trait(_) => param.trait_name(self.ctx).unwrap_or("type").to_owned(),
                    Bound::Value(t) => format!("a constant of type {}", self.type_str(t)),
                };
                let name = self.param_str(*param);
                self.error(
                    at,
                    ConstraintNotSatisfied::diag(&shown, &name, &wanted),
                );
                ok = false;
            }
        }
        ok
    }
}

/// Whether collecting has anything to do with `item` (see `relevant_children`); true when in
/// doubt, so it only has to be right about the ops it rules out.
fn is_relevant(cst: &Cst, buf: &TokenizedBuffer, item: NodeId) -> bool {
    match cst.node(item).kind {
        NodeKind::Region | NodeKind::Block => true,
        NodeKind::Op => {
            let mut name = None;
            for c in cst.children_of(item) {
                if let CstChild::Node(n) = c {
                    if cst.node(n).kind == NodeKind::Name && name.is_none() {
                        name = Some(n);
                    }
                }
            }
            let Some(name) = name else {
                return false;
            };
            let tokens = cst.children_of(name).iter().filter_map(|c| match c {
                CstChild::Token(t) => Some(t),
                CstChild::Node(_) => None,
            });
            let mut tokens = tokens.peekable();
            // written as a string: the generic form, which has no custom name
            if tokens
                .peek()
                .is_some_and(|&t| buf.get_kind(t) == Tok::StringLiteral)
            {
                return false;
            }
            let text: String = tokens.map(|t| buf.get_token_text(t).into_owned()).collect();
            matches!(text.as_str(), "type.def" | "type.trait" | "module")
        }
        _ => false,
    }
}
