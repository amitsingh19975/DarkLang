//! Functions: declaring and defining them, calling them, returning from them.

use std::panic::Location;

use smallvec::SmallVec;

use super::{Attr, Block, Builder, IntoValues, NameScope, Op, Ty, Value, Values};
use crate::parser::ir::{
    attr::AttrValue,
    flags::OpFlags,
    ids::{BlockId, OpId, TypeId},
    loc::TokenSpanIndex,
    op::{RegionKind, Use},
    traits::TraitTable,
    types::{Binding, Bindings, Dim, GenericVar, Type, subst, unify},
    value::ValueDef,
};

const NO_SPAN: TokenSpanIndex = TokenSpanIndex::INVALID;

/// What a function takes and returns.
#[derive(Debug, Clone, PartialEq)]
pub struct FuncSig {
    pub inputs: Vec<Ty>,
    pub outputs: Vec<Ty>,
}

/// A parameter of a generic function.
#[derive(Debug, Clone, PartialEq)]
pub enum GenericParam {
    /// `T: integer`: a type, constrained by a trait.
    Type { name: String, constraint: String },
    /// `N: index`: a constant of this type.
    Const { name: String, ty: Ty },
}

impl GenericParam {
    pub fn name(&self) -> &str {
        match self {
            GenericParam::Type { name, .. } | GenericParam::Const { name, .. } => name,
        }
    }
}

/// The argument for a generic parameter at a call: `@f<i32, 16>`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum CalleeArg {
    Type(Ty),
    /// A constant (a dimension, say).
    Int(u64),
}

impl From<Ty> for CalleeArg {
    fn from(t: Ty) -> Self {
        CalleeArg::Type(t)
    }
}

impl From<u64> for CalleeArg {
    fn from(n: u64) -> Self {
        CalleeArg::Int(n)
    }
}

/// A function that was declared or defined, to call. Cheap to clone; stays valid for the whole
/// build.
#[derive(Debug, Clone)]
pub struct FuncRef {
    pub(crate) op: OpId,
    pub(crate) name: String,
    pub(crate) sig: FuncSig,
    pub(crate) generics: Vec<(GenericParam, GenericVar)>,
}

impl FuncRef {
    pub fn op(&self) -> Op {
        Op(self.op)
    }

    pub fn name(&self) -> &str {
        &self.name
    }

    pub fn sig(&self) -> &FuncSig {
        &self.sig
    }

    pub fn generics(&self) -> impl Iterator<Item = &GenericParam> {
        self.generics.iter().map(|(p, _)| p)
    }
}

/// A function being declared: its name, parameters, results and generic parameters. Made by
/// [`Builder::func`]; ended with [`define`](Self::define) (with a body) or
/// [`declare`](Self::declare) (without, for a function defined elsewhere).
#[must_use = "a function is only complete once `define` or `declare` has been called"]
pub struct FuncBuilder<'b> {
    b: &'b mut Builder,
    op: OpId,
    name: String,
    at: &'static Location<'static>,
    params: Vec<(String, Ty)>,
    rets: Vec<Ty>,
    generics: Vec<(GenericParam, GenericVar)>,
    visibility: Option<&'static str>,
    attrs: Vec<(String, Attr)>,
}

impl Builder {
    /// Starts a function `@name`.
    ///
    /// ```
    /// # use dark_lang_dil::builder::prelude::*;
    /// let mut b = Builder::new();
    /// let i32 = b.i32();
    /// let twice = b.func("twice").arg("x", i32).returns(&[i32]).define(|b, a| b.addi(a[0], a[0]));
    /// assert_eq!(twice.name(), "twice");
    /// ```
    #[track_caller]
    pub fn func(&mut self, name: &str) -> FuncBuilder<'_> {
        let at = Location::caller();
        let op = self.create_op("func.func", at);
        self.define_symbol(op, name);
        FuncBuilder {
            b: self,
            op,
            name: name.to_owned(),
            at,
            params: Vec::new(),
            rets: Vec::new(),
            generics: Vec::new(),
            visibility: None,
            attrs: Vec::new(),
        }
    }

    // MARK: Calls

    /// Calls `f`. The arguments are checked against its parameters, and for a generic function
    /// the type parameters are inferred from them. Returns the results.
    #[track_caller]
    pub fn call(&mut self, f: &FuncRef, args: &[Value]) -> Values {
        self.call_impl(f, None, args, Location::caller())
    }

    /// Calls the generic function `f` with its parameters given: `@f<i32, 16>(…)`.
    #[track_caller]
    pub fn call_with(&mut self, f: &FuncRef, generic_args: &[CalleeArg], args: &[Value]) -> Values {
        self.call_impl(f, Some(generic_args), args, Location::caller())
    }

    fn call_impl(
        &mut self,
        f: &FuncRef,
        explicit: Option<&[CalleeArg]>,
        args: &[Value],
        at: &'static Location<'static>,
    ) -> Values {
        let name = "func.call";
        let poison = |n: usize| (0..n).map(|_| Value::POISON).collect::<Values>();
        if args.iter().any(|a| a.is_poison()) {
            return poison(f.sig.outputs.len());
        }
        if args.len() != f.sig.inputs.len() {
            self.fail(
                Some(name),
                format!(
                    "@{} takes {} argument(s), {} given",
                    f.name,
                    f.sig.inputs.len(),
                    args.len()
                ),
                at,
            );
            return poison(f.sig.outputs.len());
        }

        // what the parameters stand for: given, or found from the arguments
        let mut bindings = Bindings::new();
        if let Some(given) = explicit {
            if given.len() != f.generics.len() {
                self.fail(
                    Some(name),
                    format!(
                        "@{} has {} generic parameter(s), {} given",
                        f.name,
                        f.generics.len(),
                        given.len()
                    ),
                    at,
                );
                return poison(f.sig.outputs.len());
            }
            for ((param, var), arg) in f.generics.iter().zip(given) {
                match (param, arg) {
                    (GenericParam::Type { .. }, CalleeArg::Type(t)) => {
                        bindings.insert(*var, Binding::Type(t.0))
                    }
                    (GenericParam::Const { .. }, CalleeArg::Int(n)) => {
                        bindings.insert(*var, Binding::Extent(*n))
                    }
                    (p, _) => {
                        let wanted = if matches!(p, GenericParam::Type { .. }) {
                            "a type"
                        } else {
                            "an integer"
                        };
                        self.fail(
                            Some(name),
                            format!(
                                "generic parameter `{}` of @{} needs {wanted}",
                                p.name(),
                                f.name
                            ),
                            at,
                        );
                        return poison(f.sig.outputs.len());
                    }
                }
            }
        }
        for (i, (param, arg)) in f.sig.inputs.iter().zip(args).enumerate() {
            if !unify(&self.ctx, param.0, arg.ty.0, &mut bindings) {
                let expected = self.type_string(Ty(subst(&self.ctx, param.0, &bindings)));
                let found = self.type_string(arg.ty);
                self.fail(
                    Some(name),
                    format!(
                        "argument {} of @{}: expected {expected}, found {found}",
                        i + 1,
                        f.name
                    ),
                    at,
                );
                return poison(f.sig.outputs.len());
            }
        }
        for (param, var) in &f.generics {
            if bindings.get(*var).is_none() {
                self.fail(
                    Some(name),
                    format!(
                        "cannot infer `{}` for @{}; give it with `call_with`",
                        param.name(),
                        f.name
                    ),
                    at,
                );
                return poison(f.sig.outputs.len());
            }
        }
        let outs: Vec<Ty> = f
            .sig
            .outputs
            .iter()
            .map(|t| Ty(subst(&self.ctx, t.0, &bindings)))
            .collect();

        let Some(path) = self.symbol_path(f.op, self.block) else {
            self.fail(
                Some(name),
                format!("@{} is not reachable from here: a symbol is looked up in the nearest module, then inside the modules it names", f.name),
                at,
            );
            return poison(outs.len());
        };
        let callee = self
            .ctx
            .intern_attr(AttrValue::SymbolRef(path.iter().copied().collect(), NO_SPAN));
        let mut call = super::OpBuilder::start(self, name, at)
            .operands(args)
            .results(&outs);
        call = call.attr_by_id("callee", callee);
        if let Some(given) = explicit {
            let items = given
                .iter()
                .map(|a| match a {
                    CalleeArg::Type(t) => Attr::Type(*t),
                    CalleeArg::Int(n) => Attr::int(*n),
                })
                .collect();
            call = call.attr("bindings", Attr::List(items));
        }
        call = call.uses_symbol(&path);
        call.build()
    }

    /// The path a call from `from` writes to reach the symbol `callee`: its name, behind the
    /// modules between the table `from` is in and the one it is in.
    fn symbol_path(
        &self,
        callee: OpId,
        from: BlockId,
    ) -> Option<SmallVec<[dark_lang_common::value_store::IdentifierId; 2]>> {
        let op = self.module.op(callee);
        let mut path: SmallVec<_> = SmallVec::new();
        path.push(op.sym_name);
        let mut table = self.module.enclosing_table(op.parent)?;
        let from_table = self.module.enclosing_table(from)?;
        while table != from_table {
            let t = self.module.op(table);
            if !dark_lang_common::index::Index::is_valid(&t.sym_name) {
                return None;
            }
            path.push(t.sym_name);
            table = self.module.enclosing_table(t.parent)?;
        }
        path.reverse();
        Some(path)
    }

    // MARK: Return

    /// `func.return`, with the results of the function. Checked against the enclosing function.
    #[track_caller]
    pub fn ret(&mut self, values: &[Value]) {
        let at = Location::caller();
        self.ret_impl(values, at);
    }

    fn ret_impl(&mut self, values: &[Value], at: &'static Location<'static>) {
        if values.iter().any(|v| v.is_poison()) {
            return;
        }
        if let Some(expected_outputs) = self.enclosing_outputs() {
            if values.len() != expected_outputs.len() {
                let want_len = expected_outputs.len();
                self.fail(
                    Some("func.return"),
                    format!(
                        "the function returns {} value(s), {} given",
                        want_len,
                        values.len()
                    ),
                    at,
                );
                return;
            }
            let mismatch = values
                .iter()
                .zip(expected_outputs.iter())
                .enumerate()
                .find(|(_, (v, want))| v.ty.0 != **want)
                .map(|(i, (v, want))| (i, v.ty, Ty(*want)));
            if let Some((i, found_ty, want_ty)) = mismatch {
                let (found, want) = (self.type_string(found_ty), self.type_string(want_ty));
                self.fail(
                    Some("func.return"),
                    format!("value {} is {found}, the function returns {want}", i + 1),
                    at,
                );
                return;
            }
        }
        super::OpBuilder::start(self, "func.return", at)
            .operands(values)
            .build();
    }

    /// Borrowed output types of the enclosing `func.func` (zero heap allocation).
    fn enclosing_outputs(&self) -> Option<&[TypeId]> {
        let mut block = self.block;
        loop {
            let region = self.module.block(block).parent;
            let owner = self.module.region(region).parent;
            let op = self.module.op(owner);
            if op.op_id == crate::parser::ir::dialect::op_id::FuncOp::FUNC {
                let key = self.module.keys.function_type;
                let AttrValue::Dict(items, _) = self.ctx.get_attr(op.attrs)? else {
                    return None;
                };
                let (_, v) = items.iter().find(|(k, _)| *k == key)?;
                let AttrValue::Type(ty, _) = self.ctx.get_attr(*v)? else {
                    return None;
                };
                let Type::Func(sig) = self.ctx.get_type(ty.base())? else {
                    return None;
                };
                return Some(&sig.outputs);
            }
            if !op.parent.is_valid() {
                return None;
            }
            block = op.parent;
        }
    }
}

impl Builder {
    /// The `generics` attribute: one `{name, constraint}` entry per parameter (the constraint of
    /// a constant parameter is its type).
    pub(crate) fn generics_attr(
        &mut self,
        generics: &[(GenericParam, GenericVar)],
        at: &'static Location<'static>,
    ) -> crate::parser::ir::ids::AttrId {
        let constraint_key = self.module.keys.constraint;
        let entries = generics
            .iter()
            .map(|(p, _)| {
                let constraint = match p {
                    GenericParam::Type { constraint, .. } => {
                        self.attr_id(&Attr::Str(constraint.clone()), at)
                    }
                    GenericParam::Const { ty, .. } => self.attr_id(&Attr::Type(*ty), at),
                };
                AttrValue::Dict(vec![(constraint_key, constraint)], NO_SPAN)
            })
            .collect();
        self.ctx.intern_attr(AttrValue::List(entries, NO_SPAN))
    }
}

impl<'b> FuncBuilder<'b> {
    /// Adds a type parameter `T` with a trait it must satisfy (`"type"`, `"integer"`, `"float"`,
    /// `"number"`, or one defined with `type.trait`), and returns the type that stands for it.
    pub fn generic(&mut self, name: &str, constraint: &str) -> Ty {
        let table = self.b.ctx.extension::<TraitTable>();
        if !table.is_trait(constraint) {
            self.b.fail(
                Some("func.func"),
                format!("`{constraint}` is not a trait"),
                self.at,
            );
        }
        let var = GenericVar::of_trait(&self.b.ctx, self.generics.len() as u32, constraint);
        self.generics.push((
            GenericParam::Type {
                name: name.to_owned(),
                constraint: constraint.to_owned(),
            },
            var,
        ));
        Ty(self.b.ctx.intern_type(Type::Generic(var)))
    }

    /// Adds a constant parameter `N` of type `ty` (`index`, say), and returns the dimension that
    /// stands for it: `b.tensor(&[n], f32)`.
    pub fn const_generic(&mut self, name: &str, ty: Ty) -> Dim {
        let var = GenericVar::of_value(self.generics.len() as u32, ty.0);
        self.generics.push((
            GenericParam::Const {
                name: name.to_owned(),
                ty,
            },
            var,
        ));
        Dim::Param(var)
    }

    /// Adds a parameter.
    pub fn arg(&mut self, name: &str, ty: Ty) -> &mut Self {
        self.params.push((name.to_owned(), ty));
        self
    }

    /// Adds parameters.
    pub fn args(&mut self, params: &[(&str, Ty)]) -> &mut Self {
        for &(n, t) in params {
            self.arg(n, t);
        }
        self
    }

    /// The types it returns.
    pub fn returns(&mut self, tys: &[Ty]) -> &mut Self {
        self.rets = tys.to_vec();
        self
    }

    /// `func.func private @f`
    pub fn private(&mut self) -> &mut Self {
        self.visibility = Some("private");
        self
    }

    /// `func.func nested @f`
    pub fn nested(&mut self) -> &mut Self {
        self.visibility = Some("nested");
        self
    }

    /// An attribute of the function (`attributes {k = v}`).
    pub fn attr(&mut self, key: &str, value: impl Into<Attr>) -> &mut Self {
        self.attrs.push((key.to_owned(), value.into()));
        self
    }

    fn signature(&self) -> FuncSig {
        FuncSig {
            inputs: self.params.iter().map(|(_, t)| *t).collect(),
            outputs: self.rets.clone(),
        }
    }

    /// The attributes every function has: its signature, generics, visibility, and the ones given (batched into one Dict intern).
    fn set_attributes(&mut self) {
        let sig = self.signature();
        let ty = self.b.func_type(&sig.inputs, &sig.outputs);
        let mut batch = SmallVec::<[(dark_lang_common::value_store::StringLiteralId, crate::parser::ir::ids::AttrId); 6]>::new();
        let type_attr = self.b.attr_id(&Attr::Type(ty), self.at);
        let ft_key = self.b.module.keys.function_type;
        batch.push((ft_key, type_attr));

        if !self.generics.is_empty() {
            let list = self.b.generics_attr(&self.generics, self.at);
            let k = self.b.attr_key_id("generics");
            batch.push((k, list));
        }
        if let Some(v) = self.visibility {
            let a = self.b.attr_id(&Attr::Str(v.to_owned()), self.at);
            let k = self.b.attr_key_id("sym_visibility");
            batch.push((k, a));
        }
        for (k, v) in std::mem::take(&mut self.attrs) {
            let a = self.b.attr_id(&v, self.at);
            let key = self.b.attr_key_id(&k);
            batch.push((key, a));
        }
        self.b.set_attrs_batch(self.op, &batch);
    }

    fn reference(&self) -> FuncRef {
        FuncRef {
            op: self.op,
            name: self.name.clone(),
            sig: self.signature(),
            generics: self.generics.clone(),
        }
    }

    /// Declares the function without a body: it is defined elsewhere.
    pub fn declare(&mut self) -> FuncRef {
        self.set_attributes();
        self.reference()
    }

    /// Defines the function: `body` builds its body, given the parameters. What it returns is
    /// returned from the function (`b.addi(..)` as the last expression is `func.return`); a body
    /// that ends the function itself (`b.ret(..)`, a branch) returns `()`. A function that
    /// returns nothing and has no terminator gets a `func.return`.
    pub fn define<R: IntoValues>(
        &mut self,
        body: impl FnOnce(&mut Builder, &Values) -> R,
    ) -> FuncRef {
        self.set_attributes();
        let args: SmallVec<[(Option<&str>, Ty); 8]> = self
            .params
            .iter()
            .map(|(n, t)| (Some(n.as_str()), *t))
            .collect();

        self.b.scopes.push(NameScope::default());
        let region = self.b.new_region(self.op, RegionKind::SsaCfg);
        let block = self.b.new_block(region, None, &args);
        let values = self.b.block_args(block);
        let at = self.at;
        let rets_empty = self.rets.is_empty();
        let out = self.b.in_block(block, |b| {
            let out = body(b, &values).into_values();
            if !b.block_terminated(block.0) {
                if !out.is_empty() {
                    b.ret_impl(&out, at);
                } else if rets_empty {
                    b.ret_impl(&[], at);
                }
            } else if !out.is_empty() {
                b.fail(
                    Some("func.func"),
                    "the body returned values but already ended the function",
                    at,
                );
            }
            out
        });
        let _ = out;
        self.b.scopes.pop();
        self.reference()
    }

    /// Defines the function body directly from a parsed DIL IR section (`fn.ir(%a: T) -> R { ... }`).
    /// Binds each parameter's `IdentifierId` to a `BlockArg` of the converted region's entry block,
    /// and makes `types` available as local type aliases inside the IR body.
    pub fn define_from_ir(
        &mut self,
        section: crate::parser::convert::Section<'_>,
        param_idents: &[dark_lang_common::value_store::IdentifierId],
        types: &[(&str, Ty)],
        consumer: &std::sync::Arc<dyn dark_lang_diagnostics::consumer::Consumer>,
        codes: std::sync::Arc<dark_lang_diagnostics::code_registry::DiagnosticCodeRegistry>,
    ) -> Option<FuncRef> {
        use crate::parser::ir::ids::ValueId;
        use crate::parser::ir::module::Module;
        use dark_lang_features::triple::TargetTriple;

        self.set_attributes();
        let mut param_vals: SmallVec<[(dark_lang_common::value_store::IdentifierId, ValueId); 8]> =
            SmallVec::with_capacity(self.params.len());
        for (i, ((name, ty), &ident)) in self.params.iter().zip(param_idents.iter()).enumerate() {
            let v = self.b.new_value(
                *ty,
                ValueDef::BlockArg {
                    block: BlockId::INVALID,
                    index: i as u32,
                },
            );
            let ir_name = self.b.module.intern_ident(name);
            self.b.module.value_mut(v.id).name = ir_name;
            param_vals.push((ident, v.id));
        }

        let placeholder = Module::new(
            self.b.module.buf.clone(),
            self.b.registry.clone(),
            TargetTriple::default(),
        );
        let module = std::mem::replace(&mut self.b.module, placeholder);
        let ir_types: Vec<(&str, TypeId)> = types.iter().map(|&(n, t)| (n, t.0)).collect();
        let (module, region, failed) = crate::parser::convert::convert_region_into(
            &self.b.ctx,
            module,
            self.op,
            section,
            crate::parser::convert::Given { values: &param_vals, types: &ir_types, attrs: &[] },
            consumer,
            codes,
        );
        self.b.module = module;

        if !failed
            && let Some(r) = region
        {
            if let Some(&entry) = self.b.module.region(r).blocks.first()
                && self.b.module.block(entry).args.is_empty()
                && !param_vals.is_empty()
            {
                for (idx, &(_, vid)) in param_vals.iter().enumerate() {
                    self.b.module.value_mut(vid).def = ValueDef::BlockArg {
                        block: entry,
                        index: idx as u32,
                    };
                    self.b.module.block_mut(entry).args.push(vid);
                }
            }
            if self.rets.is_empty() {
                let blocks: SmallVec<[BlockId; 2]> =
                    self.b.module.region(r).blocks.iter().copied().collect();
                let at = self.at;
                for blk in blocks {
                    if !self.b.block_terminated(blk) {
                        self.b.in_block(Block(blk), |b| {
                            b.ret_impl(&[], at);
                        });
                    }
                }
            }
        }
        (!failed).then(|| self.reference())
    }
}

fn _uses(_: (Block, TypeId, OpFlags, Use, ValueDef)) {}
