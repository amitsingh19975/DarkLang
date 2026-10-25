//! Text output for the arena-based IR.
//!
//! The generic format deliberately contains every structural part of an item.
//! Dialects may replace that representation with custom syntax through
//! [`IrDialect::dump`](crate::parser::dialect::IrDialect::dump).

use std::fmt;

use dark_lang_common::{
    index::Index,
    value_store::{IdentifierId, IntId, RealId},
};

use crate::parser_v2::{dialect::DialectPayload, dialect_reg::DialectId, op_flags::OpFlags};

use super::{
    alias::{Alias, AliasValue},
    attr::{AttrKey, AttrValue},
    context::Context,
    dialect::DialectDecl,
    func::{FuncFlags, FuncInfo, Visibility},
    ids::{AttrId, BlockId, OpId, TypeId},
    loc::Loc,
    module::Module,
    op::{Op, Param},
    operand::Operand,
    types::{Dim, FloatKind, Type, TypeArg, TypeParam, TypeParamKind, TypeSig, VecDim},
};

/// An item offered to a dialect's custom dump hook.
#[derive(Debug, Clone, Copy)]
pub enum DumpItem<'a> {
    Operation(&'a Op),
    Type {
        kind: &'a str,
        payload: DialectPayload,
    },
    Attribute {
        name: &'a str,
        body: AttrId,
        payload: DialectPayload,
    },
    Alias {
        kind: &'a str,
        payload: DialectPayload,
    },
    Declaration(&'a DialectDecl),
}

/// Formatting options for an IR dump.
#[derive(Debug, Clone, Copy, Default)]
pub struct DumpOptions {
    /// Include inferred result types next to SSA result names.
    pub show_result_types: bool,
}

/// A display adapter for a complete module.
pub struct ModuleDisplay<'a> {
    module: &'a Module,
    ctx: &'a Context,
    options: DumpOptions,
}

impl fmt::Display for ModuleDisplay<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        Writer::with_options(f, self.options).write_module(self.ctx, self.module)
    }
}

/// Stateful text writer shared by the generic dumper and dialect hooks.
pub struct Writer<'a> {
    output: &'a mut dyn fmt::Write,
    indent: usize,
    options: DumpOptions,
}

impl<'a> Writer<'a> {
    pub fn new(output: &'a mut dyn fmt::Write) -> Self {
        Self::with_options(output, DumpOptions::default())
    }

    pub fn with_options(output: &'a mut dyn fmt::Write, options: DumpOptions) -> Self {
        Self {
            output,
            indent: 0,
            options,
        }
    }

    pub fn write_str(&mut self, text: &str) -> fmt::Result {
        self.output.write_str(text)
    }

    pub fn write_fmt(&mut self, args: fmt::Arguments<'_>) -> fmt::Result {
        self.output.write_fmt(args)
    }

    pub fn indent(&mut self) {
        self.indent += 2;
    }

    pub fn dedent(&mut self) {
        self.indent = self.indent.saturating_sub(2);
    }

    pub fn pad(&mut self) -> fmt::Result {
        for _ in 0..self.indent {
            self.output.write_char(' ')?;
        }
        Ok(())
    }

    pub fn write_module(&mut self, ctx: &Context, module: &Module) -> fmt::Result {
        for alias in module
            .aliases
            .iter()
            .filter(|alias| alias.owner == module.root)
        {
            self.write_alias(ctx, module, alias)?;
            self.output.write_char('\n')?;
        }

        for op in module.block_ops(module.module_block()) {
            self.write_top_level_op(ctx, module, op)?;
            self.output.write_char('\n')?;
        }

        for declaration in &module.dialect_decls {
            self.write_declaration(ctx, module, declaration)?;
            self.output.write_char('\n')?;
        }
        Ok(())
    }

    fn write_top_level_op(&mut self, ctx: &Context, module: &Module, id: OpId) -> fmt::Result {
        let op = module.op(id);
        if op.flags.contains(OpFlags::SYMBOL_TABLE) {
            return self.write_nested_module(ctx, module, id);
        }
        if let Some(function) = module.op_func(id) {
            return self.write_function(ctx, module, function);
        }
        self.pad()?;
        self.write_op(ctx, module, id)
    }

    fn write_nested_module(&mut self, ctx: &Context, module: &Module, id: OpId) -> fmt::Result {
        let op = module.op(id);
        self.pad()?;
        self.output.write_str("module")?;
        if op.sym_name.is_valid() {
            self.output.write_char(' ')?;
            self.write_global(module, op.sym_name)?;
        }
        self.output.write_str(" {\n")?;
        self.indent();
        for alias in module.aliases.iter().filter(|alias| alias.owner == id) {
            self.write_alias(ctx, module, alias)?;
            self.output.write_char('\n')?;
        }
        for child in module.body_ops(id) {
            self.write_top_level_op(ctx, module, child)?;
            self.output.write_char('\n')?;
        }
        self.dedent();
        self.pad()?;
        self.output.write_char('}')
    }

    pub fn write_function(
        &mut self,
        ctx: &Context,
        module: &Module,
        function: &FuncInfo,
    ) -> fmt::Result {
        self.pad()?;
        // Always `func.def`. An external function is just a declaration with no
        // body (the trailing `;` form below) — like MLIR's bodyless `func.func`.
        self.output.write_str("func.def ")?;
        // Visibility is a leading keyword (`func.def private @f`), matching the
        // func dialect's parse order.
        if function.visibility != Visibility::Public {
            self.output.write_str(match function.visibility {
                Visibility::Private => "private ",
                Visibility::Nested => "nested ",
                Visibility::Public => unreachable!(),
            })?;
        }
        self.write_global(module, function.name)?;
        self.output.write_char('(')?;

        let mut separator = "";
        for parameter in &function.type_params {
            self.output.write_str(separator)?;
            self.write_type_param(ctx, module, parameter)?;
            separator = ", ";
        }
        for parameter in &function.params {
            self.output.write_str(separator)?;
            self.write_param(ctx, module, parameter)?;
            separator = ", ";
        }
        if function.flags.contains(FuncFlags::VARIADIC) {
            self.output.write_str(separator)?;
            self.output.write_str("...")?;
        }
        self.output.write_char(')')?;

        self.write_type_list(ctx, module, " -> ", &function.ret_ty)?;
        // `const`-eval functions carry a `const` flag in the attribute dict
        // (there is no `#const` prefix syntax).
        let const_eval = function.flags.contains(FuncFlags::CONST_EVAL);
        if const_eval || function.attrs.is_valid() {
            self.output.write_char(' ')?;
            self.write_func_attrs(ctx, module, function.attrs, const_eval)?;
        }

        if !function.body.is_valid() || module.region(function.body).blocks.is_empty() {
            return self.output.write_char(';');
        }
        self.output.write_str(" {\n")?;
        self.indent();
        for &block in &module.region(function.body).blocks {
            self.write_block(ctx, module, block)?;
        }
        self.dedent();
        self.pad()?;
        self.output.write_char('}')
    }

    pub fn write_block(&mut self, ctx: &Context, module: &Module, id: BlockId) -> fmt::Result {
        let block = module.block(id);
        self.pad()?;
        self.output.write_char('^')?;
        self.write_identifier(module, block.label)?;
        if !block.args.is_empty() {
            self.output.write_char('(')?;
            for (index, value_id) in block.args.iter().copied().enumerate() {
                if index != 0 {
                    self.output.write_str(", ")?;
                }
                let value = module.value(value_id);
                self.output.write_char('%')?;
                self.write_identifier(module, value.name)?;
                self.output.write_str(" : ")?;
                self.write_type(ctx, module, value.ty)?;
            }
            self.output.write_char(')')?;
        }
        self.output.write_char(':')?;
        if block.attrs.is_valid() {
            self.output.write_char(' ')?;
            self.write_attrs(ctx, module, block.attrs)?;
        }
        self.output.write_char('\n')?;

        self.indent();
        for op in module.block_ops(id) {
            self.pad()?;
            self.write_op(ctx, module, op)?;
            self.output.write_char('\n')?;
        }
        self.dedent();
        Ok(())
    }

    pub fn write_op(&mut self, ctx: &Context, module: &Module, id: OpId) -> fmt::Result {
        let op = module.op(id);
        // No `#const` prefix: op-level comptime is expressed with the `jit.eval`
        // op, not a per-op flag.
        for (index, value_id) in op.results.iter().copied().enumerate() {
            if index != 0 {
                self.output.write_str(", ")?;
            }
            let value = module.value(value_id);
            self.output.write_char('%')?;
            self.write_identifier(module, value.name)?;
            if self.options.show_result_types && value.ty.is_valid() {
                self.output.write_str(" : ")?;
                self.write_type(ctx, module, value.ty)?;
            }
        }
        if !op.results.is_empty() {
            self.output.write_str(" = ")?;
        }

        if let Some(result) =
            self.try_dialect_dump(ctx, module, op.dialect, DumpItem::Operation(op))
        {
            return result;
        }
        self.write_generic_op(ctx, module, op)
    }

    pub fn write_generic_op(&mut self, ctx: &Context, module: &Module, op: &Op) -> fmt::Result {
        self.output.write_str(module.get_string(op.op_name))?;
        for (index, operand) in op.operands.iter().enumerate() {
            self.output.write_str(if index == 0 { " " } else { ", " })?;
            self.write_operand(ctx, module, operand)?;
        }
        if op.attrs.is_valid() {
            self.output.write_char(' ')?;
            self.write_attrs(ctx, module, op.attrs)?;
        }
        if let Some(signature) = &op.type_sig {
            self.output.write_str(" : ")?;
            self.write_type_signature(ctx, module, signature)?;
        }
        for &region in &op.regions {
            self.output.write_str(" {\n")?;
            self.indent();
            for &block in &module.region(region).blocks {
                self.write_block(ctx, module, block)?;
            }
            self.dedent();
            self.pad()?;
            self.output.write_char('}')?;
        }
        if let Some(location) = &op.loc {
            self.output.write_str(" ")?;
            self.write_location(module, location)?;
        }
        Ok(())
    }

    pub fn write_operand(
        &mut self,
        ctx: &Context,
        module: &Module,
        operand: &Operand,
    ) -> fmt::Result {
        match operand {
            Operand::Ssa(id) => {
                self.output.write_char('%')?;
                self.write_identifier(module, module.value(*id).name)
            }
            Operand::Global(path) => {
                for (index, id) in path.iter().copied().enumerate() {
                    if index == 0 {
                        self.write_global(module, id)?;
                    } else {
                        self.output.write_str("::")?;
                        self.write_identifier(module, id)?;
                    }
                }
                Ok(())
            }
            Operand::PhysReg(id) => self.write_identifier(module, *id),
            Operand::RegList(registers) => {
                self.output.write_char('{')?;
                for (index, register) in registers.iter().copied().enumerate() {
                    if index != 0 {
                        self.output.write_str(", ")?;
                    }
                    self.write_identifier(module, register)?;
                }
                self.output.write_char('}')
            }
            Operand::MemAddr {
                base,
                imm_offset,
                reg_offset,
                reg_shift,
                ssa_offset,
                pre_index,
            } => {
                self.output.write_char('[')?;
                self.write_identifier(module, *base)?;
                if let Some((id, negative)) = imm_offset {
                    self.output.write_str(", #")?;
                    if *negative {
                        self.output.write_char('-')?;
                    }
                    self.write_int(module, *id)?;
                } else if let Some(id) = reg_offset {
                    self.output.write_str(", ")?;
                    self.write_identifier(module, *id)?;
                    if let Some((kind, amount)) = reg_shift {
                        self.output.write_str(", ")?;
                        self.write_identifier(module, *kind)?;
                        self.output.write_str(" #")?;
                        self.write_int(module, *amount)?;
                    }
                } else if let Some(id) = ssa_offset {
                    self.output.write_str(" + %")?;
                    self.write_identifier(module, module.value(*id).name)?;
                }
                self.output.write_char(']')?;
                if *pre_index {
                    self.output.write_char('!')?;
                }
                Ok(())
            }
            Operand::IntLit { id, ty, radix, neg } => {
                if *neg {
                    self.output.write_char('-')?;
                }
                let value = module.integer(*id).ok_or(fmt::Error)?;
                match radix {
                    dark_lang_common::value_store::Radix::Binary => {
                        write!(self.output, "0b{value:b}")?
                    }
                    dark_lang_common::value_store::Radix::Octal => {
                        write!(self.output, "0o{value:o}")?
                    }
                    dark_lang_common::value_store::Radix::Decimal => {
                        write!(self.output, "{value}")?
                    }
                    dark_lang_common::value_store::Radix::Hexadecimal => {
                        write!(self.output, "0x{value:X}")?
                    }
                }
                if ty.is_valid() {
                    self.output.write_str(" : ")?;
                    self.write_type(ctx, module, *ty)?;
                }
                Ok(())
            }
            Operand::RealLit { id, ty, neg } => {
                if *neg {
                    self.output.write_char('-')?;
                }
                self.write_real(module, *id)?;
                if ty.is_valid() {
                    self.output.write_str(" : ")?;
                    self.write_type(ctx, module, *ty)?;
                }
                Ok(())
            }
            Operand::BoolLit(value) => write!(self.output, "{value}"),
            Operand::StrLit(id) => self.write_quoted(module.get_string(*id)),
            Operand::BlockRef {
                label,
                args,
                arg_spans: _,
            } => {
                self.output.write_char('^')?;
                self.write_identifier(module, *label)?;
                if !args.is_empty() {
                    self.output.write_char('(')?;
                    for (index, argument) in args.iter().enumerate() {
                        if index != 0 {
                            self.output.write_str(", ")?;
                        }
                        self.write_operand(ctx, module, argument)?;
                    }
                    self.output.write_char(')')?;
                }
                Ok(())
            }
            Operand::SymImm(id) => self.write_identifier(module, *id),
            Operand::TypeVal(ty) => self.write_type(ctx, module, *ty),
            Operand::Dialect {
                kind,
                dialect,
                payload,
                resolved,
                ..
            } => {
                let kind = module.get_string(*kind);
                if *resolved {
                    if let Some(result) = self.try_dialect_dump(
                        ctx,
                        module,
                        *dialect,
                        DumpItem::Alias {
                            kind,
                            payload: *payload,
                        },
                    ) {
                        return result;
                    }
                }
                write!(self.output, "<dialect:{kind} payload={}>", payload.bits())
            }
        }
    }

    pub fn write_type(&mut self, ctx: &Context, module: &Module, id: TypeId) -> fmt::Result {
        // `!const` is a transparent bit on the id, not an interned type.
        if id.is_const() {
            self.output.write_str("!const(")?;
            self.write_type(ctx, module, id.base())?;
            return self.output.write_char(')');
        }
        let Some(ty) = ctx.get_type(id) else {
            return write!(self.output, "!<invalid:{}>", id.value());
        };
        match ty {
            Type::Unit => self.output.write_str("!unit"),
            Type::Bool => self.output.write_str("!bool"),
            Type::Never => self.output.write_str("!never"),
            Type::Integer(bits) => write!(self.output, "!i{bits}"),
            Type::Float(kind) => write!(self.output, "!{}", float_name(*kind)),
            Type::Ptr(inner) => self.write_unary_type(ctx, module, "ptr", *inner),
            Type::Array(inner, dim) => {
                self.output.write_str("!array(")?;
                self.write_type(ctx, module, *inner)?;
                self.output.write_str(", ")?;
                self.write_dim(module, *dim)?;
                self.output.write_char(')')
            }
            Type::Vec(inner, dim) => {
                self.output.write_str("!vec(")?;
                self.write_type(ctx, module, *inner)?;
                self.output.write_str(", ")?;
                self.write_vec_dim(*dim)?;
                self.output.write_char(')')
            }
            Type::Memref(inner, dims, attrs) => {
                self.output.write_str("!memref(")?;
                self.write_type(ctx, module, *inner)?;
                for dim in dims {
                    self.output.write_str(", ")?;
                    self.write_dim(module, *dim)?;
                }
                if attrs.is_valid() {
                    self.output.write_str(", ")?;
                    self.write_attrs(ctx, module, *attrs)?;
                }
                self.output.write_char(')')
            }
            Type::Tensor(inner, dims) => {
                self.output.write_str("!tensor(")?;
                self.write_type(ctx, module, *inner)?;
                for dim in dims {
                    self.output.write_str(", ")?;
                    self.write_dim(module, *dim)?;
                }
                self.output.write_char(')')
            }
            Type::Tuple(types) => self.write_named_types(ctx, module, "tuple", types),
            Type::Complex(inner) => self.write_unary_type(ctx, module, "complex", *inner),
            Type::FuncType(signature) => self.write_type_signature(ctx, module, signature),
            Type::Aggregate { kind, fields } => {
                write!(self.output, "{} {{", kind.keyword())?;
                for (index, field) in fields.iter().enumerate() {
                    if index != 0 {
                        self.output.write_char(',')?;
                    }
                    self.output.write_char(' ')?;
                    self.write_identifier(module, field.name)?;
                    self.output.write_str(": ")?;
                    self.write_type(ctx, module, field.ty)?;
                }
                self.output.write_str(" }")
            }
            Type::Index => self.output.write_str("!index"),
            Type::None => self.output.write_str("!none"),
            Type::Any => self.output.write_str("!any"),
            Type::Opaque { namespace, data } => {
                self.output.write_str("!opaque(")?;
                self.write_quoted(module.get_string(*namespace))?;
                self.output.write_str(", ")?;
                self.write_quoted(module.get_string(*data))?;
                self.output.write_char(')')
            }
            Type::Named(name) => {
                self.output.write_char('!')?;
                self.write_identifier(module, *name)
            }
            Type::Generic(name, arguments) => {
                self.output.write_char('!')?;
                self.write_identifier(module, *name)?;
                self.output.write_char('(')?;
                for (index, argument) in arguments.iter().enumerate() {
                    if index != 0 {
                        self.output.write_str(", ")?;
                    }
                    match argument {
                        TypeArg::Type(ty) => self.write_type(ctx, module, *ty)?,
                        TypeArg::Attr(attr) => self.write_attr_value(ctx, module, attr)?,
                    }
                }
                self.output.write_char(')')
            }
            Type::TypeVal => self.output.write_str("!type"),
            Type::TypeParam(name) => {
                self.output.write_char('%')?;
                self.write_identifier(module, *name)
            }
            Type::Dialect {
                kind,
                dialect,
                payload,
            } => {
                let kind = module.get_string(*kind);
                if let Some(result) = self.try_dialect_dump(
                    ctx,
                    module,
                    *dialect,
                    DumpItem::Type {
                        kind,
                        payload: *payload,
                    },
                ) {
                    return result;
                }
                write!(self.output, "!{kind}<{}>", payload.bits())
            }
            Type::Pending => self.output.write_str("!<pending>"),
            Type::Poison => self.output.write_str("!<poison>"),
        }
    }

    pub fn write_attrs(&mut self, ctx: &Context, module: &Module, id: AttrId) -> fmt::Result {
        self.output.write_str("#{")?;
        if let Some(attributes) = ctx.get_attr(id) {
            for (index, (key, value)) in attributes.iter().enumerate() {
                if index != 0 {
                    self.output.write_str(", ")?;
                }
                self.write_attr_key(module, key)?;
                if !matches!(value, AttrValue::Unit(_)) {
                    self.output.write_str(" = ")?;
                    self.write_attr_value(ctx, module, value)?;
                }
            }
        }
        self.output.write_char('}')
    }

    /// A function's attribute dict with a leading `const` flag when the function
    /// is const-eval. Kept out of the interned dict, so it prints as a bare flag
    /// (`#{ const, … }`) — the form the converter reads back into the flag.
    fn write_func_attrs(
        &mut self,
        ctx: &Context,
        module: &Module,
        id: AttrId,
        const_eval: bool,
    ) -> fmt::Result {
        self.output.write_str("#{")?;
        let mut first = true;
        if const_eval {
            self.output.write_str("const")?;
            first = false;
        }
        if let Some(attributes) = ctx.get_attr(id) {
            for (key, value) in attributes.iter() {
                if !first {
                    self.output.write_str(", ")?;
                }
                first = false;
                self.write_attr_key(module, key)?;
                if !matches!(value, AttrValue::Unit(_)) {
                    self.output.write_str(" = ")?;
                    self.write_attr_value(ctx, module, value)?;
                }
            }
        }
        self.output.write_char('}')
    }

    pub fn write_attr_value(
        &mut self,
        ctx: &Context,
        module: &Module,
        value: &AttrValue,
    ) -> fmt::Result {
        match value {
            AttrValue::Int(id, _) => self.write_int(module, *id),
            AttrValue::Real(id, _) => self.write_real(module, *id),
            AttrValue::Bool(value, _) => write!(self.output, "{value}"),
            AttrValue::Str(id, _) => self.write_quoted(module.get_string(*id)),
            AttrValue::Id(id, _) => self.write_identifier(module, *id),
            AttrValue::Type(id, _) => self.write_type(ctx, module, *id),
            AttrValue::Alias(id, _) => {
                self.output.write_char('#')?;
                self.write_identifier(module, *id)
            }
            AttrValue::Global(id, _) => self.write_global(module, *id),
            AttrValue::List(values, _) => {
                self.output.write_char('[')?;
                for (index, value) in values.iter().enumerate() {
                    if index != 0 {
                        self.output.write_str(", ")?;
                    }
                    self.write_attr_value(ctx, module, value)?;
                }
                self.output.write_char(']')
            }
            AttrValue::Dict(id, _) => self.write_attrs(ctx, module, *id),
            AttrValue::Unit(_) => Ok(()),
            AttrValue::Dialect {
                name,
                dialect,
                body,
                payload,
            } => {
                let name = module.get_string(*name);
                if let Some(result) = self.try_dialect_dump(
                    ctx,
                    module,
                    *dialect,
                    DumpItem::Attribute {
                        name,
                        body: *body,
                        payload: *payload,
                    },
                ) {
                    return result;
                }
                self.output.write_char('#')?;
                self.output.write_str(name)?;
                if body.is_valid() {
                    self.output.write_char(' ')?;
                    self.write_attrs(ctx, module, *body)
                } else {
                    write!(self.output, "<{}>", payload.bits())
                }
            }
        }
    }

    fn write_alias(&mut self, ctx: &Context, module: &Module, alias: &Alias) -> fmt::Result {
        self.output.write_char(match alias.kind {
            super::alias::AliasKind::Type => '!',
            super::alias::AliasKind::Attr => '#',
        })?;
        self.write_identifier(module, alias.name)?;
        if !alias.params.is_empty() {
            self.output.write_char('(')?;
            for (index, parameter) in alias.params.iter().enumerate() {
                if index != 0 {
                    self.output.write_str(", ")?;
                }
                self.write_type_param(ctx, module, parameter)?;
            }
            self.output.write_char(')')?;
        }
        self.output.write_str(" = ")?;
        match &alias.value {
            AliasValue::Type(id, _) => self.write_type(ctx, module, *id)?,
            AliasValue::Global(id, _) => self.write_global(module, *id)?,
            AliasValue::AttrValue(value, _) => self.write_attr_value(ctx, module, value)?,
            AliasValue::Dialect {
                kind,
                dialect,
                payload,
                resolved,
                ..
            } => {
                let kind = module.get_string(*kind);
                if *resolved {
                    if let Some(result) = self.try_dialect_dump(
                        ctx,
                        module,
                        *dialect,
                        DumpItem::Alias {
                            kind,
                            payload: *payload,
                        },
                    ) {
                        result?;
                    } else {
                        write!(self.output, "<{kind}:{}>", payload.bits())?;
                    }
                } else {
                    write!(self.output, "<{kind}:unresolved>")?;
                }
            }
        }
        self.output.write_char(';')
    }

    fn write_declaration(
        &mut self,
        ctx: &Context,
        module: &Module,
        declaration: &DialectDecl,
    ) -> fmt::Result {
        if declaration.resolved {
            if let Some(result) = self.try_dialect_dump(
                ctx,
                module,
                declaration.dialect,
                DumpItem::Declaration(declaration),
            ) {
                return result;
            }
        }
        self.output.write_char('#')?;
        self.output.write_str(module.get_string(declaration.kind))?;
        self.output.write_char(' ')?;
        self.write_identifier(module, declaration.name)?;
        if declaration.resolved {
            write!(self.output, " <{}>", declaration.payload.bits())?;
        } else {
            self.output.write_str(" <unresolved>")?;
        }
        self.output.write_char(';')
    }

    fn try_dialect_dump(
        &mut self,
        ctx: &Context,
        module: &Module,
        id: DialectId,
        item: DumpItem<'_>,
    ) -> Option<fmt::Result> {
        if !id.is_valid() {
            return None;
        }
        let dialect = module.resolve_dialect(ctx, id)?;
        dialect.dump(self, ctx, module, item)
    }

    pub fn write_param(&mut self, ctx: &Context, module: &Module, param: &Param) -> fmt::Result {
        // No `#const` prefix: a comptime param carries it in its type,
        // `%x : !const(!T)`.
        self.output.write_char('%')?;
        self.write_identifier(module, param.name)?;
        self.output.write_str(" : ")?;
        self.write_type(ctx, module, param.ty)?;
        if param.attrs.is_valid() {
            self.output.write_char(' ')?;
            self.write_attrs(ctx, module, param.attrs)?;
        }
        Ok(())
    }

    fn write_type_param(
        &mut self,
        ctx: &Context,
        module: &Module,
        param: &TypeParam,
    ) -> fmt::Result {
        match &param.kind {
            TypeParamKind::Type { default } => {
                self.output.write_char('%')?;
                self.write_identifier(module, param.name)?;
                self.output.write_str(" : !type")?;
                if let Some(default) = default {
                    self.output.write_str(" = ")?;
                    self.write_type(ctx, module, *default)?;
                }
            }
            TypeParamKind::Const { ty, default } => {
                // A const-generic param: `%N : !const(!T)`.
                self.output.write_char('%')?;
                self.write_identifier(module, param.name)?;
                self.output.write_str(" : !const(")?;
                self.write_type(ctx, module, *ty)?;
                self.output.write_char(')')?;
                if let Some(default) = default {
                    self.output.write_str(" = ")?;
                    self.write_operand(ctx, module, default)?;
                }
            }
        }
        Ok(())
    }

    pub fn write_type_signature(
        &mut self,
        ctx: &Context,
        module: &Module,
        signature: &TypeSig,
    ) -> fmt::Result {
        self.output.write_str("(")?;
        self.write_types(ctx, module, &signature.inputs)?;
        self.output.write_str(") -> (")?;
        self.write_types(ctx, module, &signature.outputs)?;
        self.output.write_char(')')
    }

    pub fn write_type_list(
        &mut self,
        ctx: &Context,
        module: &Module,
        prefix: &str,
        types: &[TypeId],
    ) -> fmt::Result {
        if types.is_empty() {
            return Ok(());
        }
        self.output.write_str(prefix)?;
        if types.len() > 1 {
            self.output.write_char('(')?;
        }
        self.write_types(ctx, module, types)?;
        if types.len() > 1 {
            self.output.write_char(')')?;
        }
        Ok(())
    }

    fn write_types(&mut self, ctx: &Context, module: &Module, types: &[TypeId]) -> fmt::Result {
        for (index, ty) in types.iter().copied().enumerate() {
            if index != 0 {
                self.output.write_str(", ")?;
            }
            self.write_type(ctx, module, ty)?;
        }
        Ok(())
    }

    fn write_unary_type(
        &mut self,
        ctx: &Context,
        module: &Module,
        name: &str,
        inner: TypeId,
    ) -> fmt::Result {
        write!(self.output, "!{name}(")?;
        self.write_type(ctx, module, inner)?;
        self.output.write_char(')')
    }

    fn write_named_types(
        &mut self,
        ctx: &Context,
        module: &Module,
        name: &str,
        types: &[TypeId],
    ) -> fmt::Result {
        write!(self.output, "!{name}(")?;
        self.write_types(ctx, module, types)?;
        self.output.write_char(')')
    }

    fn write_attr_key(&mut self, module: &Module, key: &AttrKey) -> fmt::Result {
        match key {
            AttrKey::Ident(id, _) => self.write_identifier(module, *id),
            AttrKey::Str(id, _) => self.write_quoted(module.get_string(*id)),
            AttrKey::Global(id, _) => self.write_global(module, *id),
        }
    }

    fn write_location(&mut self, module: &Module, location: &Loc) -> fmt::Result {
        self.output.write_str("loc(")?;
        match location {
            Loc::File { file, line, col } => {
                self.write_quoted(module.get_string(*file))?;
                write!(self.output, ":{line}:{col}")?;
            }
            Loc::Unknown => self.output.write_str("unknown")?,
            Loc::Name(name) => self.write_quoted(module.get_string(*name))?,
            Loc::Callsite { callee, caller } => {
                self.output.write_str("callsite(")?;
                self.write_location(module, callee)?;
                self.output.write_str(" at ")?;
                self.write_location(module, caller)?;
                self.output.write_char(')')?;
            }
            Loc::Fused { locs, metadata } => {
                self.output.write_str("fused")?;
                if let Some(metadata) = metadata {
                    self.output.write_char('<')?;
                    self.write_quoted(module.get_string(*metadata))?;
                    self.output.write_char('>')?;
                }
                self.output.write_char('[')?;
                for (index, location) in locs.iter().enumerate() {
                    if index != 0 {
                        self.output.write_str(", ")?;
                    }
                    self.write_location(module, location)?;
                }
                self.output.write_char(']')?;
            }
        }
        self.output.write_char(')')
    }

    fn write_identifier(&mut self, module: &Module, id: IdentifierId) -> fmt::Result {
        let name = module.get_ident(id);
        if needs_quotes(name) {
            self.write_quoted(name)
        } else {
            self.output.write_str(name)
        }
    }

    fn write_global(&mut self, module: &Module, id: IdentifierId) -> fmt::Result {
        self.output.write_char('@')?;
        self.write_identifier(module, id)
    }

    fn write_quoted(&mut self, text: &str) -> fmt::Result {
        self.output.write_char('"')?;
        for character in text.chars() {
            match character {
                '\\' => self.output.write_str("\\\\")?,
                '"' => self.output.write_str("\\\"")?,
                '\n' => self.output.write_str("\\n")?,
                '\r' => self.output.write_str("\\r")?,
                '\t' => self.output.write_str("\\t")?,
                other => self.output.write_char(other)?,
            }
        }
        self.output.write_char('"')
    }

    fn write_int(&mut self, module: &Module, id: IntId) -> fmt::Result {
        write!(self.output, "{}", module.buf.value_store.get_int(&id))
    }

    fn write_real(&mut self, module: &Module, id: RealId) -> fmt::Result {
        write!(self.output, "{}", module.buf.value_store.get_real(&id))
    }

    fn write_dim(&mut self, module: &Module, dim: Dim) -> fmt::Result {
        match dim {
            Dim::Fixed(size) => write!(self.output, "{size}"),
            Dim::Dynamic => self.output.write_char('?'),
            Dim::Param(name) => write!(self.output, "%{}", module.get_ident(name)),
        }
    }

    fn write_vec_dim(&mut self, dim: VecDim) -> fmt::Result {
        match dim {
            VecDim::Fixed(size) => write!(self.output, "{size}"),
            VecDim::Scalable(size) => write!(self.output, "[{size}]"),
        }
    }
}

impl Module {
    pub fn display<'a>(&'a self, ctx: &'a Context) -> ModuleDisplay<'a> {
        ModuleDisplay {
            module: self,
            ctx,
            options: DumpOptions::default(),
        }
    }

    pub fn display_with<'a>(&'a self, ctx: &'a Context, options: DumpOptions) -> ModuleDisplay<'a> {
        ModuleDisplay {
            module: self,
            ctx,
            options,
        }
    }

    pub fn dump(&self, ctx: &Context) -> String {
        self.display(ctx).to_string()
    }
}

fn float_name(kind: FloatKind) -> &'static str {
    kind.name()
}

fn needs_quotes(name: &str) -> bool {
    let mut chars = name.chars();
    chars
        .next()
        .is_none_or(|c| !(c == '_' || c.is_alphabetic()))
        || chars.any(|c| !(c == '_' || c == '.' || c == '-' || c.is_alphanumeric()))
}
