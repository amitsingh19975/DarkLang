use std::fmt;

use dark_lang_common::{
    index::Index,
    value_store::{IdentifierId, IntId, RealId},
};

use crate::parser::ir::{
    dialect::reg::DialectId,
    flags::OpFlags,
    op::OpDetail,
    operands::{AsmMem, Operand},
};

use super::{
    attr::{AttrKey, AttrValue},
    context::Context,
    dialect::ids::DialectPayload,
    func::{FuncFlags, FuncInfo, Visibility},
    ids::{AttrId, BlockId, OpId, TypeId},
    loc::Loc,
    module::Module,
    op::{Op, Param},
    types::{TensorDim, Type, TypeSig, VecDim},
};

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
}

#[derive(Debug, Clone, Copy, Default)]
pub struct DumpOptions {
    /// Include inferred result types next to SSA result names.
    pub show_result_types: bool,
}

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
        for op in module.block_ops(module.module_block()) {
            self.write_top_level_op(ctx, module, op)?;
            self.output.write_char('\n')?;
        }

        Ok(())
    }

    fn write_top_level_op(&mut self, ctx: &Context, module: &Module, id: OpId) -> fmt::Result {
        let op = module.op(id);
        if op.flags.contains(OpFlags::SYMBOL_TABLE) || matches!(op.detail, OpDetail::Module(_)) {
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

        if let OpDetail::Module(name) = op.detail {
            self.output.write_char(' ')?;
            self.write_symbol_ref(module, &[name])?;
        };

        self.output.write_str(" {\n")?;
        self.indent();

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

        self.output.write_str("func.def ")?;

        if function.visibility != Visibility::Public {
            self.output.write_str(match function.visibility {
                Visibility::Private => "private ",
                Visibility::Nested => "nested ",
                Visibility::Public => unreachable!(),
            })?;
        }

        self.write_symbol_ref(module, &[function.name])?;
        self.output.write_char('(')?;

        let mut separator = "";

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

        self.write_type_list(
            ctx,
            module,
            " -> ",
            function
                .ret_ty
                .iter()
                .map(|(t, _)| t)
                .copied()
                .collect::<Vec<_>>()
                .as_slice(),
        )?;

        if function.attrs.is_valid() {
            self.output.write_char(' ')?;
            self.write_func_attrs(ctx, module, function.attrs)?;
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

        for (index, value_id) in op.results.iter().map(|(t, _)| t).copied().enumerate() {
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
        self.output.write_char('"')?;
        self.output.write_str(module.get_string(op.name))?;
        self.output.write_char('"')?;

        self.output.write_char('(')?;
        for (index, operand) in op.operands.iter().enumerate() {
            if index != 0 {
                self.output.write_str(", ")?;
            }
            self.write_operand(ctx, module, operand)?;
        }
        self.output.write_char(')')?;

        if op.attrs.is_valid() {
            self.output.write_char(' ')?;
            self.write_attrs(ctx, module, op.attrs)?;
        }

        if let Some(signature) = &op.ty_sig {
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

        if op.loc.is_valid() {
            self.output.write_str(" ")?;
            self.write_location(module, op.loc)?;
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
            Operand::Ssa(id, ..) => {
                self.output.write_char('%')?;
                self.write_identifier(module, module.value(*id).name)
            }
            Operand::SymbolRef(path) => {
                let tmp = path.iter().map(|(p, _)| p).copied().collect::<Vec<_>>();
                self.write_symbol_ref(module, &tmp)
            }
            Operand::Reg(name, _) => self.write_identifier(module, *name),
            Operand::RegList(regs) => {
                self.output.write_char('{')?;
                for (index, (register, _)) in regs.iter().copied().enumerate() {
                    if index != 0 {
                        self.output.write_str(", ")?;
                    }
                    self.write_identifier(module, register)?;
                }
                self.output.write_char('}')
            }
            Operand::Shift { kind, amount, .. } => {
                self.write_identifier(module, *kind)?;
                if let Some(amount) = amount {
                    let value = module.integer(*amount).ok_or(fmt::Error)?;
                    write!(self.output, " {value}")?;
                }
                Ok(())
            }
            Operand::Mem(mem) => self.write_asm_mem(ctx, module, mem),
            Operand::IntLiteral {
                id, ty, radix, neg, ..
            } => {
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
            Operand::RealLiteral { id, ty, neg, .. } => {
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
            Operand::BoolLiteral(val, ..) => {
                write!(self.output, "{val}")
            }
            Operand::StringLiteral(id, ..) => self.write_quoted(module.get_string(*id)),
            Operand::BlockRef { label, args, .. } => {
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
            Operand::SymbolicImm(id) => self.write_identifier(module, *id),
        }
    }

    /// `[a + b*4 + 8, lsl 2]! : i64`. Shifts follow the address after a comma.
    fn write_asm_mem(&mut self, ctx: &Context, module: &Module, mem: &AsmMem) -> fmt::Result {
        use super::operands::AsmMemTerm;

        self.output.write_char('[')?;
        let mut first = true;
        let sep = |out: &mut dyn fmt::Write, neg: bool, first: &mut bool| -> fmt::Result {
            if !*first {
                out.write_str(if neg { " - " } else { " + " })?;
            } else if neg {
                out.write_char('-')?;
            }
            *first = false;
            Ok(())
        };

        for term in &mem.terms {
            match term {
                AsmMemTerm::Reg { name, neg, .. } => {
                    sep(self.output, *neg, &mut first)?;
                    self.write_identifier(module, *name)?;
                }
                AsmMemTerm::Imm { value, neg, .. } => {
                    sep(self.output, *neg, &mut first)?;
                    write!(self.output, "{}", module.integer(*value).ok_or(fmt::Error)?)?;
                }
                AsmMemTerm::Scaled { reg, scale, .. } => {
                    sep(self.output, false, &mut first)?;
                    self.write_identifier(module, *reg)?;
                    write!(self.output, "*{}", module.integer(*scale).ok_or(fmt::Error)?)?;
                }
                AsmMemTerm::Symbol(name, _) => {
                    sep(self.output, false, &mut first)?;
                    self.write_identifier(module, *name)?;
                }
                AsmMemTerm::Shift { kind, amount, .. } => {
                    self.output.write_str(", ")?;
                    self.write_identifier(module, *kind)?;
                    if let Some(amount) = amount {
                        write!(self.output, " {}", module.integer(*amount).ok_or(fmt::Error)?)?;
                    }
                }
            }
        }
        self.output.write_char(']')?;
        if mem.writeback {
            self.output.write_char('!')?;
        }
        if mem.ty.is_valid() {
            self.output.write_str(" : ")?;
            self.write_type(ctx, module, mem.ty)?;
        }
        Ok(())
    }

    pub fn write_type(&mut self, ctx: &Context, module: &Module, id: TypeId) -> fmt::Result {
        let Some(ty) = ctx.get_type(id) else {
            return write!(self.output, "!<invalid:{}>", id.value());
        };

        match ty {
            Type::Unit => self.output.write_str("!unit"),
            Type::Bool => self.output.write_str("!bool"),
            Type::Never => self.output.write_str("!never"),
            Type::Integer(bits) => write!(self.output, "!i{bits}"),
            Type::Float(kind) => write!(self.output, "!{}", kind.name()),
            Type::Ptr(inner) => self.write_unary_type(ctx, module, "ptr", *inner),
            Type::Vec { ty, dims } => {
                self.output.write_str("!vec<")?;
                let len = dims.len();
                for (index, dim) in dims.iter().enumerate() {
                    self.write_vec_dim(*dim)?;
                    if index + 1 != len {
                        self.output.write_char('x')?;
                    }
                }
                self.write_type(ctx, module, *ty)?;
                self.output.write_char('>')
            }
            Type::Tensor { ty, dims, attrs } => {
                self.output.write_str("!tensor<")?;
                let len = dims.len();
                for (index, dim) in dims.iter().enumerate() {
                    self.write_tensor_dim(*dim)?;
                    if index + 1 != len {
                        self.output.write_char('x')?;
                    }
                }
                self.write_type(ctx, module, *ty)?;
                if attrs.is_valid() {
                    self.output.write_str(", ")?;
                    self.write_attrs(ctx, module, *attrs)?;
                }
                self.output.write_char('>')
            }
            Type::Memref { ty, dims, attrs } => {
                self.output.write_str("!memref<")?;
                let len = dims.len();
                for (index, dim) in dims.iter().enumerate() {
                    self.write_tensor_dim(*dim)?;
                    if index + 1 != len {
                        self.output.write_char('x')?;
                    }
                }
                self.write_type(ctx, module, *ty)?;

                if attrs.is_valid() {
                    self.output.write_str(", ")?;
                    self.write_attrs(ctx, module, *attrs)?;
                }

                self.output.write_char('>')
            }
            Type::Tuple(types) => self.write_named_types(ctx, module, "tuple", types),
            Type::Complex(inner) => self.write_unary_type(ctx, module, "complex", *inner),
            Type::FuncType(signature) => self.write_type_signature(ctx, module, signature),
            Type::Index => self.output.write_str("!index"),
            Type::None => self.output.write_str("!none"),
            Type::Any => self.output.write_str("!any"),
            Type::Opaque { namespace, data } => {
                self.output.write_str("!opaque<")?;
                self.write_quoted(module.get_string(*namespace))?;
                self.output.write_str(", ")?;
                self.write_quoted(module.get_string(*data))?;
                self.output.write_char('>')
            }
            Type::Named(name) => {
                self.output.write_char('!')?;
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
        let Some(value) = ctx.get_attr(id) else {
            return Ok(());
        };

        self.output.write_char('#')?;
        self.write_attr_value(ctx, module, value, true)
    }

    fn write_func_attrs(&mut self, ctx: &Context, module: &Module, id: AttrId) -> fmt::Result {
        self.write_attrs(ctx, module, id)
    }

    pub fn write_attr_value(
        &mut self,
        ctx: &Context,
        module: &Module,
        value: &AttrValue,
        show_list_introducer: bool,
    ) -> fmt::Result {
        match value {
            AttrValue::Int(id, ..) => self.write_int(module, *id),
            AttrValue::Real(id, ..) => self.write_real(module, *id),
            AttrValue::Bool(val, ..) => write!(self.output, "{val}"),
            AttrValue::Str(id, _) => self.write_quoted(module.get_string(*id)),
            AttrValue::Id(id, _) => self.write_identifier(module, *id),
            AttrValue::Type(id, _) => self.write_type(ctx, module, *id),
            AttrValue::SymbolRef(path, ..) => self.write_symbol_ref(module, path),
            AttrValue::List(values, ..) => {
                if show_list_introducer {
                    self.output.write_char('[')?;
                }
                for (index, value) in values.iter().enumerate() {
                    if index != 0 {
                        self.output.write_str(", ")?;
                    }
                    self.write_attr_value(ctx, module, value, true)?;
                }
                if show_list_introducer {
                    self.output.write_char(']')?;
                }

                Ok(())
            }
            AttrValue::Dict(values, ..) => {
                self.output.write_char('{')?;
                for (index, (key, value_id)) in values.iter().copied().enumerate() {
                    let Some(value) = ctx.get_attr(value_id) else {
                        continue;
                    };

                    if index != 0 {
                        self.output.write_str(", ")?;
                    }

                    self.write_attr_key(module, key)?;

                    self.output.write_str(" = ")?;

                    self.write_attr_value(ctx, module, value, true)?;
                }
                self.output.write_char('}')
            }
            AttrValue::Dialect {
                name,
                id,
                body,
                payload,
            } => {
                let name = module.get_ident(*name);
                if let Some(result) = self.try_dialect_dump(
                    ctx,
                    module,
                    *id,
                    DumpItem::Attribute {
                        name,
                        body: *body,
                        payload: *payload,
                    },
                ) {
                    return result;
                }

                self.output.write_str(name)?;
                if body.is_valid() {
                    let Some(value) = ctx.get_attr(*body) else {
                        return Ok(());
                    };
                    self.output.write_char('<')?;
                    self.write_attr_value(ctx, module, value, false)?;
                    self.output.write_char('>')?;
                }

                Ok(())
            }
        }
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
        self.output.write_char('%')?;
        let name = module.value(param.value).name;
        self.write_identifier(module, name)?;
        self.output.write_str(" : ")?;
        self.write_type(ctx, module, param.ty)?;

        if param.attrs.is_valid() {
            self.output.write_char(' ')?;
            self.write_attrs(ctx, module, param.attrs)?;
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
        write!(self.output, "!{name}<")?;
        self.write_type(ctx, module, inner)?;
        self.output.write_char('>')
    }

    fn write_named_types(
        &mut self,
        ctx: &Context,
        module: &Module,
        name: &str,
        types: &[TypeId],
    ) -> fmt::Result {
        write!(self.output, "!{name}<")?;
        self.write_types(ctx, module, types)?;
        self.output.write_char('>')
    }

    fn write_attr_key(&mut self, module: &Module, key: AttrKey) -> fmt::Result {
        let name = module.get_string(key);
        self.write_quoted(name)
    }

    fn write_location(&mut self, module: &Module, id: super::loc::LocId) -> fmt::Result {
        if !id.is_valid() {
            return Ok(());
        }
        let location = module.location(id);

        self.output.write_str("#loc(")?;

        match location {
            Loc::File { file, line, col } => {
                self.write_quoted(module.get_string(*file))?;
                write!(self.output, ",{line},{col}")?;
            }
            Loc::Unknown => self.output.write_str("unknown")?,
            Loc::Name(name) => self.write_quoted(module.get_string(*name))?,
            Loc::Callsite { callee, caller } => {
                self.output.write_str("callsite(")?;
                self.write_location(module, *callee)?;
                self.output.write_str(" at ")?;
                self.write_location(module, *caller)?;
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
                    if !location.is_valid() {
                        continue;
                    }

                    if index != 0 {
                        self.output.write_str(", ")?;
                    }
                    self.write_location(module, *location)?;
                }
                self.output.write_char(']')?;
            }
        }

        self.output.write_char(')')
    }

    fn write_identifier(&mut self, module: &Module, id: IdentifierId) -> fmt::Result {
        let name = module.get_ident(id);
        self.write_quoted(name)
    }

    fn write_symbol_ref(&mut self, module: &Module, path: &[IdentifierId]) -> fmt::Result {
        self.output.write_char('@')?;
        for (index, id) in path.iter().copied().enumerate() {
            if index != 0 {
                self.output.write_str("::")?;
            }
            self.write_identifier(module, id)?;
        }
        Ok(())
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

    fn write_vec_dim(&mut self, dim: VecDim) -> fmt::Result {
        if dim.is_fixed() {
            write!(self.output, "{}", dim.value())
        } else {
            write!(self.output, "[{}]", dim.value())
        }
    }

    fn write_tensor_dim(&mut self, dim: TensorDim) -> fmt::Result {
        if dim.is_fixed() {
            write!(self.output, "{}", dim.value())
        } else {
            write!(self.output, "?")
        }
    }
}
