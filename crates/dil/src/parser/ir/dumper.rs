use dark_lang_common::{
    index::Index,
    lexer::char_utils::{is_valid_id_start_byte_seq, scan_identifier_prefix},
    value_store::{IdentifierId, IntId, RealId, StringLiteralId},
};

use crate::parser::{ir::types::MemrefDim, utils::unpack_ids};

use super::{
    attr::{IrAttrKey, IrAttrValue},
    block::{IrBlock, IrOp, IrParam, IrStructDef},
    context::Context,
    dialect::IrDialectDecl,
    func::{FuncFlags, IrFunction},
    ids::{AttrId, MetaId, TypeId, ValueId},
    module::{IrAlias, IrAliasValue, IrGlobal, IrModule},
    operand::IrOperand,
    types::{ArrayDim, FloatKind, IrType, IrTypeParam, IrTypeSig, TypeParamKind},
};

pub struct IrModuleDisplay<'a> {
    pub module: &'a IrModule,
    pub ctx: &'a Context,
}

impl<'a> std::fmt::Display for IrModuleDisplay<'a> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let w = Writer::new(f);
        w.write_module(self.ctx, self.module)
    }
}

pub(crate) struct Writer<'a, 'f> {
    f: &'f mut std::fmt::Formatter<'a>,
    indent: usize,
}

impl<'a, 'f> std::fmt::Write for Writer<'a, 'f> {
    fn write_str(&mut self, s: &str) -> std::fmt::Result {
        self.f.write_str(s)
    }
}

impl<'a, 'f> Writer<'a, 'f> {
    fn new(f: &'f mut std::fmt::Formatter<'a>) -> Self {
        Self { f, indent: 0 }
    }

    pub(crate) fn indent(&mut self) {
        self.indent += 2;
    }

    pub(crate) fn dedent(&mut self) {
        self.indent = self.indent.saturating_sub(2);
    }

    pub(crate) fn pad(&mut self) -> std::fmt::Result {
        for _ in 0..self.indent {
            write!(self.f, " ")?;
        }
        Ok(())
    }

    pub(crate) fn ident(module: &IrModule, id: IdentifierId) -> &str {
        module
            .buf
            .value_store
            .read()
            .expect("read lock")
            .identifiers_ref()
            .get(id)
    }

    pub(crate) fn string(module: &IrModule, id: StringLiteralId) -> &str {
        module
            .buf
            .value_store
            .read()
            .expect("read lock")
            .string_literals_ref()
            .get(id)
    }

    pub(crate) fn int_str(module: &IrModule, id: IntId) -> String {
        module
            .buf
            .value_store
            .read()
            .expect("read lock")
            .get_ints()
            .get(&id)
            .to_string()
    }

    pub(crate) fn real_str(module: &IrModule, id: RealId) -> String {
        module
            .buf
            .value_store
            .read()
            .expect("read lock")
            .get_reals()
            .get(&id)
            .to_string()
    }

    fn write_global_name(&mut self, module: &IrModule, id: IdentifierId) -> std::fmt::Result {
        let name = Self::ident(module, id);
        if needs_quotes(name) {
            write!(
                self.f,
                "@\"{}\"",
                name.replace('\\', "\\\\").replace('"', "\\\"")
            )
        } else {
            write!(self.f, "@{}", name)
        }
    }

    fn write_name(&mut self, module: &IrModule, id: IdentifierId) -> std::fmt::Result {
        let name = Self::ident(module, id);
        if needs_quotes(name) {
            write!(
                self.f,
                "\"{}\"",
                name.replace('\\', "\\\\").replace('"', "\\\"")
            )
        } else {
            write!(self.f, "{}", name)
        }
    }

    pub(crate) fn write_module(mut self, ctx: &Context, module: &IrModule) -> std::fmt::Result {
        for alias in &module.aliases {
            self.write_alias(ctx, module, alias)?;
            writeln!(self.f)?;
        }

        for s in &module.structs {
            self.write_struct(ctx, module, s)?;
            writeln!(self.f)?;
        }

        for global in &module.globals {
            self.write_global(ctx, module, global)?;
            writeln!(self.f)?;
        }

        for func in &module.functions {
            self.write_function(ctx, module, func)?;
            writeln!(self.f)?;
        }

        for decl in &module.dialect_decls {
            self.write_dialect_decl(ctx, module, decl)?;
            writeln!(self.f)?;
        }

        Ok(())
    }

    pub(crate) fn write_alias(
        &mut self,
        ctx: &Context,
        module: &IrModule,
        alias: &IrAlias,
    ) -> std::fmt::Result {
        write!(self.f, "alias {} = ", Self::ident(module, alias.name))?;
        self.write_alias_value(ctx, module, &alias.value)?;
        writeln!(self.f, ";")
    }

    pub(crate) fn write_alias_value(
        &mut self,
        ctx: &Context,
        module: &IrModule,
        val: &IrAliasValue,
    ) -> std::fmt::Result {
        match val {
            IrAliasValue::Type(id) => self.write_type(ctx, module, *id),
            IrAliasValue::Int(id) => write!(self.f, "{}", Self::int_str(module, *id)),
            IrAliasValue::Real(id) => write!(self.f, "{}", Self::real_str(module, *id)),
            IrAliasValue::StrLit(id) => write!(self.f, "\"{}\"", Self::string(module, *id)),
            IrAliasValue::Global(id) => self.write_global_name(module, *id),
            IrAliasValue::Dialect {
                kind,
                payload,
                resolved,
                dialect,
                ..
            } => {
                let k = Self::string(module, *kind);
                if *resolved {
                    let p = ctx.dialects.read();
                    if let Some(p) = p.find_dialect(&dialect) {
                        return p.dump_alias(self, ctx, module, k, *payload);
                    }
                    self.write_generic_alias_value(ctx, module, k, *payload)
                } else {
                    write!(self.f, "<dialect:{} unresolved>", k)
                }
            }
        }
    }

    pub(crate) fn write_generic_alias_value(
        &mut self,
        _ctx: &Context,
        _module: &IrModule,
        kind: &str,
        payload: u64,
    ) -> std::fmt::Result {
        let (f, s) = unpack_ids(payload);
        write!(self.f, "<dialect:{} payload=({}, {})>", kind, f, s)
    }

    pub(crate) fn write_struct(
        &mut self,
        ctx: &Context,
        module: &IrModule,
        s: &IrStructDef,
    ) -> std::fmt::Result {
        self.write_global_name(module, s.name)?;

        if !s.type_params.is_empty() {
            write!(self.f, "(")?;
            for (i, p) in s.type_params.iter().enumerate() {
                if i > 0 {
                    write!(self.f, ", ")?;
                }
                self.write_type_param(ctx, module, p)?;
            }
            write!(self.f, ")")?;
        }

        writeln!(self.f, " {{")?;
        self.indent();

        for field in &s.fields {
            self.pad()?;
            write!(self.f, "{} : ", Self::ident(module, field.name))?;
            self.write_type(ctx, module, field.ty)?;
            if field.meta.is_valid() {
                write!(self.f, " ")?;
                self.write_meta(ctx, module, field.meta)?;
            }
            writeln!(self.f, ",")?;
        }

        self.dedent();
        writeln!(self.f, " }}")
    }

    pub(crate) fn write_global(
        &mut self,
        ctx: &Context,
        module: &IrModule,
        g: &IrGlobal,
    ) -> std::fmt::Result {
        if g.is_extern {
            write!(self.f, "global.extern ")?;
            self.write_global_name(module, g.name)?;
            write!(self.f, " : ")?;
        } else {
            write!(self.f, "global ")?;
            self.write_global_name(module, g.name)?;
            write!(self.f, " : ")?;
        }

        self.write_type(ctx, module, g.ty)?;

        if let Some(init) = &g.initializer {
            write!(self.f, " = ")?;
            self.write_operand(ctx, module, init)?;
        }

        if g.attrs.is_valid() {
            write!(self.f, " ")?;
            self.write_attrs(ctx, module, g.attrs)?;
        }

        writeln!(self.f, ";")
    }

    pub(crate) fn write_function(
        &mut self,
        ctx: &Context,
        module: &IrModule,
        func: &IrFunction,
    ) -> std::fmt::Result {
        if func.flags.contains(FuncFlags::CONST_EVAL) {
            write!(self.f, "#const ")?;
        }

        if func.flags.contains(FuncFlags::EXTERN) {
            write!(self.f, "func.extern")?;
        } else if func.flags.contains(FuncFlags::GENERIC) {
            write!(self.f, "func.generic")?;
        } else {
            write!(self.f, "func.def")?;
        }

        write!(self.f, " ")?;
        self.write_global_name(module, func.name)?;

        // Type params
        if !func.type_params.is_empty() {
            write!(self.f, "(")?;
            for (i, p) in func.type_params.iter().enumerate() {
                if i > 0 {
                    write!(self.f, ", ")?;
                }
                self.write_type_param(ctx, module, p)?;
            }
            write!(self.f, ")")?;
        }

        // Params
        write!(self.f, "(")?;
        for (i, p) in func.params.iter().enumerate() {
            if i > 0 {
                write!(self.f, ", ")?;
            }
            self.write_param(ctx, module, p)?;
        }
        write!(self.f, ")")?;

        // Return type(s)
        if !func.ret_ty.is_empty() {
            write!(self.f, " -> ")?;
            if func.ret_ty.len() == 1 {
                self.write_type(ctx, module, func.ret_ty[0])?;
            } else {
                write!(self.f, "(")?;
                for (i, &ty) in func.ret_ty.iter().enumerate() {
                    if i > 0 {
                        write!(self.f, ", ")?;
                    }
                    self.write_type(ctx, module, ty)?;
                }
                write!(self.f, ")")?;
            }
        }

        // Attrs / meta
        if func.attrs.is_valid() {
            write!(self.f, " ")?;
            self.write_attrs(ctx, module, func.attrs)?;
        }
        if func.meta.is_valid() {
            write!(self.f, " ")?;
            self.write_meta(ctx, module, func.meta)?;
        }

        // Body or forward decl
        if func.blocks.is_empty() {
            writeln!(self.f, ";")?;
            return Ok(());
        }

        writeln!(self.f, " {{")?;
        self.indent();
        for block in &func.blocks {
            self.write_block(ctx, module, block, func)?;
        }
        self.dedent();
        writeln!(self.f, "}}")
    }

    pub(crate) fn write_param(
        &mut self,
        ctx: &Context,
        module: &IrModule,
        p: &IrParam,
    ) -> std::fmt::Result {
        if p.is_const {
            write!(self.f, "#const ")?;
        }
        write!(self.f, "%{}", Self::ident(module, p.name))?;
        if let Some(hint) = p.reg_hint {
            write!(self.f, ":{}", Self::ident(module, hint))?;
        }
        write!(self.f, " : ")?;
        self.write_type(ctx, module, p.ty)
    }

    pub(crate) fn write_block(
        &mut self,
        ctx: &Context,
        module: &IrModule,
        block: &IrBlock,
        func: &IrFunction,
    ) -> std::fmt::Result {
        self.pad()?;
        write!(self.f, "^{}", Self::ident(module, block.label))?;

        // Block args
        if !block.args.is_empty() {
            write!(self.f, "(")?;
            for (i, &val_id) in block.args.iter().enumerate() {
                if i > 0 {
                    write!(self.f, ", ")?;
                }
                let val = &func.values[val_id.value() as usize];
                write!(self.f, "%{} : ", Self::ident(module, val.name))?;
                self.write_type(ctx, module, val.ty)?;
            }
            write!(self.f, ")")?;
        }

        write!(self.f, ":")?;

        if block.meta.is_valid() {
            write!(self.f, " ")?;
            self.write_meta(ctx, module, block.meta)?;
        }

        writeln!(self.f)?;

        self.indent();
        for &op_id in &block.ops {
            self.pad()?;
            self.write_op(ctx, module, &func.ops[op_id.value() as usize], func)?;
            writeln!(self.f)?;
        }
        self.dedent();

        Ok(())
    }

    pub(crate) fn write_op(
        &mut self,
        ctx: &Context,
        module: &IrModule,
        op: &IrOp,
        func: &IrFunction,
    ) -> std::fmt::Result {
        // #const prefix
        if op.is_const {
            write!(self.f, "#const ")?;
        }

        // Result binds
        if !op.results.is_empty() {
            for (i, &val_id) in op.results.iter().enumerate() {
                if i > 0 {
                    write!(self.f, ", ")?;
                }
                let val = &func.values[val_id.value() as usize];
                write!(self.f, "%{}", Self::ident(module, val.name))?;
            }
            write!(self.f, " = ")?;
        }

        if let Some(dialect) = op.dialect {
            let dialects = ctx.dialects.read();
            if let Some(p) = dialects.find_dialect(dialect) {
                return p.dump_op(self, ctx, module, op, func);
            }
        }

        self.write_generic_op(ctx, module, op, func)
    }

    pub(crate) fn write_generic_op(
        &mut self,
        ctx: &Context,
        module: &IrModule,
        op: &IrOp,
        func: &IrFunction,
    ) -> std::fmt::Result {
        // Op name
        write!(self.f, "{}", Self::string(module, op.op_name))?;

        // Operands
        for (i, operand) in op.operands.iter().enumerate() {
            if i == 0 {
                write!(self.f, " ")?;
            } else {
                write!(self.f, ", ")?;
            }
            self.write_operand(ctx, module, operand)?;
        }

        // Attr dict
        if op.attrs.is_valid() {
            write!(self.f, " ")?;
            self.write_attrs(ctx, module, op.attrs)?;
        }

        // Type sig
        if let Some(sig) = &op.type_sig {
            self.write_type_sig(ctx, module, sig)?;
        }

        // Meta
        if op.meta.is_valid() {
            write!(self.f, " ")?;
            self.write_meta(ctx, module, op.meta)?;
        }

        // Loc
        if let Some(loc) = &op.loc {
            write!(
                self.f,
                " #loc({}, {}, {})",
                Self::ident(module, loc.file),
                loc.offset,
                loc.len,
            )?;
        }

        // Regions
        for region in &op.regions {
            writeln!(self.f, " {{")?;
            self.indent();
            let blocks: Vec<&IrBlock> = region
                .blocks
                .iter()
                .map(|&bid| &func.blocks[bid.value() as usize])
                .collect();
            for block in blocks {
                self.write_block(ctx, module, block, func)?;
            }
            self.dedent();
            self.pad()?;
            write!(self.f, "}}")?;
        }

        Ok(())
    }

    pub(crate) fn write_operand(
        &mut self,
        ctx: &Context,
        module: &IrModule,
        op: &IrOperand,
    ) -> std::fmt::Result {
        match op {
            IrOperand::Ssa(id) => {
                write!(
                    self.f,
                    "%{}",
                    Self::ident(module, self.get_value_name(module, *id))
                )
            }
            IrOperand::Global(id) => self.write_global_name(module, *id),
            IrOperand::IntLit { id, ty } => {
                write!(self.f, "{}", Self::int_str(module, *id))?;
                if ty.is_valid() {
                    write!(self.f, "!")?;
                    self.write_type_inline(ctx, module, *ty)?;
                }
                Ok(())
            }
            IrOperand::RealLit { id, ty } => {
                write!(self.f, "{}", Self::real_str(module, *id))?;
                if ty.is_valid() {
                    write!(self.f, "!")?;
                    self.write_type_inline(ctx, module, *ty)?;
                }
                Ok(())
            }
            IrOperand::BoolLit(v) => write!(self.f, "{}", v),
            IrOperand::StrLit(id) => write!(self.f, "\"{}\"", Self::string(module, *id)),
            IrOperand::BlockRef { label, args } => {
                write!(self.f, "^{}", Self::ident(module, *label))?;
                if !args.is_empty() {
                    write!(self.f, "(")?;
                    for (i, arg) in args.iter().enumerate() {
                        if i > 0 {
                            write!(self.f, ", ")?;
                        }
                        self.write_operand(ctx, module, arg)?;
                    }
                    write!(self.f, ")")?;
                }
                Ok(())
            }
            IrOperand::Dialect {
                kind,
                payload,
                resolved,
                ..
            } => {
                let k = Self::string(module, *kind);
                if *resolved {
                    let (f, s) = unpack_ids(*payload);
                    write!(self.f, "<dialect:{} ({}, {})>", k, f, s)
                } else {
                    write!(self.f, "<dialect:{} unresolved>", k)
                }
            }
        }
    }

    pub(crate) fn get_value_name(&self, module: &IrModule, id: ValueId) -> IdentifierId {
        for func in &module.functions {
            if let Some(val) = func.values.get(id.value() as usize) {
                return val.name;
            }
        }
        IdentifierId::INVALID
    }

    pub(crate) fn write_type_sig(
        &mut self,
        ctx: &Context,
        module: &IrModule,
        sig: &IrTypeSig,
    ) -> std::fmt::Result {
        write!(self.f, " : ")?;

        // Inputs
        if sig.inputs.len() == 1 {
            self.write_type(ctx, module, sig.inputs[0])?;
        } else {
            write!(self.f, "(")?;
            for (i, &ty) in sig.inputs.iter().enumerate() {
                if i > 0 {
                    write!(self.f, ", ")?;
                }
                self.write_type(ctx, module, ty)?;
            }
            write!(self.f, ")")?;
        }

        if !sig.outputs.is_empty() {
            write!(self.f, " -> ")?;
            if sig.outputs.len() == 1 {
                self.write_type(ctx, module, sig.outputs[0])?;
            } else {
                write!(self.f, "(")?;
                for (i, &ty) in sig.outputs.iter().enumerate() {
                    if i > 0 {
                        write!(self.f, ", ")?;
                    }
                    self.write_type(ctx, module, ty)?;
                }
                write!(self.f, ")")?;
            }
        }

        Ok(())
    }

    pub(crate) fn write_type(
        &mut self,
        ctx: &Context,
        module: &IrModule,
        id: TypeId,
    ) -> std::fmt::Result {
        if !id.is_valid() {
            return write!(self.f, "!<invalid>");
        }

        write!(self.f, "!")?;
        match ctx.get_type(id) {
            None => write!(self.f, "<missing {}>", id),
            Some(ty) => self.write_type_inner(ctx, module, ty),
        }
    }

    pub(crate) fn write_type_inline(
        &mut self,
        ctx: &Context,
        module: &IrModule,
        id: TypeId,
    ) -> std::fmt::Result {
        match ctx.get_type(id) {
            None => write!(self.f, "<invalid>"),
            Some(ty) => self.write_type_inner(ctx, module, ty),
        }
    }

    fn write_type_inner(
        &mut self,
        ctx: &Context,
        module: &IrModule,
        ty: &IrType,
    ) -> std::fmt::Result {
        match ty {
            IrType::Unit => write!(self.f, "unit"),
            IrType::Bool => write!(self.f, "bool"),
            IrType::Never => write!(self.f, "never"),
            IrType::TypeVal => write!(self.f, "type"),
            IrType::SignedInt(bits) => write!(self.f, "i{}", bits),
            IrType::UnsignedInt(bits) => write!(self.f, "u{}", bits),
            IrType::Float(fk) => write!(self.f, "{}", float_kind_str(fk)),
            IrType::Pending => write!(self.f, "<pending>"),
            IrType::Poison => write!(self.f, "<poison>"),

            IrType::Ptr(inner) => {
                write!(self.f, "ptr<")?;
                self.write_type(ctx, module, *inner)?;
                write!(self.f, ">")
            }
            IrType::Array(elem, dim) => {
                write!(self.f, "array<")?;
                self.write_type(ctx, module, *elem)?;
                match dim {
                    ArrayDim::Fixed(n) => write!(self.f, ", {}>", n),
                    ArrayDim::Dynamic => write!(self.f, ", ?>"),
                }
            }
            IrType::Vec(elem, n) => {
                write!(self.f, "vec<")?;
                self.write_type(ctx, module, *elem)?;
                write!(self.f, ", {}>", n)
            }
            IrType::Memref(elem, dims) => {
                write!(self.f, "memref<")?;
                self.write_type(ctx, module, *elem)?;
                for dim in dims.iter() {
                    match dim {
                        MemrefDim::Fixed(n) => write!(self.f, ", {}", n)?,
                        MemrefDim::Dynamic => write!(self.f, ", ?")?,
                        MemrefDim::Symbol(id) => write!(self.f, ", {}", Self::ident(module, *id))?,
                    }
                }
                write!(self.f, ">")
            }
            IrType::FuncType { inputs, outputs } => {
                write!(self.f, "fn<(")?;
                for (i, &ty) in inputs.iter().enumerate() {
                    if i > 0 {
                        write!(self.f, ", ")?;
                    }
                    self.write_type(ctx, module, ty)?;
                }
                write!(self.f, ") -> (")?;
                for (i, &ty) in outputs.iter().enumerate() {
                    if i > 0 {
                        write!(self.f, ", ")?;
                    }
                    self.write_type(ctx, module, ty)?;
                }
                write!(self.f, ")>")
            }
            IrType::Named(id) => {
                write!(self.f, "{}", Self::ident(module, *id))
            }
            IrType::Generic(name, args) => {
                write!(self.f, "{}<", Self::ident(module, *name))?;
                for (i, &ty) in args.iter().enumerate() {
                    if i > 0 {
                        write!(self.f, ", ")?;
                    }
                    self.write_type(ctx, module, ty)?;
                }
                write!(self.f, ">")
            }
            IrType::TypeParam(id) => {
                write!(self.f, "${}", Self::ident(module, *id))
            }
            IrType::Dialect {
                kind,
                payload,
                dialect,
                ..
            } => {
                let kind = Self::string(module, *kind);
                let dialects = ctx.dialects.read();
                if let Some(p) = dialects.find_dialect(&dialect) {
                    return p.dump_ty(self, ctx, module, kind, *payload);
                }
                self.write_generic_type_inner(ctx, module, kind, *payload)
            }
        }
    }

    pub(crate) fn write_generic_type_inner(
        &mut self,
        _ctx: &Context,
        _module: &IrModule,
        kind: &str,
        payload: u64,
    ) -> std::fmt::Result {
        let (f, s) = unpack_ids(payload);
        write!(self.f, "<dialect:{} ({}, {})>", kind, f, s)
    }

    pub(crate) fn write_attrs(
        &mut self,
        ctx: &Context,
        module: &IrModule,
        id: AttrId,
    ) -> std::fmt::Result {
        if let Some(dict) = ctx.get_attr(id) {
            // Clone to avoid holding the borrow during write
            let dict: Vec<_> = dict.iter().cloned().collect();
            self.write_attr_dict_entries(ctx, module, &dict)
        } else {
            write!(self.f, "{{}}")
        }
    }

    pub(crate) fn write_attr_dict_entries(
        &mut self,
        ctx: &Context,
        module: &IrModule,
        dict: &[(IrAttrKey, IrAttrValue)],
    ) -> std::fmt::Result {
        write!(self.f, "{{")?;
        for (i, (key, val)) in dict.iter().enumerate() {
            if i > 0 {
                write!(self.f, ", ")?;
            }
            self.write_attr_key(module, key)?;
            write!(self.f, " = ")?;
            self.write_attr_value(ctx, module, val)?;
        }
        write!(self.f, "}}")
    }

    pub(crate) fn write_attr_key(
        &mut self,
        module: &IrModule,
        key: &IrAttrKey,
    ) -> std::fmt::Result {
        match key {
            IrAttrKey::Ident(id) => write!(self.f, "{}", Self::ident(module, *id)),
            IrAttrKey::Str(id) => write!(self.f, "\"{}\"", Self::string(module, *id)),
            IrAttrKey::Global(id) => self.write_global_name(module, *id),
        }
    }

    pub(crate) fn write_attr_value(
        &mut self,
        ctx: &Context,
        module: &IrModule,
        val: &IrAttrValue,
    ) -> std::fmt::Result {
        match val {
            IrAttrValue::Int(id) => write!(self.f, "{}", Self::int_str(module, *id)),
            IrAttrValue::Real(id) => write!(self.f, "{}", Self::real_str(module, *id)),
            IrAttrValue::Bool(v) => write!(self.f, "{}", v),
            IrAttrValue::Str(id) => write!(self.f, "\"{}\"", Self::string(module, *id)),
            IrAttrValue::Id(id) => write!(self.f, "{}", Self::ident(module, *id)),
            IrAttrValue::Type(id) => self.write_type(ctx, module, *id),
            IrAttrValue::Global(id) => self.write_global_name(module, *id),
            IrAttrValue::Unit => write!(self.f, "()"),
            IrAttrValue::List(items) => {
                let items: Vec<_> = items.iter().cloned().collect();
                write!(self.f, "[")?;
                for (i, item) in items.iter().enumerate() {
                    if i > 0 {
                        write!(self.f, ", ")?;
                    }
                    self.write_attr_value(ctx, module, item)?;
                }
                write!(self.f, "]")
            }
            IrAttrValue::Dict(id) => self.write_attrs(ctx, module, *id),
            IrAttrValue::Dialect {
                kind,
                payload,
                dialect,
                resolved,
                ..
            } => {
                let k = Self::string(module, *kind);
                if *resolved {
                    let kind = Self::string(module, *kind);
                    let dialects = ctx.dialects.read();
                    if let Some(p) = dialects.find_dialect(&dialect) {
                        return p.dump_attr_value(self, ctx, module, kind, *payload);
                    }
                    self.write_generic_attr_value(ctx, module, k, *payload)
                } else {
                    write!(self.f, "<dialect:{} unresolved>", k)
                }
            }
        }
    }

    pub(crate) fn write_generic_attr_value(
        &mut self,
        _ctx: &Context,
        _module: &IrModule,
        kind: &str,
        payload: u64,
    ) -> std::fmt::Result {
        let (f, s) = unpack_ids(payload);
        write!(self.f, "<dialect:{} ({}, {})>", kind, f, s)
    }

    /// Write phi entries as `[ ^bb1: %val1, ^bb2: %val2, ... ]`.
    ///
    /// Expects each operand in `operands` to be `IrOperand::BlockRef` where
    /// `args[0]` is the incoming value for that predecessor block.
    pub(crate) fn write_phi_entries(
        &mut self,
        ctx: &Context,
        module: &IrModule,
        operands: &[IrOperand],
    ) -> std::fmt::Result {
        write!(self.f, " [")?;
        for (i, operand) in operands.iter().enumerate() {
            if i > 0 {
                write!(self.f, ", ")?;
            }
            if let IrOperand::BlockRef { label, args } = operand {
                write!(self.f, "^{}: ", Self::ident(module, *label))?;
                if let Some(val) = args.first() {
                    self.write_operand(ctx, module, val)?;
                }
            }
        }
        write!(self.f, "]")
    }

    pub(crate) fn write_meta(
        &mut self,
        ctx: &Context,
        module: &IrModule,
        id: MetaId,
    ) -> std::fmt::Result {
        if let Some(dict) = ctx.get_meta(id) {
            let dict: Vec<_> = dict.iter().cloned().collect();
            write!(self.f, "!meta {{")?;
            for (i, (key, val)) in dict.iter().enumerate() {
                if i > 0 {
                    write!(self.f, ", ")?;
                }
                self.write_attr_key(module, key)?;
                write!(self.f, " = ")?;
                self.write_attr_value(ctx, module, val)?;
            }
            write!(self.f, "}}")
        } else {
            Ok(())
        }
    }

    pub(crate) fn write_type_param(
        &mut self,
        ctx: &Context,
        module: &IrModule,
        p: &IrTypeParam,
    ) -> std::fmt::Result {
        match &p.kind {
            TypeParamKind::Type {
                constraint,
                default,
            } => {
                write!(self.f, "${}", Self::ident(module, p.name))?;
                if let Some(c) = constraint {
                    write!(self.f, ": {}", Self::ident(module, *c))?;
                }
                if let Some(d) = default {
                    write!(self.f, " = ")?;
                    self.write_type(ctx, module, *d)?;
                }
            }
            TypeParamKind::Const { ty, default } => {
                write!(self.f, "#const ${}", Self::ident(module, p.name))?;
                if ty.is_valid() {
                    write!(self.f, " : ")?;
                    self.write_type(ctx, module, *ty)?;
                }
                if let Some(d) = default {
                    write!(self.f, " = ")?;
                    self.write_operand(ctx, module, d)?;
                }
            }
        }
        Ok(())
    }

    pub(crate) fn write_dialect_decl(
        &mut self,
        _ctx: &Context,
        module: &IrModule,
        decl: &IrDialectDecl,
    ) -> std::fmt::Result {
        let kind = Self::string(module, decl.kind);
        if decl.resolved {
            writeln!(
                self.f,
                "// dialect decl {} @{} payload={}",
                kind,
                Self::ident(module, decl.name),
                decl.payload
            )
        } else {
            writeln!(
                self.f,
                "// dialect decl {} @{} unresolved",
                kind,
                Self::ident(module, decl.name)
            )
        }
    }
}

fn float_kind_str(fk: &FloatKind) -> &'static str {
    match fk {
        FloatKind::F16 => "f16",
        FloatKind::BF16 => "bf16",
        FloatKind::F32 => "f32",
        FloatKind::F64 => "f64",
        FloatKind::F80 => "f80",
        FloatKind::F128 => "f128",
        FloatKind::PpcF128 => "ppc_f128",
    }
}

fn needs_quotes(name: &str) -> bool {
    if name.is_empty() {
        return true;
    }

    let mut bytes = name.as_bytes();

    loop {
        if !is_valid_id_start_byte_seq(bytes) {
            return true;
        }

        let component = scan_identifier_prefix(bytes);
        if component.is_empty() {
            return true;
        }
        bytes = &bytes[component.len()..];

        if bytes.is_empty() {
            return false;
        }

        if bytes.starts_with(b".") {
            bytes = &bytes[1..];
        } else if bytes.starts_with(b"::") {
            bytes = &bytes[2..];
        } else {
            return true;
        }

        if bytes.is_empty() {
            return true;
        }
    }
}
