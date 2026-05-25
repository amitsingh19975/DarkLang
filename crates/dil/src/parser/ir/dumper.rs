use dark_lang_common::{
    index::Index,
    lexer::char_utils::{is_valid_id_start_byte_seq, scan_identifier_prefix},
    value_store::{IdentifierId, IntId, RealId, StringLiteralId},
};

use crate::parser::{ir::types::MemrefDim, utils::unpack_ids};

use super::{
    attr::{IrAttrKey, IrAttrValue},
    block::{IrBlock, IrOp, IrParam, IrStructDef, RegionKind},
    context::Context,
    dialect::IrDialectDecl,
    func::{FuncFlags, IrFunction},
    ids::{AttrId, TypeId, ValueId},
    loc::IrLoc,
    module::{IrAlias, IrAliasValue, IrGlobal, IrModule, IrSubModule},
    operand::IrOperand,
    types::{
        ArrayDim, FloatKind, IrType, IrTypeArg, IrTypeParam, IrTypeSig, TensorDim, TypeParamKind,
        VecDim,
    },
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
    /// Index into `module.functions` of the function currently being dumped.
    /// `None` outside a function (globals, type params, etc.).
    current_func: Option<usize>,
}

impl<'a, 'f> std::fmt::Write for Writer<'a, 'f> {
    fn write_str(&mut self, s: &str) -> std::fmt::Result {
        self.f.write_str(s)
    }
}

impl<'a, 'f> Writer<'a, 'f> {
    fn new(f: &'f mut std::fmt::Formatter<'a>) -> Self {
        Self {
            f,
            indent: 0,
            current_func: None,
        }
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
        // Aliases are always top-level (no sub-module range tracking for them).
        for alias in &module.aliases {
            self.write_alias(ctx, module, alias)?;
            writeln!(self.f)?;
        }

        // Build a set of indices owned by sub-modules for each item kind.
        // Items whose index falls in no sub-module range are top-level.
        let in_sub: [Vec<bool>; 3] = {
            let mut funcs = vec![false; module.functions.len()];
            let mut structs = vec![false; module.structs.len()];
            let mut globals = vec![false; module.globals.len()];
            for sm in &module.sub_modules {
                for i in sm.func_range.clone() {
                    funcs[i] = true;
                }
                for i in sm.struct_range.clone() {
                    structs[i] = true;
                }
                for i in sm.global_range.clone() {
                    globals[i] = true;
                }
            }
            [funcs, structs, globals]
        };
        let (in_func, in_struct, in_global) = (&in_sub[0], &in_sub[1], &in_sub[2]);

        // Top-level structs / globals / functions.
        for (i, s) in module.structs.iter().enumerate() {
            if !in_struct[i] {
                self.write_struct(ctx, module, s)?;
                writeln!(self.f)?;
            }
        }
        for (i, g) in module.globals.iter().enumerate() {
            if !in_global[i] {
                self.write_global(ctx, module, g)?;
                writeln!(self.f)?;
            }
        }
        for (i, func) in module.functions.iter().enumerate() {
            if !in_func[i] {
                self.current_func = Some(i);
                self.write_function(ctx, module, func)?;
                writeln!(self.f)?;
            }
        }

        // Sub-module blocks — each emits its own header and braces.
        for sm in &module.sub_modules {
            self.write_sub_module(ctx, module, sm)?;
            writeln!(self.f)?;
        }

        for decl in &module.dialect_decls {
            self.write_dialect_decl(ctx, module, decl)?;
            writeln!(self.f)?;
        }

        Ok(())
    }

    fn write_sub_module(
        &mut self,
        ctx: &Context,
        module: &IrModule,
        sm: &IrSubModule,
    ) -> std::fmt::Result {
        write!(self.f, "module")?;

        // Optional @name
        if sm.name.is_valid() {
            write!(self.f, " ")?;
            self.write_global_name(module, sm.name)?;
        }

        // Inherited attr dict (only if non-empty)
        if let Some(dict) = ctx.get_attr(sm.attrs) {
            if !dict.is_empty() {
                let dict: Vec<_> = dict.iter().cloned().collect();
                write!(self.f, " ")?;
                self.write_attr_dict_entries(ctx, module, &dict)?;
            }
        }

        writeln!(self.f, " {{")?;

        for s in &module.structs[sm.struct_range.clone()] {
            write!(self.f, "    ")?;
            self.write_struct(ctx, module, s)?;
            writeln!(self.f)?;
        }
        for g in &module.globals[sm.global_range.clone()] {
            write!(self.f, "    ")?;
            self.write_global(ctx, module, g)?;
            writeln!(self.f)?;
        }
        for (i, func) in module.functions[sm.func_range.clone()].iter().enumerate() {
            self.current_func = Some(sm.func_range.start + i);
            write!(self.f, "    ")?;
            self.write_function(ctx, module, func)?;
            writeln!(self.f)?;
        }

        write!(self.f, "}}")
    }

    pub(crate) fn write_alias(
        &mut self,
        ctx: &Context,
        module: &IrModule,
        alias: &IrAlias,
    ) -> std::fmt::Result {
        let sigil = match &alias.value {
            IrAliasValue::Type(_) => "!",
            _ => "#",
        };
        write!(self.f, "{}{} = ", sigil, Self::ident(module, alias.name))?;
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
            IrAliasValue::StrLit(id) => write!(self.f, "\"{}\"", Self::string(module, *id)),
            IrAliasValue::AttrValue(val) => self.write_attr_value(ctx, module, val),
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
            if field.attrs.is_valid() {
                write!(self.f, " ")?;
                self.write_attrs(ctx, module, field.attrs)?;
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

        // Attrs
        if func.attrs.is_valid() {
            write!(self.f, " ")?;
            self.write_attrs(ctx, module, func.attrs)?;
        }

        // Body or forward decl
        if func.body.blocks.is_empty() {
            writeln!(self.f, ";")?;
            return Ok(());
        }

        writeln!(self.f, " {{")?;
        self.indent();
        for block in &func.body.blocks {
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

        if block.attrs.is_valid() {
            write!(self.f, " ")?;
            self.write_attrs(ctx, module, block.attrs)?;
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

        // Loc
        if let Some(loc) = &op.loc {
            write!(self.f, " ")?;
            self.write_loc(ctx, module, loc)?;
        }

        // Regions
        for region in &op.regions {
            // Callable regions carry an explicit parameter list: `(%x: !i32, %y: !i32)`
            if region.kind == RegionKind::Callable {
                write!(self.f, " (")?;
                for (i, p) in region.params.iter().enumerate() {
                    if i > 0 {
                        write!(self.f, ", ")?;
                    }
                    self.write_param(ctx, module, p)?;
                }
                write!(self.f, ")")?;
            }
            write!(self.f, " {{")?;
            writeln!(self.f)?;
            self.indent();
            for block in &region.blocks {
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
            IrOperand::PhysReg(id) => write!(self.f, "{}", Self::ident(module, *id)),
            IrOperand::SymImm(id) => write!(self.f, "{}", Self::ident(module, *id)),
            IrOperand::RegList(regs) => {
                write!(self.f, "{{")?;
                for (i, reg) in regs.iter().enumerate() {
                    if i > 0 {
                        write!(self.f, ", ")?;
                    }
                    write!(self.f, "{}", Self::ident(module, *reg))?;
                }
                write!(self.f, "}}")
            }
            IrOperand::MemAddr { base, imm_offset, reg_offset, reg_shift, ssa_offset, pre_index } => {
                write!(self.f, "[{}", Self::ident(module, *base))?;
                if let Some((id, neg)) = imm_offset {
                    let sign = if *neg { "-" } else { "" };
                    write!(self.f, ", {sign}{}", Self::int_str(module, *id))?;
                } else if let Some(reg) = reg_offset {
                    write!(self.f, ", {}", Self::ident(module, *reg))?;
                    if let Some((kind, amount)) = reg_shift {
                        write!(
                            self.f,
                            ", {} {}",
                            Self::ident(module, *kind),
                            Self::int_str(module, *amount)
                        )?;
                    }
                } else if let Some(val) = ssa_offset {
                    write!(self.f, " + %{}", Self::ident(module, self.get_value_name(module, *val)))?;
                }
                write!(self.f, "]")?;
                if *pre_index {
                    write!(self.f, "!")?;
                }
                Ok(())
            }
            IrOperand::Global(id) => self.write_global_name(module, *id),
            IrOperand::IntLit { id, ty, neg } => {
                if *neg {
                    write!(self.f, "-")?;
                }
                write!(self.f, "{}", Self::int_str(module, *id))?;
                if ty.is_valid() {
                    write!(self.f, " : !")?;
                    self.write_type_inline(ctx, module, *ty)?;
                }
                Ok(())
            }
            IrOperand::RealLit { id, ty, neg } => {
                if *neg {
                    write!(self.f, "-")?;
                }
                write!(self.f, "{}", Self::real_str(module, *id))?;
                if ty.is_valid() {
                    write!(self.f, " : !")?;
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
                dialect,
                payload,
                resolved,
                ..
            } => {
                let k = Self::string(module, *kind);
                if *resolved {
                    // Dispatch to dialect dumper so e.g. affine maps render properly.
                    let dialects = ctx.dialects.read();
                    if let Some(d) = dialects.find_dialect(dialect) {
                        d.dump_attr_value(self, ctx, module, k, *payload)
                    } else {
                        write!(self.f, "<dialect:{} unresolved>", k)
                    }
                } else {
                    write!(self.f, "<dialect:{} unresolved>", k)
                }
            }
        }
    }

    pub(crate) fn get_value_name(&self, module: &IrModule, id: ValueId) -> IdentifierId {
        // Look in the current function first — avoids cross-function index collisions.
        if let Some(fi) = self.current_func {
            if let Some(func) = module.functions.get(fi) {
                if let Some(val) = func.values.get(id.value() as usize) {
                    return val.name;
                }
            }
        }
        // Fallback: search all functions (e.g. globals, type params).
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
            IrType::Integer(bits) => write!(self.f, "i{}", bits),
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
            IrType::Vec(elem, dim) => {
                write!(self.f, "vec<")?;
                self.write_type(ctx, module, *elem)?;
                match dim {
                    VecDim::Fixed(n) => write!(self.f, ", {}>", n),
                    VecDim::Scalable(n) => write!(self.f, ", [{}]>", n),
                }
            }
            IrType::Memref(elem, dims, attrs) => {
                write!(self.f, "mem.ref<")?;
                self.write_type(ctx, module, *elem)?;
                for dim in dims.iter() {
                    match dim {
                        MemrefDim::Fixed(n) => write!(self.f, ", {}", n)?,
                        MemrefDim::Dynamic => write!(self.f, ", ?")?,
                        MemrefDim::Symbol(id) => write!(self.f, ", {}", Self::ident(module, *id))?,
                    }
                }
                // Named attrs: `layout = #map, space = 1`
                if let Some(dict) = ctx.get_attr(*attrs) {
                    let dict: Vec<_> = dict.iter().cloned().collect();
                    for (key, val) in &dict {
                        write!(self.f, ", ")?;
                        self.write_attr_key(module, key)?;
                        write!(self.f, " = ")?;
                        self.write_attr_value(ctx, module, val)?;
                    }
                }
                write!(self.f, ">")
            }
            IrType::Tensor(elem, dims) => {
                write!(self.f, "tensor<")?;
                self.write_type(ctx, module, *elem)?;
                for dim in dims.iter() {
                    match dim {
                        TensorDim::Fixed(n) => write!(self.f, ", {}", n)?,
                        TensorDim::Dynamic => write!(self.f, ", ?")?,
                    }
                }
                write!(self.f, ">")
            }
            IrType::Tuple(elems) => {
                write!(self.f, "tuple<")?;
                for (i, &ty) in elems.iter().enumerate() {
                    if i > 0 {
                        write!(self.f, ", ")?;
                    }
                    self.write_type(ctx, module, ty)?;
                }
                write!(self.f, ">")
            }
            IrType::Complex(inner) => {
                write!(self.f, "complex<")?;
                self.write_type(ctx, module, *inner)?;
                write!(self.f, ">")
            }
            IrType::Index => write!(self.f, "index"),
            IrType::None => write!(self.f, "none"),
            IrType::Opaque { namespace, data } => {
                write!(
                    self.f,
                    "opaque<\"{}\", \"{}\">",
                    Self::string(module, *namespace),
                    Self::string(module, *data),
                )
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
                for (i, arg) in args.iter().enumerate() {
                    if i > 0 {
                        write!(self.f, ", ")?;
                    }
                    match arg {
                        IrTypeArg::Type(ty) => self.write_type(ctx, module, *ty)?,
                        IrTypeArg::Attr(val) => self.write_attr_value(ctx, module, val)?,
                    }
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
                name,
                dialect,
                body,
                payload,
            } => {
                // Dialect owns the data (payload is valid) — must go through dumper.
                // Also call dumper for native-body attrs so dialects can customise output.
                {
                    let dialects = ctx.dialects.read();
                    if let Some(p) = dialects.find_dialect(dialect) {
                        let name_str = Self::string(module, *name);
                        return p.dump_attr_value(self, ctx, module, name_str, *payload);
                    }
                }
                // Fallback: dialect not registered — native round-trip.
                write!(self.f, "#{}", Self::string(module, *name))?;
                if body.is_valid() {
                    write!(self.f, " ")?;
                    self.write_attrs(ctx, module, *body)?;
                }
                Ok(())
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

    pub(crate) fn write_loc(
        &mut self,
        ctx: &Context,
        module: &IrModule,
        loc: &IrLoc,
    ) -> std::fmt::Result {
        match loc {
            IrLoc::File { file, line, col } => {
                write!(
                    self.f,
                    "#loc(\"{}\":{}:{})",
                    Self::string(module, *file),
                    line,
                    col
                )
            }
            IrLoc::Unknown => write!(self.f, "#loc(unknown)"),
            IrLoc::Name(id) => write!(self.f, "#loc(\"{}\")", Self::string(module, *id)),
            IrLoc::Callsite { callee, caller } => {
                write!(self.f, "#loc(callsite(")?;
                self.write_loc(ctx, module, callee)?;
                write!(self.f, " at ")?;
                self.write_loc(ctx, module, caller)?;
                write!(self.f, "))")
            }
            IrLoc::Fused { locs, metadata } => {
                if let Some(meta) = metadata {
                    write!(self.f, "#loc(fused<\"{}\">[", Self::string(module, *meta))?;
                } else {
                    write!(self.f, "#loc(fused[")?;
                }
                for (i, l) in locs.iter().enumerate() {
                    if i > 0 {
                        write!(self.f, ", ")?;
                    }
                    self.write_loc(ctx, module, l)?;
                }
                write!(self.f, "])")
            }
        }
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
