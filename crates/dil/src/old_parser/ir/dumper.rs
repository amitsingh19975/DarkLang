use dark_lang_common::{
    index::Index,
    lexer::char_utils::{is_valid_id_start_byte_seq, scan_identifier_prefix},
    value_store::{IdentifierId, IntId, RealId, StringLiteralId},
};

use crate::parser::{ir::types::MemrefDim, op::OpFlags, utils::unpack_ids};

use super::{
    attr::{IrAttrKey, IrAttrValue},
    block::{AggregateKind, IrParam, IrAggregateDef, Op, OpDetail, RegionKind},
    context::Context,
    dialect::IrDialectDecl,
    func::{FuncFlags, FuncInfo},
    ids::{AttrId, BlockId, OpId, TypeId, ValueId},
    loc::IrLoc,
    module::{IrAlias, IrAliasValue, IrModule},
    operand::IrOperand,
    types::{
        ArrayDim, FloatKind, IrType, IrTypeArg, IrTypeParam, IrTypeSig, TensorDim, TypeParamKind,
        VecDim,
    },
};

pub struct IrModuleDisplay<'a> {
    pub module: &'a IrModule,
    pub ctx: &'a Context,
    /// When `true`, print each op result's resolved type (`%r : !i32 = ...`).
    /// Off by default so the dump round-trips byte-for-byte with the source.
    pub show_types: bool,
    /// When `true`, a lowered `#const` function prints its register-bytecode
    /// disassembly instead of the SSA body. Off by default (SSA is round-trippable).
    pub show_vm_bytecode: bool,
}

impl<'a> std::fmt::Display for IrModuleDisplay<'a> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let mut w = Writer::new(f);
        w.show_types = self.show_types;
        w.show_vm_bytecode = self.show_vm_bytecode;
        w.write_module(self.ctx, self.module)
    }
}

pub struct IrFunctionDisplay<'a> {
    pub func: &'a FuncInfo,
    pub module: &'a IrModule,
    pub ctx: &'a Context,
}

impl<'a> std::fmt::Display for IrFunctionDisplay<'a> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let mut w = Writer::new(f);
        w.write_function(self.ctx, self.module, self.func)
    }
}

pub struct Writer<'a, 'f> {
    f: &'f mut std::fmt::Formatter<'a>,
    indent: usize,
    /// Index into `module.functions` of the function currently being dumped.
    /// `None` outside a function (globals, type params, etc.).
    current_func: Option<usize>,
    /// Print resolved result types inline (`%r : !i32 = ...`). Off by default.
    show_types: bool,
    /// Print lowered functions as register-bytecode disassembly. Off by default.
    show_vm_bytecode: bool,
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
            show_types: false,
            show_vm_bytecode: false,
        }
    }

    pub fn indent(&mut self) {
        self.indent += 2;
    }

    pub fn dedent(&mut self) {
        self.indent = self.indent.saturating_sub(2);
    }

    pub fn pad(&mut self) -> std::fmt::Result {
        for _ in 0..self.indent {
            write!(self.f, " ")?;
        }
        Ok(())
    }

    /// True if the attr dict `attrs` carries a bare identifier marker `name`
    /// (e.g. `#{ show_vm_bytecode }`).
    fn attrs_have_marker(
        ctx: &Context,
        module: &IrModule,
        attrs: super::ids::AttrId,
        name: &str,
    ) -> bool {
        use super::attr::IrAttrKey;
        if !attrs.is_valid() {
            return false;
        }
        ctx.attrs.get(attrs).iter().any(|(k, _)| {
            matches!(k, IrAttrKey::Ident(id, _) if module.get_ident(*id) == name)
        })
    }

    pub fn ident(module: &IrModule, id: IdentifierId) -> &str {
        module
            .buf
            .value_store
            .read()
            .expect("read lock")
            .identifiers_ref()
            .get(id)
    }

    pub fn string(module: &IrModule, id: StringLiteralId) -> &str {
        module
            .buf
            .value_store
            .read()
            .expect("read lock")
            .string_literals_ref()
            .get(id)
    }

    pub fn int_str(module: &IrModule, id: IntId) -> String {
        module
            .buf
            .value_store
            .read()
            .expect("read lock")
            .get_ints()
            .get(&id)
            .to_string()
    }

    pub fn real_str(module: &IrModule, id: RealId) -> String {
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

    pub fn write_module(mut self, ctx: &Context, module: &IrModule) -> std::fmt::Result {
        // Structs are alias-bound (`!Pair = struct.def {...}`) → dumped via aliases.
        for alias in &module.aliases {
            self.write_alias(ctx, module, alias)?;
            writeln!(self.f)?;
        }
        // Walk the root module op's block: func ops, nested modules, ops.
        let mb = module.module_block();
        self.write_module_block(ctx, module, mb)?;

        for decl in &module.dialect_decls {
            self.write_dialect_decl(ctx, module, decl)?;
            writeln!(self.f)?;
        }

        Ok(())
    }

    /// Dump the items of a module-body block (root or a nested `module`),
    /// dispatching funcs, nested modules, and generic ops. Recurses for nested
    /// modules. `self`'s indent state controls leading padding.
    fn write_module_block(
        &mut self,
        ctx: &Context,
        module: &IrModule,
        block_id: BlockId,
    ) -> std::fmt::Result {
        let op_ids: Vec<OpId> = module.block_ops(block_id).collect();
        for op_id in op_ids {
            let op = module.op(op_id);
            if op.flags.contains(OpFlags::IS_SYMBOL_TABLE) {
                self.write_nested_module(ctx, module, op_id)?;
                writeln!(self.f)?;
                continue;
            }
            match op.detail {
                OpDetail::Func(fid) => {
                    self.pad()?;
                    self.write_function(ctx, module, module.func(fid))?;
                    writeln!(self.f)?;
                }
                OpDetail::None | OpDetail::Vm(_) => {
                    self.pad()?;
                    self.write_op(ctx, module, op_id)?;
                    writeln!(self.f)?;
                }
            }
        }
        Ok(())
    }

    /// Dump a nested `module @name { ... }` op.
    fn write_nested_module(
        &mut self,
        ctx: &Context,
        module: &IrModule,
        op_id: OpId,
    ) -> std::fmt::Result {
        let op = module.op(op_id);
        self.pad()?;
        write!(self.f, "module")?;
        if op.sym_name.is_valid() {
            write!(self.f, " @{}", Self::ident(module, op.sym_name))?;
        }
        writeln!(self.f, " {{")?;
        self.indent();
        // A nested module op owns one region with one body block.
        if let Some(&rid) = op.regions.first() {
            if let Some(&body) = module.region(rid).blocks.first() {
                self.write_module_block(ctx, module, body)?;
            }
        }
        self.dedent();
        self.pad()?;
        write!(self.f, "}}")
    }

    pub fn write_alias(
        &mut self,
        ctx: &Context,
        module: &IrModule,
        alias: &IrAlias,
    ) -> std::fmt::Result {
        let sigil = match &alias.value {
            IrAliasValue::Type(..) => "!",
            _ => "#",
        };
        write!(self.f, "{}{}", sigil, Self::ident(module, alias.name))?;
        // Generic params print on the LHS for both forms:
        //   `!Pair(%T : !type, %U : !type) = !tuple(%T, %U)`     (plain alias)
        //   `!Node(%T : !type) = struct.def { ... }`             (struct)
        // Plain-alias params live on `alias.params`; aggregate params live on the
        // `IrAggregateDef` (alias.params is empty for aggregates).
        let struct_params = match &alias.value {
            IrAliasValue::Type(id, _) => match ctx.get_type(*id) {
                Some(IrType::Aggregate(s)) => Some(module.aggregate_info(*s).type_params.as_slice()),
                _ => None,
            },
            _ => None,
        };
        let params = struct_params.unwrap_or(alias.params.as_slice());
        if !params.is_empty() {
            write!(self.f, "(")?;
            for (i, p) in params.iter().enumerate() {
                if i > 0 {
                    write!(self.f, ", ")?;
                }
                self.write_type_param(ctx, module, p)?;
            }
            write!(self.f, ")")?;
        }
        write!(self.f, " = ")?;
        self.write_alias_value(ctx, module, &alias.value)?;
        writeln!(self.f, ";")
    }

    pub fn write_alias_value(
        &mut self,
        ctx: &Context,
        module: &IrModule,
        val: &IrAliasValue,
    ) -> std::fmt::Result {
        match val {
            IrAliasValue::Type(id, _) => {
                // Struct alias def prints the full body; everything else the type.
                let sid = match ctx.get_type(*id) {
                    Some(IrType::Aggregate(s)) => Some(*s),
                    _ => None,
                };
                if let Some(sid) = sid {
                    let s = module.aggregate_info(sid);
                    self.write_aggregate_def_body(ctx, module, s)
                } else {
                    self.write_type(ctx, module, *id)
                }
            }
            IrAliasValue::StrLit(id, _) => write!(self.f, "\"{}\"", Self::string(module, *id)),
            IrAliasValue::AttrValue(val, _) => self.write_attr_value(ctx, module, val),
            IrAliasValue::Global(id, _) => self.write_global_name(module, *id),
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

    pub fn write_generic_alias_value(
        &mut self,
        _ctx: &Context,
        _module: &IrModule,
        kind: &str,
        payload: u64,
    ) -> std::fmt::Result {
        let (f, s) = unpack_ids(payload);
        write!(self.f, "<dialect:{} payload=({}, {})>", kind, f, s)
    }

    /// Dump an aggregate as an alias RHS: `struct.def { field : !ty, ... }` or
    /// `union.def { member : !ty, ... }`.
    pub fn write_aggregate_def_body(
        &mut self,
        ctx: &Context,
        module: &IrModule,
        s: &IrAggregateDef,
    ) -> std::fmt::Result {
        // Generic params print on the alias LHS (see `write_alias`), not here.
        let keyword = match s.kind {
            AggregateKind::Struct => "struct.def",
            AggregateKind::Union => "union.def",
        };
        write!(self.f, "{}", keyword)?;
        // Optional def-header attr dict: `union.def #{ repr = "C" } { ... }`.
        if s.attrs.is_valid() {
            write!(self.f, " ")?;
            self.write_attrs(ctx, module, s.attrs)?;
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
        self.pad()?;
        write!(self.f, "}}")
    }

    pub fn write_function(
        &mut self,
        ctx: &Context,
        module: &IrModule,
        func: &FuncInfo,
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

        // One param list: generic type params (`$T`) first, then value params.
        write!(self.f, "(")?;
        let mut first = true;
        for p in func.type_params.iter() {
            if !first {
                write!(self.f, ", ")?;
            }
            first = false;
            self.write_type_param(ctx, module, p)?;
        }
        for p in func.params.iter() {
            if !first {
                write!(self.f, ", ")?;
            }
            first = false;
            self.write_param(ctx, module, p)?;
        }
        // Trailing `...` for a variadic signature.
        if func.flags.contains(FuncFlags::VARIADIC) {
            if !first {
                write!(self.f, ", ")?;
            }
            write!(self.f, "...")?;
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

        // Lowered + bytecode requested: dump the disassembly instead of the SSA
        // body. Requested either globally (`Writer::show_vm_bytecode`, e.g. a CLI
        // flag) or per-function via a `#{ show_vm_bytecode }` attr marker.
        let want_vm = self.show_vm_bytecode
            || Self::attrs_have_marker(ctx, module, func.attrs, "show_vm_bytecode");
        if let (true, Some(idx)) = (want_vm, func.vm) {
            let vmfn = ctx.vm_func(idx);
            writeln!(self.f, " {{")?;
            self.indent();
            // Param→slot legend (valid at entry; slots are later reused).
            if !vmfn.params.is_empty() {
                self.pad()?;
                write!(self.f, "; params:")?;
                for p in &vmfn.params {
                    write!(self.f, " %{}=s{}", Self::ident(module, p.name), p.slot.0)?;
                }
                writeln!(self.f)?;
            }
            let ind = self.indent;
            let resolve = |id| module.get_ident(id).to_string();
            vmfn.fmt_body(&mut *self.f, ind, Some(&resolve))?;
            self.dedent();
            self.pad()?;
            return writeln!(self.f, "}}");
        }

        // Body or forward decl
        let block_ids: Vec<BlockId> = if func.body.is_valid() {
            module.region(func.body).blocks.clone()
        } else {
            Vec::new()
        };
        if block_ids.is_empty() {
            writeln!(self.f, ";")?;
            return Ok(());
        }

        writeln!(self.f, " {{")?;
        self.indent();
        for block_id in block_ids {
            self.write_block(ctx, module, block_id)?;
        }
        self.dedent();
        self.pad()?;
        writeln!(self.f, "}}")
    }

    pub fn write_param(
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

    pub fn write_block(
        &mut self,
        ctx: &Context,
        module: &IrModule,
        block_id: BlockId,
    ) -> std::fmt::Result {
        let block = module.block(block_id);
        self.pad()?;
        write!(self.f, "^{}", Self::ident(module, block.label))?;

        // Block args
        if !block.args.is_empty() {
            write!(self.f, "(")?;
            for (i, &val_id) in block.args.iter().enumerate() {
                if i > 0 {
                    write!(self.f, ", ")?;
                }
                let val = module.value(val_id);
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
        let op_ids: Vec<OpId> = module.block_ops(block_id).collect();
        for op_id in op_ids {
            self.pad()?;
            self.write_op(ctx, module, op_id)?;
            writeln!(self.f)?;
        }
        self.dedent();

        Ok(())
    }

    pub fn write_op(
        &mut self,
        ctx: &Context,
        module: &IrModule,
        op_id: OpId,
    ) -> std::fmt::Result {
        let op = module.op(op_id);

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
                let val = module.value(val_id);
                write!(self.f, "%{}", Self::ident(module, val.name))?;
                // Inferred-type annotation: `%r : !i32`.
                if self.show_types && val.ty.is_valid() {
                    write!(self.f, " : ")?;
                    self.write_type(ctx, module, val.ty)?;
                }
            }
            write!(self.f, " = ")?;
        }

        if let Some(dialect) = op.dialect {
            let dialects = ctx.dialects.read();
            if let Some(p) = dialects.find_dialect(dialect) {
                return p.dump_op(self, ctx, module, op);
            }
        }

        self.write_generic_op(ctx, module, op)
    }

    pub fn write_generic_op(
        &mut self,
        ctx: &Context,
        module: &IrModule,
        op: &Op,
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
        let region_ids = op.regions.clone();
        for rid in region_ids {
            let region = module.region(rid);
            // Callable regions carry an explicit parameter list.
            if region.kind == RegionKind::Callable {
                // Snapshot param fields to avoid holding the region borrow across
                // the `&mut self` write calls.
                let params: Vec<(IdentifierId, TypeId, bool)> = region
                    .params
                    .iter()
                    .map(|p| (p.name, p.ty, p.is_const))
                    .collect();
                let ret: Vec<TypeId> = region.ret.clone();
                write!(self.f, " (")?;
                for (i, (name, ty, is_const)) in params.into_iter().enumerate() {
                    if i > 0 {
                        write!(self.f, ", ")?;
                    }
                    if is_const {
                        write!(self.f, "#const ")?;
                    }
                    write!(self.f, "%{} : ", Self::ident(module, name))?;
                    self.write_type(ctx, module, ty)?;
                }
                write!(self.f, ")")?;
                // Declared return signature `-> !Ret`.
                if !ret.is_empty() {
                    write!(self.f, " -> ")?;
                    if ret.len() == 1 {
                        self.write_type(ctx, module, ret[0])?;
                    } else {
                        write!(self.f, "(")?;
                        for (i, &ty) in ret.iter().enumerate() {
                            if i > 0 {
                                write!(self.f, ", ")?;
                            }
                            self.write_type(ctx, module, ty)?;
                        }
                        write!(self.f, ")")?;
                    }
                }
            }
            write!(self.f, " {{")?;
            writeln!(self.f)?;
            self.indent();
            let block_ids = module.region(rid).blocks.clone();
            for block_id in block_ids {
                self.write_block(ctx, module, block_id)?;
            }
            self.dedent();
            self.pad()?;
            write!(self.f, "}}")?;
        }

        Ok(())
    }

    pub fn write_operand(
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
            IrOperand::MemAddr {
                base,
                imm_offset,
                reg_offset,
                reg_shift,
                ssa_offset,
                pre_index,
            } => {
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
                    write!(
                        self.f,
                        " + %{}",
                        Self::ident(module, self.get_value_name(module, *val))
                    )?;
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
            IrOperand::BlockRef { label, args, .. } => {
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

    pub fn get_value_name(&self, module: &IrModule, id: ValueId) -> IdentifierId {
        if !id.is_valid() {
            return IdentifierId::INVALID;
        }
        module
            .values
            .get(id)
            .map(|v| v.name)
            .unwrap_or(IdentifierId::INVALID)
    }

    pub fn write_type_sig(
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

    pub fn write_type(&mut self, ctx: &Context, module: &IrModule, id: TypeId) -> std::fmt::Result {
        if !id.is_valid() {
            return write!(self.f, "!<invalid>");
        }

        // Type params carry their own `%` sigil — no leading `!`.
        if let Some(IrType::TypeParam(_)) = ctx.get_type(id) {
            return self.write_type_inner(ctx, module, ctx.get_type(id).unwrap());
        }

        write!(self.f, "!")?;
        match ctx.get_type(id) {
            None => write!(self.f, "<missing {}>", id),
            Some(ty) => self.write_type_inner(ctx, module, ty),
        }
    }

    pub fn write_type_inline(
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
            IrType::Any => write!(self.f, "any"),
            IrType::Integer(bits) => write!(self.f, "i{}", bits),
            IrType::Float(fk) => write!(self.f, "{}", float_kind_str(fk)),
            IrType::Pending => write!(self.f, "<pending>"),
            IrType::Poison => write!(self.f, "<poison>"),

            IrType::Ptr(inner) => {
                write!(self.f, "ptr(")?;
                self.write_type(ctx, module, *inner)?;
                write!(self.f, ")")
            }
            IrType::Array(elem, dim) => {
                write!(self.f, "array(")?;
                self.write_type(ctx, module, *elem)?;
                match dim {
                    ArrayDim::Fixed(n) => write!(self.f, ", {})", n),
                    ArrayDim::Dynamic => write!(self.f, ", ?)"),
                    ArrayDim::Param(id) => write!(self.f, ", %{})", Self::ident(module, *id)),
                }
            }
            IrType::Vec(elem, dim) => {
                write!(self.f, "vec(")?;
                self.write_type(ctx, module, *elem)?;
                match dim {
                    VecDim::Fixed(n) => write!(self.f, ", {})", n),
                    VecDim::Scalable(n) => write!(self.f, ", [{}])", n),
                    VecDim::Param(id) => write!(self.f, ", %{})", Self::ident(module, *id)),
                }
            }
            IrType::Memref(elem, dims, attrs) => {
                write!(self.f, "memref(")?;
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
                write!(self.f, ")")
            }
            IrType::Tensor(elem, dims) => {
                write!(self.f, "tensor(")?;
                self.write_type(ctx, module, *elem)?;
                for dim in dims.iter() {
                    match dim {
                        TensorDim::Fixed(n) => write!(self.f, ", {}", n)?,
                        TensorDim::Dynamic => write!(self.f, ", ?")?,
                        TensorDim::Param(id) => {
                            write!(self.f, ", %{}", Self::ident(module, *id))?
                        }
                    }
                }
                write!(self.f, ")")
            }
            IrType::Tuple(elems) => {
                write!(self.f, "tuple(")?;
                for (i, &ty) in elems.iter().enumerate() {
                    if i > 0 {
                        write!(self.f, ", ")?;
                    }
                    self.write_type(ctx, module, ty)?;
                }
                write!(self.f, ")")
            }
            IrType::Complex(inner) => {
                write!(self.f, "complex(")?;
                self.write_type(ctx, module, *inner)?;
                write!(self.f, ")")
            }
            IrType::Index => write!(self.f, "index"),
            IrType::None => write!(self.f, "none"),
            IrType::Opaque { namespace, data } => {
                write!(
                    self.f,
                    "opaque(\"{}\", \"{}\")",
                    Self::string(module, *namespace),
                    Self::string(module, *data),
                )
            }
            IrType::FuncType { inputs, outputs } => {
                write!(self.f, "fn((")?;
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
                write!(self.f, "))")
            }
            IrType::Named(id) => {
                write!(self.f, "{}", Self::ident(module, *id))
            }
            IrType::Generic(name, args) => {
                write!(self.f, "{}(", Self::ident(module, *name))?;
                for (i, arg) in args.iter().enumerate() {
                    if i > 0 {
                        write!(self.f, ", ")?;
                    }
                    match arg {
                        IrTypeArg::Type(ty) => self.write_type(ctx, module, *ty)?,
                        IrTypeArg::Attr(val) => self.write_attr_value(ctx, module, val)?,
                    }
                }
                write!(self.f, ")")
            }
            IrType::TypeParam(id) => {
                write!(self.f, "%{}", Self::ident(module, *id))
            }
            // Use site: nominal aggregate prints by NAME (body printed only at the
            // alias definition). Keeps recursive aggregates finite.
            IrType::Aggregate(sid) => {
                let name = module.aggregate_info(*sid).name;
                write!(self.f, "{}", Self::ident(module, name))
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

    pub fn write_generic_type_inner(
        &mut self,
        _ctx: &Context,
        _module: &IrModule,
        kind: &str,
        payload: u64,
    ) -> std::fmt::Result {
        let (f, s) = unpack_ids(payload);
        write!(self.f, "<dialect:{} ({}, {})>", kind, f, s)
    }

    pub fn write_attrs(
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

    pub fn write_attr_dict_entries(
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
            // Bare marker (`#{ show_vm_bytecode }`) — Unit value prints no `= …`.
            if !matches!(val, IrAttrValue::Unit(_)) {
                write!(self.f, " = ")?;
                self.write_attr_value(ctx, module, val)?;
            }
        }
        write!(self.f, "}}")
    }

    pub fn write_attr_key(&mut self, module: &IrModule, key: &IrAttrKey) -> std::fmt::Result {
        match key {
            IrAttrKey::Ident(id, _) => write!(self.f, "{}", Self::ident(module, *id)),
            IrAttrKey::Str(id, _) => write!(self.f, "\"{}\"", Self::string(module, *id)),
            IrAttrKey::Global(id, _) => self.write_global_name(module, *id),
        }
    }

    pub fn write_attr_value(
        &mut self,
        ctx: &Context,
        module: &IrModule,
        val: &IrAttrValue,
    ) -> std::fmt::Result {
        match val {
            IrAttrValue::Int(id, _) => write!(self.f, "{}", Self::int_str(module, *id)),
            IrAttrValue::Real(id, _) => write!(self.f, "{}", Self::real_str(module, *id)),
            IrAttrValue::Bool(v, _) => write!(self.f, "{}", v),
            IrAttrValue::Str(id, _) => write!(self.f, "\"{}\"", Self::string(module, *id)),
            IrAttrValue::Id(id, _) => write!(self.f, "{}", Self::ident(module, *id)),
            IrAttrValue::Type(id, _) => self.write_type(ctx, module, *id),
            IrAttrValue::Global(id, _) => self.write_global_name(module, *id),
            IrAttrValue::Unit(_) => write!(self.f, "()"),
            IrAttrValue::List(items, _) => {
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
            IrAttrValue::Dict(id, _) => self.write_attrs(ctx, module, *id),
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

    pub fn write_generic_attr_value(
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
    pub fn write_phi_entries(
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
            if let IrOperand::BlockRef { label, args, .. } = operand {
                write!(self.f, "^{}: ", Self::ident(module, *label))?;
                if let Some(val) = args.first() {
                    self.write_operand(ctx, module, val)?;
                }
            }
        }
        write!(self.f, "]")
    }

    pub fn write_type_param(
        &mut self,
        ctx: &Context,
        module: &IrModule,
        p: &IrTypeParam,
    ) -> std::fmt::Result {
        match &p.kind {
            TypeParamKind::Type { default } => {
                write!(self.f, "%{} : !type", Self::ident(module, p.name))?;
                if let Some(d) = default {
                    write!(self.f, " = ")?;
                    self.write_type(ctx, module, *d)?;
                }
            }
            TypeParamKind::Const { ty, default } => {
                write!(self.f, "#const %{}", Self::ident(module, p.name))?;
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

    pub fn write_loc(&mut self, ctx: &Context, module: &IrModule, loc: &IrLoc) -> std::fmt::Result {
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

    pub fn write_dialect_decl(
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
