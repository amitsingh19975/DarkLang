use std::fmt;

use dark_lang_common::{
    index::Index,
    value_store::{IdentifierId, IntId, RealId},
};

use crate::parser::ir::{
    dialect::reg::DialectId,
    flags::OpFlags,
    operands::{AsmMem, AsmOperand},
};

use super::{
    attr::{AttrKey, AttrValue, DenseData, ElemKind},
    context::Context,
    dialect::ids::DialectPayload,
    func::{FuncFlags, FuncInfo, Visibility},
    ids::{AttrId, BlockId, OpId, TypeId},
    loc::Loc,
    module::Module,
    op::{Op, Param},
    types::{Dim, GenericArg, Type, TypeSig, VecDim},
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
    /// Write for MLIR's parser rather than ours: the places where the two differ (affine maps are `affine_map<…>`, an op
    /// MLIR has no custom syntax for is in the generic form).
    pub mlir: bool,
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
    type_aliases: std::collections::HashMap<TypeId, usize>,
    expanding_alias: Option<TypeId>,
}

impl<'a> Writer<'a> {
    /// Whether the output is for MLIR's parser (see [`DumpOptions::mlir`]).
    pub fn mlir(&self) -> bool {
        self.options.mlir
    }

    pub fn new(output: &'a mut dyn fmt::Write) -> Self {
        Self::with_options(output, DumpOptions::default())
    }

    pub fn with_options(output: &'a mut dyn fmt::Write, options: DumpOptions) -> Self {
        Self {
            output,
            indent: 0,
            options,
            type_aliases: std::collections::HashMap::new(),
            expanding_alias: None,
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
        if !self.options.mlir {
            self.emit_structural_type_aliases(ctx, module)?;
        }
        self.write_capture_tables(module)?;
        for op in module.block_ops(module.module_block()) {
            self.write_top_level_op(ctx, module, op)?;
            self.output.write_char('\n')?;
        }

        Ok(())
    }

    /// Hoists large repeated structural `struct<...>` types into top-level `!sN = struct<...>`
    /// aliases so deeply nested generic/opaque types don't blow up DIL text size exponentially.
    fn emit_structural_type_aliases(&mut self, ctx: &Context, module: &Module) -> fmt::Result {
        use std::collections::{HashMap, HashSet};

        fn collect_attr_types(ctx: &Context, attr: AttrId, counts: &mut HashMap<TypeId, usize>) {
            let Some(val) = ctx.get_attr(attr) else { return };
            collect_attr_value_types(ctx, val, counts);
        }
        fn collect_attr_value_types(ctx: &Context, val: &AttrValue, counts: &mut HashMap<TypeId, usize>) {
            match val {
                AttrValue::Type(ty, _) => {
                    *counts.entry(*ty).or_insert(0) += 1;
                }
                AttrValue::Typed { value, ty, .. } => {
                    *counts.entry(*ty).or_insert(0) += 1;
                    collect_attr_types(ctx, *value, counts);
                }
                AttrValue::List(items, _) => {
                    for item in items {
                        collect_attr_value_types(ctx, item, counts);
                    }
                }
                AttrValue::Dict(items, _) => {
                    for &(_, v) in items {
                        collect_attr_types(ctx, v, counts);
                    }
                }
                _ => {}
            }
        }

        let mut roots: HashMap<TypeId, usize> = HashMap::new();
        for (_, v) in module.values.iter() {
            *roots.entry(v.ty).or_insert(0) += 1;
        }
        for (_, op) in module.ops.iter() {
            if op.attrs.is_valid() {
                collect_attr_types(ctx, op.attrs, &mut roots);
            }
        }

        // Compute structural node count for each referenced type (memoized, capped).
        fn complexity(ctx: &Context, id: TypeId, memo: &mut HashMap<TypeId, usize>, depth: usize) -> usize {
            if let Some(&c) = memo.get(&id) {
                return c;
            }
            if depth > 128 {
                return 1000;
            }
            let c = match ctx.get_type(id) {
                Some(Type::Struct { fields, .. }) => {
                    let mut sum = 1usize;
                    for f in fields {
                        sum = sum.saturating_add(complexity(ctx, f.ty, memo, depth + 1)).min(1000);
                    }
                    sum
                }
                Some(Type::Array { elem, .. } | Type::Vector { elem, .. } | Type::Memref { elem, .. } | Type::Tensor { elem, .. }) => {
                    1usize.saturating_add(complexity(ctx, *elem, memo, depth + 1)).min(1000)
                }
                Some(Type::Func(sig)) => {
                    let mut sum = 1usize;
                    for &t in sig.inputs.iter().chain(sig.outputs.iter()) {
                        sum = sum.saturating_add(complexity(ctx, t, memo, depth + 1)).min(1000);
                    }
                    sum
                }
                _ => 1,
            };
            memo.insert(id, c);
            c
        }

        // Count total occurrences of every struct sub-type across all roots.
        let mut memo: HashMap<TypeId, usize> = HashMap::new();
        let mut struct_counts: HashMap<TypeId, usize> = HashMap::new();
        let mut order: Vec<TypeId> = Vec::new();
        let mut visited: HashSet<TypeId> = HashSet::new();

        fn visit_postorder(
            ctx: &Context,
            id: TypeId,
            weight: usize,
            memo: &mut HashMap<TypeId, usize>,
            struct_counts: &mut HashMap<TypeId, usize>,
            visited: &mut HashSet<TypeId>,
            order: &mut Vec<TypeId>,
        ) {
            if let Some(Type::Struct { .. }) = ctx.get_type(id) {
                *struct_counts.entry(id).or_insert(0) += weight;
            }
            if !visited.insert(id) {
                return;
            }
            match ctx.get_type(id) {
                Some(Type::Struct { fields, .. }) => {
                    for f in fields {
                        visit_postorder(ctx, f.ty, 1, memo, struct_counts, visited, order);
                    }
                    let _ = complexity(ctx, id, memo, 0);
                    order.push(id);
                }
                Some(Type::Array { elem, .. } | Type::Vector { elem, .. } | Type::Memref { elem, .. } | Type::Tensor { elem, .. }) => {
                    visit_postorder(ctx, *elem, 1, memo, struct_counts, visited, order);
                }
                Some(Type::Func(sig)) => {
                    for &t in sig.inputs.iter().chain(sig.outputs.iter()) {
                        visit_postorder(ctx, t, 1, memo, struct_counts, visited, order);
                    }
                }
                _ => {}
            }
        }

        let mut root_list: Vec<(TypeId, usize)> = roots.into_iter().collect();
        root_list.sort_by_key(|(id, _)| id.value());
        for (id, weight) in root_list {
            visit_postorder(ctx, id, weight, &mut memo, &mut struct_counts, &mut visited, &mut order);
        }

        let mut emitted = Vec::new();
        for id in order {
            let c = memo.get(&id).copied().unwrap_or(1);
            let cnt = struct_counts.get(&id).copied().unwrap_or(0);
            // Only alias large nested structs (>= 16 nodes repeated, or >= 32 nodes anywhere)
            // so small structs stay inline and readable.
            if (c >= 16 && cnt >= 2) || c >= 32 {
                let idx = emitted.len();
                self.type_aliases.insert(id, idx);
                emitted.push((id, idx));
            }
        }

        for (id, idx) in emitted {
            write!(self.output, "!s{idx} = ")?;
            self.expanding_alias = Some(id);
            self.write_type(ctx, module, id)?;
            self.expanding_alias = None;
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
            self.write_symbol_ref(module, &[op.sym_name])?;
        }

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
                self.write_value_name(if value.name.is_valid() {
                    module.get_ident(value.name)
                } else {
                    "_"
                })?;
                self.output.write_str(": ")?;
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
        self.write_op_inner(ctx, module, id)
    }

    fn write_op_inner(&mut self, ctx: &Context, module: &Module, id: OpId) -> fmt::Result {
        let op = module.op(id);

        let printed = self.write_results(ctx, module, op)?;
        if printed {
            self.output.write_str(" = ")?;
        }

        if let Some(result) =
            self.try_dialect_dump(ctx, module, op.dialect, DumpItem::Operation(op))
        {
            result?;
            // the generic form writes its own
            self.write_op_location(module, op.loc)?;
            return Ok(());
        }
        self.write_generic_op(ctx, module, op)
    }

    /// `%a, %b:2, %c`. A group (`r#0`, `r#1`, ...) prints as `%r:N`; unnamed results are skipped.
    /// Returns whether anything was written.
    fn write_results(
        &mut self,
        ctx: &Context,
        module: &Module,
        op: &Op,
    ) -> Result<bool, fmt::Error> {
        let mut wrote = false;
        let mut i = 0;
        while i < op.results.len() {
            let value = module.value(op.results[i].0);
            if !value.name.is_valid() {
                i += 1;
                continue;
            }
            let name = module.get_ident(value.name);
            if wrote {
                self.output.write_str(", ")?;
            }
            wrote = true;
            self.output.write_char('%')?;
            match name.split_once('#') {
                Some((base, "0")) => {
                    // a group: count the members that follow in order
                    let mut n = 1;
                    while i + n < op.results.len() {
                        let next = module.value(op.results[i + n].0);
                        let expect = format!("{base}#{n}");
                        if next.name.is_valid() && module.get_ident(next.name) == expect {
                            n += 1;
                        } else {
                            break;
                        }
                    }
                    self.write_name(base)?;
                    write!(self.output, ":{n}")?;
                    i += n;
                    continue;
                }
                _ => {
                    self.write_value_name(name)?;
                    if self.options.show_result_types && value.ty.is_valid() {
                        self.output.write_str(" : ")?;
                        self.write_type(ctx, module, value.ty)?;
                    }
                }
            }
            i += 1;
        }
        Ok(wrote)
    }

    /// `r`, or `r#1` for a member of a result group.
    pub(crate) fn write_value_name(&mut self, name: &str) -> fmt::Result {
        match name.split_once('#') {
            Some((base, index)) => {
                self.write_name(base)?;
                write!(self.output, "#{index}")
            }
            None => self.write_name(name),
        }
    }

    /// The generic form: `"name"(%a, %b)[^bb1(%x)] ({ … }) {attrs} : (A, B) -> (C) loc(…)`.
    /// Operand and result types come from the values.
    pub fn write_generic_op(&mut self, ctx: &Context, module: &Module, op: &Op) -> fmt::Result {
        self.output.write_char('"')?;
        self.output.write_str(module.get_string(op.name))?;
        self.output.write_char('"')?;

        self.output.write_char('(')?;
        self.write_uses(module, &op.operands)?;
        self.output.write_char(')')?;

        if !op.successors.is_empty() {
            self.output.write_char('[')?;
            for (index, successor) in op.successors.iter().enumerate() {
                if index != 0 {
                    self.output.write_str(", ")?;
                }
                self.output.write_char('^')?;
                self.write_identifier(module, module.block(successor.block).label)?;
                if !successor.args.is_empty() {
                    self.output.write_char('(')?;
                    self.write_uses(module, &successor.args)?;
                    self.output.write_char(')')?;
                }
            }
            self.output.write_char(']')?;
        }

        if !op.regions.is_empty() {
            self.output.write_str(" (")?;
            for (index, &region) in op.regions.iter().enumerate() {
                if index != 0 {
                    self.output.write_str(", ")?;
                }
                self.output.write_str("{\n")?;
                self.indent();
                for &block in &module.region(region).blocks {
                    self.write_block(ctx, module, block)?;
                }
                self.dedent();
                self.pad()?;
                self.output.write_char('}')?;
            }
            self.output.write_char(')')?;
        }

        if let Some(value) = ctx.get_attr(op.attrs) {
            self.output.write_char(' ')?;
            self.write_attr_value(ctx, module, value, true)?;
        }

        self.output.write_str(" : (")?;
        for (index, operand) in op.operands.iter().enumerate() {
            if index != 0 {
                self.output.write_str(", ")?;
            }
            self.write_type(ctx, module, module.value(operand.value).ty)?;
        }
        self.output.write_str(") -> (")?;
        for (index, (result, _)) in op.results.iter().enumerate() {
            if index != 0 {
                self.output.write_str(", ")?;
            }
            self.write_type(ctx, module, module.value(*result).ty)?;
        }
        self.output.write_char(')')?;

        self.write_op_location(module, op.loc)?;
        Ok(())
    }

    /// What follows an op: ` ~table` when its location is tagged with one, then ` loc(…)`.
    fn write_op_location(&mut self, module: &Module, id: super::loc::LocId) -> fmt::Result {
        if !id.is_valid() {
            return Ok(());
        }
        let mut id = id;
        if let Loc::Tagged { base, table } = module.location(id) {
            self.output.write_str(" ~")?;
            self.write_name(module.get_ident(module.capture_table(*table).name))?;
            id = *base;
            if !id.is_valid() || matches!(module.location(id), Loc::Unknown) {
                return Ok(());
            }
        }
        self.output.write_str(" ")?;
        self.write_location(module, id)
    }

    /// `~name = [ part = loc(…), … ]`, one for each capture table (the ops that use one name it).
    fn write_capture_tables(&mut self, module: &Module) -> fmt::Result {
        for index in 0..module.capture_tables.len() {
            let table = module.capture_table(super::loc::CaptureTableId::new(index as i32));
            self.pad()?;
            self.output.write_char('~')?;
            self.write_name(module.get_ident(table.name))?;
            self.output.write_str(" = [")?;
            for (at, (name, loc)) in table.entries.iter().enumerate() {
                if at != 0 {
                    self.output.write_char(',')?;
                }
                self.output.write_char(' ')?;
                self.write_name(module.get_ident(*name))?;
                self.output.write_str(" = ")?;
                self.write_location(module, *loc)?;
            }
            self.output.write_str(" ]\n")?;
        }
        Ok(())
    }

    pub(crate) fn write_uses(&mut self, module: &Module, uses: &[super::op::Use]) -> fmt::Result {
        for (index, used) in uses.iter().enumerate() {
            if index != 0 {
                self.output.write_str(", ")?;
            }
            self.output.write_char('%')?;
            let name = module.value(used.value).name;
            self.write_value_name(if name.is_valid() {
                module.get_ident(name)
            } else {
                "_"
            })?;
        }
        Ok(())
    }

    /// `^label(%a, %b : T1, T2)`: a branch target with the values it is passed.
    pub(crate) fn write_successor(
        &mut self,
        ctx: &Context,
        module: &Module,
        successor: &super::op::Successor,
    ) -> fmt::Result {
        self.output.write_char('^')?;
        self.write_identifier(module, module.block(successor.block).label)?;
        if !successor.args.is_empty() {
            self.output.write_char('(')?;
            self.write_uses(module, &successor.args)?;
            self.output.write_str(" : ")?;
            for (i, arg) in successor.args.iter().enumerate() {
                if i != 0 {
                    self.output.write_str(", ")?;
                }
                self.write_type(ctx, module, module.value(arg.value).ty)?;
            }
            self.output.write_char(')')?;
        }
        Ok(())
    }

    /// `%name` for a value.
    pub(crate) fn write_value_ref(
        &mut self,
        module: &Module,
        id: super::ids::ValueId,
    ) -> fmt::Result {
        let name = module.value(id).name;
        self.output.write_char('%')?;
        self.write_value_name(if name.is_valid() {
            module.get_ident(name)
        } else {
            "_"
        })
    }

    /// `prefix{k = v, ...}` with the entries of `attrs` whose key is not in `skip`; nothing
    /// if none remain. For dialect printers: their own attributes are part of their syntax.
    pub(crate) fn write_extra_attrs(
        &mut self,
        ctx: &Context,
        module: &Module,
        attrs: AttrId,
        skip: &[&str],
        prefix: &str,
    ) -> fmt::Result {
        let Some(AttrValue::Dict(items, _)) = ctx.get_attr(attrs) else {
            return Ok(());
        };
        let mut first = true;
        for (key, value) in items {
            if skip.contains(&module.get_string(*key)) {
                continue;
            }
            let Some(value) = ctx.get_attr(*value) else {
                continue;
            };
            self.output.write_str(if first { prefix } else { ", " })?;
            if first {
                self.output.write_char('{')?;
            }
            first = false;
            self.write_attr_key(module, *key)?;
            if !matches!(value, AttrValue::Unit(_)) {
                self.output.write_str(" = ")?;
                self.write_attr_value(ctx, module, value, true)?;
            }
        }
        if !first {
            self.output.write_char('}')?;
        }
        Ok(())
    }

    /// `{ … }` for a region at the current indentation: the blocks' ops, with the entry block's
    /// header only when `entry_header` (its arguments are not part of the op's own syntax), and a
    /// closing `scf.yield`-style terminator without operands left out when `elide` names it.
    pub(crate) fn write_region_body(
        &mut self,
        ctx: &Context,
        module: &Module,
        region: super::ids::RegionId,
        entry_header: bool,
        elide: Option<&str>,
    ) -> fmt::Result {
        self.output.write_str("{\n")?;
        self.indent();
        let elide = if module.region(region).blocks.len() == 1 {
            elide
        } else {
            None
        };
        for (i, &block) in module.region(region).blocks.iter().enumerate() {
            if i == 0 && !entry_header {
                self.write_block_ops_eliding(ctx, module, block, elide)?;
            } else {
                self.pad()?;
                self.output.write_char('^')?;
                self.write_identifier(module, module.block(block).label)?;
                let args = &module.block(block).args;
                if !args.is_empty() {
                    self.output.write_char('(')?;
                    for (k, arg) in args.iter().enumerate() {
                        if k != 0 {
                            self.output.write_str(", ")?;
                        }
                        self.write_value_ref(module, *arg)?;
                        self.output.write_str(": ")?;
                        self.write_type(ctx, module, module.value(*arg).ty)?;
                    }
                    self.output.write_char(')')?;
                }
                self.output.write_str(":\n")?;
                self.indent();
                self.write_block_ops_eliding(ctx, module, block, elide)?;
                self.dedent();
            }
        }
        self.dedent();
        self.pad()?;
        self.output.write_char('}')
    }

    fn write_block_ops_eliding(
        &mut self,
        ctx: &Context,
        module: &Module,
        block: BlockId,
        elide: Option<&str>,
    ) -> fmt::Result {
        let tail = module.block_tail(block);
        for op in module.block_ops(block) {
            if let Some(name) = elide {
                let o = module.op(op);
                if op == tail && o.operands.is_empty() && module.get_string(o.name) == name {
                    continue;
                }
            }
            self.pad()?;
            self.write_op(ctx, module, op)?;
            self.output.write_char('\n')?;
        }
        Ok(())
    }

    /// The ops of a block, one per line at the current indentation.
    pub(crate) fn write_block_ops(
        &mut self,
        ctx: &Context,
        module: &Module,
        block: BlockId,
    ) -> fmt::Result {
        for op in module.block_ops(block) {
            self.pad()?;
            self.write_op(ctx, module, op)?;
            self.output.write_char('\n')?;
        }
        Ok(())
    }

    /// One operand of an asm instruction. Names are the source spellings, written as they were
    /// (`v0.4s`, `1f`, `.pred`), never quoted.
    pub fn write_asm_operand(
        &mut self,
        ctx: &Context,
        module: &Module,
        operand: &AsmOperand,
    ) -> fmt::Result {
        let word = |w: &mut Self, id| -> fmt::Result { w.output.write_str(module.get_ident(id)) };
        match operand {
            AsmOperand::SymbolRef(path) => {
                for (i, (id, _)) in path.iter().enumerate() {
                    if i != 0 {
                        self.output.write_str("::")?;
                    }
                    self.output.write_char('@')?;
                    word(self, *id)?;
                }
                Ok(())
            }
            AsmOperand::Reg(name, _) => word(self, *name),
            AsmOperand::RegList(regs) => {
                self.output.write_char('{')?;
                for (index, (register, _)) in regs.iter().enumerate() {
                    if index != 0 {
                        self.output.write_str(", ")?;
                    }
                    word(self, *register)?;
                }
                self.output.write_char('}')
            }
            AsmOperand::Shift {
                kind, amount, hash, ..
            } => {
                word(self, *kind)?;
                if let Some(amount) = amount {
                    let value = module.integer(*amount).ok_or(fmt::Error)?;
                    write!(self.output, " {}{value}", if *hash { "#" } else { "" })?;
                }
                Ok(())
            }
            AsmOperand::Mem(mem) => self.write_asm_mem(ctx, module, mem),
            AsmOperand::Imm {
                id,
                ty,
                radix,
                neg,
                hash,
                ..
            } => {
                if *hash {
                    self.output.write_char('#')?;
                }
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
                        write!(self.output, "0x{value:x}")?
                    }
                }
                if ty.is_valid() {
                    self.output.write_str(" : ")?;
                    self.write_type(ctx, module, *ty)?;
                }
                Ok(())
            }
            AsmOperand::Real {
                id, ty, neg, hash, ..
            } => {
                if *hash {
                    self.output.write_char('#')?;
                }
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
            AsmOperand::Str(id, ..) => self.write_quoted(module.get_string(*id)),
            AsmOperand::Label(name, _) => word(self, *name),
            AsmOperand::SymbolicImm(id) => word(self, *id),
        }
    }

    /// `[a + b*4 + 8, lsl 2]! : i64`. Shifts follow the address after a comma.
    fn write_asm_mem(&mut self, ctx: &Context, module: &Module, mem: &AsmMem) -> fmt::Result {
        use super::operands::AsmMemTerm;
        let word = |w: &mut Self, id| -> fmt::Result { w.output.write_str(module.get_ident(id)) };
        let int = |id| module.integer(id).ok_or(fmt::Error);

        if mem.disp_form {
            // `8(a1)`: the displacement, then the base register in parentheses
            for term in &mem.terms {
                match term {
                    AsmMemTerm::Imm { value, neg, .. } => {
                        if *neg {
                            self.output.write_char('-')?;
                        }
                        write!(self.output, "{}", int(*value)?)?;
                    }
                    AsmMemTerm::Reg { name, .. } => {
                        self.output.write_char('(')?;
                        word(self, *name)?;
                        self.output.write_char(')')?;
                    }
                    _ => {}
                }
            }
            return Ok(());
        }

        self.output.write_char('[')?;
        let mut first = true;
        // a separator before every term but the first: a comma, or the sign
        let sep =
            |out: &mut dyn fmt::Write, comma: bool, neg: bool, first: &mut bool| -> fmt::Result {
                if !*first {
                    out.write_str(if comma {
                        ", "
                    } else if neg {
                        " - "
                    } else {
                        " + "
                    })?;
                    if comma && neg {
                        out.write_char('-')?;
                    }
                } else if neg {
                    out.write_char('-')?;
                }
                *first = false;
                Ok(())
            };

        for term in &mem.terms {
            match term {
                AsmMemTerm::Reg {
                    name, neg, comma, ..
                } => {
                    sep(self.output, *comma, *neg, &mut first)?;
                    word(self, *name)?;
                }
                AsmMemTerm::Imm {
                    value,
                    neg,
                    hash,
                    comma,
                    ..
                } => {
                    sep(self.output, *comma, *neg && !*comma, &mut first)?;
                    if *hash {
                        self.output.write_char('#')?;
                    }
                    if *neg && *comma {
                        self.output.write_char('-')?;
                    }
                    write!(self.output, "{}", int(*value)?)?;
                }
                AsmMemTerm::Scaled {
                    reg, scale, comma, ..
                } => {
                    sep(self.output, *comma, false, &mut first)?;
                    word(self, *reg)?;
                    write!(self.output, "*{}", int(*scale)?)?;
                }
                AsmMemTerm::Symbol { name, comma, .. } => {
                    sep(self.output, *comma, false, &mut first)?;
                    word(self, *name)?;
                }
                AsmMemTerm::Shift {
                    kind, amount, hash, ..
                } => {
                    self.output.write_str(", ")?;
                    word(self, *kind)?;
                    if let Some(amount) = amount {
                        write!(
                            self.output,
                            " {}{}",
                            if *hash { "#" } else { "" },
                            int(*amount)?
                        )?;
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

    /// Prints a type in the surface syntax: builtin types bare (`i32`, `f32`, `index`,
    /// `tensor<4x?xf32>`), dialect types with `!`.
    /// A struct's layout words, `reorder` or `[reorder, packed]`, and a comma when `more` follows; nothing for C's layout.
    fn write_layout_words(&mut self, layout: crate::parser::ir::types::StructLayout, more: bool) -> fmt::Result {
        let words = layout.words();
        match words.as_slice() {
            [] => return Ok(()),
            [one] => self.output.write_str(one)?,
            many => write!(self.output, "[{}]", many.join(", "))?,
        }
        if more {
            self.output.write_str(", ")?;
        }
        Ok(())
    }

    pub fn write_type(&mut self, ctx: &Context, module: &Module, id: TypeId) -> fmt::Result {
        if self.expanding_alias != Some(id)
            && let Some(&idx) = self.type_aliases.get(&id)
        {
            return write!(self.output, "!s{idx}");
        }
        let Some(ty) = ctx.get_type(id) else {
            return write!(self.output, "<invalid type {}>", id.value());
        };

        match ty {
            Type::Integer(bits) => write!(self.output, "i{bits}"),
            Type::Signed(bits) => write!(self.output, "si{bits}"),
            Type::Unsigned(bits) => write!(self.output, "ui{bits}"),
            Type::Mxi8 => self.output.write_str("mxi8"),
            Type::Token => self.output.write_str("token"),
            Type::Opaque { dialect, text } => write!(
                self.output,
                "opaque<{:?}, {:?}>",
                module.get_string(*dialect),
                module.get_string(*text)
            ),
            Type::Float(kind) => self.output.write_str(kind.name()),
            Type::Index => self.output.write_str("index"),
            Type::Ptr => self.output.write_str("!llvm.ptr"),
            Type::Vector { elem, dims } => {
                self.output.write_str("vector<")?;
                for dim in dims {
                    self.write_vec_dim(ctx, module, *dim)?;
                    self.output.write_char('x')?;
                }
                self.write_type(ctx, module, *elem)?;
                self.output.write_char('>')
            }
            Type::Tensor { elem, dims, attrs } => {
                self.write_shaped(ctx, module, "tensor", *elem, dims, *attrs)
            }
            Type::Memref { elem, dims, attrs } => {
                self.write_shaped(ctx, module, "memref", *elem, dims, *attrs)
            }
            // a struct whose fields are named 0, 1, 2…: written as the tuple it is (the layout words first: `tuple<reorder, i32, i8>`)
            Type::Struct { fields, layout } if !fields.is_empty()
                && fields
                    .iter()
                    .enumerate()
                    .all(|(i, f)| module.get_string(f.name) == i.to_string()) =>
            {
                self.output.write_str("tuple<")?;
                self.write_layout_words(*layout, true)?;
                for (i, f) in fields.iter().enumerate() {
                    if i > 0 {
                        self.output.write_str(", ")?;
                    }
                    self.write_type(ctx, module, f.ty)?;
                }
                self.output.write_char('>')
            }
            Type::Struct { fields, layout } => {
                self.output.write_str("struct<")?;
                self.write_layout_words(*layout, !fields.is_empty())?;
                for (i, f) in fields.iter().enumerate() {
                    if i > 0 {
                        self.output.write_str(", ")?;
                    }
                    self.write_name(module.get_string(f.name))?;
                    self.output.write_str(": ")?;
                    self.write_type(ctx, module, f.ty)?;
                }
                self.output.write_char('>')
            }
            Type::Complex(inner) => self.write_unary_type(ctx, module, "complex", *inner),
            Type::Array { elem, len } => {
                self.output.write_str("array<")?;
                match len {
                    Dim::Fixed(n) => write!(self.output, "{n}")?,
                    Dim::Param(var) => self.write_generic_param(ctx, module, *var)?,
                    Dim::Dynamic => self.output.write_char('?')?,
                }
                self.output.write_char('x')?;
                self.write_type(ctx, module, *elem)?;
                self.output.write_char('>')
            }
            Type::Unranked { memref, elem } => {
                self.output
                    .write_str(if *memref { "memref<*x" } else { "tensor<*x" })?;
                self.write_type(ctx, module, *elem)?;
                self.output.write_char('>')
            }
            Type::Func(signature) => self.write_type_signature(ctx, module, signature),
            Type::Generic(var) => self.write_generic_param(ctx, module, *var),
            Type::Apply { def, args } => {
                match module
                    .ops
                    .get(*def)
                    .map(|o| o.sym_name)
                    .filter(|n| n.is_valid())
                {
                    Some(name) => {
                        self.output.write_char('@')?;
                        self.write_identifier(module, name)?;
                    }
                    None => self.output.write_str("@<type.def>")?,
                }
                if !args.is_empty() {
                    self.output.write_char('<')?;
                    for (index, arg) in args.iter().enumerate() {
                        if index != 0 {
                            self.output.write_str(", ")?;
                        }
                        match arg {
                            GenericArg::Type(t) => self.write_type(ctx, module, *t)?,
                            GenericArg::Const(a) => match ctx.get_attr(*a) {
                                Some(value) => self.write_attr_value(ctx, module, value, true)?,
                                None => self.output.write_str("?")?,
                            },
                            GenericArg::Param(v) => {
                                self.write_generic_param(ctx, module, *v)?
                            }
                        }
                    }
                    self.output.write_char('>')?;
                }
                Ok(())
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
                write!(self.output, "!{kind}")?;
                if payload.is_valid() {
                    let body = AttrId::new(payload.to_i32s().0);
                    if let Some(value) = ctx.get_attr(body) {
                        self.output.write_char('<')?;
                        self.write_attr_value(ctx, module, value, false)?;
                        self.output.write_char('>')?;
                    }
                }
                Ok(())
            }
            Type::Pending => self.output.write_str("<pending type>"),
            Type::Poison => self.output.write_str("<poison type>"),
        }
    }

    fn write_shaped(
        &mut self,
        ctx: &Context,
        module: &Module,
        name: &str,
        elem: TypeId,
        dims: &[Dim],
        attrs: AttrId,
    ) -> fmt::Result {
        write!(self.output, "{name}<")?;
        for dim in dims {
            self.write_tensor_dim(ctx, module, *dim)?;
            self.output.write_char('x')?;
        }
        self.write_type(ctx, module, elem)?;
        if attrs.is_valid() {
            self.output.write_str(", ")?;
            // a layout is written as it is read (`strided<…>`), not as an attribute with `#`
            match ctx.get_attr(attrs) {
                Some(value @ AttrValue::Dialect { .. }) => {
                    self.write_attr_value(ctx, module, value, true)?
                }
                _ => self.write_attrs(ctx, module, attrs)?,
            }
        }
        self.output.write_char('>')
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
            AttrValue::Unit(..) => self.output.write_str("unit"),
            AttrValue::Typed { value, ty, .. } => {
                if let Some(inner) = ctx.get_attr(*value) {
                    self.write_attr_value(ctx, module, inner, true)?;
                }
                self.output.write_str(" : ")?;
                self.write_type(ctx, module, *ty)
            }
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

                    // a unit attribute is written as its bare key: `{inline}`
                    if !matches!(value, AttrValue::Unit(_)) {
                        self.output.write_str(" = ")?;
                        self.write_attr_value(ctx, module, value, true)?;
                    }
                }
                self.output.write_char('}')
            }
            AttrValue::Dense { ty, data, .. } => {
                self.output.write_str("dense<")?;
                match data {
                    DenseData::Splat(v) => self.write_attr_value(ctx, module, v, false)?,
                    DenseData::Strings(items) => {
                        self.output.write_char('[')?;
                        for (i, s) in items.iter().enumerate() {
                            if i > 0 {
                                self.output.write_str(", ")?;
                            }
                            self.write_quoted(module.get_string(*s))?;
                        }
                        self.output.write_char(']')?;
                    }
                    DenseData::Packed { .. } | DenseData::Floats(_) | DenseData::Ints(_) => {
                        let dims: Vec<u64> = match ctx.get_type(ty.base()) {
                            Some(Type::Tensor { dims, .. }) | Some(Type::Memref { dims, .. }) => {
                                dims.iter().map(|d| d.value().unwrap_or(0)).collect()
                            }
                            Some(Type::Vector { dims, .. }) => {
                                dims.iter().map(|d| d.value().unwrap_or(0) as u64).collect()
                            }
                            _ => Vec::new(),
                        };
                        let mut at = 0u64;
                        self.write_dense_nested(ctx, data, &dims, &mut at)?;
                    }
                }
                self.output.write_str("> : ")?;
                self.write_type(ctx, module, *ty)
            }
            AttrValue::Sparse {
                ty,
                indices,
                values,
                ..
            } => {
                self.output.write_str("sparse<")?;
                if let Some(v) = ctx.get_attr(*indices) {
                    self.write_attr_value(ctx, module, v, true)?;
                }
                self.output.write_str(", ")?;
                if let Some(v) = ctx.get_attr(*values) {
                    self.write_attr_value(ctx, module, v, true)?;
                }
                self.output.write_str("> : ")?;
                self.write_type(ctx, module, *ty)
            }
            AttrValue::DenseArray { elem, values, .. } => {
                self.output.write_str("array<")?;
                self.write_type(ctx, module, *elem)?;
                for (i, v) in values.iter().enumerate() {
                    self.output.write_str(if i == 0 { ": " } else { ", " })?;
                    self.write_attr_value(ctx, module, v, true)?;
                }
                self.output.write_char('>')
            }
            AttrValue::Distinct { id, value, .. } => {
                write!(self.output, "distinct[{id}]<")?;
                if let Some(v) = ctx.get_attr(*value) {
                    self.write_attr_value(ctx, module, v, true)?;
                }
                self.output.write_char('>')
            }
            AttrValue::Opaque { dialect, text, .. } => {
                self.output.write_str("opaque<")?;
                self.write_quoted(module.get_string(*dialect))?;
                self.output.write_str(", ")?;
                self.write_quoted(module.get_string(*text))?;
                self.output.write_char('>')
            }
            AttrValue::DenseResource { name, ty, .. } => {
                self.output.write_str("dense_resource<")?;
                self.write_quoted(module.get_string(*name))?;
                self.output.write_str("> : ")?;
                self.write_type(ctx, module, *ty)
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

    /// Packed elements as nested lists following the shape: `[[1, 2], [3, 4]]`.
    fn write_dense_nested(
        &mut self,
        ctx: &Context,
        data: &DenseData,
        dims: &[u64],
        at: &mut u64,
    ) -> fmt::Result {
        let Some((&n, rest)) = dims.split_first() else {
            return self.write_dense_scalar(ctx, data, *at).map(|_| *at += 1);
        };
        self.output.write_char('[')?;
        for i in 0..n {
            if i != 0 {
                self.output.write_str(", ")?;
            }
            self.write_dense_nested(ctx, data, rest, at)?;
        }
        self.output.write_char(']')
    }

    fn write_dense_scalar(&mut self, ctx: &Context, data: &DenseData, i: u64) -> fmt::Result {
        use super::dense::{unpack_float, unpack_int};
        match data {
            DenseData::Floats(v) => {
                return match v.get(i as usize) {
                    Some(b) => write!(self.output, "{:?}", f64::from_bits(*b)),
                    None => Err(fmt::Error),
                };
            }
            DenseData::Ints(v) => {
                return match v.get(i as usize) {
                    Some(n) => write!(self.output, "{n}"),
                    None => Err(fmt::Error),
                };
            }
            _ => {}
        }
        let DenseData::Packed { kind, bits, .. } = data else {
            return Ok(());
        };
        if *kind == ElemKind::Int {
            match unpack_int(ctx, data, i) {
                Some(v) => write!(self.output, "{v}"),
                None => Err(fmt::Error),
            }
        } else {
            match unpack_float(ctx, data, i) {
                Some(v) if *bits == 32 => write!(self.output, "{:?}", v as f32),
                Some(v) => write!(self.output, "{v:?}"),
                None => Err(fmt::Error),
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
        write!(self.output, "{name}<")?;
        self.write_type(ctx, module, inner)?;
        self.output.write_char('>')
    }

    fn write_attr_key(&mut self, module: &Module, key: AttrKey) -> fmt::Result {
        let name = module.get_string(key);
        self.write_name(name)
    }

    /// `loc("file":1:2)`
    fn write_location(&mut self, module: &Module, id: super::loc::LocId) -> fmt::Result {
        if !id.is_valid() {
            return Ok(());
        }
        self.output.write_str("loc(")?;
        self.write_location_body(module, id)?;
        self.output.write_char(')')
    }

    fn write_location_body(&mut self, module: &Module, id: super::loc::LocId) -> fmt::Result {
        match module.location(id) {
            Loc::File { file, line, col } => {
                self.write_quoted(module.get_string(*file))?;
                write!(self.output, ":{line}:{col}")
            }
            Loc::FileRange {
                file,
                line,
                col,
                end_line,
                end_col,
            } => {
                self.write_quoted(module.get_string(*file))?;
                write!(self.output, ":{line}:{col} to {end_line}:{end_col}")
            }
            // the tag is written on the op (`~name`), not in the location
            Loc::Tagged { base, .. } => self.write_location_body(module, *base),
            Loc::Unknown => self.output.write_str("unknown"),
            // a front end's tokens: not text the IR can read back
            Loc::Source {
                source,
                first,
                last,
            } => write!(self.output, "source({source}, {first}, {last})"),
            Loc::Name(name) => self.write_quoted(module.get_string(*name)),
            Loc::Callsite { callee, caller } => {
                self.output.write_str("callsite(")?;
                self.write_location_body(module, *callee)?;
                self.output.write_str(" at ")?;
                self.write_location_body(module, *caller)?;
                self.output.write_char(')')
            }
            Loc::Fused { locs, metadata } => {
                self.output.write_str("fused")?;
                if let Some(metadata) = metadata {
                    self.output.write_char('<')?;
                    self.write_quoted(module.get_string(*metadata))?;
                    self.output.write_char('>')?;
                }
                self.output.write_char('[')?;
                for (index, location) in locs.iter().filter(|l| l.is_valid()).enumerate() {
                    if index != 0 {
                        self.output.write_str(", ")?;
                    }
                    self.write_location_body(module, *location)?;
                }
                self.output.write_char(']')
            }
        }
    }

    fn write_identifier(&mut self, module: &Module, id: IdentifierId) -> fmt::Result {
        let name = module.get_ident(id);
        // a shape run of a dialect type (`16x64xi8`, `?x4xf32`, `[4]xf32`) is written as it was read
        let run = name.contains('x')
            && name.starts_with(|c: char| c.is_ascii_digit() || matches!(c, '?' | '*' | '['))
            && name.chars().all(|c| c.is_ascii_alphanumeric() || matches!(c, '?' | '*' | '[' | ']' | '_' | '!' | '.' | '<' | '>' | ','));
        if run {
            return self.output.write_str(name);
        }
        self.write_name(name)
    }

    /// A name bare when the surface syntax accepts it unquoted (`a`, `bb0`, `a.b.c`, `42`),
    /// quoted otherwise.
    pub(crate) fn write_name(&mut self, text: &str) -> fmt::Result {
        if is_bare_name(text) {
            self.output.write_str(text)
        } else {
            self.write_quoted(text)
        }
    }

    pub(crate) fn write_symbol_ref(
        &mut self,
        module: &Module,
        path: &[IdentifierId],
    ) -> fmt::Result {
        for (index, id) in path.iter().copied().enumerate() {
            if index != 0 {
                self.output.write_str("::")?;
            }
            self.output.write_char('@')?;
            // a symbol that starts with an underscore is written in quotes: the surface syntax has no bare symbol that begins with one
            let name = module.get_ident(id);
            if name.starts_with('_') {
                self.write_quoted(name)?;
            } else {
                self.write_name(name)?;
            }
        }
        Ok(())
    }

    pub(crate) fn write_quoted(&mut self, text: &str) -> fmt::Result {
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
        let text = module.buf.value_store.get_real(&id).to_string();
        if !text.contains('.')
            && !text.contains('e')
            && !text.contains('E')
            && text
                .bytes()
                .all(|b| b.is_ascii_digit() || b == b'-' || b == b'+')
        {
            write!(self.output, "{text}.0")
        } else {
            self.output.write_str(&text)
        }
    }

    /// A generic parameter as it is written: `!gen.t<0: number>` (`!gen.t<0>` for `type`), `#gen.v<1>` (`#gen.v<1: i32>` for a value
    /// that is not an `index`).
    fn write_generic_param(&mut self, ctx: &Context, module: &Module, var: super::types::GenericVar) -> fmt::Result {
        use crate::parser::dialects::generic::{TYPE_PARAM, VALUE_PARAM};
        match var.bound {
            super::types::Bound::Trait(_) => match var.trait_name(ctx) {
                Some(bound) if bound != "type" => write!(self.output, "!{TYPE_PARAM}<{}: {bound}>", var.index),
                _ => write!(self.output, "!{TYPE_PARAM}<{}>", var.index),
            },
            super::types::Bound::Value(ty) => {
                write!(self.output, "#{VALUE_PARAM}<{}", var.index)?;
                if !matches!(ctx.get_type(ty), Some(Type::Index)) {
                    self.output.write_str(": ")?;
                    self.write_type(ctx, module, ty)?;
                }
                self.output.write_char('>')
            }
        }
    }

    fn write_vec_dim(&mut self, ctx: &Context, module: &Module, dim: VecDim) -> fmt::Result {
        match dim {
            VecDim::Fixed(n) => write!(self.output, "{n}"),
            VecDim::Scalable(n) => write!(self.output, "[{n}]"),
            VecDim::Param(v) => self.write_generic_param(ctx, module, v),
        }
    }

    fn write_tensor_dim(&mut self, ctx: &Context, module: &Module, dim: Dim) -> fmt::Result {
        match dim {
            Dim::Fixed(n) => write!(self.output, "{n}"),
            Dim::Dynamic => self.output.write_char('?'),
            Dim::Param(v) => self.write_generic_param(ctx, module, v),
        }
    }
}

/// `identifier ('.' (identifier | integer))*` or an integer: the names the parser reads without
/// quotes.
pub(crate) fn is_bare_name(text: &str) -> bool {
    fn ident(seg: &str) -> bool {
        let mut chars = seg.chars();
        matches!(chars.next(), Some(c) if c.is_alphabetic() || c == '_')
            && chars.all(|c| c.is_alphanumeric() || c == '_')
    }
    fn number(seg: &str) -> bool {
        !seg.is_empty() && seg.chars().all(|c| c.is_ascii_digit())
    }
    if text.is_empty() {
        return false;
    }
    if number(text) {
        return true;
    }
    let mut parts = text.split('.');
    ident(parts.next().unwrap_or("")) && parts.all(|p| ident(p) || number(p))
}

