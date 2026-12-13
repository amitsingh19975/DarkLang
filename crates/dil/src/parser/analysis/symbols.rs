//! Symbol tables as an analysis, wrapping `ir::symbols::SymbolTables`.

use ahash::AHashSet;
use dark_lang_common::{index::Index, lexer::token_buffer::TokenIndex, value_store::IdentifierId};
use smallvec::SmallVec;

use crate::parser::{
    analysis::{Analysis, AnalysisCx},
    ir::{
        attr::AttrValue,
        context::Context,
        dialect::reg::{ArcDialect, DialectId},
        ids::{AttrId, OpId, TypeId},
        loc::TokenSpanIndex,
        module::Module,
        symbols::{RefSink, SymbolDef, SymbolError, SymbolTables, SymbolUse},
        types::{GenericArg, Type},
    },
    pass::{ChangeSet, PassResult},
};

/// The symbols defined under an op and what every reference to a symbol under it resolves to.
///
/// The converter and the builder fill `Module::symbols` once, when they finish; this is the same
/// thing computed again from the IR as it is now, so a pass that renames, moves or erases symbols
/// sees the result of its edits (the manager drops it on a `SYMBOLS` or `STRUCTURE` change).
///
/// Duplicate definitions and unresolved references are *recorded*, not reported: a verifier pass
/// reads [`errors`](Self::errors) and decides how to say it.
///
/// References come in two kinds. A *path* (`@a::@b`) in an attribute is looked up by name and goes
/// into `tables`. A *type* can also name a symbol: `@list<i32>` in a type is an application of the
/// `type.def` `@list`, kept as such when the definition is recursive. It refers to the definition
/// by identity, so it needs no lookup, and is recorded in [`type_uses`](Self::type_uses): "is this
/// `type.def` still used?" is answered from there.
pub struct SymbolTableInfo {
    pub tables: SymbolTables,
    /// Duplicates, then unresolved references, in the order they were found.
    pub errors: Vec<SymbolError>,
    /// Every place a `type.def` is applied in a type: the type of a result, a block argument, a
    /// region parameter, or a type written in an attribute (a function's signature, say).
    pub type_uses: Vec<TypeUse>,
}

/// `op` mentions, in the type of one of its values or in an attribute, the application of the
/// `type.def` `def`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TypeUse {
    /// The op whose result, region, block arguments or attributes hold the type.
    pub op: OpId,
    pub def: OpId,
    /// Whether `def` is still in the module. False after something erased a definition that is
    /// still applied: a dangling reference for a verifier to report.
    pub defined: bool,
}

impl SymbolTableInfo {
    /// The symbol `name` defined directly in the table op `table`.
    pub fn lookup(&self, table: OpId, name: IdentifierId) -> Option<OpId> {
        self.tables.lookup(table, name)
    }

    /// Every reference and the op it resolved to (`None` if it did not resolve).
    pub fn resolved(&self) -> &[(SymbolUse, Option<OpId>)] {
        self.tables.resolved()
    }

    /// The op that the reference `path`, written inside `op`, names.
    pub fn resolve_from(&self, module: &Module, op: OpId, path: &[IdentifierId]) -> Option<OpId> {
        let block = module.op(op).parent;
        if !block.is_valid() {
            return None;
        }
        let reference = SymbolUse {
            block,
            op,
            path: path.iter().copied().collect(),
            at: TokenIndex::INVALID,
            ends: SmallVec::new(),
        };
        self.tables.resolve(module, &reference).ok()
    }

    pub fn has_errors(&self) -> bool {
        !self.errors.is_empty() || self.type_uses.iter().any(|u| !u.defined)
    }

    /// The places the `type.def` `def` is applied in a type.
    pub fn type_uses_of(&self, def: OpId) -> impl Iterator<Item = &TypeUse> + '_ {
        self.type_uses.iter().filter(move |u| u.def == def)
    }

    /// Whether a type outside `def` applies the `type.def` `def`. A recursive definition applies
    /// itself in its own body; that does not keep it alive, so it is not counted. (A cycle of
    /// two definitions that apply each other is not detected: each keeps the other alive.)
    pub fn is_type_used(&self, def: OpId) -> bool {
        self.type_uses_of(def).any(|u| u.op != def)
    }

    /// Whether anything refers to the symbol-defining op `def`: a path that resolved to it, or a
    /// type that applies it.
    pub fn is_referenced(&self, def: OpId) -> bool {
        self.is_type_used(def)
            || self
                .resolved()
                .iter()
                .any(|(_, target)| *target == Some(def))
    }
}

impl Analysis for SymbolTableInfo {
    const INVALIDATED_BY: ChangeSet = ChangeSet::SYMBOLS.union(ChangeSet::STRUCTURE);

    fn name() -> &'static str {
        "symbol-tables"
    }

    /// One walk of the subtree collects the definitions (ops with a `sym_name`) and the references
    /// (symbol-reference attributes, however deep in lists and dictionaries); then the tables are
    /// built and every reference resolved, on several threads when there are enough of them.
    fn compute(cx: &mut AnalysisCx<'_>, op: OpId) -> PassResult<Self> {
        let (module, ctx) = (cx.module(), cx.ctx());
        // The walk is cut into runs that are walked on several threads, each with its own
        // accumulator; they are joined in program order, so definitions come out in the order a
        // single walk finds them (a repeated name keeps its first definition, as in the converter).
        let parts =
            crate::parser::ir::walk::fold(module, op, true, Collected::default, |acc, current| {
                collect_op(module, ctx, acc, current)
            });
        let mut defs: Vec<SymbolDef> = Vec::with_capacity(parts.iter().map(|p| p.defs.len()).sum());
        let mut uses: Vec<SymbolUse> = Vec::with_capacity(parts.iter().map(|p| p.uses.len()).sum());
        let mut type_uses: Vec<TypeUse> = Vec::new();
        // a type is looked at once per run, so a type used in several runs is listed in each
        for part in parts {
            defs.extend(part.defs);
            uses.extend(part.uses);
            type_uses.extend(part.type_uses);
        }

        let (mut tables, mut errors) = SymbolTables::build(module, &defs, true);
        errors.extend(tables.resolve_all(module, uses, true));
        Ok(SymbolTableInfo {
            tables,
            errors,
            type_uses,
        })
    }
}

/// What one run of the walk found.
#[derive(Default)]
struct Collected {
    defs: Vec<SymbolDef>,
    uses: Vec<SymbolUse>,
    type_uses: Vec<TypeUse>,
    // types are shared, so a type seen once is not walked again
    seen_types: AHashSet<TypeId>,
    // interned AttrIds already walked that contain zero SymbolRefs (types already recorded in seen_types)
    no_sym_ref_attrs: AHashSet<AttrId>,
    found: Vec<OpId>,
    dialects: Vec<(DialectId, Option<ArcDialect>)>,
}

/// The definitions, references and type uses of `current` itself.
fn collect_op(module: &Module, ctx: &Context, acc: &mut Collected, current: OpId) {
    let Collected {
        defs,
        uses,
        type_uses,
        seen_types,
        no_sym_ref_attrs,
        found,
        dialects,
    } = acc;
    let o = module.op(current);
    if o.sym_name.is_valid() {
        defs.push(SymbolDef {
            block: o.parent,
            name: o.sym_name,
            op: current,
            at: first_token(module, o.name_span),
        });
    }
    // the types this op holds: its results, its attributes, and what its regions declare
    found.clear();
    if o.attrs.is_valid() && !no_sym_ref_attrs.contains(&o.attrs) {
        let uses_before = uses.len();
        collect_attr_refs_and_types(
            module,
            ctx,
            o.attrs,
            o.parent,
            current,
            uses,
            seen_types,
            found,
        );
        if o.parent.is_valid() && uses.len() == uses_before {
            no_sym_ref_attrs.insert(o.attrs);
        }
    }
    for (result, _) in &o.results {
        applied_defs(ctx, module.value(*result).ty, seen_types, found);
    }
    for &region in &o.regions {
        let r = module.region(region);
        for param in &r.params {
            applied_defs(ctx, param.ty, seen_types, found);
        }
        for &block in &r.blocks {
            for &arg in &module.block(block).args {
                applied_defs(ctx, module.value(arg).ty, seen_types, found);
            }
        }
    }
    // what the op's dialect says it refers to (payloads, side tables)
    if let Some(dialect) = dialect_of(module, ctx, dialects, o.dialect) {
        if let Some(refs) = dialect.as_symbol_refs() {
            let mut sink = Sink {
                block: o.parent,
                op: current,
                module,
                uses,
                defs: found,
            };
            refs.collect(module, ctx, current, &mut sink);
        }
    }
    for &def in found.iter() {
        type_uses.push(TypeUse {
            op: current,
            def,
            defined: module.ops.contains(def),
        });
    }
}

/// The dialect of an op, looked up once per dialect for the run of the walk: a lookup takes the
/// registry's lock and a reference count that every thread would fight over.
fn dialect_of<'a>(
    module: &Module,
    ctx: &Context,
    known: &'a mut Vec<(DialectId, Option<ArcDialect>)>,
    id: DialectId,
) -> Option<&'a ArcDialect> {
    let at = match known.iter().position(|(cached, _)| *cached == id) {
        Some(at) => at,
        None => {
            known.push((id, module.resolve_dialect(ctx, id)));
            known.len() - 1
        }
    };
    known[at].1.as_ref()
}

/// Collects what a dialect reports into the analysis' lists.
struct Sink<'a> {
    block: crate::parser::ir::ids::BlockId,
    op: OpId,
    module: &'a Module,
    uses: &'a mut Vec<SymbolUse>,
    defs: &'a mut Vec<OpId>,
}

impl RefSink for Sink<'_> {
    fn path(&mut self, path: &[IdentifierId], at: TokenSpanIndex) {
        if self.block.is_valid() && !path.is_empty() {
            self.uses.push(SymbolUse {
                block: self.block,
                op: self.op,
                path: path.iter().copied().collect(),
                at: first_token(self.module, at),
                ends: SmallVec::new(),
            });
        }
    }

    fn type_def(&mut self, def: OpId) {
        if !self.defs.contains(&def) {
            self.defs.push(def);
        }
    }
}

/// The `type.def`s applied anywhere inside `ty`, appended to `out` (each type is walked once per
/// analysis: `seen` is shared by the whole walk, so a type the same in a hundred values costs one
/// visit, and the op that holds the first one gets the use).
fn applied_defs(ctx: &Context, ty: TypeId, seen: &mut AHashSet<TypeId>, out: &mut Vec<OpId>) {
    if !seen.insert(ty.base()) {
        return;
    }
    let Some(t) = ctx.get_type(ty) else { return };
    if !matches!(
        t,
        Type::Apply { .. }
            | Type::Vector { .. }
            | Type::Tensor { .. }
            | Type::Memref { .. }
            | Type::Unranked { .. }
            | Type::Complex(_)
            | Type::Array { .. }
            | Type::Struct { .. }
            | Type::Func(_)
    ) {
        return;
    }
    let mut pending: SmallVec<[TypeId; 8]> = SmallVec::new();
    let mut first = Some(t);
    loop {
        let t = match first.take() {
            Some(t) => t,
            None => {
                let Some(next) = pending.pop() else { break };
                if !seen.insert(next.base()) {
                    continue;
                }
                let Some(t) = ctx.get_type(next) else { continue };
                t
            }
        };
        match t {
            Type::Apply { def, args } => {
                if !out.contains(def) {
                    out.push(*def);
                }
                pending.extend(args.iter().filter_map(|a| match a {
                    GenericArg::Type(t) => Some(*t),
                    _ => None,
                }));
            }
            Type::Vector { elem, .. }
            | Type::Tensor { elem, .. }
            | Type::Memref { elem, .. }
            | Type::Unranked { elem, .. } => pending.push(*elem),
            Type::Complex(inner) => pending.push(*inner),
            Type::Array { elem, .. } => pending.push(*elem),
            Type::Struct { fields, .. } => pending.extend(fields.iter().map(|f| f.ty)),
            Type::Func(sig) => pending.extend(sig.inputs.iter().chain(&sig.outputs).copied()),
            _ => {}
        }
    }
}

/// Walks `attrs` once, collecting both `@a::@b` symbol references (when `block.is_valid()`) and
/// any `type.def` applications inside type attributes.
#[allow(clippy::too_many_arguments)]
fn collect_attr_refs_and_types(
    module: &Module,
    ctx: &Context,
    attrs: AttrId,
    block: crate::parser::ir::ids::BlockId,
    op: OpId,
    uses: &mut Vec<SymbolUse>,
    seen_types: &mut AHashSet<TypeId>,
    type_out: &mut Vec<OpId>,
) {
    let Some(root) = ctx.get_attr(attrs) else {
        return;
    };
    let want_refs = block.is_valid();
    let mut pending: SmallVec<[&AttrValue; 8]> = SmallVec::new();
    pending.push(root);
    while let Some(value) = pending.pop() {
        match value {
            AttrValue::SymbolRef(path, span) if want_refs => uses.push(SymbolUse {
                block,
                op,
                path: path.iter().copied().collect(),
                at: first_token(module, *span),
                ends: segment_ends(module, *span),
            }),
            AttrValue::Type(ty, _) => applied_defs(ctx, *ty, seen_types, type_out),
            AttrValue::Typed { value, ty, .. } => {
                applied_defs(ctx, *ty, seen_types, type_out);
                pending.extend(ctx.get_attr(*value));
            }
            AttrValue::Dict(items, _) => {
                pending.extend(items.iter().rev().filter_map(|(_, id)| ctx.get_attr(*id)));
            }
            AttrValue::List(items, _) => pending.extend(items.iter().rev()),
            _ => {}
        }
    }
}

/// The first token of a recorded span, or invalid.
fn first_token(module: &Module, span: TokenSpanIndex) -> TokenIndex {
    if !span.is_valid() {
        return TokenIndex::INVALID;
    }
    let span = module.get_token_span(span);
    if span.is_valid() {
        span.start_index()
    } else {
        TokenIndex::INVALID
    }
}

/// The last token of each segment of the reference written in `span` (`@a::@b`): the token after each `@`.
fn segment_ends(module: &Module, span: TokenSpanIndex) -> SmallVec<[TokenIndex; 2]> {
    let mut ends = SmallVec::new();
    if !span.is_valid() {
        return ends;
    }
    let tokens = module.get_token_span(span);
    if !tokens.is_valid() {
        return ends;
    }
    let (first, last) = (tokens.start_index(), tokens.end_index());
    if !first.is_valid() || !last.is_valid() {
        return ends;
    }
    for i in first.value()..last.value() {
        let at = TokenIndex::from_raw(i as _);
        if module.buf.get_kind(at) == crate::lexer::Tok::At {
            ends.push(TokenIndex::from_raw((i + 1) as _));
        }
    }
    ends
}



#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        builder::prelude::*, instrument::InstrumentManager, parser::analysis::AnalysisManager,
    };

    fn info(built: &crate::builder::Built, op: OpId) -> std::sync::Arc<SymbolTableInfo> {
        AnalysisManager::new()
            .get::<SymbolTableInfo>(&built.module, &built.ctx, &InstrumentManager::new(), op)
            .expect("computes")
    }

    #[test]
    fn references_resolve_to_their_definitions() {
        let mut b = Builder::new();
        let i32 = b.i32();
        let g = b
            .func("g")
            .arg("a", i32)
            .returns(&[i32])
            .define(|_, a| a[0]);
        b.func("f")
            .arg("x", i32)
            .returns(&[i32])
            .define(|b, a| b.call(&g, &[a[0]]).one());
        let built = b.finish().expect("builds");
        let info = info(&built, built.module.root);

        assert!(!info.has_errors(), "{:?}", info.errors);
        let resolved = info.resolved();
        assert_eq!(resolved.len(), 1);
        assert_eq!(resolved[0].1, Some(g.op().0), "the call names @g");
        // lookup by name in the module table
        let name = built.module.intern_ident("g");
        assert_eq!(info.lookup(built.module.root, name), Some(g.op().0));
    }

    #[test]
    fn a_missing_symbol_and_a_duplicate_are_recorded() {
        let mut b = Builder::new();
        let i32 = b.i32();
        b.func("dup").define(|_, _| ());
        b.func("dup").define(|_, _| ());
        b.func("caller").arg("x", i32).define(|b, _| {
            b.op("test.use")
                .attr("callee", Attr::sym("nowhere"))
                .build();
        });
        let built = b.finish_lenient().0;
        let info = info(&built, built.module.root);

        let duplicates = info
            .errors
            .iter()
            .filter(|e| matches!(e, SymbolError::Duplicate { .. }))
            .count();
        let unresolved = info
            .errors
            .iter()
            .filter(|e| matches!(e, SymbolError::Unresolved { .. }))
            .count();
        assert_eq!((duplicates, unresolved), (1, 1), "{:?}", info.errors);
        assert!(info.resolved().iter().any(|(_, target)| target.is_none()));
    }

    #[test]
    fn a_path_goes_through_nested_modules() {
        let c = crate::testing::convert::run(
            "module @m {\n func.func @h() {\n func.return\n }\n}\n\
             func.func @user() {\n \"test.use\"() {callee = @m::@h} : () -> ()\n func.return\n}",
        );
        assert!(!c.has_error, "{}", c.diagnostics);
        let info = AnalysisManager::new()
            .get::<SymbolTableInfo>(&c.module, &c.ctx, &InstrumentManager::new(), c.module.root)
            .unwrap();
        assert!(!info.has_errors(), "{:?}", info.errors);
        let (reference, target) = info
            .resolved()
            .iter()
            .find(|(u, _)| u.path.len() == 2)
            .expect("collected");
        assert_eq!(reference.path.len(), 2);
        let target = target.expect("@m::@h resolves");
        assert_eq!(c.module.get_ident(c.module.op(target).sym_name), "h");
        // and a path through something that is not a table does not
        let bad = crate::testing::convert::run(
            "func.func @h() {\n func.return\n}\nfunc.func @user() {\n \"test.use\"() {callee = @h::@x} : () -> ()\n func.return\n}",
        );
        let info = AnalysisManager::new()
            .get::<SymbolTableInfo>(
                &bad.module,
                &bad.ctx,
                &InstrumentManager::new(),
                bad.module.root,
            )
            .unwrap();
        assert!(info.has_errors());
    }

    #[test]
    fn it_covers_only_the_subtree_it_was_asked_about() {
        let mut b = Builder::new();
        b.func("f").define(|b, _| {
            b.op("test.use").attr("callee", Attr::sym("f")).build();
        });
        b.func("g").define(|b, _| {
            b.op("test.use").attr("callee", Attr::sym("f")).build();
        });
        let built = b.finish().expect("builds");
        let f = built.module.body_ops(built.module.root).next().unwrap();
        assert_eq!(
            info(&built, f).resolved().len(),
            1,
            "only the reference inside @f"
        );
        assert_eq!(info(&built, built.module.root).resolved().len(), 2);
    }

    #[test]
    fn resolve_from_answers_for_one_op() {
        let mut b = Builder::new();
        let g = b.func("g").define(|_, _| ());
        b.func("f").define(|b, _| {
            b.op("test.use").attr("callee", Attr::sym("g")).build();
        });
        let built = b.finish().expect("builds");
        let info = info(&built, built.module.root);
        let user = built
            .module
            .ops
            .iter()
            .find(|(_, o)| built.module.get_string(o.name) == "test.use")
            .map(|(id, _)| id)
            .unwrap();
        let g_name = built.module.intern_ident("g");
        let nope = built.module.intern_ident("nope");
        assert_eq!(
            info.resolve_from(&built.module, user, &[g_name]),
            Some(g.op().0)
        );
        assert_eq!(info.resolve_from(&built.module, user, &[nope]), None);
    }

    fn type_def_of(module: &Module, name: &str) -> OpId {
        module
            .ops
            .iter()
            .find(|(_, o)| {
                module.get_string(o.name) == "type.def" && module.get_ident(o.sym_name) == name
            })
            .map(|(id, _)| id)
            .unwrap_or_else(|| panic!("no type.def @{name}"))
    }

    fn analyse(module: &Module, ctx: &Context) -> std::sync::Arc<SymbolTableInfo> {
        AnalysisManager::new()
            .get::<SymbolTableInfo>(module, ctx, &InstrumentManager::new(), module.root)
            .expect("computes")
    }

    #[test]
    fn an_applied_recursive_type_def_is_a_reference() {
        let c = crate::testing::convert::run(
            "type.def @list = tuple<!gen.t<0>, @list<!gen.t<0>>>\n\
             type.def @unused = tuple<!gen.t<0>, @unused<!gen.t<0>>>\n\
             func.func @f(%l: @list<i32>) {\n func.return\n}",
        );
        assert!(!c.has_error, "{}", c.diagnostics);
        let info = analyse(&c.module, &c.ctx);
        let (list, unused) = (
            type_def_of(&c.module, "list"),
            type_def_of(&c.module, "unused"),
        );

        assert!(info.is_type_used(list), "{:?}", info.type_uses);
        assert!(info.is_referenced(list));
        assert!(
            !info.is_type_used(unused) && !info.is_referenced(unused),
            "nothing applies @unused"
        );
        assert!(info.type_uses.iter().all(|u| u.defined));
        // the use is on the function (its parameter) or on the type.def itself (its own body)
        assert!(info.type_uses_of(list).count() >= 1);
    }

    #[test]
    fn applications_inside_other_types_and_signatures_are_found() {
        let c = crate::testing::convert::run(
            "type.def @list = tuple<!gen.t<0>, @list<!gen.t<0>>>\n\
             func.func @g(%a: tuple<i32, @list<f32>>) -> @list<i32> {\n func.return %a\n}",
        );
        let info = analyse(&c.module, &c.ctx);
        let list = type_def_of(&c.module, "list");
        let on_g: Vec<_> = info
            .type_uses_of(list)
            .filter(|u| c.module.get_string(c.module.op(u.op).name) == "func.func")
            .collect();
        assert_eq!(
            on_g.len(),
            1,
            "one use for the function, however many times it mentions the type: {:?}",
            info.type_uses
        );
    }

    #[test]
    fn a_non_recursive_type_def_is_expanded_so_nothing_applies_it() {
        let c = crate::testing::convert::run(
            "type.def @pair = tuple<!gen.t<0>, !gen.t<0>>\nfunc.func @f(%p: @pair<i32>) {\n func.return\n}",
        );
        let info = analyse(&c.module, &c.ctx);
        assert!(!info.is_type_used(type_def_of(&c.module, "pair")));
    }

    #[test]
    fn built_recursive_types_count_too() {
        let mut b = Builder::new();
        let i32 = b.i32();
        let mut d = b.type_def("list");
        let t = d.generic("T", "type");
        let list = d.define(|b, me| {
            let rest = me.apply(b, &[t.into()]);
            b.tuple(&[t, rest])
        });
        let ints = list.apply(&mut b, &[i32.into()]);
        b.func("f").arg("l", ints).define(|_, _| ());
        let built = b.finish().expect("builds");
        let info = analyse(&built.module, &built.ctx);
        assert!(info.is_type_used(type_def_of(&built.module, "list")));
    }

    #[test]
    fn an_erased_definition_that_is_still_applied_is_dangling() {
        let mut c = crate::testing::convert::run(
            "type.def @list = tuple<!gen.t<0>, @list<!gen.t<0>>>\nfunc.func @f(%l: @list<i32>) {\n func.return\n}",
        );
        let list = type_def_of(&c.module, "list");
        c.module.remove_op(list);
        let info = analyse(&c.module, &c.ctx);
        assert!(
            info.type_uses.iter().any(|u| !u.defined),
            "{:?}",
            info.type_uses
        );
        assert!(info.has_errors());
    }

    #[test]
    fn a_dialect_can_report_references_that_are_not_in_attributes() {
        use crate::parser::dialects::asm::AsmDialect;
        let c = crate::testing::convert::run_with(
            "func.func @callee() {\n func.return\n}\n\
             func.func @caller() {\n asm.block aarch64 {\n bl @callee\n bl @missing\n }\n func.return\n}",
            std::sync::Arc::new(AsmDialect),
        );
        assert!(
            !c.has_error || c.diagnostics.contains("missing"),
            "{}",
            c.diagnostics
        );
        let info = analyse(&c.module, &c.ctx);
        let callee = c
            .module
            .ops
            .iter()
            .find(|(_, o)| o.sym_name.is_valid() && c.module.get_ident(o.sym_name) == "callee")
            .map(|(id, _)| id)
            .unwrap();
        assert!(
            info.is_referenced(callee),
            "the `bl @callee` in the asm body: {:?}",
            info.resolved().len()
        );
        let unresolved = info
            .errors
            .iter()
            .filter(|e| matches!(e, SymbolError::Unresolved { .. }))
            .count();
        assert_eq!(unresolved, 1, "`bl @missing`: {:?}", info.errors);
    }
}
