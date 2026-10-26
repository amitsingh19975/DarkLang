//! Symbol resolution pass.
//!
//! Binds `@name` / `@ns::name` references to their declarations and reports
//! unresolved (E063) and duplicate (E064) symbols. Like [`AliasResolver`], it
//! builds its scope table inline — there is a single consumer, so a cached
//! analysis would be premature. Run it before `VerifyPass`.
//!
//! [`AliasResolver`]: super::AliasResolver

use ahash::AHashMap;
use dark_lang_common::{index::Index, value_store::IdentifierId};
use dark_lang_diagnostics::{
    annotated_string::AnnotatedString,
    errors::diganostic_error::{DuplicateSymbol, UnresolvedSymbol},
};
use smallvec::{SmallVec, smallvec};

use crate::parser::{
    ir::{
        context::Context,
        ids::{OpId, RegionId, TypeId},
        loc::TokenSpanIndex,
        module::Module,
        op::{Op, RegionKind},
        operand::Operand,
        types::{Type, TypeSig},
    },
    op_flags::OpFlags,
    pass::{
        Analysis, AnalysisManager, IrDiagnosticLoc, Pass, PassDiagnostics, PassFailure, PassResult,
        PassSession,
    },
    rewrite::ChangeSet,
    utils::closest_match,
};

/// Whether `@name` operands in a region of this kind denote module symbols.
///
/// Mirrors verify's `RegionPolicy::for_kind`: keeping the table explicit makes
/// each new region kind a deliberate decision. Assembly regions carry their own
/// label/symbol space (`@`/operands are asm-local), so they are neither scanned
/// for symbol definitions nor checked for symbol uses.
fn region_carries_symbols(kind: RegionKind) -> bool {
    match kind {
        RegionKind::SsaCfg | RegionKind::Callable | RegionKind::Graph => true,
        RegionKind::Asm => false,
    }
}

#[derive(Clone, Copy)]
struct Symbol {
    op: OpId,
    loc: TokenSpanIndex,
}

struct DuplicateInfo {
    name: IdentifierId,
    first: Symbol,
    duplicate: Symbol,
}

#[derive(Default)]
struct SymbolScope {
    symbols: AHashMap<IdentifierId, Symbol>,
}

/// A tree of symbol scopes rooted at a `SYMBOL_TABLE` op.
///
/// Cached as an [`Analysis`] so downstream passes (call checking, inlining,
/// type inference) can reuse the same resolution instead of rebuilding it. The
/// pass framework rebuilds it after any symbol or structural edit.
#[derive(Default)]
pub struct SymbolTable {
    root: OpId,
    scopes: AHashMap<OpId, SymbolScope>,
    parent_scope: AHashMap<OpId, OpId>,
    duplicates: Vec<DuplicateInfo>,
}

impl Analysis for SymbolTable {
    const INVALIDATED_BY: ChangeSet = ChangeSet::SYMBOLS.union(ChangeSet::STRUCTURE);

    fn name() -> &'static str {
        "symbol-table"
    }

    fn compute(module: &Module, target: OpId, _analyses: &mut AnalysisManager) -> PassResult<Self> {
        Ok(Self::build(module, target))
    }
}

impl SymbolTable {
    fn build(module: &Module, root: OpId) -> Self {
        let mut table = SymbolTable {
            root,
            ..Default::default()
        };
        table.ensure_scope(root);
        table.collect_inside(module, root);
        table
    }

    fn ensure_scope(&mut self, owner: OpId) -> &mut SymbolScope {
        self.scopes.entry(owner).or_default()
    }

    fn collect_inside(&mut self, module: &Module, owner: OpId) {
        for &region in &module.op(owner).regions {
            self.collect_region(module, region, owner);
        }
    }

    fn collect_region(&mut self, module: &Module, region: RegionId, scope: OpId) {
        let region = module.region(region);
        if !region_carries_symbols(region.kind) {
            return;
        }
        for &block in &region.blocks {
            for op in module.block_ops(block) {
                self.collect_op(module, op, scope);
            }
        }
    }

    fn collect_op(&mut self, module: &Module, op: OpId, scope: OpId) {
        let current = module.op(op);

        if current.flags.contains(OpFlags::SYMBOL) {
            if let Some(path) = symbol_decl_path(module, current) {
                self.insert_symbol(
                    module,
                    scope,
                    path,
                    Symbol {
                        op,
                        loc: current.op_name_token,
                    },
                );
            }
        }

        // A symbol-table op opens a nested scope; ops below it belong there, not
        // in the parent.
        if current.flags.contains(OpFlags::SYMBOL_TABLE) {
            self.ensure_scope(op);
            self.parent_scope.insert(op, scope);
            self.collect_inside(module, op);
            return;
        }

        for &region in &current.regions {
            self.collect_region(module, region, scope);
        }
    }

    /// Insert a possibly-qualified declaration name, descending namespaces.
    fn insert_symbol(
        &mut self,
        module: &Module,
        root_scope: OpId,
        path: SmallVec<[IdentifierId; 2]>,
        symbol: Symbol,
    ) {
        let Some((&leaf, namespaces)) = path.split_last() else {
            return;
        };

        let mut scope = root_scope;
        for &namespace in namespaces {
            match self.lookup(scope, namespace) {
                Some(found) if module.op(found.op).flags.contains(OpFlags::SYMBOL_TABLE) => {
                    scope = found.op;
                }
                // An unknown or non-table namespace segment drops the symbol; the
                // dangling `@ns::name` uses then report themselves as unresolved.
                _ => return,
            }
        }

        let table = self.ensure_scope(scope);
        if let Some(&first) = table.symbols.get(&leaf) {
            self.duplicates.push(DuplicateInfo {
                name: leaf,
                first,
                duplicate: symbol,
            });
        } else {
            table.symbols.insert(leaf, symbol);
        }
    }

    fn lookup(&self, scope: OpId, name: IdentifierId) -> Option<Symbol> {
        self.scopes
            .get(&scope)
            .and_then(|scope| scope.symbols.get(&name))
            .copied()
    }

    /// Walk enclosing scopes for `name` (unqualified visibility).
    fn lookup_visible(&self, mut scope: OpId, name: IdentifierId) -> Option<Symbol> {
        loop {
            if let Some(symbol) = self.lookup(scope, name) {
                return Some(symbol);
            }
            scope = *self.parent_scope.get(&scope)?;
        }
    }

    /// Resolve `@a::b::c` starting from the nearest symbol table enclosing `from`.
    fn resolve(&self, module: &Module, from: OpId, path: &[IdentifierId]) -> Option<Symbol> {
        let scope = nearest_symbol_table(module, from).unwrap_or(self.root);
        let (&first, rest) = path.split_first()?;

        let mut symbol = self.lookup_visible(scope, first)?;
        for &component in rest {
            if !module.op(symbol.op).flags.contains(OpFlags::SYMBOL_TABLE) {
                return None;
            }
            symbol = self.lookup(symbol.op, component)?;
        }
        Some(symbol)
    }

    /// The type of the symbol `path` names, as seen from `from`.
    ///
    /// Functions resolve to their `FuncType` (params → returns); this is what the
    /// type-inference engine uses to type a `Global` operand (`@foo` in a call)
    /// without the hook ever touching the table. Non-function symbols return
    /// `None` for now (their result types come from explicit annotations).
    pub fn symbol_type(
        &self,
        module: &Module,
        ctx: &Context,
        from: OpId,
        path: &[IdentifierId],
    ) -> Option<TypeId> {
        let symbol = self.resolve(module, from, path)?;
        let func = module.op_func(symbol.op)?;
        let signature = TypeSig {
            inputs: func.params.iter().map(|param| param.ty).collect(),
            outputs: func.ret_ty.clone(),
        };
        Some(ctx.intern_type(Type::FuncType(signature)))
    }

    /// Every symbol name visible from `from`, for did-you-mean suggestions.
    fn visible_names(&self, module: &Module, from: OpId) -> Vec<String> {
        let mut names = Vec::new();
        let mut scope = nearest_symbol_table(module, from).unwrap_or(self.root);
        loop {
            if let Some(table) = self.scopes.get(&scope) {
                names.extend(
                    table
                        .symbols
                        .keys()
                        .map(|&id| module.get_ident(id).to_owned()),
                );
            }
            match self.parent_scope.get(&scope) {
                Some(&parent) => scope = parent,
                None => break,
            }
        }
        names
    }
}

pub struct SymbolResolver;

impl Pass for SymbolResolver {
    fn name(&self) -> &'static str {
        "symbol-resolver"
    }

    fn run(&mut self, target: OpId, session: &mut PassSession<'_>) -> PassResult {
        let table = session.analysis::<SymbolTable>(target)?;
        let module = session.module();
        let diagnostics = session.diagnostic();
        let mut errors = 0;

        for duplicate in &table.duplicates {
            errors += 1;
            emit_duplicate(&diagnostics, module, duplicate);
        }

        errors += resolve_uses(&diagnostics, module, &table, target);

        if errors == 0 {
            Ok(())
        } else {
            Err(PassFailure)
        }
    }
}

fn resolve_uses(
    diagnostics: &PassDiagnostics<'_>,
    module: &Module,
    table: &SymbolTable,
    target: OpId,
) -> usize {
    let mut errors = 0;
    visit_ops(module, target, &mut |op| {
        let data = module.op(op);
        for (index, operand) in data.operands.iter().enumerate() {
            let span = data.operand_spans.get(index).copied();
            for_each_global(operand, &mut |path| {
                if table.resolve(module, op, path).is_none() {
                    errors += 1;
                    emit_unresolved(diagnostics, module, table, op, index, span, path);
                }
            });
        }
    });
    errors
}

fn emit_duplicate(diagnostics: &PassDiagnostics<'_>, module: &Module, duplicate: &DuplicateInfo) {
    let name = format!("@{}", module.get_ident(duplicate.name));
    let first_loc = IrDiagnosticLoc::Symbol {
        op: duplicate.first.op,
        source: duplicate.first.loc,
    };
    diagnostics.error_with(
        IrDiagnosticLoc::Symbol {
            op: duplicate.duplicate.op,
            source: duplicate.duplicate.loc,
        },
        DuplicateSymbol::diag(&name),
        |builder| {
            builder.group(|g| {
                g.note_at_loc(
                    first_loc,
                    AnnotatedString::builder()
                        .plain("first definition of ")
                        .expected(name.clone())
                        .plain(" is here")
                        .build(),
                )
            })
        },
    );
}

fn emit_unresolved(
    diagnostics: &PassDiagnostics<'_>,
    module: &Module,
    table: &SymbolTable,
    op: OpId,
    index: usize,
    span: Option<TokenSpanIndex>,
    path: &[IdentifierId],
) {
    let name = format!("@{}", join_path(module, path));
    let loc = IrDiagnosticLoc::Operand {
        op,
        index,
        source: span.unwrap_or_else(|| module.op(op).src_token),
    };
    diagnostics.error_with(loc, UnresolvedSymbol::diag(&name), |mut diagnostic| {
        if let Some(&leaf) = path.last() {
            let leaf_text = module.get_ident(leaf);
            let candidates = table.visible_names(module, op);
            let refs: Vec<&str> = candidates.iter().map(String::as_str).collect();
            if let Some((suggested, _)) = closest_match(leaf_text, &refs, 3) {
                diagnostic = diagnostic.help(
                    AnnotatedString::builder()
                        .plain("did you mean ")
                        .expected(format!("`@{suggested}`"))
                        .plain("?")
                        .build(),
                );
            }
        }
        diagnostic
    });
}

/// Visit `op` and every operation structurally below it, skipping regions whose
/// kind does not participate in module-symbol resolution (assembly).
fn visit_ops(module: &Module, op: OpId, callback: &mut impl FnMut(OpId)) {
    callback(op);
    for &region in &module.op(op).regions {
        if !region_carries_symbols(module.region(region).kind) {
            continue;
        }
        for &block in &module.region(region).blocks {
            for child in module.block_ops(block) {
                visit_ops(module, child, callback);
            }
        }
    }
}

fn for_each_global(operand: &Operand, callback: &mut impl FnMut(&[IdentifierId])) {
    match operand {
        Operand::Global(path) => callback(path),
        Operand::BlockRef { args, .. } => {
            for arg in args {
                for_each_global(arg, callback);
            }
        }
        _ => {}
    }
}

fn join_path(module: &Module, path: &[IdentifierId]) -> String {
    path.iter()
        .map(|&id| module.get_ident(id))
        .collect::<Vec<_>>()
        .join("::")
}

/// The declared name of a symbol op as a path.
///
/// `func.def`/`module` store it in `sym_name`; dialect symbol ops such as
/// `mem.global @counter` keep the `@name` as their leading `Global` operand
/// instead, so fall back to that.
fn symbol_decl_path(module: &Module, op: &Op) -> Option<SmallVec<[IdentifierId; 2]>> {
    if op.sym_name.is_valid() {
        return Some(symbol_path(module, op.sym_name));
    }
    op.operands.iter().find_map(|operand| match operand {
        Operand::Global(path) if !path.is_empty() => Some(path.iter().copied().collect()),
        _ => None,
    })
}

/// Split an interned declaration name on `::` (declarations store the whole
/// qualified name as one identifier; uses arrive pre-split as a path).
fn symbol_path(module: &Module, name: IdentifierId) -> SmallVec<[IdentifierId; 2]> {
    let text = module.get_ident(name);
    if text.is_empty() {
        return smallvec![];
    }
    if !text.contains("::") {
        return smallvec![name];
    }
    text.split("::")
        .filter(|component| !component.is_empty())
        .map(|component| module.intern_ident(component))
        .collect()
}

fn nearest_symbol_table(module: &Module, from: OpId) -> Option<OpId> {
    let mut current = from;
    loop {
        if module.op(current).flags.contains(OpFlags::SYMBOL_TABLE) {
            return Some(current);
        }
        let block = module.blocks.get(module.op(current).parent)?;
        current = module.region(block.parent).parent;
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use dark_lang_diagnostics::{
        code_registry,
        consumer::{Consumer, StringConsumer},
    };

    use crate::{parser::pass::PassManager, parser::passes::SymbolResolver, testing::compile};

    fn resolve_diagnostics(source: &str) -> String {
        let compiled = compile(source);
        assert!(
            compiled.diagnostics.is_empty(),
            "parse diagnostics before symbol resolution:\n{}",
            compiled.diagnostics
        );

        let mut module = compiled.module;
        let capture = StringConsumer::new();
        let consumer: Arc<dyn Consumer> = capture.clone();
        let mut passes = PassManager::new();
        passes.add_pass(SymbolResolver);
        let _ = passes.run(compiled.ctx, &mut module, consumer, code_registry());
        capture.take()
    }

    #[test]
    fn resolves_a_defined_function_reference() {
        let diagnostics = resolve_diagnostics(
            "func.def @adder(%a: !i32) -> !i32 { ^e: ctrl.ret %a : !i32 }
func.def @main(%x: !i32) -> !i32 {
^entry:
  %r = func.call @adder(%x) : (!i32) -> !i32
  ctrl.ret %r : !i32
}",
        );
        assert!(diagnostics.is_empty(), "{diagnostics}");
    }

    #[test]
    fn unresolved_symbol_reports_e063_with_suggestion() {
        let diagnostics = resolve_diagnostics(
            "func.def @adder(%a: !i32) -> !i32 { ^e: ctrl.ret %a : !i32 }
func.def @main() -> !fn {
^entry:
  %r = func.ref @addr : !fn
  ctrl.ret %r : !fn
}",
        );
        assert!(diagnostics.contains("E063"), "{diagnostics}");
        assert!(diagnostics.contains("did you mean"), "{diagnostics}");
        assert!(diagnostics.contains("@adder"), "{diagnostics}");
    }

    #[test]
    fn duplicate_symbol_reports_e064_with_first_definition() {
        let diagnostics = resolve_diagnostics(
            "func.def @dup(%a: !i32) -> !i32 { ^e: ctrl.ret %a : !i32 }
func.def @dup(%b: !i32) -> !i32 { ^e: ctrl.ret %b : !i32 }",
        );
        assert!(diagnostics.contains("E064"), "{diagnostics}");
        assert!(diagnostics.contains("first definition"), "{diagnostics}");
    }

    #[test]
    fn qualified_reference_resolves_into_a_nested_module() {
        let diagnostics = resolve_diagnostics(
            "module @inner {
  func.def @helper(%a: !i32) -> !i32 { ^e: ctrl.ret %a : !i32 }
}
func.def @main(%x: !i32) -> !i32 {
^entry:
  %r = func.call @inner::helper(%x) : (!i32) -> !i32
  ctrl.ret %r : !i32
}",
        );
        assert!(diagnostics.is_empty(), "{diagnostics}");
    }
}
