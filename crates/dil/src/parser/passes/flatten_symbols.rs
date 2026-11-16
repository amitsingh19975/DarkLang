//! `flatten-symbols`: the symbols of the nested modules (`module @lib { func.func @inc … }`) become symbols of the module around them, named by their path
//! (`lib::inc`), and every reference to one names the new name. The modules that are left empty are erased.
//!
//! A nested module is a namespace and nothing more: a pass that runs before this one sees the program as it was written, nested as MLIR has it. What
//! runs the program (the VM, which finds a function by its name; the JIT, which builds the functions of the top level one at a time) has no use for
//! the nesting, so this is the one place that knows how a path becomes a name, and the backends see a flat module.
//!
//! References in the attributes of an op are rewritten (`@lib::@inc`, or `@inc` written inside `lib`: both become the one name), and so are the ones a
//! dialect keeps elsewhere (`IrDialect::as_symbol_refs`, `SymbolRefs::rewrite`: the symbols of an assembly instruction).

use ahash::AHashMap;
use dark_lang_common::{index::Index as _, lexer::token_buffer::TokenIndex, value_store::IdentifierId};
use smallvec::{SmallVec, smallvec};

use crate::parser::{
    analysis::SymbolTableInfo,
    ir::{
        attr::AttrValue,
        context::Context,
        flags::OpFlags,
        ids::{AttrId, OpId},
        loc::TokenSpanIndex,
        module::Module,
    },
    pass::{ChangeSet, Effect, MutationEvent, Pass, PassCx, PassResult},
};

/// Gives the symbols of nested modules the names of their paths.
#[derive(Clone, Copy, Default)]
pub struct FlattenSymbolsPass;

/// A symbol to hoist: its op, the module it is in, and the name it gets.
struct Hoist {
    op: OpId,
    from: OpId,
    name: String,
}

impl Pass for FlattenSymbolsPass {
    fn name(&self) -> &'static str {
        "flatten-symbols"
    }

    fn effect(&self) -> Effect {
        Effect::Mutates
    }

    fn run(&mut self, cx: &mut PassCx<'_>, target: OpId) -> PassResult {
        let ctx = cx.ctx_shared();
        let (hoists, modules) = {
            let module = cx.module();
            let mut hoists = Vec::new();
            let mut modules = Vec::new();
            let top = module.op(target).regions.first().and_then(|&r| module.region(r).blocks.first().copied());
            if let Some(top) = top {
                for op in module.block_ops(top).collect::<Vec<_>>() {
                    if is_module(module, op) {
                        collect(module, op, String::new(), &mut hoists, &mut modules);
                    }
                }
            }
            (hoists, modules)
        };
        if modules.is_empty() {
            return Ok(());
        }

        // what every reference to a hoisted symbol becomes: found by the op that makes it and the path it is written with
        let info = cx.analysis::<SymbolTableInfo>(target)?;
        let module = cx.module();
        let mut idents: AHashMap<OpId, IdentifierId> = AHashMap::new();
        for h in &hoists {
            idents.insert(h.op, module.intern_ident(&h.name));
        }
        let mut renames: AHashMap<OpId, Vec<(SmallVec<[IdentifierId; 2]>, IdentifierId)>> = AHashMap::new();
        for (use_, resolved) in info.resolved() {
            let Some(to) = resolved else { continue };
            let (Some(&new), true) = (idents.get(to), use_.op.is_valid()) else {
                continue;
            };
            renames.entry(use_.op).or_default().push((use_.path.clone(), new));
        }
        drop(info);

        let mut ed = cx.edit()?;
        let (module, _, log) = ed.parts();
        // references first: they are found by the paths as they are now
        for (op, rewrites) in &renames {
            let Some(attrs) = module.ops.get(*op).map(|o| o.attrs) else { continue };
            if let Some(new) = rewrite(&ctx, attrs, &rewrites[..]) {
                module.op_mut(*op).attrs = new;
            }
            // the references a dialect keeps outside the attributes (`bl @lib::@f` in assembly)
            if let Some(dialect) = module.resolve_dialect(&ctx, module.ops[*op].dialect) {
                if let Some(refs) = dialect.as_symbol_refs() {
                    refs.rewrite(module, &ctx, *op, &mut |path| rewrites.iter().find(|(p, _)| p.as_slice() == path).map(|(_, to)| *to));
                }
            }
        }
        let root_table = module.root;
        for h in &hoists {
            let (old, ident) = (module.op(h.op).sym_name, idents[&h.op]);
            let table = module.enclosing_table(module.op(h.op).parent);
            module.symbols.forget(h.op, table, old);
            set_name(module, &ctx, h.op, &h.name, ident);
            let anchor = h.from;
            module.unlink_op(h.op);
            module.insert_op_before(anchor, h.op);
            module.symbols.define(root_table, ident, h.op, TokenIndex::INVALID);
        }
        // innermost first, so a module that held only an empty module goes too
        for &m in modules.iter().rev() {
            let empty = module.op(m).regions.iter().all(|&r| module.region(r).blocks.iter().all(|&b| module.block_ops(b).next().is_none()));
            if empty {
                module.remove_op(m);
            }
        }
        log.push(MutationEvent {
            changes: ChangeSet::STRUCTURE | ChangeSet::SYMBOLS | ChangeSet::EFFECTS,
            op: module.root,
        });
        drop(ed);
        cx.stat("hoisted", hoists.len() as u64);
        Ok(())
    }
}

fn is_module(module: &Module, op: OpId) -> bool {
    module.op(op).flags.contains(OpFlags::SYMBOL_TABLE) && module.get_string(module.op(op).name) == "builtin.module"
}

/// The symbols of `m` and of the modules inside it, with their names (`prefix` is the path of `m`'s own table).
fn collect(module: &Module, m: OpId, prefix: String, hoists: &mut Vec<Hoist>, modules: &mut Vec<OpId>) {
    modules.push(m);
    let own = module.op(m).sym_name;
    let path = if own.is_valid() {
        let name = module.get_ident(own);
        if prefix.is_empty() { name.to_owned() } else { format!("{prefix}::{name}") }
    } else {
        prefix
    };
    for &region in &module.op(m).regions {
        for &block in &module.region(region).blocks {
            for op in module.block_ops(block).collect::<Vec<_>>() {
                if is_module(module, op) {
                    collect(module, op, path.clone(), hoists, modules);
                } else if module.op(op).sym_name.is_valid() {
                    let name = module.get_ident(module.op(op).sym_name);
                    let name = if path.is_empty() { name.to_owned() } else { format!("{path}::{name}") };
                    hoists.push(Hoist { op, from: modules[0], name });
                }
            }
        }
    }
}

/// Gives the op the name, as its `sym_name` field and the attribute that carries it.
fn set_name(module: &mut Module, ctx: &Context, op: OpId, name: &str, ident: IdentifierId) {
    let key = module.keys.sym_name;
    let text = module.intern_string(name);
    let value = ctx.intern_attr(AttrValue::Str(text, TokenSpanIndex::INVALID));
    if let Some(AttrValue::Dict(items, span)) = ctx.get_attr(module.op(op).attrs).map(|a| (*a).clone()) {
        let mut items = items;
        match items.iter_mut().find(|(k, _)| *k == key) {
            Some(entry) => entry.1 = value,
            None => items.push((key, value)),
        }
        module.op_mut(op).attrs = ctx.intern_attr(AttrValue::Dict(items, span));
    }
    module.op_mut(op).sym_name = ident;
}

/// `attr` with the references that name `from` (a path as written) made to name `to`; `None` if there is none.
fn rewrite(ctx: &Context, attr: AttrId, table: &[(SmallVec<[IdentifierId; 2]>, IdentifierId)]) -> Option<AttrId> {
    let value = ctx.get_attr(attr)?;
    match &*value {
        AttrValue::SymbolRef(path, span) => {
            let (_, to) = table.iter().find(|(p, _)| p.as_slice() == path.as_slice())?;
            let to: SmallVec<[IdentifierId; 1]> = smallvec![*to];
            Some(ctx.intern_attr(AttrValue::SymbolRef(to, *span)))
        }
        AttrValue::Dict(items, span) => {
            let mut changed = false;
            let items: Vec<_> = items
                .iter()
                .map(|&(k, v)| match rewrite(ctx, v, table) {
                    Some(new) => {
                        changed = true;
                        (k, new)
                    }
                    None => (k, v),
                })
                .collect();
            changed.then(|| ctx.intern_attr(AttrValue::Dict(items, *span)))
        }
        AttrValue::List(items, span) => {
            let mut changed = false;
            let items: Vec<AttrValue> = items
                .iter()
                .map(|item| {
                    let id = ctx.intern_attr(item.clone());
                    match rewrite(ctx, id, table) {
                        Some(new) => {
                            changed = true;
                            (*ctx.get_attr(new).expect("just interned")).clone()
                        }
                        None => item.clone(),
                    }
                })
                .collect();
            changed.then(|| ctx.intern_attr(AttrValue::List(items, *span)))
        }
        _ => None,
    }
}
