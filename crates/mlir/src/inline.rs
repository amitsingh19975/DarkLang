//! Which calls the JIT makes inlinable, by what it knows of the program and of the run, as the JVM does: a small function always, a bigger one when it is called
//! from a loop or called a lot.
//!
//! A function compiled earlier lives in a module of its own: LLVM cannot inline it into a function compiled later. For a call the heuristics below pick, the module
//! being built gets a private copy of the callee ([`crate::build::build_with_inlines`]) and the call goes to it.
//!
//! * a callee of at most [`ALWAYS`] ops is inlined wherever it is called (the JVM's `MaxInlineSize`);
//! * one of at most [`HOT`] ops when a call of it is in a loop of the caller, or it, or the caller, was called at least [`HOT_CALLS`] times (`FreqInlineSize`);
//! * never a recursive one, one with static data of its own, one used as a value (`func.constant`: its address would differ), or one marked `noinline`;
//! * and at most [`BUDGET`] ops of copies in a module.

use dark_lang_adt::map::{FastMap, FastSet};
use dark_lang_common::index::Index as _;
use dark_lang_dil::parser::ir::{
    attr::AttrValue,
    ids::OpId,
    mlir::{MlirAttr, ir_attr},
    module::Module,
    walk::ops_under,
};

use crate::frontend::Compiled;

/// A callee this small is inlined at every call.
pub const ALWAYS: usize = 35;
/// A callee this small is inlined at a hot call.
pub const HOT: usize = 325;
/// A callee called this many times (by the VM) is hot wherever it is called.
pub const HOT_CALLS: u32 = 1000;
/// The most ops of copies in one module.
pub const BUDGET: usize = 2000;

/// The ops of a function that nest loops: a call in one of them is hot.
const LOOPS: [&str; 6] = [
    "scf.for",
    "scf.while",
    "scf.parallel",
    "scf.forall",
    "affine.for",
    "affine.parallel",
];

/// The name a `func.call` or `func.constant` refers to.
fn callee_of(compiled: &Compiled, op: OpId) -> Option<String> {
    let Some(MlirAttr::Ir(AttrValue::SymbolRef(path, _))) =
        ir_attr(&compiled.ctx, &compiled.module, op, "callee")
    else {
        return None;
    };
    path.last().map(|p| compiled.module.get_ident(*p).to_owned())
}

/// How many loops the op is inside of.
fn loop_depth(module: &Module, op: OpId, within: OpId) -> usize {
    let mut depth = 0;
    let mut at = op;
    while at != within {
        let block = module.op(at).parent;
        if !block.is_valid() {
            break;
        }
        let owner = module.region(module.block(block).parent).parent;
        if !owner.is_valid() || owner == within {
            break;
        }
        if LOOPS.contains(&module.get_string(module.op(owner).name)) {
            depth += 1;
        }
        at = owner;
    }
    depth
}

/// The functions to make private copies of for the module that defines `defining` (the others of the program are `done`, compiled earlier). `calls` says
/// how many times the VM saw a function called.
pub fn choose(
    compiled: &Compiled,
    defining: &FastSet<String>,
    done: &FastSet<String>,
    calls: &dyn Fn(&str) -> u32,
) -> Vec<String> {
    let module = &compiled.module;
    let mut functions: FastMap<String, OpId> = FastMap::default();
    for op in module.block_ops(module.module_block()) {
        let data = module.op(op);
        if data.sym_name.is_valid()
            && module.get_string(data.name) == "func.func"
            && data
                .regions
                .iter()
                .any(|&r| !module.region(r).blocks.is_empty())
        {
            functions.insert(module.get_ident(data.sym_name).to_owned(), op);
        }
    }
    // the functions used as values stay as they are
    let mut as_value: FastSet<String> = FastSet::default();
    for (id, op) in module.ops.iter() {
        if module.get_string(op.name) == "func.constant" {
            as_value.extend(callee_of(compiled, id));
        }
    }
    let size = |name: &str| functions.get(name).map(|&op| ops_under(module, op).len());
    let allowed = |name: &str| -> bool {
        let Some(&op) = functions.get(name) else {
            return false;
        };
        if as_value.contains(name) || ir_attr(&compiled.ctx, module, op, "noinline").is_some() {
            return false;
        }
        // no static data of its own, no call of itself
        ops_under(module, op).into_iter().all(|inner| {
            let n = module.get_string(module.op(inner).name);
            n != "llvm.mlir.global" && n != "memref.global" && n != "memref.get_global"
                && !(n == "func.call" && callee_of(compiled, inner).as_deref() == Some(name))
        })
    };

    let mut chosen: Vec<String> = Vec::new();
    let mut spent = 0usize;
    for caller in defining {
        let Some(&root) = functions.get(caller) else {
            continue;
        };
        for op in ops_under(module, root) {
            if module.get_string(module.op(op).name) != "func.call" {
                continue;
            }
            let Some(callee) = callee_of(compiled, op) else {
                continue;
            };
            if &callee == caller
                || chosen.contains(&callee)
                || defining.contains(&callee)
                || !done.contains(&callee)
            {
                continue;
            }
            let Some(&callee_op) = functions.get(&callee) else { continue };
            let Some(ops) = size(&callee) else { continue };
            let force = ir_attr(&compiled.ctx, module, callee_op, "alwaysinline").is_some()
                || ir_attr(&compiled.ctx, module, callee_op, "inline").is_some();
            let hint = ir_attr(&compiled.ctx, module, callee_op, "inlinehint").is_some();
            // a call in a loop, of a function called a lot, or in a function called a lot (a call in it runs about as often as it does)
            let hot = loop_depth(module, op, root) > 0
                || calls(&callee) >= HOT_CALLS
                || calls(caller) >= HOT_CALLS;
            let wanted = force || ops <= ALWAYS || ((hot || hint) && ops <= HOT);
            if wanted && allowed(&callee) && (force || spent + ops <= BUDGET) {
                spent += ops;
                chosen.push(callee);
            }
        }
    }
    chosen
}
