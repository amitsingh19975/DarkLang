//! `check-accesses`: for the code the JIT builds when memory checking is on (the interpreter has its own check, `vm::heap::check_access`), the calls that
//! ask the runtime about memory before the code touches it, and **no call where the code is provably right**. A refusal ends the program on the spot, with
//! the report and the machine stack of the access: the checks are calls that do not return when they fail, so the code needs no way to go on after a wrong
//! access, and asking twice is asking once.
//!
//! ```text
//! %v = ptr.load %p : i64            func.call @__internal_dark_check(%p, 8, 0)        looks; does not come back if the access is refused
//!                              =>   %v = ptr.load %p : i64
//!
//! %v = memref.load %m[%i, %j]       %ok = arith.cmpi ult, %i, %rows                   a comparison, that LLVM folds when it can show it true
//!                              =>   cf.cond_br %ok, ^go, ^bad                          ^bad: func.call @__internal_dark_index(%i, %rows, 0)
//!                                                                                              llvm.unreachable
//!                                   (the same for %j)
//!                                   func.call @__internal_dark_check(%a, bytes, 0)    the block is live, the bytes are written
//!                                   %v = memref.load %m[%i, %j]
//!
//! func.call @strdup(%p)             func.call @__internal_dark_escape(%p)             a C function may write the block: its bytes count as written
//! ```
//!
//! The program must declare what the calls call (the JIT's front end adds the declarations). An access that **cannot be wrong needs no call**, as with the
//! bounds checks the JVM drops: a load or store at a constant offset (or one that a loop counts up to a constant bound) from a block of constant size, that
//! the function allocated and has not freed (or given to a call) on any path to the access, and, for a `memref`, an index that the shape contains. What is
//! proven is only what the function itself shows: anything that depends on a size, a pointer or an index that is an argument keeps its test.
//!
//! What is known of an index comes from constants and sums, loops that count up to a constant, the width of the integer it was made from (an `i8` is
//! below 256), the remainder or mask by a constant, and `{range = [lo, hi]}` on the op that made it. A block of a size the function knows and still has, at an
//! offset not known to be inside, is tested with a comparison in the code (and the call, which says by how much, only on the path that fails). A question asked
//! twice for the same address with no call between is asked once. These are checks for native code only: the interpreter's are in the VM.
//!
//! # How an access is decided
//!
//! For a `ptr.load` / `ptr.store` (`pointer`), in this order; the first that applies wins:
//!
//! 1. **Proven** (`own::proven`): inside a block of constant size that this function made and no `free` or call can have ended before the access. Nothing is
//!    asked, and the block is told once, right after it is made, that its bytes are not followed (`__internal_dark_escape`).
//! 2. **Counted loop** (`hoist`): one body block, the test at the head the only way out, `base[i]` for the counter. One question before the loop about all the
//!    bytes of its trips. Not done by the `in-place` variant (a hot loop continued natively enters at the head and skips what stands before it).
//! 3. **A block of a known size** (`own::place`, `Sized`): a comparison with the size in the code, and the call that says by how much only on the path
//!    that fails. LLVM folds the comparison when it can show it.
//! 4. **A block of a computed size** (`Dynamic`): the same with the size as a value (`size >= bytes && off <= size - bytes`, written so it cannot wrap).
//! 5. **Asked already** (`own::already_asked`): the same address, at least as much, earlier on the way here (across an index test that cut the block).
//! 6. Otherwise **the question**: `__internal_dark_check(address, bytes, write, site)`.
//!
//! For a `memref.load` / `memref.store` (`buffer`): each index against the shape (a comparison, folded when `facts::interval` shows it inside), then the
//! element's address as a `ptr` access (5, 6), or nothing when `own::own_memref` holds: a `memref.alloc` of a shape the function knows, every access of which the
//! shape contains.
//!
//! # What is traded
//!
//! * An access that is not asked about does not say which bytes it wrote, so a **read of bytes never written is not found** in a block whose accesses are all
//!   proven (the interpreter's check finds it).
//! * A hoisted question is **reported before the loop runs**, and a loop that writes counts its bytes as written from the start.
//! * A loop with another way out is never hoisted (it might not reach the bad trip).
//!
//! # Variants and the runtime
//!
//! * `check-accesses`: all of the above. `check-accesses-in-place`: without 2. `check-indices`: only the index tests of `memref` accesses, for a module about to
//!   be lowered for the VM (the lowering turns the access into a `ptr` one, where the shape is gone).
//! * A failing branch calls `INDEX` / `BOUNDS` / the panic and ends in `llvm.unreachable`; the JIT declares those `noreturn`, `cold`, `nounwind`.
//! * Each call carries the number of its place (`emit::site_for`); when the access is tagged with a capture table (`~table`) the places of its parts are
//!   resolved then (`emit::check_table`), so a refusal marks the source (`vm::heap::CheckTable`).
//!
//! # Files
//!
//! `facts` (what values show), `own` (the function's own blocks and what is proven of them), `hoist` (counted loops), `emit` (building the code), `pointer`
//! and `buffer` (the two kinds of access); this file registers the passes and asks `escape_blocks` for the blocks given to C functions.

use ahash::AHashSet;
use dark_lang_common::index::Index;
use smallvec::smallvec;

use crate::parser::{
    ir::{
        attr::AttrValue,
        ids::{BlockId, OpId, ValueId},
        loc::TokenSpanIndex,
        types::{Dim, Type},
        value::ValueDef,
    },
    rewrite::{GreedyConfig, OpSpec, PatternPass, PatternSet, Rewriter},
};

mod buffer;
mod emit;
mod facts;
mod hoist;
mod own;
mod pointer;

pub use self::buffer::check_indices;
use self::buffer::*;
use self::{emit::*, facts::*, hoist::*, own::*, pointer::*};

/// The names are the runtime's own, long enough not to meet a program's: the program never writes them, the pass does.
///
/// The function a `ptr` access is asked of (it does not return when the access is refused): `(address, bytes, write) -> address to use`.
pub const CHECK: &str = "__internal_dark_check";

/// The function that ends the program for an index of a `memref` found out of bounds by the comparison in the code: `(index, size, dimension)`.
pub const INDEX: &str = "__internal_dark_index";

/// The function that tells a block is given to code the VM cannot see into: `(address)`.
pub const ESCAPE: &str = "__internal_dark_escape";

/// The function that ends the program for an access the code has shown to be outside the block it was made from: `(block, address, bytes, write)`.
pub const BOUNDS: &str = "__internal_dark_bounds";

/// What the front end declares for the calls (after the last line of the program).
pub fn declarations() -> String {
    // (a name that starts with `__` is written in quotes)
    format!(
        "func.func private @\"{CHECK}\"(ptr, i64, i64, i64)\nfunc.func private @\"{INDEX}\"(index, index, index, i64) attributes {{passthrough = [\"noreturn\", \"cold\", \"nounwind\"]}}\nfunc.func private @\"{ESCAPE}\"(ptr)\nfunc.func private @\"{BOUNDS}\"(ptr, ptr, i64, i64, i64) attributes {{passthrough = [\"noreturn\", \"cold\", \"nounwind\"]}}\n"
    )
}

/// The attribute that says an op has been through the pass.
const DONE: &str = "checked";

type Rw<'a, 'b> = Rewriter<'a, 'b>;

/// A call of a function with no body in the program (a C function, the host's): the blocks it is given may be written there, so before it they are
/// told to the runtime as given away.
fn escape_blocks(rw: &mut Rw<'_, '_>, op: OpId) -> Option<()> {
    if rw.m().attr(op, DONE).is_some() {
        return None;
    }
    let AttrValue::SymbolRef(path, _) = rw.m().attr(op, "callee")? else {
        return None;
    };
    let name = rw.module().get_ident(*path.last()?).to_owned();
    if [CHECK, INDEX, ESCAPE, BOUNDS].contains(&name.as_str())
        || crate::vm::heap::is_heap_function(&name)
        || name == "memcpy"
    {
        return None;
    }
    // declared with no body: C wrote there; a function of the program: the blocks this function owns, whose accesses here need no question, may have been
    // written without being told
    let module = rw.module();
    let function = module.block_ops(module.module_block()).find(|&f| {
        module.get_string(module.op(f).name) == "func.func"
            && module.op(f).sym_name.is_valid()
            && module.get_ident(module.op(f).sym_name) == name
    });
    let bodyless = function.is_none_or(|f| {
        module
            .op(f)
            .regions
            .iter()
            .all(|&r| module.region(r).blocks.is_empty())
    });
    let at = module.op(op).parent;
    let pointers: Vec<ValueId> = module
        .op(op)
        .operands
        .iter()
        .map(|o| o.value)
        .filter(|&v| {
            matches!(
                rw.ctx().get_type(rw.module().value(v).ty.base()),
                Some(Type::Ptr)
            )
        })
        .filter(|&v| {
            bodyless || root_of(rw, v, at).is_some_and(|(root, _)| own_block(rw, root).is_some())
        })
        .collect();
    if pointers.is_empty() {
        return None;
    }
    let sym = symbol(rw, ESCAPE);
    for p in pointers {
        let call = rw.create_before(op, OpSpec::new("func.call").operand(p).attr("callee", sym));
        rw.editor.copy_name_span(call, op);
    }
    mark(rw, op);
    Some(())
}

pub fn check_accesses() -> PatternPass {
    accesses("check-accesses", true)
}

/// `check-accesses-in-place`: [`check_accesses`] without the questions hoisted out of loops, for code that enters a loop at its head (a hot loop continued in
/// native code skips what stands before it).
pub fn check_accesses_in_place() -> PatternPass {
    accesses("check-accesses-in-place", false)
}

fn accesses(name: &'static str, hoist: bool) -> PatternPass {
    let mut set = PatternSet::new();
    set.on("ptr.load")
        .named("check-load")
        .run(move |rw, op| check_pointer(rw, op, false, hoist));
    set.on("ptr.store")
        .named("check-store")
        .run(move |rw, op| check_pointer(rw, op, true, hoist));
    set.on("memref.load")
        .named("check-buffer-load")
        .run(|rw, op| check_buffer(rw, op, false, false));
    set.on("memref.store")
        .named("check-buffer-store")
        .run(|rw, op| check_buffer(rw, op, true, false));
    set.on("func.call").named("check-escape").run(escape_blocks);
    PatternPass::new(name, set).with_config(GreedyConfig {
        reseed: false,
        erase_trivially_dead: false,
        ..GreedyConfig::default()
    })
}
