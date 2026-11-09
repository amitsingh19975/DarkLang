//! `verify-ownership`: who owns a `memref` or `ptr`, checked where the program says so.
//!
//! Ownership is written as attributes, and nothing else changes: a parameter or result has a mode
//! (`{own}`, `{borrow}`, `{mut}`, `{out}`). The result of `memref.alloc` is always owned, and
//! `memref.dealloc` frees only an owned value. The result of `memref.alloca` is the frame's: it can be
//! lent but not freed, returned, stored or given away (`E173`). Any other value with no mode is not
//! checked beyond use after a move.
//!
//! ```text
//! func.func private @take(memref<?xi32> {own})
//! func.func @peek(%a: memref<?xi32> {borrow}) -> i32 { … }     reads, never writes or frees
//! func.func @fill(%a: memref<?xi32> {mut}) { … }               reads and writes, never frees
//! func.func @init(%s: memref<i32> {out}) { … }                 uninitialized; written on every path
//! func.func @make(%n: index) -> memref<?xi32> attributes {res_attrs = [{own}]} { … }
//! ```
//!
//! A value is consumed by `memref.dealloc`, by an `{own}` parameter, by returning it as an `{own}`
//! result, by a branch that passes it on, by a store of it, and by `memref.cast` (the result is the
//! same object, so it is owned in turn). It cannot be used after that. A borrow lasts the call:
//! it needs no lifetime. The checks are a forward dataflow over each function's blocks: the values
//! that may have been consumed, may still be owned, and may not have been written yet.
//!
//! Functions are found by name, whole-module: a call to a function that is not here is unchecked.
//!
//! # Regions
//!
//! A parameter can be named as a region of memory, `{mut, region = "a"}`, and another parameter or a result
//! can say its views are views of it: `{borrow, holds = ["a"]}`. Inside the callee the views are of that
//! parameter, so writing it while they are used is a conflict; at a call the argument that holds views must
//! hold views of what is passed as the region (`E183`), and the callee is allowed to use both (it knows),
//! but the views are not what they were after it if it may change the region. A result that holds a region
//! is a view of the argument passed for it, and the function can return nothing else (`E178`).
//!
//! # Escape hatches
//!
//! The checks are the IR's, and the program can say where it knows better. A parameter marked `{alias}`
//! may be the same memory as another argument: it can be read and written, not freed or given away, and
//! nothing is promised of it, so a caller passes one buffer twice without `E166`, and the buffer is not
//! lent to anything. An op marked `{unchecked}` (`memref.dealloc %b {unchecked}`, `func.call @f(%b)
//! {unchecked}`) is trusted: what it moves is moved, and none of its operands is checked, held against a
//! loan, or reported.
//!
//! # Fields with modes of their own
//!
//! A struct parameter or result can give its fields modes: `{own = ["a"], borrow = ["b"]}`; fields not
//! listed have the mode of the whole (`{own, borrow = ["b"]}`), or none. A call moves the fields the
//! callee owns out of the caller's struct and lends the others; a function that returns a struct
//! moves out the fields its result owns. A callee is found by the path its call names, from where the
//! call is made, so nested modules have names of their own.
//!
//! # Buffers in memory
//!
//! Memory this function allocates (`memref.alloc`, `memref.alloca`) can hold buffers: a rank 0
//! `memref<memref<…>>`, one field of a `memref<struct<…>>` (through `memref.field`), a whole struct of
//! them, or the elements of an array (`memref<4xmemref<…>>`, one slot for each index known when
//! it is used; an index only known at run time may be any). Each such slot is full or empty. `memref.store` moves an owned buffer in (over a full slot is
//! `E175`); `memref.load` lends it read only by default, `{mut}` lends it exclusively and `{own}` moves it
//! out; a load from a slot that nothing was stored in on any path is `E179`; freeing the memory, or
//! returning with it on the frame, while a slot is full is `E180`. A callee given the memory to change
//! (`{mut}`, `{own}`, `{out}`) can fill or empty it, so its slots are not followed after.
//!
//! # Structs and unions
//!
//! A struct or union that holds a `memref` or a `ptr` owns or lends it field by field: the checker
//! tracks one kind per buffer in it (its *leaves*), so an aggregate cannot be used to hide a buffer
//! from the checks. An op moves what it consumes and borrows what it reads:
//!
//! ```text
//! %s = struct.make %a, %b                       moves an owned operand in; a view stays the view it was
//! %s = struct.make %a, %b {borrow = ["a"]}      a loan of %a: it stays owned here
//! %s = struct.make %a, %b {mut = ["b"]}         an exclusive loan
//! %v = struct.extract %s, a                     a {borrow} of the field, for as long as %s lives
//! %v = struct.extract %s, a {mut}               an exclusive view
//! %v = struct.extract %s, a {own}               moves the field out: %s is partly moved
//! %a, %b = struct.unpack %s                     moves every field out, consuming %s
//! %a, %b = struct.unpack %s {borrow}            views of every field; %s is left as it was ({mut}: exclusive)
//! %t = struct.insert %v into %s, a              the same rules as struct.make; the old field must be gone
//! ```
//!
//! A struct that still owns a buffer must be taken apart, passed to an `{own}` parameter or returned as
//! an `{own}` result, or the leak check reports it. A union is one leaf: only the front end knows which
//! member is live, so it owns whatever is in it as a whole.

//! # Layout
//!
//! `modes` (modes, signatures, regions as declared), `places` (places, paths, windows), `leaves` (the buffers
//! inside a type, slots), `verify` (the pass), `audit` (`audit-ownership` and `explain-ownership` output),
//! `state` (the dataflow state), `checks` (per-op effects), `loans` (loan scan), `env` (the region/CFG driver),
//! `strip` (`strip-ownership`).

use crate::parser::report as rep;
use ahash::{AHashMap, AHashSet};
use dark_lang_common::index::Index;

use crate::parser::{
    analysis::SymbolTableInfo,
    ir::{
        attr::AttrValue,
        context::Context,
        ids::{BlockId, OpId, RegionId, TypeId, ValueId},
        module::Module,
        types::{AggKind, Type},
        walk::ops_under,
    },
    pass::{Effect, Pass, PassCx, PassFailure, PassLoc, PassResult},
    rewrite::Matchers,
};

/// Checks the ownership modes under the target. `leaks` also reports an owned value that a path
/// ends without consuming.
#[derive(Clone, Copy)]
pub struct OwnershipVerifyPass {
    /// Check only the functions `specialize` made: the instances of generic functions, where the types a
    /// generic body was written for are known. The rest was checked before.
    pub instances: bool,
    /// Also say, for each function, what the check made of each value: its kind, what it holds, and why.
    pub explain: bool,
    /// Also report an owned value that a path ends without consuming. On unless a test turns it off:
    /// the IR checks that everything was dropped, moved or leaked on purpose (`memref.leak`).
    pub leaks: bool,
    /// Insert the drops of owners a path ends without consuming (`insert-drops`), instead of checking.
    pub drops: bool,
    /// With `drops`: also check, from the same dataflow when nothing had to be dropped (the standard `ownership` pass).
    pub fused: bool,
}

impl Default for OwnershipVerifyPass {
    fn default() -> Self {
        OwnershipVerifyPass {
            instances: false,
            explain: false,
            leaks: true,
            drops: false,
            fused: false,
        }
    }
}

mod audit;
mod checks;
mod drops;
mod env;
mod leaves;
mod loans;
mod modes;
mod places;
mod state;
mod strip;
#[cfg(test)]
mod tests;
mod verify;

pub use self::audit::AuditOwnershipPass;
use self::audit::EXPLAINED;
use self::drops::*;
use self::env::*;
use self::leaves::*;
use self::loans::*;
pub(super) use self::modes::parameter_modes;
use self::modes::*;
use self::places::*;
use self::state::*;
pub use self::strip::StripOwnershipPass;
pub(in crate::parser::passes) use self::strip::hints_for;
use self::verify::*;
