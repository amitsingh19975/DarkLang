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

use ahash::{AHashMap, AHashSet};
use dark_lang_common::index::Index;
use crate::parser::report as rep;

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
}

impl Default for OwnershipVerifyPass {
    fn default() -> Self {
        OwnershipVerifyPass { instances: false, explain: false, leaks: true }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Mode {
    Own,
    Borrow,
    Mut,
    Out,
    /// May be the same memory as another argument: nothing is promised, and nothing is checked of it.
    Alias,
}

impl Mode {
    const KEYS: [(&'static str, Mode); 5] = [
        ("own", Mode::Own),
        ("borrow", Mode::Borrow),
        ("mut", Mode::Mut),
        ("out", Mode::Out),
        ("alias", Mode::Alias),
    ];

    fn name(self) -> &'static str {
        Mode::KEYS.iter().find(|(_, m)| *m == self).map_or("", |(k, _)| k)
    }
}

/// What a value is, for the checks.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Kind {
    Owned,
    Borrowed,
    Exclusive,
    Out,
    /// A `memref.alloca`: owned by the frame, which frees it when the function returns.
    Stack,
    /// An `{alias}` parameter: memory that may be shared with other arguments. It can be read and
    /// written, and not freed or given away; nothing is promised about who else reaches it.
    Alias,
    /// The result of `memref.leak`: a view of a buffer that is never freed. It may be read,
    /// written, copied, stored and returned, and not freed or given away.
    Leaked,
}

impl Kind {
    fn of(mode: Mode) -> Kind {
        match mode {
            Mode::Own => Kind::Owned,
            Mode::Borrow => Kind::Borrowed,
            Mode::Mut => Kind::Exclusive,
            Mode::Out => Kind::Out,
            Mode::Alias => Kind::Alias,
        }
    }

    fn label(self) -> &'static str {
        match self {
            Kind::Owned => "own",
            Kind::Borrowed => "borrow",
            Kind::Exclusive => "mut",
            Kind::Out => "out",
            Kind::Alias => "alias",
            Kind::Stack => "stack",
            Kind::Leaked => "leaked",
        }
    }
}

/// The modes of a function's parameters and results.
#[derive(Default, Clone)]
struct Sig {
    params: Vec<Option<Mode>>,
    results: Vec<Option<Mode>>,
    /// For a result that is a view: the parameters it is a view of (`{borrow, from = [0]}`), when written.
    result_from: Vec<Option<Vec<usize>>>,
    /// The modes of fields of a struct parameter or result (`{own = ["a"], borrow = ["b"]}`): the
    /// field and its mode. A field not listed has the mode of the whole, if there is one.
    param_paths: Vec<Vec<(String, Mode)>>,
    result_paths: Vec<Vec<(String, Mode)>>,
    /// The region each parameter is, and the regions each parameter's views are of.
    param_region: Vec<Option<String>>,
    param_holds: Vec<Vec<String>>,
    param_holds_paths: Vec<Vec<(String, Vec<String>)>>,
    result_holds: Vec<Vec<String>>,
    result_holds_paths: Vec<Vec<(String, Vec<String>)>>,
}

/// The regions that name the leaf `leaf`: the most specific field that names it, else the whole.
fn holds_for<'a>(whole: &'a [String], paths: &'a [(String, Vec<String>)], leaf: &str) -> &'a [String] {
    paths
        .iter()
        .filter(|(p, _)| is_under(leaf, p))
        .max_by_key(|(p, _)| p.len())
        .map_or(whole, |(_, names)| names.as_slice())
}

impl Sig {
    /// The parameters that are one of the regions `names`.
    fn region_params(&self, names: &[String]) -> Vec<usize> {
        self.param_region.iter().enumerate().filter(|(_, r)| r.as_ref().is_some_and(|r| names.contains(r))).map(|(j, _)| j).collect()
    }

    /// Every region parameter `i` holds anything of.
    fn holds_any(&self, i: usize) -> Vec<String> {
        let mut found: Vec<String> = self.param_holds.get(i).cloned().unwrap_or_default();
        found.extend(self.param_holds_paths.get(i).into_iter().flatten().flat_map(|(_, n)| n.iter().cloned()));
        found
    }

    /// The parameters the leaf `leaf` of result `i` is a view of: those its regions name, else those `from` says,
    /// else (when there are none) all of them.
    fn result_sources(&self, i: usize, leaf: &str) -> Option<Vec<usize>> {
        let names = holds_for(self.result_holds.get(i).map_or(&[], |h| h.as_slice()), self.result_holds_paths.get(i).map_or(&[], |h| h.as_slice()), leaf);
        if names.is_empty() {
            return self.result_from.get(i).cloned().flatten();
        }
        Some(self.region_params(names))
    }
}

/// The mode of the leaf `leaf` of a struct: the most specific field that names it, else the whole.
fn leaf_mode(paths: &[(String, Mode)], whole: Option<Mode>, leaf: &str) -> Option<Mode> {
    paths
        .iter()
        .filter(|(p, _)| is_under(leaf, p))
        .max_by_key(|(p, _)| p.len())
        .map(|(_, m)| *m)
        .or(whole)
}

/// What a dictionary says about ownership: the mode of the whole value (`{own}`), and the modes of
/// fields (`{own = ["a"]}`).
#[derive(Default, Clone)]
struct Declared {
    whole: Option<Mode>,
    paths: Vec<(String, Mode)>,
    /// `region = "a"`: this parameter is the memory called `a`, which others can say they hold views of.
    region: Option<String>,
    /// `holds = ["a"]`: the views in this parameter or result are views of those regions.
    holds: Vec<String>,
    /// `holds = {f = ["a"], g = ["b"]}`: the views in the field `f` are views of a, those in `g` of b.
    holds_paths: Vec<(String, Vec<String>)>,
}

/// The mode a dictionary names, or why it names several for the whole.
fn declared_of(module: &Module, ctx: &Context, dict: &AttrValue) -> Result<Declared, rep::BadMode> {
    let AttrValue::Dict(items, _) = dict else {
        return Ok(Declared::default());
    };
    let mut found = Declared::default();
    for (key, value) in items {
        let text = module.get_string(*key);
        let name = |a: &AttrValue| match a {
            AttrValue::Str(s, _) => Some(module.get_string(*s).to_owned()),
            _ => None,
        };
        if text == "region" {
            found.region = ctx.get_attr(*value).and_then(name);
            continue;
        }
        if text == "holds" {
            match ctx.get_attr(*value) {
                Some(AttrValue::List(names, _)) => found.holds.extend(names.iter().filter_map(name)),
                Some(single @ AttrValue::Str(..)) => found.holds.extend(name(single)),
                // a field and the regions its views are of
                Some(AttrValue::Dict(entries, _)) => {
                    for (field, regions) in entries {
                        let names: Vec<String> = match ctx.get_attr(*regions) {
                            Some(AttrValue::List(items, _)) => items.iter().filter_map(name).collect(),
                            Some(single @ AttrValue::Str(..)) => name(single).into_iter().collect(),
                            _ => Vec::new(),
                        };
                        found.holds_paths.push((module.get_string(*field).to_owned(), names));
                    }
                }
                _ => {}
            }
            continue;
        }
        let Some(&(_, mode)) = Mode::KEYS.iter().find(|(k, _)| *k == text) else { continue };
        match ctx.get_attr(*value) {
            Some(AttrValue::List(names, _)) => found.paths.extend(names.iter().filter_map(name).map(|n| (n, mode))),
            Some(single @ AttrValue::Str(..)) => found.paths.extend(name(single).map(|n| (n, mode))),
            _ => {
                if let Some(first) = found.whole {
                    return Err(rep::BadMode::Both(first.name(), mode.name()));
                }
                found.whole = Some(mode);
            }
        }
    }
    Ok(found)
}

/// The `from = [i, …]` of each dictionary of a list: the parameters a returned view is of.
fn froms(module: &Module, ctx: &Context, list: Option<&AttrValue>, len: usize) -> Vec<Option<Vec<usize>>> {
    let mut out = vec![None; len];
    let Some(AttrValue::List(items, _)) = list else { return out };
    for (i, item) in items.iter().enumerate().take(len) {
        let AttrValue::Dict(entries, _) = item else { continue };
        for (key, value) in entries {
            if module.get_string(*key) != "from" {
                continue;
            }
            let number = |a: &AttrValue| match a {
                AttrValue::Int(id, _) => module.integer(*id).and_then(|n| n.to_i64()).and_then(|n| usize::try_from(n).ok()),
                _ => None,
            };
            out[i] = match ctx.get_attr(*value) {
                Some(AttrValue::List(parts, _)) => Some(parts.iter().filter_map(number).collect()),
                Some(single) => number(single).map(|n| vec![n]),
                None => None,
            };
        }
    }
    out
}

fn declared(module: &Module, ctx: &Context, list: Option<&AttrValue>, len: usize, bad: &mut Vec<rep::BadMode>) -> Vec<Declared> {
    let mut out = vec![Declared::default(); len];
    if let Some(AttrValue::List(items, _)) = list {
        for (i, item) in items.iter().enumerate().take(len) {
            match declared_of(module, ctx, item) {
                Ok(d) => out[i] = d,
                Err(why) => bad.push(why),
            }
        }
    }
    out
}

/// The modes (`"own"`, `"borrow"`, `"mut"`, `"out"`) of the parameters of the function `func`,
/// one per parameter; `None` for a parameter that has none. For the passes that need to know
/// what a callee may do with a buffer it is given.
pub(super) fn parameter_modes(module: &Module, ctx: &Context, func: OpId) -> Option<Vec<Option<&'static str>>> {
    let m = Matchers::new(module, ctx);
    let Some(AttrValue::Type(ty, _)) = m.attr(func, "function_type") else { return None };
    let Some(Type::Func(sig)) = ctx.get_type(ty.base()) else { return None };
    let mut ignored = Vec::new();
    let modes = declared(module, ctx, m.attr(func, "arg_attrs"), sig.inputs.len(), &mut ignored);
    Some(modes.into_iter().map(|d| d.whole.map(Mode::name)).collect())
}

/// The name of the field a `memref.field` views.
fn field_name(module: &Module, ctx: &Context, op: OpId) -> Option<String> {
    match Matchers::new(module, ctx).attr(op, "field")? {
        AttrValue::Str(s, _) => Some(module.get_string(*s).to_owned()),
        _ => None,
    }
}

/// Where a memref points: the memref it is a view of (through `cast` and `field`), and the fields it
/// goes through, each with whether the aggregate it is a field of is a union.
fn place_of(module: &Module, ctx: &Context, mut v: ValueId) -> (ValueId, Vec<(String, bool)>) {
    use crate::parser::ir::{types::AggKind, value::ValueDef};
    let mut path = Vec::new();
    loop {
        let ValueDef::OpResult { op } = module.value(v).def else { break };
        let data = module.op(op);
        let Some(src) = data.operands.first().map(|u| u.value) else { break };
        match module.get_string(data.name) {
            "memref.cast" => v = src,
            // a window onto part of the buffer: which part, when it is written in the op
            "memref.subview" => {
                path.push((window_segment(module, ctx, op), false));
                v = src;
            }
            "memref.field" => {
                let union = match ctx.get_type(module.value(src).ty) {
                    Some(Type::Memref { elem, .. }) => matches!(ctx.get_type(*elem), Some(Type::Aggregate { kind: AggKind::Union, .. })),
                    _ => false,
                };
                path.push((field_name(module, ctx, op).unwrap_or_default(), union));
                v = src;
            }
            _ => break,
        }
    }
    path.reverse();
    (v, compose_windows(path))
}

/// Where a window starts in a dimension: a number of elements past a value known only at run time
/// (`base` is a stand-in for it, 0 for none), such as `%i + 2`.
#[derive(Clone, Copy, PartialEq, Eq)]
struct Off {
    base: u64,
    k: i64,
}

/// One dimension of a window: where it starts, how many it has and the step, each when it is known.
#[derive(Clone, Copy, PartialEq, Eq)]
struct Dim {
    offset: Option<Off>,
    size: Option<i64>,
    stride: Option<i64>,
}

/// An `index` value as a base and a constant: a constant, `x + constant`, or the value itself.
fn symbolic(m: &Matchers<'_>, module: &Module, v: ValueId, depth: u32) -> Off {
    use std::hash::{Hash, Hasher};
    if let Some(k) = m.const_int(v).and_then(|k| i64::try_from(k).ok()) {
        return Off { base: 0, k };
    }
    if depth < 8 {
        if let Some(def) = m.defining_op(v) {
            let d = module.op(def);
            let name = module.get_string(d.name);
            if matches!(name, "arith.addi" | "arith.subi") {
                if let [a, b] = d.operands.as_slice() {
                    let (x, c) = match (m.const_int(a.value), m.const_int(b.value)) {
                        (_, Some(c)) if name == "arith.subi" => (a.value, -c),
                        (_, Some(c)) => (a.value, c),
                        (Some(c), _) if name == "arith.addi" => (b.value, c),
                        _ => return symbol(v),
                    };
                    if let Ok(c) = i64::try_from(c) {
                        let inner = symbolic(m, module, x, depth + 1);
                        if let Some(k) = inner.k.checked_add(c) {
                            return Off { base: inner.base, k };
                        }
                    }
                }
            }
        }
    }
    return symbol(v);

    fn symbol(v: ValueId) -> Off {
        let mut h = std::collections::hash_map::DefaultHasher::new();
        v.hash(&mut h);
        Off { base: h.finish() | 1, k: 0 }
    }
}

/// The name of the path segment for the window `memref.subview` takes: `#` and the dimensions as
/// `offset:size:stride` joined by `;`, with `?` for what is only known at run time. An offset that is
/// a run-time value plus a constant is `b<value>+<constant>`.
fn window_segment(module: &Module, ctx: &Context, op: OpId) -> String {
    let m = Matchers::new(module, ctx);
    let data = module.op(op);
    // the entries that are values are the operands after the source, offsets first
    let mut dynamic = data.operands.iter().skip(1).map(|u| u.value);
    let mut list = |key: &str| -> Vec<Option<(Option<i64>, Option<ValueId>)>> {
        match m.attr(op, key) {
            Some(AttrValue::List(items, _)) => items
                .iter()
                .map(|i| match i {
                    AttrValue::Int(id, _) => Some((module.integer(*id).and_then(|n| n.to_i64()), None)),
                    _ => Some((None, dynamic.next())),
                })
                .collect(),
            _ => Vec::new(),
        }
    };
    let (o, s, t) = (list("static_offsets"), list("static_sizes"), list("static_strides"));
    let number = |e: Option<&Option<(Option<i64>, Option<ValueId>)>>| match e.copied().flatten() {
        Some((Some(n), _)) => Some(n),
        Some((None, Some(v))) => m.const_int(v).and_then(|k| i64::try_from(k).ok()),
        _ => None,
    };
    let dims: Vec<Dim> = (0..o.len().max(s.len()).max(t.len()))
        .map(|i| Dim {
            offset: match o.get(i).copied().flatten() {
                Some((Some(k), _)) => Some(Off { base: 0, k }),
                Some((None, Some(v))) => Some(symbolic(&m, module, v, 0)),
                _ => None,
            },
            size: number(s.get(i)),
            stride: number(t.get(i)),
        })
        .collect();
    window_text(&dims)
}

fn window_dims(segment: &str) -> Option<Vec<Dim>> {
    let body = segment.strip_prefix('#')?;
    let num = |t: &str| t.parse::<i64>().ok();
    let off = |t: &str| match t.strip_prefix('b') {
        Some(rest) => {
            let (base, k) = rest.split_once('+')?;
            Some(Off { base: u64::from_str_radix(base, 16).ok()?, k: k.parse().ok()? })
        }
        None => num(t).map(|k| Off { base: 0, k }),
    };
    Some(
        body.split(';')
            .map(|d| {
                let mut p = d.split(':');
                Dim { offset: p.next().and_then(off), size: p.next().and_then(num), stride: p.next().and_then(num) }
            })
            .collect(),
    )
}

fn window_text(dims: &[Dim]) -> String {
    let show = |n: Option<i64>| n.map_or("?".to_owned(), |n| n.to_string());
    let at = |o: Option<Off>| match o {
        Some(Off { base: 0, k }) => k.to_string(),
        Some(Off { base, k }) => format!("b{base:x}+{k}"),
        None => "?".to_owned(),
    };
    format!("#{}", dims.iter().map(|d| format!("{}:{}:{}", at(d.offset), show(d.size), show(d.stride))).collect::<Vec<_>>().join(";"))
}

/// The indices of an element segment (`[1,2]`), with `None` for one only known at run time (`[*]`).
fn index_of(segment: &str) -> Option<Vec<i64>> {
    let body = segment.strip_prefix('[')?.strip_suffix(']')?;
    body.split(',').map(|t| t.trim().parse::<i64>().ok()).collect()
}

/// An element index that is a number of cells past a base only known at run time (`[b1f+3]`).
fn sym_of(segment: &str) -> Option<(u64, i64)> {
    let body = segment.strip_prefix("[b")?.strip_suffix(']')?;
    let (base, k) = body.split_once('+')?;
    Some((u64::from_str_radix(base, 16).ok()?, k.parse().ok()?))
}

/// Whether the element at `index` is one the window visits: `Some(false)` when it is certainly not.
fn window_has(dims: &[Dim], index: &[i64]) -> bool {
    if dims.len() != index.len() {
        return true;
    }
    dims.iter().zip(index).all(|(d, &i)| {
        let (Some(o), Some(s), Some(t)) = (d.offset, d.size, d.stride) else { return true };
        if o.base != 0 || t == 0 || s < 0 {
            return true;
        }
        let rel = i - o.k;
        rel % t == 0 && (0..s).contains(&(rel / t))
    })
}

/// A window onto a window is one window onto the buffer: the inner offsets count in the outer steps.
/// An index into a window is the index into the buffer when the window is known.
fn compose_windows(path: Path) -> Path {
    let mut out: Path = Vec::with_capacity(path.len());
    for seg in path {
        if seg.0.starts_with('[') {
            if let Some(window) = out.last().and_then(|l| window_dims(&l.0)) {
                // a window that starts past a base known only at run time: the index stays past that base
                if let (Some(idx), [Dim { offset: Some(Off { base, k }), stride: Some(t), .. }]) = (index_of(&seg.0), window.as_slice()) {
                    if *base != 0 && idx.len() == 1 {
                        if let Some(at) = idx[0].checked_mul(*t).and_then(|d| d.checked_add(*k)) {
                            *out.last_mut().expect("there is a last") = (format!("[b{base:x}+{at}]"), false);
                            continue;
                        }
                    }
                }
                let absolute = index_of(&seg.0).and_then(|idx| {
                    (idx.len() == window.len())
                        .then(|| window.iter().zip(&idx).map(|(d, &i)| d.offset.filter(|o| o.base == 0).zip(d.stride).and_then(|(o, t)| i.checked_mul(t)?.checked_add(o.k))).collect::<Option<Vec<i64>>>())
                        .flatten()
                });
                *out.last_mut().expect("there is a last") = match absolute {
                    Some(idx) => (format!("[{}]", idx.iter().map(i64::to_string).collect::<Vec<_>>().join(",")), false),
                    None => ("[*]".to_owned(), false),
                };
                continue;
            }
        }
        if let (Some(last), Some(inner)) = (out.last(), window_dims(&seg.0)) {
            if let Some(outer) = window_dims(&last.0) {
                let dims: Vec<Dim> = outer
                    .iter()
                    .zip(&inner)
                    .map(|(o, i)| Dim {
                        offset: (|| {
                            let (start, step, at) = (o.offset?, o.stride?, i.offset?);
                            // the inner offset counts in outer steps: a run-time part stays only if the step is one
                            let scaled = match at.base {
                                0 => Off { base: 0, k: at.k.checked_mul(step)? },
                                _ if step == 1 => at,
                                _ => return None,
                            };
                            let base = match (start.base, scaled.base) {
                                (0, b) | (b, 0) => b,
                                _ => return None,
                            };
                            Some(Off { base, k: start.k.checked_add(scaled.k)? })
                        })(),
                        size: i.size,
                        stride: o.stride.zip(i.stride).and_then(|(a, b)| a.checked_mul(b)),
                    })
                    .collect();
                *out.last_mut().expect("there is a last") = (window_text(&dims), false);
                continue;
            }
        }
        out.push(seg);
    }
    out
}

/// Whether two windows onto one buffer share no element: in some dimension both are known (from the
/// same base) and their ranges do not meet, or they step the same way and start at different offsets
/// of the step.
fn windows_disjoint(a: &[Dim], b: &[Dim]) -> bool {
    a.iter().zip(b).any(|(x, y)| {
        let (Some(xo), Some(yo), Some(xs), Some(ys), Some(xt), Some(yt)) = (x.offset, y.offset, x.size, y.size, x.stride, y.stride) else {
            return false;
        };
        if xo.base != yo.base || xs < 1 || ys < 1 || xt == 0 || yt == 0 {
            return false;
        }
        // small enough to look at the cells: the ranges may meet where the cells do not (0, 2 and 1)
        if xs <= 512 && ys <= 512 {
            let cells: AHashSet<i64> = (0..xs).filter_map(|k| k.checked_mul(xt)?.checked_add(xo.k)).collect();
            return !(0..ys).filter_map(|k| k.checked_mul(yt)?.checked_add(yo.k)).any(|c| cells.contains(&c));
        }
        // the first and last element, whichever way it steps
        let span = |o: i64, s: i64, t: i64| -> Option<(i64, i64)> {
            let end = (s - 1).checked_mul(t)?.checked_add(o)?;
            Some((o.min(end), o.max(end)))
        };
        let (Some((xl, xh)), Some((yl, yh))) = (span(xo.k, xs, xt), span(yo.k, ys, yt)) else { return false };
        xh < yl || yh < xl || (xt.abs() == yt.abs() && xt.abs() > 1 && (xo.k - yo.k).rem_euclid(xt.abs()) != 0)
    })
}

/// Whether two memrefs may be (parts of) the same memory: views of one memref overlap unless they
/// go through different fields of a struct. A union's fields share storage.
fn places_overlap(module: &Module, ctx: &Context, a: ValueId, b: ValueId) -> bool {
    let ((ra, pa), (rb, pb)) = (place_of(module, ctx, a), place_of(module, ctx, b));
    ra == rb && paths_overlap(&pa, &pb)
}

/// The fields from a root to a part of it, each with whether the aggregate it is a field of is a union.
type Path = Vec<(String, bool)>;

/// Whether two parts of one root can be the same memory.
fn paths_overlap(pa: &Path, pb: &Path) -> bool {
    for (x, y) in pa.iter().zip(pb) {
        // windows onto the same buffer: apart when no element is in both
        if let (Some(a), Some(b)) = (window_dims(&x.0), window_dims(&y.0)) {
            if windows_disjoint(&a, &b) {
                return false;
            }
            continue;
        }
        // element against element: apart when both are known and differ, or past the same base by different amounts
        if x.0.starts_with('[') && y.0.starts_with('[') {
            if let (Some(a), Some(b)) = (index_of(&x.0), index_of(&y.0)) {
                if a != b {
                    return false;
                }
            }
            if let (Some((bx, kx)), Some((by, ky))) = (sym_of(&x.0), sym_of(&y.0)) {
                if bx == by && kx != ky {
                    return false;
                }
            }
            continue;
        }
        // an element against a window: apart when the window does not visit it
        let element_in = |w: &str, e: &str| match (window_dims(w), index_of(e), sym_of(e)) {
            (Some(dims), Some(idx), _) => window_has(&dims, &idx),
            // past a base: it is in the window if the window starts past the same base and reaches it
            (Some(dims), None, Some((base, k))) => match dims.as_slice() {
                [Dim { offset: Some(o), size: Some(n), stride: Some(t) }] if o.base == base && *t != 0 && *n >= 0 => {
                    let rel = k - o.k;
                    rel % t == 0 && (0..*n).contains(&(rel / t))
                }
                _ => true,
            },
            _ => true,
        };
        if (x.0.starts_with('#') && y.0.starts_with('[') && !element_in(&x.0, &y.0))
            || (y.0.starts_with('#') && x.0.starts_with('[') && !element_in(&y.0, &x.0))
        {
            return false;
        }
        if x.0.starts_with('#') || y.0.starts_with('#') || x.0.starts_with('[') || y.0.starts_with('[') {
            continue;
        }
        if x.0 != y.0 {
            // they leave each other at a struct: apart; at a union: the same bytes
            return x.1;
        }
    }
    // one is the whole of the other, or the same
    true
}

/// The part of the memory `v` is: the root it was taken from and the fields to it, through the loan
/// it holds when it is a view of a field of a struct.
fn place_with(loans: &AHashMap<ValueId, Loans>, module: &Module, ctx: &Context, v: ValueId) -> (ValueId, Path) {
    let (root, path) = place_of(module, ctx, v);
    match loans.get(&root).and_then(|l| l.iter().find(|(p, _)| p.is_empty())) {
        Some((_, loan)) => (loan.root, compose_windows(loan.path.iter().cloned().chain(path).collect())),
        None => (root, path),
    }
}

/// What a view or a struct field holds on the memory it was taken from, for as long as the view or the
/// struct lives.
#[derive(Clone, PartialEq, Eq, Hash, Debug)]
struct Loan {
    root: ValueId,
    path: Path,
    exclusive: bool,
}

/// The loans a value holds, each with the path of the leaf that holds it (`""` for a view itself).
type Loans = Vec<(String, Loan)>;

/// How a message names a slot: `its slot` for the memory itself, else the field.
fn place_text(key: &str) -> String {
    if key.is_empty() {
        "its slot".to_owned()
    } else if key.starts_with('[') {
        format!("its element {key}")
    } else {
        format!("its field {key}")
    }
}

/// The fields of a path, as the text a slot is known by.
fn path_text(path: &Path) -> String {
    path.iter().map(|(n, _)| n.as_str()).collect::<Vec<_>>().join(".")
}

fn segments(path: &str) -> Path {
    path.split('.').filter(|s| !s.is_empty()).map(|s| (s.to_owned(), false)).collect()
}

/// Whether a type is, or has a field that is, a type parameter: what it holds is not known until it is specialized.
fn mentions_generic(ctx: &Context, ty: TypeId, depth: u32) -> bool {
    match ctx.get_type(ty.base()) {
        Some(Type::Generic(_)) => true,
        Some(Type::Aggregate { fields, .. }) if depth < 8 => fields.iter().any(|f| mentions_generic(ctx, f.ty, depth + 1)),
        _ => false,
    }
}

/// A type that has an owner: a `memref` or a `ptr`.
fn ownable(ctx: &Context, ty: TypeId) -> bool {
    matches!(
        ctx.get_type(ty),
        Some(Type::Memref { .. } | Type::Unranked { memref: true, .. } | Type::Ptr)
    )
}

/// The one leaf of a union: only the front end knows which member is live.
const UNION_LEAF: &str = "~";

/// The buffers inside a value, each with the kind it has there: its *leaves*. A path is the fields to
/// the buffer, joined by `.`; the empty path is a value that is a buffer itself.
type Leaves = Vec<(String, Kind)>;

fn join(prefix: &str, name: &str) -> String {
    match (prefix.is_empty(), name.is_empty()) {
        (_, true) => prefix.to_owned(),
        (true, false) => name.to_owned(),
        (false, false) => format!("{prefix}.{name}"),
    }
}

/// The fields of a struct or union type, in order.
fn fields_of(module: &Module, ctx: &Context, ty: TypeId) -> Option<(AggKind, Vec<(String, TypeId)>)> {
    let Some(Type::Aggregate { kind, fields }) = ctx.get_type(ty.base()) else { return None };
    Some((*kind, fields.iter().map(|f| (module.get_string(f.name).to_owned(), f.ty)).collect()))
}

/// The paths of the buffers a type holds, below `prefix`.
fn leaf_paths(module: &Module, ctx: &Context, ty: TypeId, prefix: &str, out: &mut Vec<String>, depth: u32) {
    if ownable(ctx, ty.base()) {
        out.push(prefix.to_owned());
        return;
    }
    let Some((kind, fields)) = fields_of(module, ctx, ty) else { return };
    if depth > 16 {
        return;
    }
    match kind {
        AggKind::Struct => {
            for (name, fty) in fields {
                leaf_paths(module, ctx, fty, &join(prefix, &name), out, depth + 1);
            }
        }
        AggKind::Union => {
            let mut inner = Vec::new();
            for (_, fty) in fields {
                leaf_paths(module, ctx, fty, "", &mut inner, depth + 1);
            }
            if !inner.is_empty() {
                out.push(join(prefix, UNION_LEAF));
            }
        }
    }
}

/// A struct or union that holds a buffer.
fn holds(module: &Module, ctx: &Context, ty: TypeId) -> bool {
    let mut paths = Vec::new();
    fields_of(module, ctx, ty).is_some() && {
        leaf_paths(module, ctx, ty, "", &mut paths, 0);
        !paths.is_empty()
    }
}

/// Whether `path` is the field `name` or inside it.
fn is_under(path: &str, name: &str) -> bool {
    path == name || path.strip_prefix(name).is_some_and(|rest| rest.starts_with('.'))
}

/// The leaves inside the field `name` of a struct, as paths from that field.
fn under(leaves: &[(String, Kind)], name: &str) -> Leaves {
    leaves
        .iter()
        .filter(|(p, _)| is_under(p, name))
        .map(|(p, k)| (p.strip_prefix(name).unwrap_or("").trim_start_matches('.').to_owned(), *k))
        .collect()
}

/// One kind for the leaves of a union that holds all of them in the same storage: owned if any is.
fn collapse(parts: &[(String, Kind)]) -> Option<Kind> {
    parts
        .iter()
        .map(|(_, k)| *k)
        .find(|k| *k == Kind::Owned)
        .or_else(|| parts.first().map(|(_, k)| *k))
}

/// What a value stored in an aggregate (or taken out of one) is lent as.
fn lent_as(k: Kind, mode: Option<Mode>) -> Kind {
    match (k, mode) {
        (Kind::Out, _) => Kind::Exclusive,
        (Kind::Exclusive, Some(Mode::Borrow)) => Kind::Borrowed,
        (Kind::Owned, Some(Mode::Borrow)) => Kind::Borrowed,
        (Kind::Owned, Some(Mode::Mut)) => Kind::Exclusive,
        (k, _) => k,
    }
}

/// A place in memory that holds a buffer (or a struct of them): which memory, the fields and element
/// to it, and the type held.
struct Slot {
    root: ValueId,
    path: Path,
    elem: TypeId,
    /// The memory was allocated by this function: its slots start empty and can be followed.
    local: bool,
}

impl Slot {
    fn text(&self) -> String {
        path_text(&self.path)
    }

    /// An element of an array.
    fn element(&self) -> bool {
        self.path.last().is_some_and(|(n, _)| n.starts_with('['))
    }

    /// An element whose index is only known at run time: any of them.
    fn dynamic(&self) -> bool {
        self.path.last().is_some_and(|(n, _)| n.starts_with('[') && n.contains('*'))
    }

    /// The key that stands for every element of the array this is one of.
    fn summary(&self) -> String {
        let mut path = self.path.clone();
        if let Some(last) = path.last_mut() {
            last.0 = "[*]".to_owned();
        }
        path_text(&path)
    }
}

/// Whether two slot keys can be the same place: they differ at a field, or at two elements that are
/// both known.
fn keys_overlap(a: &str, b: &str) -> bool {
    for (x, y) in a.split('.').zip(b.split('.')) {
        if x == y {
            continue;
        }
        if x.starts_with('[') && y.starts_with('[') {
            match (index_of(x), index_of(y)) {
                (Some(i), Some(j)) if i != j => return false,
                _ => continue,
            }
        }
        return false;
    }
    true
}

struct Checks<'a> {
    module: &'a Module,
    ctx: &'a Context,
    /// The modes of the functions that name any, by function.
    sigs: AHashMap<OpId, Sig>,
    /// What a call's callee path names, from where the call is made.
    symbols: std::sync::Arc<SymbolTableInfo>,
    leaks: bool,
    /// What the check made of each value, as text, when it is asked to say.
    explain: Option<std::cell::RefCell<String>>,
}

impl Pass for OwnershipVerifyPass {
    fn name(&self) -> &'static str {
        if self.explain {
            "explain-ownership"
        } else if self.instances {
            "verify-ownership-instances"
        } else {
            "verify-ownership"
        }
    }

    fn effect(&self) -> Effect {
        Effect::ReadOnly
    }

    fn fork(&self) -> Option<Box<dyn Pass>> {
        Some(Box::new(*self))
    }

    fn run(&mut self, cx: &mut PassCx<'_>, target: OpId) -> PassResult {
        let (module, ctx) = (cx.module(), cx.ctx());
        // most programs name no mode: look in the arena before walking the tree
        let (func, alloc, alloca) = (
            module.intern_string("func.func"),
            module.intern_string("memref.alloc"),
            module.intern_string("memref.alloca"),
        );
        let m = Matchers::new(module, ctx);
        let used = module.ops.iter().any(|(id, op)| {
            op.name == alloc
                || op.name == alloca
                || (op.name == func && (m.attr(id, "arg_attrs").is_some() || m.attr(id, "res_attrs").is_some()))
        });
        if !used {
            return Ok(());
        }
        // a call names its function by a path from where it is made: nested modules have names of their own
        let symbols = cx.analysis::<SymbolTableInfo>(target)?;
        let (module, ctx) = (cx.module(), cx.ctx());
        let m = Matchers::new(module, ctx);
        let ops = ops_under(module, target);
        let functions: Vec<OpId> = ops.iter().copied().filter(|&o| module.op(o).name == func).collect();

        let mut found: Vec<rep::Report> = Vec::new();
        let mut sigs = AHashMap::new();
        for &f in &functions {
            let Some(AttrValue::Type(ty, _)) = m.attr(f, "function_type") else { continue };
            let Some(Type::Func(sig)) = ctx.get_type(ty.base()) else { continue };
            let mut bad = Vec::new();
            let params = declared(module, ctx, m.attr(f, "arg_attrs"), sig.inputs.len(), &mut bad);
            let results = declared(module, ctx, m.attr(f, "res_attrs"), sig.outputs.len(), &mut bad);
            for (d, ty) in params.iter().zip(&sig.inputs).chain(results.iter().zip(&sig.outputs)) {
                // a type parameter may be a buffer: that is known when there is an instance
                let open = mentions_generic(ctx, *ty, 0);
                let fits = match d.whole {
                    Some(Mode::Out) => ownable(ctx, ty.base()) || open,
                    Some(_) => ownable(ctx, ty.base()) || holds(module, ctx, ty.base()) || open,
                    None => true,
                };
                if !fits {
                    bad.push(rep::BadMode::NotOwnable);
                }
                // a field has to be one the struct has, and hold a buffer
                if !d.paths.is_empty() {
                    let mut leaves = Vec::new();
                    leaf_paths(module, ctx, *ty, "", &mut leaves, 0);
                    for (path, _) in &d.paths {
                        if !leaves.iter().any(|l| is_under(l, path)) {
                            bad.push(rep::BadMode::NoSuchField(path.clone()));
                        }
                    }
                }
            }
            // the regions of the function: named once, and held only if they are named
            let mut regions: Vec<&str> = Vec::new();
            for d in &params {
                if let Some(r) = &d.region {
                    if regions.contains(&r.as_str()) {
                        bad.push(rep::BadMode::DuplicateRegion(r.clone()));
                    }
                    regions.push(r);
                }
            }
            for d in params.iter().chain(&results) {
                let named = d.holds.iter().chain(d.holds_paths.iter().flat_map(|(_, n)| n.iter()));
                for h in named.filter(|h| !regions.contains(&h.as_str())) {
                    bad.push(rep::BadMode::UnknownRegion(h.clone()));
                }
            }
            // a field that holds regions is a field of the struct
            for (d, ty) in params.iter().zip(&sig.inputs).chain(results.iter().zip(&sig.outputs)) {
                if d.holds_paths.is_empty() {
                    continue;
                }
                let mut leaves = Vec::new();
                leaf_paths(module, ctx, *ty, "", &mut leaves, 0);
                for (field, _) in &d.holds_paths {
                    if !leaves.iter().any(|l| is_under(l, field)) {
                        bad.push(rep::BadMode::NoSuchField(field.clone()));
                    }
                }
            }
            for why in bad {
                found.push(rep::Report { kind: rep::Kind::BadMode(why), primary: PassLoc::Op(f), labels: Vec::new() });
            }
            let regional = params.iter().chain(&results).any(|d| d.region.is_some() || !d.holds.is_empty() || !d.holds_paths.is_empty());
            if regional || params.iter().chain(&results).any(|d| d.whole.is_some() || !d.paths.is_empty()) {
                let mut result_from = froms(module, ctx, m.attr(f, "res_attrs"), sig.outputs.len());
                // a result that holds regions is a view of the arguments that are those regions
                for (i, d) in results.iter().enumerate() {
                    let named: Vec<String> = d.holds.iter().cloned().chain(d.holds_paths.iter().flat_map(|(_, n)| n.iter().cloned())).collect();
                    if named.is_empty() {
                        continue;
                    }
                    let mut at: Vec<usize> = params
                        .iter()
                        .enumerate()
                        .filter(|(_, p)| p.region.as_ref().is_some_and(|r| named.contains(r)))
                        .map(|(j, _)| j)
                        .collect();
                    if let Some(Some(explicit)) = result_from.get(i) {
                        at.extend(explicit.iter().copied());
                    }
                    at.sort_unstable();
                    at.dedup();
                    if let Some(slot) = result_from.get_mut(i) {
                        *slot = Some(at);
                    }
                }
                sigs.insert(
                    f,
                    Sig {
                        params: params.iter().map(|d| d.whole).collect(),
                        results: results.iter().map(|d| d.whole).collect(),
                        result_from,
                        param_region: params.iter().map(|d| d.region.clone()).collect(),
                        param_holds: params.iter().map(|d| d.holds.clone()).collect(),
                        param_holds_paths: params.iter().map(|d| d.holds_paths.clone()).collect(),
                        result_holds: results.iter().map(|d| d.holds.clone()).collect(),
                        result_holds_paths: results.iter().map(|d| d.holds_paths.clone()).collect(),
                        param_paths: params.into_iter().map(|d| d.paths).collect(),
                        result_paths: results.into_iter().map(|d| d.paths).collect(),
                    },
                );
            }
        }

        let checks = Checks { module, ctx, sigs, symbols, leaks: self.leaks, explain: self.explain.then(std::cell::RefCell::default) };
        // every function's modes are known to a call; the bodies checked are all of them, or the instances
        let wanted: AHashSet<OpId> = if self.instances { module.instances.iter().copied().collect() } else { AHashSet::new() };
        for &f in functions.iter().filter(|f| !self.instances || wanted.contains(f)) {
            checks.function(f, &mut found);
        }
        let explained = checks.explain.map(|t| t.into_inner());
        let failed = !found.is_empty();
        for report in &found {
            cx.diagnostics().report(report);
        }
        if let Some(text) = explained {
            // a test collects it; otherwise it is the output
            EXPLAINED.with(|c| match c.borrow_mut().as_mut() {
                Some(buffer) => buffer.push_str(&text),
                None => print!("{text}"),
            });
        }
        if failed { Err(PassFailure) } else { Ok(()) }
    }
}

/// `audit-ownership`: every place the program says it knows better than the check, so a review can find
/// them: a parameter marked `{alias}`, an op marked `{unchecked}`, a `memref.leak`.
#[derive(Clone, Copy, Default)]
pub struct AuditOwnershipPass;

impl Pass for AuditOwnershipPass {
    fn name(&self) -> &'static str {
        "audit-ownership"
    }

    fn effect(&self) -> Effect {
        Effect::ReadOnly
    }

    fn fork(&self) -> Option<Box<dyn Pass>> {
        Some(Box::new(*self))
    }

    fn run(&mut self, cx: &mut PassCx<'_>, target: OpId) -> PassResult {
        let (module, ctx) = (cx.module(), cx.ctx());
        let m = Matchers::new(module, ctx);
        let names = rep::MapCx { module, ctx };
        let (mut unchecked, mut aliased, mut leaked) = (0, 0, 0);
        let mut text = String::new();
        for f in ops_under(module, target).into_iter().filter(|&o| module.get_string(module.op(o).name) == "func.func") {
            let fname = module.get_ident(module.op(f).sym_name);
            if let Some(modes) = parameter_modes(module, ctx, f) {
                for (i, mode) in modes.iter().enumerate() {
                    if *mode == Some("alias") {
                        aliased += 1;
                        text.push_str(&format!("alias      @{fname}: parameter {}\n", i + 1));
                    }
                }
            }
            for op in ops_under(module, f) {
                let name = module.get_string(module.op(op).name);
                let first = module.op(op).operands.first().map(|u| names.value_name(u.value)).unwrap_or_default();
                if m.attr(op, "unchecked").is_some() {
                    unchecked += 1;
                    text.push_str(&format!("unchecked  @{fname}: {name} {first}\n"));
                }
                if name == "memref.leak" {
                    leaked += 1;
                    text.push_str(&format!("leak       @{fname}: {name} {first}\n"));
                }
            }
        }
        text.push_str(&format!("{unchecked} unchecked, {aliased} alias, {leaked} leak\n"));
        EXPLAINED.with(|c| match c.borrow_mut().as_mut() {
            Some(buffer) => buffer.push_str(&text),
            None => print!("{text}"),
        });
        Ok(())
    }
}

thread_local! {
    /// Where `explain-ownership` puts its text instead of printing it, for a test that wants to read it.
    static EXPLAINED: std::cell::RefCell<Option<String>> = const { std::cell::RefCell::new(None) };
}

/// What a use does to a value.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Role {
    /// Only has to be there.
    Touch,
    Read,
    Write,
    /// Read, then written.
    Update,
    Consume,
    /// Consumed by `memref.dealloc`, which wants an owner.
    Free,
    /// Handed on by a branch: an owned value moves, the others go along.
    Pass,
    /// Leaves the function (returned without being owned by the caller).
    Escape,
}

/// Where and how a value was consumed: shown at the later use, like Rust's "value moved here".
#[derive(Clone, PartialEq, Eq)]
struct Moved {
    op: OpId,
    index: Option<usize>,
    action: rep::Action,
}

#[derive(Clone, Default, PartialEq, Eq)]
struct State {
    /// May have been consumed.
    moved: AHashMap<ValueId, Moved>,
    /// May still be owned.
    live: AHashSet<ValueId>,
    /// May not have been written (`{out}`).
    uninit: AHashSet<ValueId>,
    /// Leaves moved out of a struct (`struct.extract {own}`), by the struct and the path.
    taken: AHashMap<(ValueId, String), Moved>,
    /// The slots of memory this function allocated that may hold an owned buffer, by the memory and the
    /// path of the field (`""` for the memory itself), with where the buffer was stored.
    slots: AHashMap<(ValueId, String), Moved>,
    /// The slots that may hold nothing: empty from the allocation, or since the buffer was moved out.
    maybe_empty: AHashSet<(ValueId, String)>,
    /// The slots (of an array) known to hold a view that is not owned: not empty, not full.
    viewed: AHashSet<(ValueId, String)>,
    /// The loans of the views that may already have been stored in memory: until one is, the memory holds none.
    holding: AHashMap<ValueId, Vec<Loan>>,
    /// Memory whose slots are not followed any more: it was given away, or lent to be changed.
    opaque: AHashSet<ValueId>,
}

impl State {
    fn join(&mut self, other: &State) {
        for (v, m) in &other.moved {
            // the first path that moved it names the move
            self.moved.entry(*v).or_insert_with(|| m.clone());
        }
        for (k, m) in &other.taken {
            self.taken.entry(k.clone()).or_insert_with(|| m.clone());
        }
        for (k, m) in &other.slots {
            self.slots.entry(k.clone()).or_insert_with(|| m.clone());
        }
        self.maybe_empty.extend(other.maybe_empty.iter().cloned());
        self.viewed.extend(other.viewed.iter().cloned());
        for (memory, loans) in &other.holding {
            let mine = self.holding.entry(*memory).or_default();
            for l in loans {
                if !mine.contains(l) {
                    mine.push(l.clone());
                }
            }
        }
        self.opaque.extend(other.opaque.iter().copied());
        self.live.extend(other.live.iter().copied());
        self.uninit.extend(other.uninit.iter().copied());
    }
}

/// A report with no places yet.
fn report(kind: rep::Kind, primary: PassLoc) -> rep::Report {
    rep::Report { kind, primary, labels: Vec::new() }
}

/// What the first pass over a function finds: the kind of each value and, for the structs and unions
/// that hold buffers, the kind of each buffer in them.
struct Flow {
    kinds: AHashMap<ValueId, Kind>,
    leaves: AHashMap<ValueId, Leaves>,
    origin: AHashMap<ValueId, (PassLoc, rep::Origin)>,
    /// The loans a view or a struct holds.
    loans: AHashMap<ValueId, Loans>,
    /// The value a view or a field was taken from.
    parent: AHashMap<ValueId, ValueId>,
    changed: bool,
}

impl Default for Flow {
    fn default() -> Self {
        Flow {
            kinds: AHashMap::new(),
            leaves: AHashMap::new(),
            origin: AHashMap::new(),
            loans: AHashMap::new(),
            parent: AHashMap::new(),
            changed: true,
        }
    }
}

impl Flow {
    /// `v` is `k` from `at`; the first thing found stays.
    fn kind(&mut self, v: ValueId, k: Kind, at: PassLoc, why: rep::Origin) {
        if let std::collections::hash_map::Entry::Vacant(e) = self.kinds.entry(v) {
            e.insert(k);
            self.origin.insert(v, (at, why));
            self.changed = true;
        }
    }

    /// The loans `v` holds; like the leaves they only grow.
    fn set_loans(&mut self, v: ValueId, from: Option<ValueId>, loans: Loans) {
        if let Some(from) = from {
            self.parent.insert(v, from);
        }
        if !loans.is_empty() && self.loans.get(&v) != Some(&loans) {
            self.loans.insert(v, loans);
            self.changed = true;
        }
    }

    /// The part of the memory `v` is: the root it was taken from and the fields to it, through the
    /// loan it holds when it is a view of a struct's field.
    fn place(&self, module: &Module, ctx: &Context, v: ValueId) -> (ValueId, Path) {
        place_with(&self.loans, module, ctx, v)
    }

    /// The leaves of `v`: they only grow as more of the function is seen, so a change is progress.
    fn set_leaves(&mut self, v: ValueId, leaves: Leaves) {
        if !leaves.is_empty() && self.leaves.get(&v) != Some(&leaves) {
            self.leaves.insert(v, leaves);
            self.changed = true;
        }
    }
}

impl Checks<'_> {
    /// The types of a function's parameters.
    fn param_types(&self, f: OpId) -> Vec<Option<TypeId>> {
        let Some(AttrValue::Type(ty, _)) = Matchers::new(self.module, self.ctx).attr(f, "function_type") else { return Vec::new() };
        match self.ctx.get_type(ty.base()) {
            Some(Type::Func(sig)) => sig.inputs.iter().map(|t| Some(*t)).collect(),
            _ => Vec::new(),
        }
    }

    /// Whether a view is only read: loaded from, copied from or given to a `{borrow}` parameter, or a
    /// view of it is. A view that is written, kept or passed anywhere else is held exclusively.
    fn only_read(&self, v: ValueId, uses: &AHashMap<ValueId, Vec<(OpId, Option<usize>)>>, depth: u32) -> bool {
        if depth > 8 {
            return false;
        }
        let Some(list) = uses.get(&v) else { return true };
        list.iter().all(|&(op, index)| {
            let Some(i) = index else { return false };
            let d = self.module.op(op);
            match self.module.get_string(d.name) {
                "memref.load" | "memref.dim" | "memref.copy" => i == 0,
                "func.call" => {
                    let mode = self.sig_of(op).and_then(|s| s.params.get(i).copied().flatten());
                    mode == Some(Mode::Borrow)
                }
                "memref.cast" | "memref.field" | "memref.subview" => {
                    i == 0 && d.results.first().is_some_and(|&(r, _)| self.only_read(r, uses, depth + 1))
                }
                _ => false,
            }
        })
    }

    /// The operands of the ops that end a region by yielding or forwarding (`scf.yield`, `scf.condition`),
    /// one list per such op in the region's blocks.
    fn exit_operands(&self, op: OpId, region: usize) -> Vec<Vec<ValueId>> {
        let module = self.module;
        let Some(&r) = module.op(op).regions.get(region) else { return Vec::new() };
        let mut found = Vec::new();
        for &b in module.region(r).blocks.iter() {
            let t = module.block_tail(b);
            if t.is_valid() && is_region_exit(module.get_string(module.op(t).name)) {
                found.push(module.op(t).operands.iter().map(|u| u.value).collect());
            }
        }
        found
    }

    /// An op the program marks `{unchecked}`: its operands are trusted. What it moves is moved, and
    /// nothing it does is held against anything else.
    fn is_unchecked(&self, op: OpId) -> bool {
        Matchers::new(self.module, self.ctx).attr(op, "unchecked").is_some()
    }

    /// What the check made of each value of a function, one line each: its kind and where that began, the
    /// buffers a struct holds with their kinds, and the loans it holds.
    fn facts(
        &self,
        f: OpId,
        kinds: &AHashMap<ValueId, Kind>,
        leaves: &AHashMap<ValueId, Leaves>,
        loans: &AHashMap<ValueId, Loans>,
        origin: &AHashMap<ValueId, (PassLoc, rep::Origin)>,
    ) -> String {
        let module = self.module;
        let cx = rep::MapCx { module, ctx: self.ctx };
        let mut values: Vec<ValueId> = kinds.keys().chain(leaves.keys()).chain(loans.keys()).copied().collect();
        values.sort_by_key(|v| module.value(*v).name_span);
        values.dedup();
        let mut text = format!("@{}\n", module.get_ident(module.op(f).sym_name));
        let place = |l: &Loan| {
            let path = if l.path.is_empty() { String::new() } else { format!(".{}", path_text(&l.path)) };
            format!("{} loan of {}{path}", if l.exclusive { "exclusive" } else { "shared" }, cx.value_name(l.root))
        };
        for v in values {
            let name = cx.value_name(v);
            let kind = kinds.get(&v).map_or("-", |k| k.label());
            let why = origin.get(&v).map(|(_, o)| rep::origin_text(&cx, v, o)).unwrap_or_default();
            let why = why.strip_prefix(&format!("{name} ")).map_or(why.clone(), str::to_owned);
            text.push_str(&format!("  {name:<8} {kind:<8} {why}\n"));
            if let Some(ls) = leaves.get(&v) {
                let parts: Vec<String> = ls.iter().map(|(p, k)| format!("{}: {}", if p.is_empty() { "(it)" } else { p }, k.label())).collect();
                text.push_str(&format!("           holds buffers  {}\n", parts.join(", ")));
            }
            for (leaf, l) in loans.get(&v).into_iter().flatten() {
                let at = match leaf.as_str() {
                    "" => String::new(),
                    k if k.starts_with('@') => format!("(stored{}) ", if k.len() > 1 { format!(" at {}", &k[1..]) } else { String::new() }),
                    k => format!("({k}) "),
                };
                text.push_str(&format!("           {at}{}\n", place(l)));
            }
        }
        text
    }

    /// The values that flow from one place to another through a structured op: what a loop is given
    /// to what its body receives, what the body yields to what the loop returns and receives next time.
    fn region_flow(&self, op: OpId) -> Vec<(ValueId, ValueId)> {
        let module = self.module;
        let data = module.op(op);
        let entry = |region: usize| data.regions.get(region).and_then(|r| module.region(*r).blocks.first().copied());
        let mut pairs = Vec::new();
        match module.get_string(data.name) {
            "scf.for" | "affine.for" => {
                let (Some(body), n) = (entry(0), data.results.len()) else { return pairs };
                let args = &module.block(body).args;
                let inits = data.operands.len().saturating_sub(n);
                let exits = self.exit_operands(op, 0);
                for i in 0..n {
                    let (Some(init), Some(arg), Some(&(res, _))) = (data.operands.get(inits + i), args.get(1 + i), data.results.get(i)) else { continue };
                    pairs.push((init.value, *arg));
                    pairs.push((init.value, res));
                    for y in exits.iter().filter_map(|e| e.get(i)) {
                        pairs.push((*y, res));
                        pairs.push((*y, *arg));
                    }
                }
            }
            "scf.while" => {
                let (Some(before), Some(after)) = (entry(0), entry(1)) else { return pairs };
                let (bargs, aargs) = (&module.block(before).args, &module.block(after).args);
                for (init, arg) in data.operands.iter().zip(bargs) {
                    pairs.push((init.value, *arg));
                }
                for forwarded in self.exit_operands(op, 0) {
                    for (i, f) in forwarded.iter().skip(1).enumerate() {
                        if let Some(a) = aargs.get(i) {
                            pairs.push((*f, *a));
                        }
                        if let Some(&(r, _)) = data.results.get(i) {
                            pairs.push((*f, r));
                        }
                    }
                }
                for yielded in self.exit_operands(op, 1) {
                    for (y, arg) in yielded.iter().zip(bargs) {
                        pairs.push((*y, *arg));
                    }
                }
            }
            _ => {}
        }
        pairs
    }

    /// The loans a view that a call returns holds: one on everything the callee was lent that the
    /// result can be a view of (all of the arguments unless the result says `from`). A loan is
    /// exclusive when the argument was lent `{mut}` and the result is `{mut}` too.
    fn call_loans(&self, flow: &Flow, op: OpId, result: usize, result_mut: bool, leaf: &str) -> Vec<Loan> {
        let module = self.module;
        let d = module.op(op);
        let sig = self.sig_of(op);
        // the arguments this part of the result is a view of: those its regions name, else all that were lent
        let from = sig.and_then(|s| s.result_sources(result, leaf));
        let mut found = Vec::new();
        for (j, u) in d.operands.iter().enumerate() {
            if from.as_ref().is_some_and(|f| !f.contains(&j)) {
                continue;
            }
            let pm = sig.and_then(|s| s.params.get(j).copied().flatten());
            let vty = module.value(u.value).ty;
            if matches!(pm, Some(Mode::Own | Mode::Out | Mode::Alias)) || !(ownable(self.ctx, vty.base()) || holds(module, self.ctx, vty)) {
                continue;
            }
            let exclusive = pm == Some(Mode::Mut) && result_mut;
            match flow.loans.get(&u.value) {
                // a view brings its own loans: what the result is a view of is what that is a view of
                Some(held) => found.extend(held.iter().map(|(_, l)| l.clone())),
                None => {
                    let (root, path) = flow.place(module, self.ctx, u.value);
                    found.push(Loan { root, path, exclusive });
                }
            }
        }
        found
    }

    /// How `memref.load` holds the buffer it loads: `{own}` moves it out of the slot, `{mut}` lends it
    /// exclusively, and nothing written lends it read only.
    fn load_mode(&self, op: OpId) -> Mode {
        let m = Matchers::new(self.module, self.ctx);
        if m.attr(op, "own").is_some() {
            Mode::Own
        } else if m.attr(op, "mut").is_some() {
            Mode::Mut
        } else {
            Mode::Borrow
        }
    }

    /// A memory that holds a buffer or a struct of them: a slot, or an array of them.
    fn container_of_buffers(&self, ty: TypeId) -> bool {
        matches!(self.ctx.get_type(ty.base()), Some(Type::Memref { elem, .. }) if ownable(self.ctx, elem.base()) || holds(self.module, self.ctx, *elem))
    }

    /// The text of an element index: `[1,2]` when every index is a constant, `[*]` when one is only
    /// known at run time.
    fn index_text(&self, indices: &[ValueId]) -> String {
        let m = Matchers::new(self.module, self.ctx);
        let known: Option<Vec<i64>> = indices.iter().map(|&i| m.const_int(i).and_then(|k| i64::try_from(k).ok())).collect();
        match known {
            Some(k) => format!("[{}]", k.iter().map(i64::to_string).collect::<Vec<_>>().join(",")),
            None => "[*]".to_owned(),
        }
    }

    /// The slot a `memref.load` or `memref.store` through `container[indices]` names, when it holds a
    /// buffer or a struct of them: a rank 0 memref (or a field of one), or one element of an array.
    fn slot_of(&self, container: ValueId, indices: &[ValueId]) -> Option<Slot> {
        let module = self.module;
        let Some(Type::Memref { elem, dims, .. }) = self.ctx.get_type(module.value(container).ty.base()) else { return None };
        if dims.len() != indices.len() || !(ownable(self.ctx, elem.base()) || holds(module, self.ctx, *elem)) {
            return None;
        }
        let (root, mut path) = place_of(module, self.ctx, container);
        if !indices.is_empty() {
            path.push((self.index_text(indices), false));
            path = compose_windows(path);
        }
        let local = Matchers::new(module, self.ctx)
            .defining_op(root)
            .is_some_and(|d| matches!(module.get_string(module.op(d).name), "memref.alloc" | "memref.alloca"));
        Some(Slot { root, path, elem: *elem, local })
    }

    /// The slots of a freshly allocated memory that can hold buffers: its memory and one key for each
    /// buffer in it (an array has the one key that stands for every element).
    fn container_keys(&self, r: ValueId) -> Option<(ValueId, Vec<String>)> {
        let module = self.module;
        let Some(Type::Memref { elem, dims, .. }) = self.ctx.get_type(module.value(r).ty.base()) else { return None };
        if !(ownable(self.ctx, elem.base()) || holds(module, self.ctx, *elem)) {
            return None;
        }
        let leaves = self.slot_leaves(*elem);
        let keys = if dims.is_empty() { leaves } else { leaves.iter().map(|p| join("[*]", p)).collect() };
        Some((r, keys))
    }

    /// The buffers a type held in a slot is made of, as paths from the slot.
    fn slot_leaves(&self, elem: TypeId) -> Vec<String> {
        let mut paths = Vec::new();
        leaf_paths(self.module, self.ctx, elem, "", &mut paths, 0);
        paths
    }

    /// The field an aggregate op names with its `field` attribute.
    fn field_attr(&self, op: OpId) -> Option<String> {
        field_name(self.module, self.ctx, op)
    }

    /// The field that operand `i` of `struct.make`, `union.make` or `struct.insert` is stored into.
    fn stored_field(&self, op: OpId, i: usize) -> Option<String> {
        let module = self.module;
        let data = module.op(op);
        match module.get_string(data.name) {
            "struct.make" => {
                let &(r, _) = data.results.first()?;
                fields_of(module, self.ctx, module.value(r).ty)?.1.into_iter().nth(i).map(|(n, _)| n)
            }
            _ => self.field_attr(op),
        }
    }

    /// How the value stored into `field` is held, when the op says: `own`, `borrow` or `mut` list the
    /// fields (`{borrow = ["a"]}`). With nothing written an owned value is moved in and a view stays the view.
    fn store_mode(&self, op: OpId, field: &str) -> Option<Mode> {
        let m = Matchers::new(self.module, self.ctx);
        for (key, mode) in [("own", Mode::Own), ("borrow", Mode::Borrow), ("mut", Mode::Mut)] {
            let listed = match m.attr(op, key) {
                Some(AttrValue::List(items, _)) => items.iter().any(|i| matches!(i, AttrValue::Str(s, _) if self.module.get_string(*s) == field)),
                Some(AttrValue::Str(s, _)) => self.module.get_string(*s) == field,
                _ => false,
            };
            if listed {
                return Some(mode);
            }
        }
        None
    }

    /// How `struct.unpack` holds the fields: it takes them (and the struct) unless `{borrow}` or `{mut}`
    /// asks for views and leaves the struct as it was.
    fn unpack_mode(&self, op: OpId) -> Mode {
        let m = Matchers::new(self.module, self.ctx);
        if m.attr(op, "mut").is_some() {
            Mode::Mut
        } else if m.attr(op, "borrow").is_some() {
            Mode::Borrow
        } else {
            Mode::Own
        }
    }

    /// How `struct.extract` holds the field: `{own}` moves it out, `{mut}` lends it exclusively, and
    /// nothing written lends it read only.
    fn extract_mode(&self, op: OpId) -> Option<Mode> {
        let m = Matchers::new(self.module, self.ctx);
        if m.attr(op, "own").is_some() {
            Some(Mode::Own)
        } else if m.attr(op, "mut").is_some() {
            Some(Mode::Mut)
        } else {
            Some(Mode::Borrow)
        }
    }

    /// The kinds of the buffers in the result of an aggregate op, as far as the function has shown.
    fn aggregate_flow(&self, op: OpId, flow: &mut Flow) {
        let module = self.module;
        let data = module.op(op);
        let name = module.get_string(data.name);
        match name {
            "struct.make" | "union.make" | "struct.insert" => {
                let Some(&(r, _)) = data.results.first() else { return };
                let mut leaves: Leaves = Vec::new();
                let mut held: Loans = Vec::new();
                if name == "struct.insert" {
                    // the other fields stay what they were
                    let (Some(s), Some(field)) = (data.operands.get(1), self.field_attr(op)) else { return };
                    if let Some(old) = flow.leaves.get(&s.value) {
                        leaves.extend(old.iter().filter(|(p, _)| !is_under(p, &field)).cloned());
                    }
                    if let Some(old) = flow.loans.get(&s.value) {
                        held.extend(old.iter().filter(|(p, _)| !is_under(p, &field)).cloned());
                    }
                }
                for (i, u) in data.operands.iter().enumerate() {
                    if name == "struct.insert" && i == 1 {
                        continue;
                    }
                    let Some(field) = self.stored_field(op, i) else { continue };
                    let mode = self.store_mode(op, &field);
                    if let Some(parts) = flow.leaves.get(&u.value) {
                        leaves.extend(parts.iter().map(|(p, k)| (join(&field, p), lent_as(*k, mode))));
                        if let Some(inner) = flow.loans.get(&u.value) {
                            held.extend(inner.iter().map(|(p, l)| (join(&field, p), l.clone())));
                        }
                    } else if let Some(&k) = flow.kinds.get(&u.value) {
                        // a view brings its loan along; a buffer that is only lent is borrowed from here
                        let loan = match flow.loans.get(&u.value).and_then(|l| l.first()) {
                            Some((_, l)) => Some(l.clone()),
                            None if matches!(mode, Some(Mode::Borrow | Mode::Mut)) && k == Kind::Owned || matches!(k, Kind::Borrowed | Kind::Exclusive) => {
                                let (root, path) = flow.place(module, self.ctx, u.value);
                                // asked for read only, it is read only, even of memory lent exclusively
                                let exclusive = match mode {
                                    Some(Mode::Borrow) => false,
                                    Some(Mode::Mut) => true,
                                    _ => k == Kind::Exclusive,
                                };
                                Some(Loan { root, path, exclusive })
                            }
                            None => None,
                        };
                        if let Some(l) = loan {
                            held.push((field.clone(), l));
                        }
                        leaves.push((field, lent_as(k, mode)));
                    }
                }
                if name == "union.make" {
                    leaves = collapse(&leaves).map(|k| vec![(UNION_LEAF.to_owned(), k)]).unwrap_or_default();
                }
                if name == "union.make" {
                    held = held.into_iter().map(|(_, l)| (UNION_LEAF.to_owned(), l)).collect();
                }
                if leaves.iter().any(|(_, k)| *k == Kind::Owned) {
                    flow.kind(r, Kind::Owned, PassLoc::Op(op), rep::Origin::Aggregate { op: name.to_owned() });
                }
                flow.set_leaves(r, leaves);
                flow.set_loans(r, None, held);
            }
            "struct.extract" | "union.extract" => {
                let (Some(s), Some(&(r, _)), Some(field)) = (data.operands.first(), data.results.first(), self.field_attr(op)) else { return };
                let Some(all) = flow.leaves.get(&s.value).cloned() else { return };
                let parts = if name == "union.extract" { all } else { under(&all, &field) };
                let mode = self.extract_mode(op);
                self.field_result(flow, op, s.value, r, &field, &parts, mode);
            }
            "struct.unpack" => {
                let (Some(s), Some((_, fields))) = (data.operands.first(), data.operands.first().and_then(|s| fields_of(module, self.ctx, module.value(s.value).ty))) else { return };
                let Some(all) = flow.leaves.get(&s.value).cloned() else { return };
                for (&(r, _), (field, _)) in data.results.iter().zip(&fields) {
                    let parts = under(&all, field);
                    self.field_result(flow, op, s.value, r, field, &parts, Some(self.unpack_mode(op)));
                }
            }
            _ => {}
        }
    }

    /// The kind of the value `r` read out of the field `field` of the struct `from`.
    #[allow(clippy::too_many_arguments)]
    fn field_result(&self, flow: &mut Flow, op: OpId, from: ValueId, r: ValueId, field: &str, parts: &[(String, Kind)], mode: Option<Mode>) {
        let before = parts;
        let parts: Leaves = parts.iter().map(|(p, k)| (p.clone(), lent_as(*k, mode))).collect();
        // a loan in the field goes with it; a buffer the struct owns is lent from the struct itself
        let mut held: Loans = Vec::new();
        for (rest, k) in before {
            let full = if rest.is_empty() { field.to_owned() } else { join(field, rest) };
            let inner = flow.loans.get(&from).and_then(|l| l.iter().find(|(p, _)| *p == full || *p == UNION_LEAF)).map(|(_, l)| l.clone());
            let loan = match (inner, mode) {
                (Some(l), _) => Some(l),
                (None, Some(Mode::Borrow | Mode::Mut)) if *k == Kind::Owned => {
                    let (root, mut path) = flow.place(self.module, self.ctx, from);
                    path.extend(segments(&full));
                    Some(Loan { root, path, exclusive: mode == Some(Mode::Mut) })
                }
                _ => None,
            };
            if let Some(l) = loan {
                held.push((rest.clone(), l));
            }
        }
        flow.set_loans(r, Some(from), held);
        let why = |k: Kind| match mode {
            Some(Mode::Own) => rep::Origin::Taken { from, field: field.to_owned() },
            _ => rep::Origin::Extracted { from, field: field.to_owned(), mode: k.label() },
        };
        if ownable(self.ctx, self.module.value(r).ty.base()) {
            if let Some(k) = collapse(&parts) {
                flow.kind(r, k, PassLoc::Op(op), why(k));
            }
        } else if !parts.is_empty() {
            if parts.iter().any(|(_, k)| *k == Kind::Owned) {
                flow.kind(r, Kind::Owned, PassLoc::Op(op), why(Kind::Owned));
            }
            flow.set_leaves(r, parts);
        }
    }

    /// The function a call names, when it is defined here: the path is looked up from the call, so a
    /// name in a nested module is the one of that module.
    fn callee_op(&self, op: OpId) -> Option<OpId> {
        match Matchers::new(self.module, self.ctx).attr(op, "callee")? {
            AttrValue::SymbolRef(path, _) => self.symbols.resolve_from(self.module, op, path),
            _ => None,
        }
    }

    /// The modes of the function a call names, when it has any.
    fn sig_of(&self, op: OpId) -> Option<&Sig> {
        self.callee_op(op).and_then(|f| self.sigs.get(&f))
    }

    /// What `op` does with the value at operand `index` when it takes it away; `None` for a branch
    /// argument (the target block is named).
    fn action(&self, op: OpId, index: Option<usize>) -> rep::Action {
        let module = self.module;
        let data = module.op(op);
        let Some(i) = index else {
            let target = data
                .successors
                .first()
                .map(|s| module.block(s.block).label)
                .filter(|l| l.is_valid())
                .map(|l| format!("^{}", module.get_ident(l)));
            return rep::Action::PassOn { target };
        };
        match module.get_string(data.name) {
            "memref.dealloc" => rep::Action::Free,
            "func.call" => rep::Action::GiveToParam { callee: self.callee_op(op), param: i },
            "func.return" => rep::Action::Return,
            "memref.cast" => rep::Action::Cast,
            "memref.leak" => rep::Action::Leak,
            "struct.make" | "union.make" | "struct.insert" | "struct.unpack" => rep::Action::Pack(module.get_string(data.name).to_owned()),
            "scf.for" | "affine.for" | "scf.while" | "scf.yield" | "affine.yield" | "target.yield" | "scf.condition" => {
                rep::Action::Carry(module.get_string(data.name).to_owned())
            }
            other => rep::Action::Store(other.to_owned()),
        }
    }

    fn function(&self, f: OpId, out: &mut Vec<rep::Report>) {
        let module = self.module;
        let data = module.op(f);
        let [region] = data.regions.as_slice() else { return };
        let blocks: Vec<BlockId> = module.region(*region).blocks.to_vec();
        let Some(&entry) = blocks.first() else { return };
        let sig = self.sigs.get(&f).cloned().unwrap_or_default();

        // where each value is used, for telling a view that is only read from one that is written
        let mut uses: AHashMap<ValueId, Vec<(OpId, Option<usize>)>> = AHashMap::new();
        for op in ops_under(module, f) {
            let d = module.op(op);
            for (i, u) in d.operands.iter().enumerate() {
                uses.entry(u.value).or_default().push((op, Some(i)));
            }
            for u in d.successors.iter().flat_map(|s| s.args.iter()) {
                uses.entry(u.value).or_default().push((op, None));
            }
        }

        // what each value is, and where that started
        let mut flow = Flow::default();
        for (index, (arg, ty)) in module.block(entry).args.iter().zip(self.param_types(f)).enumerate() {
            let whole = sig.params.get(index).copied().flatten();
            let paths: &[(String, Mode)] = sig.param_paths.get(index).map_or(&[], |p| p.as_slice());
            let Some(ty) = ty else { continue };
            if whole.is_none() && paths.is_empty() {
                continue;
            }
            let label = whole.or(paths.first().map(|(_, m)| *m)).map_or("", Mode::name);
            let why = rep::Origin::Param { mode: label, func: f };
            if holds(module, self.ctx, ty) {
                // a struct: the mode of each buffer in it is the most specific one that names it
                let mut found = Vec::new();
                leaf_paths(module, self.ctx, ty, "", &mut found, 0);
                let leaves: Leaves = found.into_iter().filter_map(|p| leaf_mode(paths, whole, &p).map(|m| (p, Kind::of(m)))).collect();
                let kind = if leaves.iter().any(|(_, k)| *k == Kind::Owned) {
                    Kind::Owned
                } else if leaves.iter().any(|(_, k)| *k == Kind::Borrowed) {
                    Kind::Borrowed
                } else if leaves.iter().any(|(_, k)| *k == Kind::Exclusive) {
                    Kind::Exclusive
                } else {
                    leaves.first().map_or(Kind::Alias, |(_, k)| *k)
                };
                if !leaves.is_empty() {
                    flow.kinds.insert(*arg, kind);
                    flow.origin.insert(*arg, (PassLoc::Value(*arg), why));
                    flow.leaves.insert(*arg, leaves);
                }
            } else if let Some(mode) = whole {
                flow.kinds.insert(*arg, Kind::of(mode));
                flow.origin.insert(*arg, (PassLoc::Value(*arg), why));
            }
        }
        // views a parameter holds are views of the regions it names: the callee knows what they are of. A field
        // can have regions of its own, and the views stored in memory a parameter is can have regions too.
        let entry_args = module.block(entry).args.to_vec();
        for (index, arg) in entry_args.iter().enumerate() {
            let whole: &[String] = sig.param_holds.get(index).map_or(&[], |h| h.as_slice());
            let paths: &[(String, Vec<String>)] = sig.param_holds_paths.get(index).map_or(&[], |h| h.as_slice());
            if whole.is_empty() && paths.is_empty() {
                continue;
            }
            let roots_of = |names: &[String]| -> Vec<ValueId> { sig.region_params(names).into_iter().filter_map(|j| entry_args.get(j).copied()).collect() };
            let lent = |k: Kind| matches!(k, Kind::Borrowed | Kind::Exclusive);
            let mut held: Loans = Vec::new();
            if let Some(leaves) = flow.leaves.get(arg) {
                for (p, k) in leaves.iter().filter(|(_, k)| lent(*k)) {
                    held.extend(roots_of(holds_for(whole, paths, p)).into_iter().map(|root| (p.clone(), Loan { root, path: Vec::new(), exclusive: *k == Kind::Exclusive })));
                }
            } else if let Some(&k) = flow.kinds.get(arg).filter(|k| lent(**k)) {
                let ty = module.value(*arg).ty;
                if let Some(Type::Memref { elem, dims, .. }) = self.ctx.get_type(ty.base()).filter(|_| self.container_of_buffers(ty)) {
                    // memory that holds views: what is stored in it is a view of the region
                    let _ = elem;
                    let key = if dims.is_empty() { "@" } else { "@[*]" };
                    held.extend(roots_of(whole).into_iter().map(|root| (key.to_owned(), Loan { root, path: Vec::new(), exclusive: false })));
                } else {
                    held.extend(roots_of(whole).into_iter().map(|root| (String::new(), Loan { root, path: Vec::new(), exclusive: k == Kind::Exclusive })));
                }
            }
            flow.set_loans(*arg, None, held);
        }
        let nested = ops_under(module, f);
        while flow.changed {
            flow.changed = false;
            {
                for &op in &nested {
                    let d = module.op(op);
                    // what a loop is given reaches its body and its results, and what the body yields comes round
                    for (from, to) in self.region_flow(op) {
                        if let Some(&k) = flow.kinds.get(&from) {
                            flow.kind(to, k, PassLoc::Op(op), rep::Origin::BlockArg { from, mode: k.label() });
                        }
                        if let Some(l) = flow.leaves.get(&from).cloned() {
                            flow.set_leaves(to, l);
                        }
                        if let Some(l) = flow.loans.get(&from).cloned() {
                            flow.set_loans(to, Some(from), l);
                        }
                    }
                    match module.get_string(d.name) {
                        "memref.alloc" | "memref.alloca" => {
                            if let Some(&(r, _)) = d.results.first() {
                                let heap = module.get_string(d.name) == "memref.alloc";
                                let kind = if heap { Kind::Owned } else { Kind::Stack };
                                let why = if heap { rep::Origin::Alloc } else { rep::Origin::Alloca { func: f } };
                                flow.kind(r, kind, PassLoc::Op(op), why);
                            }
                        }
                        "func.call" => {
                            let sig = self.sig_of(op);
                            for (i, &(r, _)) in d.results.iter().enumerate() {
                                let whole = sig.and_then(|s| s.results.get(i).copied().flatten());
                                let paths: &[(String, Mode)] = sig.and_then(|s| s.result_paths.get(i)).map_or(&[], |p| p.as_slice());
                                if whole.is_none() && paths.is_empty() {
                                    continue;
                                }
                                let ty = module.value(r).ty;
                                // each buffer in the result, with its mode
                                let mut modes: Vec<(String, Mode)> = Vec::new();
                                if holds(module, self.ctx, ty) {
                                    let mut found = Vec::new();
                                    leaf_paths(module, self.ctx, ty, "", &mut found, 0);
                                    modes = found.into_iter().filter_map(|p| leaf_mode(paths, whole, &p).map(|m| (p, m))).collect();
                                } else if let Some(m) = whole {
                                    modes.push((String::new(), m));
                                }
                                if modes.is_empty() {
                                    continue;
                                }
                                let kind = if modes.iter().any(|(_, m)| *m == Mode::Own) {
                                    Kind::Owned
                                } else if modes.iter().any(|(_, m)| *m == Mode::Borrow) {
                                    Kind::Borrowed
                                } else {
                                    Kind::of(modes[0].1)
                                };
                                let shown = whole.or(paths.first().map(|(_, m)| *m)).map_or("", Mode::name);
                                flow.kind(r, kind, PassLoc::Op(op), rep::Origin::CallResult { callee: self.callee_op(op), mode: shown });
                                if holds(module, self.ctx, ty) {
                                    flow.set_leaves(r, modes.iter().map(|(p, m)| (p.clone(), Kind::of(*m))).collect());
                                }
                                // a view the callee returns is taken from what it was lent
                                let mut held: Loans = Vec::new();
                                for (path, mode) in &modes {
                                    if matches!(mode, Mode::Borrow | Mode::Mut) {
                                        held.extend(self.call_loans(&flow, op, i, *mode == Mode::Mut, path).into_iter().map(|l| (path.clone(), l)));
                                    }
                                }
                                flow.set_loans(r, d.operands.first().map(|u| u.value), held);
                            }
                        }
                        // the lifetime is given up: what is left is a view that is never freed
                        "memref.leak" => {
                            if let (Some(u), Some(&(r, _))) = (d.operands.first(), d.results.first()) {
                                flow.kind(r, Kind::Leaked, PassLoc::Op(op), rep::Origin::Leaked { from: u.value });
                            }
                        }
                        // a view of one field: it can be written (unless the whole is read only) but not freed
                        "memref.field" => {
                            if let (Some(u), Some(&(r, _))) = (d.operands.first(), d.results.first()) {
                                if let Some(&k) = flow.kinds.get(&u.value) {
                                    let view = if matches!(k, Kind::Owned | Kind::Out) { Kind::Exclusive } else { k };
                                    let field = field_name(module, self.ctx, op).unwrap_or_default();
                                    flow.kind(r, view, PassLoc::Op(op), rep::Origin::Field { from: u.value, field, mode: view.label() });
                                    let (root, path) = flow.place(module, self.ctx, r);
                                    let exclusive = view == Kind::Exclusive && !self.only_read(r, &uses, 0);
                                    flow.set_loans(r, Some(u.value), vec![(String::new(), Loan { root, path, exclusive })]);
                                }
                            }
                        }
                        // a window is a view of part of the buffer: written to like the whole, freed never
                        "memref.subview" => {
                            if let (Some(u), Some(&(r, _))) = (d.operands.first(), d.results.first()) {
                                if let Some(&k) = flow.kinds.get(&u.value) {
                                    let view = if matches!(k, Kind::Owned | Kind::Out) { Kind::Exclusive } else { k };
                                    flow.kind(r, view, PassLoc::Op(op), rep::Origin::Window { from: u.value, mode: view.label() });
                                    let (root, path) = flow.place(module, self.ctx, r);
                                    let exclusive = view == Kind::Exclusive && !self.only_read(r, &uses, 0);
                                    if view != Kind::Alias {
                                        flow.set_loans(r, Some(u.value), vec![(String::new(), Loan { root, path, exclusive })]);
                                    }
                                }
                            }
                        }
                        // a buffer loaded from memory: borrowed from the slot, or moved out of it
                        "memref.load" => {
                            let operands: Vec<ValueId> = d.operands.iter().map(|u| u.value).collect();
                            let (Some(&container), Some(&(r, _))) = (operands.first(), d.results.first()) else { continue };
                            let Some(slot) = self.slot_of(container, &operands[1..]) else { continue };
                            let Some(&root_kind) = flow.kinds.get(&slot.root) else { continue };
                            if !matches!(root_kind, Kind::Owned | Kind::Stack | Kind::Borrowed | Kind::Exclusive) {
                                continue;
                            }
                            let mode = self.load_mode(op);
                            // memory that is someone else's is not emptied: what is loaded from it is a view
                            let ours = matches!(root_kind, Kind::Owned | Kind::Stack);
                            let kind = match mode {
                                Mode::Own if ours => Kind::Owned,
                                Mode::Mut if root_kind != Kind::Borrowed => Kind::Exclusive,
                                _ => Kind::Borrowed,
                            };
                            let why = rep::Origin::Slot { from: container, mode: kind.label() };
                            let rty = module.value(r).ty;
                            let exclusive = kind == Kind::Exclusive;
                            let base = slot.text();
                            let in_memory: Loans = flow.loans.get(&slot.root).cloned().unwrap_or_default();
                            let stored = |leaf: &str| -> Vec<Loan> {
                                let key = join(&base, leaf);
                                in_memory
                                    .iter()
                                    .filter(|(k, _)| k.strip_prefix('@').is_some_and(|k| keys_overlap(k, &key)))
                                    .map(|(_, l)| l.clone())
                                    .collect()
                            };
                            let paths: Vec<String> = if ownable(self.ctx, rty.base()) {
                                vec![String::new()]
                            } else if holds(module, self.ctx, rty) {
                                self.slot_leaves(rty)
                            } else {
                                continue;
                            };
                            if ownable(self.ctx, rty.base()) || kind == Kind::Owned {
                                flow.kind(r, kind, PassLoc::Op(op), why.clone());
                            }
                            if !ownable(self.ctx, rty.base()) {
                                flow.kind(r, kind, PassLoc::Op(op), why);
                                flow.set_leaves(r, paths.iter().map(|p| (p.clone(), kind)).collect());
                            }
                            // a view of the slot, and of what was stored in it if that was a view
                            let mut held: Loans = Vec::new();
                            for p in &paths {
                                if kind != Kind::Owned {
                                    held.push((p.clone(), Loan { root: slot.root, path: slot.path.iter().cloned().chain(segments(p)).collect(), exclusive }));
                                }
                                held.extend(stored(p).into_iter().map(|l| (p.clone(), l)));
                            }
                            flow.set_loans(r, Some(container), held);
                        }
                        // a view stored in memory: the memory holds its loan for as long as it lives
                        "memref.store" => {
                            let operands: Vec<ValueId> = d.operands.iter().map(|u| u.value).collect();
                            let (Some(&v), Some(&container)) = (operands.first(), operands.get(1)) else { continue };
                            let Some(slot) = self.slot_of(container, &operands[2..]) else { continue };
                            let mut brought: Loans = flow.loans.get(&v).cloned().unwrap_or_default();
                            if brought.is_empty() {
                                if let Some(&k @ (Kind::Borrowed | Kind::Exclusive)) = flow.kinds.get(&v) {
                                    let (root, path) = flow.place(module, self.ctx, v);
                                    brought.push((String::new(), Loan { root, path, exclusive: k == Kind::Exclusive }));
                                }
                            }
                            if brought.is_empty() {
                                continue;
                            }
                            let base = slot.text();
                            let mut merged = flow.loans.get(&slot.root).cloned().unwrap_or_default();
                            for (leaf, l) in brought {
                                let key = format!("@{}", join(&base, &leaf));
                                if !merged.iter().any(|(k, m)| *k == key && *m == l) {
                                    merged.push((key, l));
                                }
                            }
                            flow.set_loans(slot.root, None, merged);
                        }
                        "memref.cast" => {
                            if let (Some(u), Some(&(r, _))) = (d.operands.first(), d.results.first()) {
                                if let Some(&k) = flow.kinds.get(&u.value) {
                                    flow.kind(r, k, PassLoc::Op(op), rep::Origin::Cast { from: u.value, mode: k.label() });
                                    // the same object: what the operand holds, the result holds, and neither waits for the other
                                    let held = flow.loans.get(&u.value).cloned().unwrap_or_default();
                                    flow.set_loans(r, None, held);
                                }
                            }
                        }
                        "struct.make" | "union.make" | "struct.insert" | "struct.extract" | "union.extract" | "struct.unpack" => {
                            self.aggregate_flow(op, &mut flow);
                        }
                        _ => {}
                    }
                    for succ in &d.successors {
                        for (arg, used) in module.block(succ.block).args.iter().zip(&succ.args) {
                            if let Some(&k) = flow.kinds.get(&used.value) {
                                flow.kind(*arg, k, PassLoc::Block(succ.block), rep::Origin::BlockArg { from: used.value, mode: k.label() });
                            }
                            if let Some(l) = flow.leaves.get(&used.value).cloned() {
                                flow.set_leaves(*arg, l);
                            }
                            if let Some(l) = flow.loans.get(&used.value).cloned() {
                                flow.set_loans(*arg, Some(used.value), l);
                            }
                        }
                    }
                }
            }
        }
        let Flow { kinds, leaves, origin, loans, parent, .. } = flow;
        if let Some(text) = &self.explain {
            text.borrow_mut().push_str(&self.facts(f, &kinds, &leaves, &loans, &origin));
        }

        let mut start = State::default();
        for (arg, mode) in module.block(entry).args.iter().zip(&sig.params) {
            if kinds.get(arg) == Some(&Kind::Owned) {
                start.live.insert(*arg);
            }
            if *mode == Some(Mode::Out) {
                start.uninit.insert(*arg);
            }
        }

        for (v, held) in &loans {
            if module.block(entry).args.contains(v) && held.iter().all(|(k, _)| k.starts_with('@')) {
                start.holding.insert(*v, held.iter().map(|(_, l)| l.clone()).collect());
            }
        }
        let env = Env { checks: self, holding_at: std::cell::RefCell::new(AHashMap::new()), params: &module.block(entry).args, kinds: &kinds, leaves: &leaves, loans: &loans, origin: &origin, sig: &sig };
        let run = env.run_cfg(&blocks, &start, Some(out));
        // a block that takes an owned value must be given one on every path into it
        for &b in &blocks {
            let tail = module.block_tail(b);
            if !tail.is_valid() || !run.reached.contains(&b) {
                continue;
            }
            for succ in &module.op(tail).successors {
                for (arg, used) in module.block(succ.block).args.iter().zip(&succ.args) {
                    if kinds.get(arg) == Some(&Kind::Owned) && kinds.get(&used.value) != Some(&Kind::Owned) {
                        let mut r = report(rep::Kind::MixedOwnership { value: *arg, given: used.value }, PassLoc::Op(tail));
                        r.labels.push((rep::Role::Given { value: used.value }, PassLoc::Value(used.value)));
                        out.push(r);
                    }
                }
            }
        }
        let holding_at = env.holding_at.take();
        self.check_loans(&blocks, &kinds, &loans, &parent, &origin, &sig, &module.block(entry).args, &holding_at, out);
    }

    /// A loan lasts as long as what holds it lives. Wherever memory is used, any loan of the same
    /// memory that is still held (its holder is used later, or by this op) has to allow it: a loan
    /// that is exclusive allows nothing else, and one that is read only allows only reads.
    #[allow(clippy::too_many_arguments)]
    fn check_loans(
        &self,
        blocks: &[BlockId],
        kinds: &AHashMap<ValueId, Kind>,
        loans: &AHashMap<ValueId, Loans>,
        parent: &AHashMap<ValueId, ValueId>,
        origin: &AHashMap<ValueId, (PassLoc, rep::Origin)>,
        sig: &Sig,
        params: &[ValueId],
        holding_at: &AHashMap<OpId, AHashSet<ValueId>>,
        out: &mut Vec<rep::Report>,
    ) {
        // nothing to hold against anything, and no result that says what it is a view of
        if loans.is_empty() && sig.result_from.iter().all(Option::is_none) {
            return;
        }
        let mut same: AHashMap<&Loans, Vec<ValueId>> = AHashMap::new();
        for (holder, held) in loans {
            same.entry(held).or_default().push(*holder);
        }
        let mut by_root: AHashMap<ValueId, RootIndex> = AHashMap::new();
        for (held, mut holders) in same {
            holders.sort_by_key(|v| module_value_order(self.module, *v));
            let mut roots: Vec<ValueId> = held.iter().map(|(_, l)| l.root).collect();
            roots.sort_by_key(|v| module_value_order(self.module, *v));
            roots.dedup();
            for root in roots {
                let index = by_root.entry(root).or_default();
                let at = index.groups.len();
                index.groups.push(Group { loans: held.clone(), holders: holders.clone() });
                // where each loan of this memory begins
                for (_, l) in held.iter().filter(|(_, l)| l.root == root) {
                    match key_of(&l.path) {
                        Key::Field(f) => index.fields.entry(f).or_default().push(at),
                        Key::Span(lo, hi) => index.spans.push((lo, hi, at)),
                        Key::Whole | Key::Wild => index.wild.push(at),
                    }
                }
            }
        }
        by_root.values_mut().for_each(RootIndex::finish);
        let stored_only: AHashSet<ValueId> = loans.iter().filter(|(_, l)| l.iter().all(|(k, _)| k.starts_with('@'))).map(|(v, _)| *v).collect();
        let scan = LoanScan { c: self, kinds, loans, parent, origin, sig, params, by_root, holding_at, stored_only };
        scan.cfg(blocks, &AHashSet::new(), Some((out, true)));
    }

    /// The memory `op` uses, and how: shared (read, borrowed) or exclusive (written, moved, freed, lent mutably).
    fn accesses(&self, op: OpId, kinds: &AHashMap<ValueId, Kind>, loans: &AHashMap<ValueId, Loans>) -> Vec<Access> {
        let module = self.module;
        if self.is_unchecked(op) {
            return Vec::new();
        }
        let data = module.op(op);
        let name = module.get_string(data.name);
        let operands: Vec<ValueId> = data.operands.iter().map(|u| u.value).collect();
        let at = |index: usize, exclusive: bool, what: &'static str| -> Option<Access> {
            let value = *operands.get(index)?;
            Some(Access { value, index, place: place_with(loans, module, self.ctx, value), exclusive, what })
        };
        // through `container[indices]`: the element when the memory is an array
        let element = |container: usize, from: usize, exclusive: bool, what: &'static str| -> Option<Access> {
            let value = *operands.get(container)?;
            let mut place = place_with(loans, module, self.ctx, value);
            let indices = operands.get(from..).unwrap_or(&[]);
            if !indices.is_empty() {
                place.1.push((self.index_text(indices), false));
                place.1 = compose_windows(place.1);
            }
            Some(Access { value, index: container, place, exclusive, what })
        };
        let owned = |i: usize| operands.get(i).is_some_and(|v| kinds.get(v) == Some(&Kind::Owned));
        let mut found: Vec<Option<Access>> = Vec::new();
        match name {
            "func.call" => {
                let sig = self.sig_of(op);
                for i in 0..operands.len() {
                    // a struct with modes on its fields: exclusive if the callee takes or changes any of them
                    if let Some(paths) = sig.and_then(|s| s.param_paths.get(i)).filter(|p| !p.is_empty()) {
                        let whole = sig.and_then(|s| s.params.get(i).copied().flatten());
                        let takes = paths.iter().map(|(_, m)| *m).chain(whole).any(|m| m == Mode::Own);
                        let changes = paths.iter().map(|(_, m)| *m).chain(whole).any(|m| matches!(m, Mode::Mut | Mode::Out));
                        found.push(if takes { at(i, true, "moved") } else if changes { at(i, true, "written") } else { at(i, false, "read") });
                        continue;
                    }
                    found.push(match sig.and_then(|s| s.params.get(i).copied().flatten()) {
                        Some(Mode::Own) => at(i, true, "moved"),
                        Some(Mode::Mut | Mode::Out) => at(i, true, "written"),
                        Some(Mode::Borrow) | None => at(i, false, "read"),
                        // shared with others, and the callee promises nothing: there is nothing to hold it to
                        Some(Mode::Alias) => None,
                    });
                }
            }
            "memref.load" => found.push(match self.load_mode(op) {
                Mode::Own => element(0, 1, true, "moved"),
                Mode::Mut => element(0, 1, true, "lent mutably"),
                _ => element(0, 1, false, "read"),
            }),
            "memref.store" => {
                found.push(if owned(0) { at(0, true, "moved") } else { at(0, false, "read") });
                found.push(element(1, 2, true, "written"));
            }
            "memref.copy" => {
                found.push(at(0, false, "read"));
                found.push(at(1, true, "written"));
            }
            // freeing ends the memory; a leak and a cast keep it (the views taken before stay valid)
            "memref.dealloc" => found.push(at(0, true, "freed")),
            // a view is a loan of the part it names
            "memref.field" | "memref.subview" => {
                if let (Some(&(r, _)), Some(u)) = (data.results.first(), operands.first()) {
                    if let Some((_, l)) = loans.get(&r).and_then(|l| l.first()) {
                        let what = if l.exclusive { "lent mutably" } else { "borrowed" };
                        found.push(Some(Access { value: *u, index: 0, place: (l.root, l.path.clone()), exclusive: l.exclusive, what }));
                    }
                }
            }
            "struct.make" | "union.make" | "struct.insert" => {
                for i in 0..operands.len() {
                    if name == "struct.insert" && i == 1 {
                        found.push(if owned(1) { at(1, true, "moved") } else { None });
                        continue;
                    }
                    let Some(field) = self.stored_field(op, i) else { continue };
                    found.push(match self.store_mode(op, &field) {
                        Some(Mode::Borrow) => at(i, false, "borrowed"),
                        Some(Mode::Mut) => at(i, true, "lent mutably"),
                        Some(Mode::Own) => at(i, true, "moved"),
                        _ if owned(i) => at(i, true, "moved"),
                        _ => None,
                    });
                }
            }
            "struct.extract" | "union.extract" => {
                if let (Some(mut a), Some(field)) = (at(0, false, "borrowed"), self.field_attr(op)) {
                    if name == "struct.extract" {
                        a.place.1.extend(segments(&field));
                    }
                    match self.extract_mode(op) {
                        Some(Mode::Own) => (a.exclusive, a.what) = (true, "moved"),
                        Some(Mode::Mut) => (a.exclusive, a.what) = (true, "lent mutably"),
                        _ => {}
                    }
                    found.push(Some(a));
                }
            }
            // a buffer handed to a loop, yielded, forwarded or returned is moved out of its place
            "scf.for" | "affine.for" => {
                for i in operands.len().saturating_sub(data.results.len())..operands.len() {
                    found.push(if owned(i) { at(i, true, "moved") } else { None });
                }
            }
            "scf.while" => {
                for i in 0..operands.len() {
                    found.push(if owned(i) { at(i, true, "moved") } else { None });
                }
            }
            "scf.yield" | "affine.yield" | "target.yield" | "func.return" => {
                for i in 0..operands.len() {
                    found.push(if owned(i) { at(i, true, "moved") } else { None });
                }
            }
            "scf.condition" => {
                for i in 1..operands.len() {
                    found.push(if owned(i) { at(i, true, "moved") } else { None });
                }
            }
            "struct.unpack" => found.push(match self.unpack_mode(op) {
                Mode::Own if owned(0) => at(0, true, "moved"),
                Mode::Mut => at(0, true, "lent mutably"),
                _ => at(0, false, "read"),
            }),
            _ => {}
        }
        found.into_iter().flatten().collect()
    }
}

/// The backward scan over a function's ops for the loans that are held: which holders are still used
/// after each op, and what that op does to the memory they lent.
struct LoanScan<'a, 'b> {
    c: &'b Checks<'a>,
    kinds: &'b AHashMap<ValueId, Kind>,
    loans: &'b AHashMap<ValueId, Loans>,
    parent: &'b AHashMap<ValueId, ValueId>,
    origin: &'b AHashMap<ValueId, (PassLoc, rep::Origin)>,
    sig: &'b Sig,
    params: &'b [ValueId],
    /// For each memory, the loans held of it, so an access looks only at those that could meet it.
    by_root: AHashMap<ValueId, RootIndex>,
    /// Where each memory has been given a view, and the memory whose only loans are of that kind.
    holding_at: &'b AHashMap<OpId, AHashSet<ValueId>>,
    stored_only: AHashSet<ValueId>,
}

/// Values that hold the same loans.
struct Group {
    loans: Loans,
    /// In the order they were written.
    holders: Vec<ValueId>,
}

/// Where the first step of a path goes from its memory: a field, a span of elements, or anywhere.
enum Key {
    /// The whole memory.
    Whole,
    Field(String),
    /// The elements from `.0` to `.1` along the first dimension (an element is a span of one).
    Span(i64, i64),
    /// A union's field, or an element or window that is only known at run time.
    Wild,
}

fn key_of(path: &Path) -> Key {
    let Some((name, union)) = path.first() else { return Key::Whole };
    if *union {
        return Key::Wild;
    }
    if let Some(dims) = window_dims(name) {
        return match dims.first() {
            Some(Dim { offset: Some(Off { base: 0, k }), size: Some(n), stride: Some(t) }) if *n >= 1 && *t != 0 => {
                match (n - 1).checked_mul(*t).and_then(|d| k.checked_add(d)) {
                    Some(end) => Key::Span((*k).min(end), (*k).max(end)),
                    None => Key::Wild,
                }
            }
            _ => Key::Wild,
        };
    }
    if name.starts_with('[') {
        return match index_of(name) {
            Some(i) if !i.is_empty() => Key::Span(i[0], i[0]),
            _ => Key::Wild,
        };
    }
    Key::Field(name.clone())
}

/// The loans held of one memory, sorted by where they begin so that those an access could meet are found
/// without looking at the others. A loan that is not a field or a span of known elements is always looked at.
#[derive(Default)]
struct RootIndex {
    groups: Vec<Group>,
    fields: AHashMap<String, Vec<usize>>,
    /// `(first, last, group)` by `first`, and the largest `last` up to each.
    spans: Vec<(i64, i64, usize)>,
    reach: Vec<i64>,
    wild: Vec<usize>,
}

impl RootIndex {
    fn finish(&mut self) {
        self.spans.sort_by_key(|s| s.0);
        let mut most = i64::MIN;
        self.reach = self.spans.iter().map(|s| { most = most.max(s.1); most }).collect();
    }

    /// The groups whose loans could meet an access at `path`.
    fn near(&self, path: &Path) -> Vec<&Group> {
        let mut found: Vec<usize> = Vec::new();
        match key_of(path) {
            Key::Whole | Key::Wild => return self.groups.iter().collect(),
            Key::Field(f) => found.extend(self.fields.get(&f).into_iter().flatten().copied()),
            Key::Span(lo, hi) => {
                let upto = self.spans.partition_point(|s| s.0 <= hi);
                for i in (0..upto).rev() {
                    if self.reach[i] < lo {
                        break;
                    }
                    if self.spans[i].1 >= lo {
                        found.push(self.spans[i].2);
                    }
                }
            }
        }
        found.extend(self.wild.iter().copied());
        found.into_iter().map(|i| &self.groups[i]).collect()
    }
}

impl LoanScan<'_, '_> {
    /// What an op that has no regions does to the holders that are live: its results are defined here,
    /// and the holders it uses are live before it.
    fn transfer(&self, op: OpId, live: &mut AHashSet<ValueId>) {
        let d = self.c.module.op(op);
        for &(r, _) in &d.results {
            live.remove(&r);
        }
        // freeing memory does not read what it holds: the views in it are not kept alive by that
        let dropping = matches!(self.c.module.get_string(d.name), "memref.dealloc" | "memref.leak");
        for u in d.operands.iter().chain(d.successors.iter().flat_map(|s| s.args.iter())) {
            if self.loans.contains_key(&u.value) && !dropping {
                live.insert(u.value);
            }
        }
    }

    /// `ops` backward: `live` goes in as what is live after them and comes out as what is live before.
    /// With `found`, the conflicts are reported (last first).
    fn ops(&self, ops: &[OpId], live: &mut AHashSet<ValueId>, mut found: Option<&mut Vec<rep::Report>>) {
        for (at, &op) in ops.iter().enumerate().rev() {
            self.op(op, &ops[at + 1..], live, found.as_deref_mut());
        }
    }

    fn region_blocks(&self, op: OpId, region: usize) -> Vec<BlockId> {
        let module = self.c.module;
        module.op(op).regions.get(region).map(|r| module.region(*r).blocks.to_vec()).unwrap_or_default()
    }

    /// The blocks of a region as a graph, backward: `exit_live` is what is live after an op that ends
    /// the region by yielding. Returns what is live at the start of the first block, its arguments
    /// included. With `found`, the conflicts are reported: in program order when the flag is set, and
    /// last first (for a scan that is itself going backward) when it is not.
    fn cfg(&self, blocks: &[BlockId], exit_live: &AHashSet<ValueId>, found: Option<(&mut Vec<rep::Report>, bool)>) -> AHashSet<ValueId> {
        let module = self.c.module;
        let Some(&entry) = blocks.first() else { return AHashSet::new() };
        let inside: AHashSet<BlockId> = blocks.iter().copied().collect();
        let live_out = |b: BlockId, live_in: &AHashMap<BlockId, AHashSet<ValueId>>| -> AHashSet<ValueId> {
            let tail = module.block_tail(b);
            let mut live = AHashSet::new();
            if !tail.is_valid() {
                return live;
            }
            let d = module.op(tail);
            if d.successors.is_empty() && is_region_exit(module.get_string(d.name)) {
                live.extend(exit_live.iter().copied());
            }
            for succ in d.successors.iter().filter(|s| inside.contains(&s.block)) {
                if let Some(l) = live_in.get(&succ.block) {
                    live.extend(l.iter().copied());
                }
            }
            live
        };
        let mut live_in: AHashMap<BlockId, AHashSet<ValueId>> = AHashMap::new();
        let mut at_entry = AHashSet::new();
        // no branch goes back: a block's successors are all after it, so going from the last block to the
        // first settles every block at once, and reports on the way
        let position: AHashMap<BlockId, usize> = blocks.iter().enumerate().map(|(i, b)| (*b, i)).collect();
        let acyclic = blocks.iter().enumerate().all(|(i, &b)| {
            let tail = module.block_tail(b);
            !tail.is_valid() || module.op(tail).successors.iter().all(|s| position.get(&s.block).is_none_or(|&j| j > i))
        });
        if acyclic {
            let mut per_block: Vec<Vec<rep::Report>> = vec![Vec::new(); blocks.len()];
            for (i, &b) in blocks.iter().enumerate().rev() {
                let mut live = live_out(b, &live_in);
                let ops: Vec<OpId> = module.block_ops(b).collect();
                if found.is_some() {
                    let mut here = Vec::new();
                    self.ops(&ops, &mut live, Some(&mut here));
                    here.reverse();
                    per_block[i] = here;
                } else {
                    self.ops(&ops, &mut live, None);
                }
                if b == entry {
                    at_entry = live.clone();
                }
                for arg in &module.block(b).args {
                    live.remove(arg);
                }
                live_in.insert(b, live);
            }
            if let Some((found, forward)) = found {
                let mut all: Vec<rep::Report> = per_block.into_iter().flatten().collect();
                if !forward {
                    all.reverse();
                }
                found.extend(all);
            }
            return at_entry;
        }
        for _ in 0..64 {
            let mut changed = false;
            for &b in blocks.iter().rev() {
                let mut live = live_out(b, &live_in);
                let ops: Vec<OpId> = module.block_ops(b).collect();
                self.ops(&ops, &mut live, None);
                if b == entry {
                    at_entry = live.clone();
                }
                for arg in &module.block(b).args {
                    live.remove(arg);
                }
                if live_in.get(&b) != Some(&live) {
                    live_in.insert(b, live);
                    changed = true;
                }
            }
            if !changed {
                break;
            }
        }
        if let Some((found, forward)) = found {
            let mut all: Vec<rep::Report> = Vec::new();
            for &b in blocks {
                let ops: Vec<OpId> = module.block_ops(b).collect();
                let mut live = live_out(b, &live_in);
                let mut here: Vec<rep::Report> = Vec::new();
                self.ops(&ops, &mut live, Some(&mut here));
                here.reverse();
                all.extend(here);
            }
            if !forward {
                all.reverse();
            }
            found.extend(all);
        }
        at_entry
    }

    /// Every holder used anywhere under `op`, and every value defined there (block arguments and results).
    fn flat(&self, op: OpId) -> (AHashSet<ValueId>, AHashSet<ValueId>) {
        let module = self.c.module;
        let (mut used, mut defs) = (AHashSet::new(), AHashSet::new());
        let mut work: Vec<RegionId> = module.op(op).regions.to_vec();
        while let Some(r) = work.pop() {
            for &b in module.region(r).blocks.iter() {
                defs.extend(module.block(b).args.iter().copied());
                for o in module.block_ops(b) {
                    let d = module.op(o);
                    defs.extend(d.results.iter().map(|(v, _)| *v));
                    for u in d.operands.iter().chain(d.successors.iter().flat_map(|s| s.args.iter())) {
                        if self.loans.contains_key(&u.value) {
                            used.insert(u.value);
                        }
                    }
                    work.extend(d.regions.iter().copied());
                }
            }
        }
        (used, defs)
    }

    fn op(&self, op: OpId, later: &[OpId], live: &mut AHashSet<ValueId>, mut found: Option<&mut Vec<rep::Report>>) {
        let module = self.c.module;
        if let Some(found) = found.as_deref_mut() {
            self.check(op, later, live, found);
        }
        let data = module.op(op);
        match module.get_string(data.name) {
            // A body runs again, so what it uses of the holders from outside is live all through it. Nothing
            // in the body defines such a holder, so those are the holders it uses at all; a carried value
            // keeps what it came from alive for as long as it lives. That is the whole fixpoint, so the
            // body is scanned once.
            "scf.for" | "affine.for" => {
                let blocks = self.region_blocks(op, 0);
                if blocks.is_empty() {
                    self.transfer(op, live);
                    return;
                }
                let pairs = self.c.region_flow(op);
                let yielded: AHashSet<ValueId> = self.c.exit_operands(op, 0).into_iter().flatten().collect();
                let args: Vec<ValueId> = module.block(blocks[0]).args.to_vec();
                let after = live.clone();
                let (used, defs) = self.flat(op);
                let carriers: AHashSet<ValueId> = args.iter().filter(|a| used.contains(a)).copied().collect();
                let mut exit = after.clone();
                exit.extend(used.iter().filter(|v| !defs.contains(v)).copied());
                for (f, t) in &pairs {
                    if yielded.contains(f) && (after.contains(t) || carriers.contains(t)) {
                        exit.insert(*f);
                    }
                }
                let head = self.cfg(&blocks, &exit, found.as_deref_mut().map(|f| (f, false)));
                let mut before = after.clone();
                before.extend(head.iter().filter(|v| !args.contains(v)).copied());
                // what the loop is given stays live while the carrier made from it does
                for (f, t) in &pairs {
                    if data.operands.iter().any(|u| u.value == *f) && (after.contains(t) || head.contains(t)) {
                        before.insert(*f);
                    }
                }
                *live = before;
                self.transfer(op, live);
            }
            "scf.while" => {
                let (before, after) = (self.region_blocks(op, 0), self.region_blocks(op, 1));
                if before.is_empty() || after.is_empty() {
                    self.transfer(op, live);
                    return;
                }
                let pairs = self.c.region_flow(op);
                let cond: AHashSet<ValueId> = self.c.exit_operands(op, 0).into_iter().flatten().collect();
                let yielded: AHashSet<ValueId> = self.c.exit_operands(op, 1).into_iter().flatten().collect();
                let (bargs, aargs): (Vec<ValueId>, Vec<ValueId>) = (module.block(before[0]).args.to_vec(), module.block(after[0]).args.to_vec());
                let exit = live.clone();
                let (used, defs) = self.flat(op);
                // live through both blocks: after the loop, or used in it from outside
                let mut through = exit.clone();
                through.extend(used.iter().filter(|v| !defs.contains(v)).copied());
                let mut a_out = through.clone();
                for (y, t) in &pairs {
                    if yielded.contains(y) && bargs.contains(t) && used.contains(t) {
                        a_out.insert(*y);
                    }
                }
                let mut b_out = through;
                for (f, t) in &pairs {
                    if cond.contains(f) && ((aargs.contains(t) && used.contains(t)) || exit.contains(t)) {
                        b_out.insert(*f);
                    }
                }
                // reported back to front: the body, then the condition
                self.cfg(&after, &a_out, found.as_deref_mut().map(|f| (f, false)));
                let head = self.cfg(&before, &b_out, found.as_deref_mut().map(|f| (f, false)));
                let mut b = exit;
                b.extend(head.iter().filter(|v| !bargs.contains(v)).copied());
                for (f, t) in &pairs {
                    if data.operands.iter().any(|u| u.value == *f) && head.contains(t) {
                        b.insert(*f);
                    }
                }
                *live = b;
                self.transfer(op, live);
            }
            "target.if" => {
                let after = live.clone();
                let mut all = after.clone();
                for region in 0..data.regions.len() {
                    let blocks = self.region_blocks(op, region);
                    let l = self.cfg(&blocks, &after, found.as_deref_mut().map(|f| (f, false)));
                    all.extend(l);
                }
                *live = all;
                self.transfer(op, live);
            }
            _ => self.transfer(op, live),
        }
    }

    /// Whether the callee of `op` says that its parameter `holder` is passed as holds views of the region the
    /// parameter `other` is, or the other way round.
    fn declared_between(&self, op: OpId, holder: ValueId, other: usize) -> bool {
        let c = self.c;
        let Some(sig) = c.sig_of(op) else { return false };
        let holds = |a: usize, b: usize| {
            sig.param_region.get(b).cloned().flatten().is_some_and(|r| sig.holds_any(a).contains(&r))
        };
        c.module.op(op).operands.iter().enumerate().any(|(i, u)| u.value == holder && (holds(i, other) || holds(other, i)))
    }

    /// Whether `op`, a call, takes `holder` as a parameter that holds a region which another parameter
    /// lets the callee change or take.
    fn region_changed_for(&self, op: OpId, holder: ValueId) -> bool {
        let c = self.c;
        let Some(sig) = c.sig_of(op) else { return false };
        let operands = &c.module.op(op).operands;
        operands.iter().enumerate().any(|(i, u)| {
            u.value == holder && {
                let holds = sig.holds_any(i);
                sig.param_region.iter().enumerate().any(|(j, r)| {
                    r.as_ref().is_some_and(|r| holds.contains(r)) && matches!(sig.params.get(j).copied().flatten(), Some(Mode::Mut | Mode::Own | Mode::Out))
                })
            }
        })
    }

    /// What `op` does against the loans that are held at it (`live` is what is live after it).
    fn check(&self, op: OpId, later: &[OpId], live: &AHashSet<ValueId>, found: &mut Vec<rep::Report>) {
        let (c, kinds, loans, parent, origin) = (self.c, self.kinds, self.loans, self.parent, self.origin);
        let module = c.module;
        let d = module.op(op);
        if module.get_string(d.name) == "func.return" {
            for (index, u) in d.operands.iter().enumerate() {
                let bad = loans.get(&u.value).into_iter().flatten().find_map(|(_, l)| match kinds.get(&l.root) {
                    Some(Kind::Owned) => Some((l.root, "it is owned by this function, which frees it or gives it away before it returns")),
                    Some(Kind::Stack) => Some((l.root, "it is a stack slot, freed with the frame when the function returns")),
                    _ => None,
                });
                // a result that names the parameters it is a view of is a view of those: each field of it of its own
                let other = (|| {
                    let named = |from: &Vec<usize>| {
                        let n: Vec<String> = from.iter().map(|i| (i + 1).to_string()).collect();
                        format!("parameter {}", n.join(" and "))
                    };
                    for (leaf, l) in loans.get(&u.value).into_iter().flatten() {
                        let Some(from) = self.sig.result_sources(index, leaf) else { continue };
                        if let Some(at) = self.params.iter().position(|p| *p == l.root) {
                            if !from.contains(&at) {
                                return Some((l.root, named(&from)));
                            }
                        }
                    }
                    // a parameter returned as it is
                    let from = self.sig.result_sources(index, "")?;
                    let lent = matches!(kinds.get(&u.value), Some(Kind::Borrowed | Kind::Exclusive | Kind::Alias));
                    let at = self.params.iter().position(|p| *p == u.value).filter(|_| lent)?;
                    (!from.contains(&at)).then(|| (u.value, named(&from)))
                })();
                if let Some((root, from)) = other {
                    let mut r = report(rep::Kind::ReturnsOtherView { value: u.value, root, from }, PassLoc::Operand { op, index });
                    if let Some((l, o)) = origin.get(&u.value) {
                        r.labels.push((rep::Role::Origin { value: u.value, origin: o.clone() }, *l));
                    }
                    found.push(r);
                }
                if let Some((root, why)) = bad {
                    let mut r = report(rep::Kind::ReturnsLocalView { value: u.value, root, why }, PassLoc::Operand { op, index });
                    if let Some((l, o)) = origin.get(&u.value) {
                        r.labels.push((rep::Role::Origin { value: u.value, origin: o.clone() }, *l));
                    }
                    if let Some((l, o)) = origin.get(&root) {
                        r.labels.push((rep::Role::Origin { value: root, origin: o.clone() }, *l));
                    }
                    found.push(r);
                }
            }
        }
        let accesses = c.accesses(op, kinds, loans);
        if accesses.is_empty() {
            return;
        }
        let is_call = module.get_string(d.name) == "func.call";
        for acc in accesses {
            let own = loans.get(&acc.value);
            // The holders of a loan of this memory: the loans of a group either clash with the access
            // or not, whichever of its values it is; then the first one that is still held and is not
            // the access itself, or what it is used through, stands for the group.
            let hit = self
                .by_root
                .get(&acc.place.0)
                .map(|index| index.near(&acc.place.1))
                .into_iter()
                .flatten()
                .filter_map(|g| {
                    let clashing: Vec<&Loan> = g
                        .loans
                        .iter()
                        .map(|(_, l)| l)
                        .filter(|l| l.root == acc.place.0 && paths_overlap(&l.path, &acc.place.1) && (l.exclusive || acc.exclusive))
                        .collect();
                    let first = clashing.first()?;
                    // the value accessed holds these loans itself: what holds them with it is the same party,
                    // unless it was made from the value, which it then must be done with
                    let same = own.is_some_and(|o| clashing.iter().all(|l| o.iter().any(|(_, m)| m == *l)));
                    let exclusive = first.exclusive;
                    let holder = g.holders.iter().copied().find(|&h| {
                        if !(live.contains(&h) || d.operands.iter().any(|u| u.value == h)) || d.results.iter().any(|(r, _)| *r == h) {
                            return false;
                        }
                        // made from the value that is accessed: it is a reborrow, and the value waits for it
                        let derived = {
                            let mut up = parent.get(&h).copied();
                            let mut found = false;
                            for _ in 0..16 {
                                match up {
                                    Some(p) if p == acc.value => {
                                        found = true;
                                        break;
                                    }
                                    Some(p) => up = parent.get(&p).copied(),
                                    None => break,
                                }
                            }
                            found
                        };
                        if same && !derived {
                            return false;
                        }
                        // memory holds a loan only once a view was put in it
                        if self.stored_only.contains(&h) && !self.holding_at.get(&op).is_some_and(|s| s.contains(&h)) {
                            return false;
                        }
                        // an operand of the call is looked at by the call itself; unless it holds a region the call
                        // lets the callee change, and is used after: its views are not what they were
                        let invalidated = is_call && live.contains(&h) && self.region_changed_for(op, h);
                        // an operand that holds a loan of what the call also uses is a conflict like any other, unless the
                        // callee says that the one holds views of the other
                        let known = is_call && self.declared_between(op, h, acc.index);
                        if h == acc.value || (known && !invalidated) {
                            return false;
                        }
                        // taken from what it is used through: not another party
                        let mut up = parent.get(&acc.value).copied();
                        for _ in 0..16 {
                            match up {
                                Some(p) if p == h => return false,
                                Some(p) => up = parent.get(&p).copied(),
                                None => break,
                            }
                        }
                        true
                    })?;
                    Some((holder, exclusive))
                })
                .min_by_key(|(h, _)| module_value_order(module, *h));
            if let Some((holder, exclusive)) = hit {
                let loc = PassLoc::Operand { op, index: acc.index };
                let mut r = report(rep::Kind::LoanConflict { value: acc.value, holder, exclusive, access: acc.what }, loc);
                match origin.get(&holder) {
                    Some((l, why)) => r.labels.push((rep::Role::Origin { value: holder, origin: why.clone() }, *l)),
                    None => r.labels.push((rep::Role::Origin { value: holder, origin: rep::Origin::Holds }, PassLoc::Value(holder))),
                }
                let after = later.iter().find_map(|&o| {
                    module.op(o).operands.iter().position(|u| u.value == holder).map(|index| PassLoc::Operand { op: o, index })
                });
                if let Some(l) = after {
                    r.labels.push((rep::Role::StillUsed { value: holder }, l));
                }
                found.push(r);
            }
        }
    }
}

/// Where a value was written: the order the holders of a loan are looked at in.
fn module_value_order(module: &Module, v: ValueId) -> crate::parser::ir::loc::TokenSpanIndex {
    module.value(v).name_span
}

/// A use of memory: through which operand, of which part of which root.
struct Access {
    value: ValueId,
    index: usize,
    place: (ValueId, Path),
    exclusive: bool,
    what: &'static str,
}

/// What running the blocks of a region found.
struct CfgRun {
    /// The blocks something reached.
    reached: AHashSet<BlockId>,
    /// The blocks that end the region (no successor), with the state there.
    exits: Vec<(BlockId, State)>,
}

/// Whether an op ends a region by handing control and values to the op that owns it.
fn is_region_exit(name: &str) -> bool {
    matches!(name, "scf.yield" | "affine.yield" | "target.yield" | "scf.condition")
}

struct Env<'a, 'b> {
    checks: &'b Checks<'a>,
    /// For each op that is run, the memory that may already hold a stored view before it (the last pass wins).
    holding_at: std::cell::RefCell<AHashMap<OpId, AHashSet<ValueId>>>,
    /// The function's own parameters.
    params: &'b [ValueId],
    kinds: &'b AHashMap<ValueId, Kind>,
    leaves: &'b AHashMap<ValueId, Leaves>,
    loans: &'b AHashMap<ValueId, Loans>,
    origin: &'b AHashMap<ValueId, (PassLoc, rep::Origin)>,
    sig: &'b Sig,
}

impl Env<'_, '_> {
    /// `r` with the place where `v` started.
    fn with_origin(&self, v: ValueId, mut r: rep::Report) -> rep::Report {
        if let Some((at, origin)) = self.origin.get(&v) {
            r.labels.push((rep::Role::Origin { value: v, origin: origin.clone() }, *at));
        }
        r
    }

    /// What `op` does to the state; what it does wrong goes to `out`.
    fn step(&self, op: OpId, st: &mut State, out: &mut Vec<rep::Report>) {
        let c = self.checks;
        if st.holding.is_empty() {
            self.holding_at.borrow_mut().remove(&op);
        } else {
            self.holding_at.borrow_mut().insert(op, st.holding.keys().copied().collect());
        }
        let module = c.module;
        let data = module.op(op);
        let operands: Vec<ValueId> = data.operands.iter().map(|u| u.value).collect();
        let name = module.get_string(data.name);

        if matches!(name, "scf.for" | "affine.for" | "scf.while" | "target.if") {
            self.region_op(op, st, out);
            for &(r, _) in &data.results {
                if self.kinds.get(&r) == Some(&Kind::Owned) {
                    st.live.insert(r);
                }
            }
            return;
        }

        let mut roles: Vec<Role> = vec![Role::Touch; operands.len()];
        let set = |roles: &mut Vec<Role>, i: usize, r: Role| {
            if let Some(slot) = roles.get_mut(i) {
                *slot = r;
            }
        };
        match name {
            "func.call" => {
                let sig = c.sig_of(op);
                let mut exclusive: Vec<(usize, ValueId)> = Vec::new();
                for (i, &v) in operands.iter().enumerate() {
                    // a struct whose fields have modes of their own is looked at field by field below
                    if sig.and_then(|s| s.param_paths.get(i)).is_some_and(|p| !p.is_empty()) {
                        roles[i] = Role::Touch;
                        continue;
                    }
                    let role = match sig.and_then(|s| s.params.get(i).copied().flatten()) {
                        Some(Mode::Own) => {
                            exclusive.push((i, v));
                            Role::Consume
                        }
                        Some(Mode::Mut) => {
                            exclusive.push((i, v));
                            Role::Update
                        }
                        Some(Mode::Out) => {
                            exclusive.push((i, v));
                            Role::Write
                        }
                        Some(Mode::Borrow) | None => Role::Read,
                        Some(Mode::Alias) => Role::Touch,
                    };
                    roles[i] = role;
                }
                let callee = c.callee_op(op);
                // two arguments that are the same memory, one of them exclusive: the other cannot be
                // reached through the exclusive one. Views of different fields of a struct are not.
                let is_alias = |i: usize| sig.and_then(|s| s.params.get(i).copied().flatten()) == Some(Mode::Alias);
                for i in 1..operands.len() {
                    if c.is_unchecked(op) {
                        break;
                    }
                    for first in 0..i {
                        if is_alias(i) || is_alias(first) {
                            continue;
                        }
                        let exclusive_pair = exclusive.iter().any(|(k, _)| *k == i || *k == first);
                        // the callee says the one holds views of the other: it knows
                        let declared = sig.is_some_and(|s| {
                            let holds = |a: usize, b: usize| {
                                s.param_region.get(b).cloned().flatten().is_some_and(|r| s.holds_any(a).contains(&r))
                            };
                            holds(i, first) || holds(first, i)
                        });
                        if exclusive_pair && !declared && self.reaches_alike(operands[first], operands[i]) {
                            let mut r = report(rep::Kind::AliasInCall { value: operands[i], callee }, PassLoc::Operand { op, index: i });
                            r.labels.push((rep::Role::FirstUse { value: operands[first] }, PassLoc::Operand { op, index: first }));
                            out.push(r);
                            break;
                        }
                    }
                }
            }
            "memref.dealloc" => set(&mut roles, 0, Role::Free),
            // its lifetime is given up: a consume, like a free
            "memref.leak" => set(&mut roles, 0, Role::Consume),
            "memref.cast" => set(
                &mut roles,
                0,
                if self.kinds.get(operands.first().unwrap_or(&ValueId::INVALID)) == Some(&Kind::Owned) { Role::Consume } else { Role::Touch },
            ),
            "memref.load" => set(&mut roles, 0, Role::Read),
            "memref.store" => {
                // an owned buffer moves in; a view of memory that is lent stays a view, held by the memory
                let view = operands.first().is_some_and(|v| matches!(self.kinds.get(v), Some(Kind::Borrowed | Kind::Exclusive)));
                set(&mut roles, 0, if view { Role::Touch } else { Role::Consume });
                set(&mut roles, 1, Role::Write);
            }
            "memref.copy" => {
                set(&mut roles, 0, Role::Read);
                set(&mut roles, 1, Role::Write);
            }
            "ptr.store" => set(&mut roles, 0, Role::Consume),
            // what a region yields leaves it: the value that receives it owns it
            "scf.yield" | "affine.yield" | "target.yield" => roles.iter_mut().for_each(|r| *r = Role::Pass),
            "scf.condition" => roles.iter_mut().skip(1).for_each(|r| *r = Role::Pass),
            // an owned value is moved into the aggregate unless the op lends it
            "struct.make" | "union.make" | "struct.insert" => {
                for (i, &v) in operands.iter().enumerate() {
                    if name == "struct.insert" && i == 1 {
                        continue;
                    }
                    let Some(field) = c.stored_field(op, i) else { continue };
                    let owned = self.kinds.get(&v) == Some(&Kind::Owned);
                    roles[i] = match c.store_mode(op, &field) {
                        Some(Mode::Borrow) => Role::Read,
                        Some(Mode::Mut) => Role::Update,
                        Some(Mode::Own) => Role::Consume,
                        _ if owned => Role::Consume,
                        _ => Role::Touch,
                    };
                }
            }
            "struct.unpack" => {
                let owned = operands.first().is_some_and(|v| self.kinds.get(v) == Some(&Kind::Owned));
                let takes = c.unpack_mode(op) == Mode::Own;
                set(&mut roles, 0, if owned && takes { Role::Consume } else if takes { Role::Touch } else { Role::Read });
            }
            "func.return" => {
                for (i, _) in operands.iter().enumerate() {
                    let own = self.sig.results.get(i).copied().flatten() == Some(Mode::Own);
                    let by_field = self.sig.result_paths.get(i).is_some_and(|p| !p.is_empty());
                    roles[i] = if by_field {
                        Role::Escape
                    } else if own {
                        Role::Consume
                    } else {
                        Role::Escape
                    };
                }
            }
            _ => {}
        }
        // one buffer put in twice, with a way to change it among them: the struct would hold two ways in
        if matches!(name, "struct.make" | "union.make" | "struct.insert") && !c.is_unchecked(op) {
            let changes = |k: usize| matches!(roles[k], Role::Update | Role::Consume | Role::Write);
            'pairs: for i in 1..operands.len() {
                for first in 0..i {
                    if (changes(i) || changes(first)) && places_overlap(module, c.ctx, operands[first], operands[i]) {
                        let mut r = report(rep::Kind::AliasInAggregate { value: operands[i], op: name.to_owned() }, PassLoc::Operand { op, index: i });
                        r.labels.push((rep::Role::FirstUse { value: operands[first] }, PassLoc::Operand { op, index: first }));
                        out.push(r);
                        break 'pairs;
                    }
                }
            }
        }
        // a branch passes a value on: it is consumed
        let branch_args: Vec<ValueId> = data
            .successors
            .iter()
            .flat_map(|s| s.args.iter().map(|a| a.value))
            .collect();

        for (i, (&v, &role)) in operands.iter().zip(&roles).enumerate() {
            self.apply(op, Some(i), v, role, st, out);
        }
        for v in branch_args {
            self.apply(op, None, v, Role::Pass, st, out);
        }
        match name {
            _ if c.is_unchecked(op) => {}
            "struct.extract" | "union.extract" => self.extract_effects(op, st, out),
            "struct.insert" => self.insert_effects(op, st, out),
            "memref.store" => self.store_effects(op, st, out),
            "memref.load" => self.load_effects(op, st, out),
            "func.call" | "memref.copy" => {
                self.call_effects(op, st);
                self.call_paths(op, st, out);
            }
            "func.return" => self.return_paths(op, st, out),
            _ => {}
        }
        if name == "func.call" && !c.is_unchecked(op) {
            self.call_regions(op, st, out);
        }
        for &(r, _) in &data.results {
            if self.kinds.get(&r) == Some(&Kind::Owned) {
                st.live.insert(r);
            }
            // memory that can hold buffers is allocated holding none
            if matches!(name, "memref.alloc" | "memref.alloca") {
                if let Some((root, keys)) = c.container_keys(r) {
                    for key in keys {
                        st.maybe_empty.insert((root, key));
                    }
                }
            }
        }
        if name == "struct.insert" {
            // a field that was taken out and is put back: only what is still in the struct counts
            for &(r, _) in &data.results {
                self.settle(r, st);
            }
        }
        if name == "func.return" {
            let mut uninit: Vec<ValueId> = st.uninit.iter().copied().collect();
            uninit.sort_by_key(|v| c.module.value(*v).name_span);
            for v in uninit {
                out.push(self.with_origin(v, report(rep::Kind::OutNotInitialized { value: v }, PassLoc::Op(op))));
            }
            if c.leaks {
                // memory on this frame goes with it, and so does what it owns
                let mut stacked: Vec<(ValueId, String)> = st
                    .slots
                    .keys()
                    .filter(|k| !st.opaque.contains(&k.0) && self.kinds.get(&k.0) == Some(&Kind::Stack))
                    .cloned()
                    .collect();
                stacked.sort_by(|a, b| c.module.value(a.0).name_span.cmp(&c.module.value(b.0).name_span).then(a.1.cmp(&b.1)));
                for (root, key) in stacked {
                    let kind = rep::Kind::SlotStillOwns { value: root, place: place_text(&key), how: "gone with its frame" };
                    out.push(self.with_origin(root, report(kind, PassLoc::Op(op))));
                }
                let mut live: Vec<ValueId> = st.live.iter().copied().collect();
                live.sort_by_key(|v| c.module.value(*v).name_span);
                for v in live {
                    out.push(self.with_origin(v, report(rep::Kind::OwnershipLeak { value: v }, PassLoc::Op(op))));
                }
            }
        }
    }

    /// The values defined in a region: its block arguments and the results of every op in it.
    fn defs_in(&self, region: RegionId) -> AHashSet<ValueId> {
        let module = self.checks.module;
        let mut found = AHashSet::new();
        let mut work = vec![region];
        while let Some(r) = work.pop() {
            for &b in module.region(r).blocks.iter() {
                found.extend(module.block(b).args.iter().copied());
                for op in module.block_ops(b) {
                    let d = module.op(op);
                    found.extend(d.results.iter().map(|(v, _)| *v));
                    work.extend(d.regions.iter().copied());
                }
            }
        }
        found
    }

    /// `st` without what was defined in a region: those values are gone when it ends or starts again.
    fn forget(&self, st: &mut State, inner: &AHashSet<ValueId>) {
        st.moved.retain(|v, _| !inner.contains(v));
        st.live.retain(|v| !inner.contains(v));
        st.uninit.retain(|v| !inner.contains(v));
        st.taken.retain(|k, _| !inner.contains(&k.0));
        st.slots.retain(|k, _| !inner.contains(&k.0));
        st.maybe_empty.retain(|k| !inner.contains(&k.0));
        st.viewed.retain(|k| !inner.contains(&k.0));
        st.holding.retain(|v, _| !inner.contains(v));
        st.opaque.retain(|v| !inner.contains(v));
    }

    /// The state at the start of a pass through a region: its own values are new, and the arguments it
    /// is given own what they were given.
    fn fresh(&self, st: &mut State, inner: &AHashSet<ValueId>, args: &[ValueId]) {
        self.forget(st, inner);
        for a in args {
            if self.kinds.get(a) == Some(&Kind::Owned) {
                st.live.insert(*a);
            }
        }
    }

    /// What a region owned and did not yield, move or free is leaked when it ends.
    fn leak_inner(&self, b: BlockId, inner: &AHashSet<ValueId>, st: &State, out: &mut Vec<rep::Report>) {
        let c = self.checks;
        if !c.leaks {
            return;
        }
        let tail = c.module.block_tail(b);
        let mut live: Vec<ValueId> = st.live.iter().copied().filter(|v| inner.contains(v)).collect();
        live.sort_by_key(|v| c.module.value(*v).name_span);
        for v in live {
            out.push(self.with_origin(v, report(rep::Kind::OwnershipLeak { value: v }, PassLoc::Op(tail))));
        }
    }

    /// The blocks of a region of `op`.
    fn region_blocks(&self, op: OpId, region: usize) -> Vec<BlockId> {
        let module = self.checks.module;
        module.op(op).regions.get(region).map(|r| module.region(*r).blocks.to_vec()).unwrap_or_default()
    }

    /// The blocks run from `start`: every block is followed to a fixpoint, so a branch back or round a
    /// diamond joins what its paths did. What is wrong goes to `out`, once, from the states that settled.
    fn run_cfg(&self, blocks: &[BlockId], start: &State, out: Option<&mut Vec<rep::Report>>) -> CfgRun {
        let module = self.checks.module;
        let Some(&entry) = blocks.first() else { return CfgRun { reached: AHashSet::new(), exits: Vec::new() } };
        let inside: AHashSet<BlockId> = blocks.iter().copied().collect();
        let mut preds: AHashMap<BlockId, Vec<BlockId>> = AHashMap::new();
        for &b in blocks {
            let tail = module.block_tail(b);
            if tail.is_valid() {
                for succ in &module.op(tail).successors {
                    if inside.contains(&succ.block) {
                        preds.entry(succ.block).or_default().push(b);
                    }
                }
            }
        }
        // no branch goes back: every block is reached after the blocks before it, so one pass settles
        // the states and reports, and a loop body nested in loops costs what it does once
        let position: AHashMap<BlockId, usize> = blocks.iter().enumerate().map(|(i, b)| (*b, i)).collect();
        let acyclic = blocks.iter().enumerate().all(|(i, b)| preds.get(b).into_iter().flatten().all(|p| position[p] < i));
        if acyclic {
            let mut outs: AHashMap<BlockId, State> = AHashMap::new();
            let mut reached: AHashSet<BlockId> = AHashSet::new();
            let mut exits = Vec::new();
            let mut sink = Vec::new();
            let out = out.unwrap_or(&mut sink);
            for &b in blocks {
                let mut state = if b == entry { start.clone() } else { State::default() };
                let mut here = b == entry;
                for p in preds.get(&b).into_iter().flatten() {
                    if let Some(o) = outs.get(p) {
                        state.join(o);
                        here = true;
                    }
                }
                if !here {
                    continue;
                }
                reached.insert(b);
                for arg in &module.block(b).args {
                    if self.kinds.get(arg) == Some(&Kind::Owned) {
                        state.live.insert(*arg);
                    }
                }
                for op in module.block_ops(b) {
                    self.step(op, &mut state, out);
                }
                let tail = module.block_tail(b);
                if tail.is_valid() && module.op(tail).successors.is_empty() {
                    exits.push((b, state.clone()));
                }
                outs.insert(b, state);
            }
            return CfgRun { reached, exits };
        }
        let mut outs: AHashMap<BlockId, State> = AHashMap::new();
        let mut ins: AHashMap<BlockId, State> = AHashMap::new();
        let mut changed = true;
        let mut rounds = 0;
        while changed && rounds < 64 {
            changed = false;
            rounds += 1;
            for &b in blocks {
                let mut state = if b == entry { start.clone() } else { State::default() };
                let mut reached = b == entry;
                for p in preds.get(&b).into_iter().flatten() {
                    if let Some(o) = outs.get(p) {
                        state.join(o);
                        reached = true;
                    }
                }
                if !reached {
                    continue;
                }
                for arg in &module.block(b).args {
                    if self.kinds.get(arg) == Some(&Kind::Owned) {
                        state.live.insert(*arg);
                    }
                }
                ins.insert(b, state.clone());
                let mut scratch = Vec::new();
                for op in module.block_ops(b) {
                    self.step(op, &mut state, &mut scratch);
                }
                if outs.get(&b) != Some(&state) {
                    outs.insert(b, state);
                    changed = true;
                }
            }
        }
        // report once, with the states that settled
        let reached: AHashSet<BlockId> = ins.keys().copied().collect();
        let mut exits = Vec::new();
        let mut sink = Vec::new();
        let out = out.unwrap_or(&mut sink);
        for &b in blocks {
            let Some(mut state) = ins.remove(&b) else { continue };
            for op in module.block_ops(b) {
                self.step(op, &mut state, out);
            }
            let tail = module.block_tail(b);
            if tail.is_valid() && module.op(tail).successors.is_empty() {
                exits.push((b, state));
            }
        }
        CfgRun { reached, exits }
    }

    /// One pass through the blocks of a region, from `from` with the region's own values new: the states
    /// where a yield or a condition leaves it (a return or a trap leaves the function, not the region).
    fn region_pass(&self, blocks: &[BlockId], inner: &AHashSet<ValueId>, from: &State, mut out: Option<&mut Vec<rep::Report>>) -> Vec<(BlockId, State)> {
        let module = self.checks.module;
        let Some(&entry) = blocks.first() else { return Vec::new() };
        let mut s = from.clone();
        self.fresh(&mut s, inner, &module.block(entry).args.to_vec());
        let run = self.run_cfg(blocks, &s, out.as_deref_mut());
        let mut exits = Vec::new();
        for (b, state) in run.exits {
            if !is_region_exit(module.get_string(module.op(module.block_tail(b)).name)) {
                continue;
            }
            if let Some(out) = out.as_deref_mut() {
                self.leak_inner(b, inner, &state, out);
            }
            exits.push((b, state));
        }
        exits
    }

    /// A structured op: its regions run from the state before it. A loop's body runs again and again,
    /// so what it moved the first time is moved the second; what it allocated must be gone by its end.
    fn region_op(&self, op: OpId, st: &mut State, out: &mut Vec<rep::Report>) {
        let c = self.checks;
        let module = c.module;
        let data = module.op(op);
        let name = module.get_string(data.name);

        // bounds are read; a value a loop carries is handed to it
        let carried_from = match name {
            "scf.for" | "affine.for" => data.operands.len().saturating_sub(data.results.len()),
            "scf.while" => 0,
            _ => data.operands.len(),
        };
        for (i, u) in data.operands.iter().enumerate() {
            let role = if i >= carried_from { Role::Pass } else { Role::Touch };
            self.apply(op, Some(i), u.value, role, st, out);
        }
        let region_values = |i: usize| data.regions.get(i).map(|r| self.defs_in(*r)).unwrap_or_default();
        // the states where the passes ended, joined
        let joined = |states: Vec<State>| -> Option<State> {
            let mut it = states.into_iter();
            let mut first = it.next()?;
            for s in it {
                first.join(&s);
            }
            Some(first)
        };

        match name {
            "scf.for" | "affine.for" => {
                let blocks = self.region_blocks(op, 0);
                if blocks.is_empty() {
                    return;
                }
                let inner = region_values(0);
                let entry = st.clone();
                let mut head = entry.clone();
                // a pass from a head that does not change it is the settled pass: it reports
                let mut ends: Vec<State> = Vec::new();
                for round in 0..16 {
                    let mut found = Vec::new();
                    let mut next = head.clone();
                    ends.clear();
                    for (_, mut s) in self.region_pass(&blocks, &inner, &head, Some(&mut found)) {
                        self.forget(&mut s, &inner);
                        next.join(&s);
                        ends.push(s);
                    }
                    if next == head || round == 15 {
                        out.extend(found);
                        break;
                    }
                    head = next;
                }
                *st = entry;
                for s in &ends {
                    st.join(s);
                }
            }
            "scf.while" => {
                let (before, after) = (self.region_blocks(op, 0), self.region_blocks(op, 1));
                if before.is_empty() || after.is_empty() {
                    return;
                }
                let (ib, ia) = (region_values(0), region_values(1));
                let all: AHashSet<ValueId> = ib.union(&ia).copied().collect();
                // one pass: the condition block, then (if it goes on) the body; where it stops, and where it comes round
                let pass = |from: &State, mut out: Option<&mut Vec<rep::Report>>| -> (Vec<State>, Vec<State>) {
                    let mut stops = Vec::new();
                    let mut back = Vec::new();
                    for (_, cond) in self.region_pass(&before, &ib, from, out.as_deref_mut()) {
                        stops.push(cond.clone());
                        for (_, end) in self.region_pass(&after, &ia, &cond, out.as_deref_mut()) {
                            back.push(end);
                        }
                    }
                    (stops, back)
                };
                let entry = st.clone();
                let mut head = entry.clone();
                let mut stops: Vec<State> = Vec::new();
                for round in 0..16 {
                    let mut found = Vec::new();
                    let (stopped, back) = pass(&head, Some(&mut found));
                    let mut next = head.clone();
                    for mut s in back {
                        self.forget(&mut s, &all);
                        next.join(&s);
                    }
                    stops = stopped;
                    if next == head || round == 15 {
                        out.extend(found);
                        break;
                    }
                    head = next;
                }
                let stops: Vec<State> = stops
                    .into_iter()
                    .map(|mut s| {
                        self.forget(&mut s, &all);
                        s
                    })
                    .collect();
                if let Some(exit) = joined(stops) {
                    *st = exit;
                }
            }
            _ => {
                // target.if: one of the bodies runs (and none, without an else)
                let arms = Matchers::new(module, c.ctx);
                let queries = match arms.attr(op, "arms") {
                    Some(AttrValue::List(items, _)) => items.len(),
                    _ => data.regions.len(),
                };
                let entry = st.clone();
                let mut result: Option<State> = (data.regions.len() <= queries).then(|| entry.clone());
                for i in 0..data.regions.len() {
                    let blocks = self.region_blocks(op, i);
                    let inner = region_values(i);
                    for (_, mut s) in self.region_pass(&blocks, &inner, &entry, Some(out)) {
                        self.forget(&mut s, &inner);
                        match result.as_mut() {
                            Some(r) => r.join(&s),
                            None => result = Some(s),
                        }
                    }
                }
                if let Some(r) = result {
                    *st = r;
                }
            }
        }
    }

    /// Whether the slots of the memory a slot is in are followed: it was allocated here and has not
    /// been given away, or lent to be changed.
    fn followed(&self, slot: &Slot, st: &State) -> bool {
        slot.local && matches!(self.kinds.get(&slot.root), Some(Kind::Owned | Kind::Stack)) && !st.opaque.contains(&slot.root)
    }

    /// The first time an element with an index known now is looked at, it is what an element no
    /// store has reached is: the state of the array as a whole.
    fn materialize(&self, slot: &Slot, leaves: &[String], st: &mut State) {
        if !slot.element() || slot.dynamic() {
            return;
        }
        let (base, summary) = (slot.text(), slot.summary());
        for p in leaves {
            let (key, from) = (join(&base, p), join(&summary, p));
            let known = st.slots.contains_key(&(slot.root, key.clone())) || st.maybe_empty.contains(&(slot.root, key.clone())) || st.viewed.contains(&(slot.root, key.clone()));
            if known {
                continue;
            }
            if st.maybe_empty.contains(&(slot.root, from.clone())) {
                st.maybe_empty.insert((slot.root, key.clone()));
            }
            if let Some(m) = st.slots.get(&(slot.root, from)).cloned() {
                st.slots.insert((slot.root, key), m);
            }
        }
    }

    /// Memory that is freed, given away or leaked takes what its slots own with it: freeing it while a
    /// slot owns a buffer leaks that buffer. Nothing is followed after.
    fn leave_slots(&self, v: ValueId, freed: bool, loc: PassLoc, st: &mut State, out: &mut Vec<rep::Report>) {
        let mut full: Vec<String> = st.slots.keys().filter(|k| k.0 == v).map(|k| k.1.clone()).collect();
        full.sort();
        if freed && !st.opaque.contains(&v) {
            for key in full {
                let kind = rep::Kind::SlotStillOwns { value: v, place: place_text(&key), how: "freed" };
                out.push(self.with_origin(v, report(kind, loc)));
            }
        }
        st.slots.retain(|k, _| k.0 != v);
        st.maybe_empty.retain(|k| k.0 != v);
        st.viewed.retain(|k| k.0 != v);
        st.opaque.insert(v);
    }

    /// `memref.store %b, %slot[]`: an owned buffer moves into the slot, and one the slot already owns is
    /// lost. A view stored in memory that outlives this function must not be of what this function owns.
    fn store_effects(&self, op: OpId, st: &mut State, out: &mut Vec<rep::Report>) {
        let c = self.checks;
        let data = c.module.op(op);
        let operands: Vec<ValueId> = data.operands.iter().map(|u| u.value).collect();
        let (Some(&v), Some(&container)) = (operands.first(), operands.get(1)) else { return };
        let Some(slot) = c.slot_of(container, &operands[2..]) else { return };
        // from here the memory holds the loans of what it was given, if that was a view
        let brought: Vec<Loan> = match self.loans.get(&v) {
            Some(held) => held.iter().map(|(_, l)| l.clone()).collect(),
            None => match self.kinds.get(&v) {
                Some(&k @ (Kind::Borrowed | Kind::Exclusive)) => {
                    let (root, path) = place_with(self.loans, c.module, c.ctx, v);
                    vec![Loan { root, path, exclusive: k == Kind::Exclusive }]
                }
                _ => Vec::new(),
            },
        };
        {
            let mine = st.holding.entry(slot.root).or_default();
            for l in brought {
                if !mine.contains(&l) {
                    mine.push(l);
                }
            }
        }
        // a view of something this function owns, in memory it does not
        if !slot.local {
            let own_root = self.loans.get(&v).into_iter().flatten().find_map(|(_, l)| match self.kinds.get(&l.root) {
                Some(Kind::Owned | Kind::Stack) => Some(l.root),
                _ => None,
            });
            if let Some(root) = own_root {
                let kind = rep::Kind::ViewOutlives { value: v, root, container: slot.root };
                out.push(self.with_origin(v, report(kind, PassLoc::Operand { op, index: 0 })));
            }
        }
        // memory the caller gave, that says its views are of a region: what is stored is a view of it
        if let Some(index) = self.params.iter().position(|p| *p == slot.root) {
            let named: &[String] = self.sig.param_holds.get(index).map_or(&[], |h| h.as_slice());
            if !named.is_empty() {
                let roots: Vec<ValueId> = self.sig.region_params(named).into_iter().filter_map(|j| self.params.get(j).copied()).collect();
                if self.loans.get(&v).into_iter().flatten().any(|(_, l)| !roots.contains(&l.root)) {
                    let kind = rep::Kind::RegionMismatch { value: v, regions: named.join(", ") };
                    out.push(self.with_origin(v, report(kind, PassLoc::Operand { op, index: 0 })));
                }
            }
        }
        if !self.followed(&slot, st) {
            return;
        }
        let leaves = c.slot_leaves(slot.elem);
        let owned: Vec<String> = match self.leaves.get(&v) {
            Some(ls) => ls.iter().filter(|(_, k)| *k == Kind::Owned).map(|(p, _)| p.clone()).collect(),
            None if self.kinds.get(&v) == Some(&Kind::Owned) => vec![String::new()],
            None => Vec::new(),
        };
        let stored = Moved { op, index: Some(0), action: rep::Action::Store("memref.store".to_owned()) };
        let base = slot.text();
        if slot.dynamic() {
            // some element of the array: it may be any, so no element is surely empty or surely full. If any may
            // hold a buffer, this may be the one it is stored over
            if st.slots.keys().any(|k| k.0 == slot.root) {
                let field = if base.is_empty() { "slot".to_owned() } else { base.clone() };
                out.push(self.with_origin(slot.root, report(rep::Kind::OverwriteOwned { value: slot.root, field }, PassLoc::Operand { op, index: 1 })));
            }
            for p in owned {
                st.slots.insert((slot.root, join(&base, &p)), stored.clone());
            }
            return;
        }
        self.materialize(&slot, &leaves, st);
        if let Some(key) = leaves.iter().map(|p| join(&base, p)).find(|k| st.slots.contains_key(&(slot.root, k.clone()))) {
            let field = if key.is_empty() { "slot".to_owned() } else { key };
            out.push(self.with_origin(slot.root, report(rep::Kind::OverwriteOwned { value: slot.root, field }, PassLoc::Operand { op, index: 1 })));
        }
        for p in &leaves {
            let key = (slot.root, join(&base, p));
            st.slots.remove(&key);
            st.maybe_empty.remove(&key);
            st.viewed.remove(&key);
            if owned.is_empty() {
                st.viewed.insert(key);
            }
        }
        for p in owned {
            st.slots.insert((slot.root, join(&base, &p)), stored.clone());
        }
    }

    /// `memref.load %slot[]`: the slot has to hold a buffer on every path to here; `{own}` takes it out.
    /// Memory that is someone else's can be read, and neither changed nor emptied.
    fn load_effects(&self, op: OpId, st: &mut State, out: &mut Vec<rep::Report>) {
        let c = self.checks;
        let data = c.module.op(op);
        let operands: Vec<ValueId> = data.operands.iter().map(|u| u.value).collect();
        let Some(&container) = operands.first() else { return };
        let Some(slot) = c.slot_of(container, &operands[1..]) else { return };
        let (mode, loc) = (c.load_mode(op), PassLoc::Operand { op, index: 0 });
        if let Some(&k @ (Kind::Borrowed | Kind::Exclusive)) = self.kinds.get(&slot.root) {
            if mode == Mode::Own || (mode == Mode::Mut && k == Kind::Borrowed) {
                let wrong = if mode == Mode::Own {
                    rep::Kind::ConsumeBorrowed { value: slot.root, mode: k.label(), action: rep::Action::Take { field: place_text(&slot.text()) } }
                } else {
                    rep::Kind::WriteThroughBorrow { value: slot.root }
                };
                out.push(self.with_origin(slot.root, report(wrong, loc)));
            }
        }
        if !self.followed(&slot, st) {
            return;
        }
        let base = slot.text();
        let keys: Vec<String> = c.slot_leaves(slot.elem).iter().map(|p| join(&base, p)).collect();
        if slot.dynamic() {
            // any element: only an array nothing was ever stored in is surely empty
            let nothing_stored = !st.slots.keys().any(|k| k.0 == slot.root);
            if nothing_stored && keys.iter().any(|k| st.maybe_empty.contains(&(slot.root, k.clone()))) {
                let kind = rep::Kind::EmptySlot { value: slot.root, place: place_text(&base), certain: true };
                out.push(self.with_origin(slot.root, report(kind, loc)));
            }
            return;
        }
        self.materialize(&slot, &c.slot_leaves(slot.elem), st);
        // empty on some path to here: nothing there to load, or not on every path
        if let Some(key) = keys.iter().find(|k| st.maybe_empty.contains(&(slot.root, (*k).clone()))) {
            let certain = !st.slots.contains_key(&(slot.root, key.clone()));
            let kind = rep::Kind::EmptySlot { value: slot.root, place: place_text(key), certain };
            out.push(self.with_origin(slot.root, report(kind, loc)));
        }
        // what is stored may be a view, which the memory does not own and so cannot give
        if mode == Mode::Own {
            if let Some(key) = keys.iter().find(|k| st.viewed.contains(&(slot.root, (*k).clone()))) {
                let wrong = rep::Kind::ConsumeBorrowed { value: slot.root, mode: "view", action: rep::Action::Take { field: place_text(key) } };
                out.push(self.with_origin(slot.root, report(wrong, loc)));
            }
            for key in keys {
                st.slots.remove(&(slot.root, key.clone()));
                st.viewed.remove(&(slot.root, key.clone()));
                st.maybe_empty.insert((slot.root, key));
            }
        }
    }

    /// The memory a value reaches: where it is, and what the views it holds are of.
    fn reach(&self, v: ValueId) -> Vec<(ValueId, Path)> {
        let c = self.checks;
        let mut found = vec![place_with(self.loans, c.module, c.ctx, v)];
        found.extend(self.loans.get(&v).into_iter().flatten().map(|(_, l)| (l.root, l.path.clone())));
        found
    }

    /// Whether two values can reach the same memory.
    fn reaches_alike(&self, a: ValueId, b: ValueId) -> bool {
        let (ra, rb) = (self.reach(a), self.reach(b));
        ra.iter().any(|x| rb.iter().any(|y| x.0 == y.0 && paths_overlap(&x.1, &y.1)))
    }

    /// An argument that holds views of a region has to hold views of what the call passes as that region.
    /// Each field is held to the regions it names; the views stored in memory that is passed, to its own.
    fn call_regions(&self, op: OpId, st: &State, out: &mut Vec<rep::Report>) {
        let c = self.checks;
        let Some(sig) = c.sig_of(op) else { return };
        let operands: Vec<ValueId> = c.module.op(op).operands.iter().map(|u| u.value).collect();
        for (i, &v) in operands.iter().enumerate() {
            let whole: &[String] = sig.param_holds.get(i).map_or(&[], |h| h.as_slice());
            let paths: &[(String, Vec<String>)] = sig.param_holds_paths.get(i).map_or(&[], |h| h.as_slice());
            if whole.is_empty() && paths.is_empty() {
                continue;
            }
            let mut stray: Option<String> = None;
            // what is held now: a field's own loans, and the views that have been stored in memory by here
            let now = self
                .loans
                .get(&v)
                .into_iter()
                .flatten()
                .filter(|(leaf, _)| !leaf.starts_with('@'))
                .map(|(leaf, l)| (leaf.clone(), l.clone()))
                .chain(st.holding.get(&v).into_iter().flatten().map(|l| (String::new(), l.clone())));
            for (leaf, l) in now {
                let key = leaf.as_str();
                let names = holds_for(whole, paths, key);
                if names.is_empty() {
                    continue;
                }
                // the memory the call passes for those regions
                let given: Vec<ValueId> = sig.region_params(names).into_iter().filter_map(|j| operands.get(j).map(|&a| place_with(self.loans, c.module, c.ctx, a).0)).collect();
                if !given.contains(&l.root) {
                    stray = Some(names.join(", "));
                    break;
                }
            }
            if let Some(regions) = stray {
                let kind = rep::Kind::RegionMismatch { value: v, regions };
                out.push(self.with_origin(v, report(kind, PassLoc::Operand { op, index: i })));
            }
        }
    }

    /// A struct given to a parameter whose fields have modes of their own: the fields it owns are
    /// taken out of the caller's struct, the ones lent are read or written in place.
    fn call_paths(&self, op: OpId, st: &mut State, out: &mut Vec<rep::Report>) {
        let c = self.checks;
        let Some(sig) = c.sig_of(op) else { return };
        let callee = c.callee_op(op);
        for (i, u) in c.module.op(op).operands.iter().enumerate() {
            let Some(paths) = sig.param_paths.get(i).filter(|p| !p.is_empty()) else { continue };
            let whole = sig.params.get(i).copied().flatten();
            let (s, Some(leaves)) = (u.value, self.leaves.get(&u.value)) else { continue };
            if st.moved.contains_key(&s) {
                continue;
            }
            let loc = PassLoc::Operand { op, index: i };
            let action = rep::Action::GiveToParam { callee, param: i };
            for (p, k) in leaves {
                let Some(mode) = leaf_mode(paths, whole, p) else { continue };
                if let Some(m) = st.taken.get(&(s, p.clone())).cloned() {
                    out.push(self.moved_report(s, &m, loc));
                    continue;
                }
                match (mode, *k) {
                    (Mode::Own, Kind::Owned) => {
                        st.taken.insert((s, p.clone()), Moved { op, index: Some(i), action: action.clone() });
                    }
                    (Mode::Own, k) => out.push(self.with_origin(s, report(rep::Kind::ConsumeBorrowed { value: s, mode: k.label(), action: action.clone() }, loc))),
                    (Mode::Mut | Mode::Out, Kind::Borrowed) => out.push(self.with_origin(s, report(rep::Kind::WriteThroughBorrow { value: s }, loc))),
                    _ => {}
                }
            }
            self.settle(s, st);
        }
    }

    /// A struct returned with modes on its fields: the fields the result owns leave with it; the
    /// ones it does not are still the function's to drop.
    fn return_paths(&self, op: OpId, st: &mut State, out: &mut Vec<rep::Report>) {
        let c = self.checks;
        for (i, u) in c.module.op(op).operands.iter().enumerate() {
            let Some(paths) = self.sig.result_paths.get(i).filter(|p| !p.is_empty()) else { continue };
            let whole = self.sig.results.get(i).copied().flatten();
            let (s, Some(leaves)) = (u.value, self.leaves.get(&u.value)) else { continue };
            if st.moved.contains_key(&s) {
                continue;
            }
            let loc = PassLoc::Operand { op, index: i };
            for (p, k) in leaves {
                if leaf_mode(paths, whole, p) != Some(Mode::Own) || st.taken.contains_key(&(s, p.clone())) {
                    continue;
                }
                match k {
                    Kind::Owned => {
                        st.taken.insert((s, p.clone()), Moved { op, index: Some(i), action: rep::Action::Return });
                    }
                    k => out.push(self.with_origin(s, report(rep::Kind::ConsumeBorrowed { value: s, mode: k.label(), action: rep::Action::Return }, loc))),
                }
            }
            self.settle(s, st);
        }
    }

    /// A callee that is given memory it may change, or take, can fill or empty its slots: they are not followed after.
    fn call_effects(&self, op: OpId, st: &mut State) {
        let c = self.checks;
        if c.module.get_string(c.module.op(op).name) == "memref.copy" {
            // what is copied into memory may be buffers: not followed after
            if let Some(dst) = c.module.op(op).operands.get(1) {
                let root = place_of(c.module, c.ctx, dst.value).0;
                if matches!(self.kinds.get(&root), Some(Kind::Owned | Kind::Stack)) {
                    st.slots.retain(|k, _| k.0 != root);
                    st.maybe_empty.retain(|k| k.0 != root);
                    st.opaque.insert(root);
                }
            }
            return;
        }
        let sig = c.sig_of(op);
        for (i, u) in c.module.op(op).operands.iter().enumerate() {
            if matches!(sig.and_then(|s| s.params.get(i).copied().flatten()), Some(Mode::Own | Mode::Mut | Mode::Out)) {
                let root = place_of(c.module, c.ctx, u.value).0;
                if matches!(self.kinds.get(&root), Some(Kind::Owned | Kind::Stack)) {
                    st.slots.retain(|k, _| k.0 != root);
                    st.maybe_empty.retain(|k| k.0 != root);
                    st.opaque.insert(root);
                }
            }
        }
    }

    /// The report of a use of `v` after `m` took it, with the place that did.
    fn moved_report(&self, v: ValueId, m: &Moved, loc: PassLoc) -> rep::Report {
        let mut r = report(rep::Kind::UseAfterMove { value: v, moved_by: m.action.clone() }, loc);
        let at = match (&m.action, m.index) {
            // what took it is the function named, so that is what is shown
            (rep::Action::GiveToParam { .. }, Some(_)) => PassLoc::Callee(m.op),
            (_, Some(index)) => PassLoc::Operand { op: m.op, index },
            (_, None) => PassLoc::Op(m.op),
        };
        r.labels.push((rep::Role::Moved { value: v, action: m.action.clone() }, at));
        self.with_origin(v, r)
    }

    /// The first leaf of the struct `v` (inside the field `field`, if given) that was moved out.
    fn first_taken(&self, v: ValueId, st: &State, field: Option<&str>) -> Option<Moved> {
        self.leaves
            .get(&v)?
            .iter()
            .filter(|(p, _)| field.is_none_or(|f| is_under(p, f)))
            .find_map(|(p, _)| st.taken.get(&(v, p.clone())).cloned())
    }

    /// A struct whose owned buffers have all been moved out owns nothing any more.
    fn settle(&self, v: ValueId, st: &mut State) {
        let Some(leaves) = self.leaves.get(&v) else { return };
        let owned = leaves.iter().filter(|(_, k)| *k == Kind::Owned);
        if owned.clone().next().is_some() && owned.into_iter().all(|(p, _)| st.taken.contains_key(&(v, p.clone()))) {
            st.live.remove(&v);
        }
    }

    /// `struct.extract %s, f`: reading a field that was taken is a use after a move; `{own}` takes it.
    fn extract_effects(&self, op: OpId, st: &mut State, out: &mut Vec<rep::Report>) {
        let c = self.checks;
        let module = c.module;
        let data = module.op(op);
        let (Some(s), Some(field)) = (data.operands.first().map(|u| u.value), c.field_attr(op)) else { return };
        let Some(all) = self.leaves.get(&s) else { return };
        let union = module.get_string(data.name) == "union.extract";
        let loc = PassLoc::Operand { op, index: 0 };
        let mine: Vec<(String, Kind)> = all.iter().filter(|(p, _)| union || is_under(p, &field)).cloned().collect();
        if st.moved.contains_key(&s) {
            return;
        }
        if let Some(m) = mine.iter().find_map(|(p, _)| st.taken.get(&(s, p.clone())).cloned()) {
            out.push(self.moved_report(s, &m, loc));
            return;
        }
        if c.extract_mode(op) != Some(Mode::Own) {
            return;
        }
        let action = rep::Action::Take { field: field.clone() };
        for (path, k) in mine {
            match k {
                Kind::Owned => {
                    st.taken.insert((s, path), Moved { op, index: Some(0), action: action.clone() });
                }
                k => out.push(self.with_origin(s, report(rep::Kind::ConsumeBorrowed { value: s, mode: k.label(), action: action.clone() }, loc))),
            }
        }
        self.settle(s, st);
    }

    /// `struct.insert %v into %s, f`: the struct is rebuilt, so `%s` is moved on into the result; the
    /// field it replaces must hold nothing owned.
    fn insert_effects(&self, op: OpId, st: &mut State, out: &mut Vec<rep::Report>) {
        let c = self.checks;
        let data = c.module.op(op);
        let (Some(s), Some(&(r, _)), Some(field)) = (data.operands.get(1).map(|u| u.value), data.results.first(), c.field_attr(op)) else { return };
        if st.moved.contains_key(&s) {
            return;
        }
        if let Some(old) = self.leaves.get(&s) {
            for (p, k) in old.iter().filter(|(p, _)| is_under(p, &field)) {
                if *k == Kind::Owned && !st.taken.contains_key(&(s, p.clone())) {
                    let value = report(rep::Kind::OverwriteOwned { value: s, field: field.clone() }, PassLoc::Op(op));
                    out.push(self.with_origin(s, value));
                    break;
                }
            }
            // what was taken out of the other fields stays out of the new struct
            let kept: Vec<(String, Moved)> = old
                .iter()
                .filter(|(p, _)| !is_under(p, &field))
                .filter_map(|(p, _)| st.taken.get(&(s, p.clone())).map(|m| (p.clone(), m.clone())))
                .collect();
            for (p, m) in kept {
                st.taken.insert((r, p), m);
            }
        }
        if self.kinds.get(&s) == Some(&Kind::Owned) {
            st.live.remove(&s);
            st.moved.insert(s, Moved { op, index: Some(1), action: rep::Action::Pack("struct.insert".to_owned()) });
        }
    }

    fn apply(&self, op: OpId, index: Option<usize>, v: ValueId, role: Role, st: &mut State, out: &mut Vec<rep::Report>) {
        let c = self.checks;
        let loc = match index {
            Some(index) => PassLoc::Operand { op, index },
            None => PassLoc::Op(op),
        };
        // trusted: what the op moves is moved, and nothing is held against it
        if c.is_unchecked(op) {
            if matches!(role, Role::Consume | Role::Free | Role::Pass) && self.kinds.get(&v) == Some(&Kind::Owned) {
                let action = c.action(op, index);
                st.live.remove(&v);
                st.moved.insert(v, Moved { op, index, action });
                self.leave_slots(v, false, loc, st, out);
            }
            return;
        }
        if let Some(m) = st.moved.get(&v) {
            out.push(self.moved_report(v, m, loc));
            return;
        }
        // a struct with a field taken out is used as a whole
        if role != Role::Touch {
            if let Some(m) = self.first_taken(v, st, None) {
                out.push(self.moved_report(v, &m, loc));
                return;
            }
        }
        // a struct that holds a stack slot is the frame's too
        if matches!(role, Role::Escape | Role::Consume)
            && !matches!(c.action(op, index), rep::Action::Pack(_))
            && self.kinds.get(&v) != Some(&Kind::Stack)
            && self.leaves.get(&v).is_some_and(|l| l.iter().any(|(_, k)| *k == Kind::Stack))
        {
            let action = if role == Role::Escape { rep::Action::Return } else { c.action(op, index) };
            out.push(self.with_origin(v, report(rep::Kind::StackEscapes { value: v, action }, loc)));
        }
        let kind = self.kinds.get(&v).copied();
        match role {
            Role::Touch => {}
            Role::Read => {
                if st.uninit.contains(&v) {
                    out.push(self.with_origin(v, report(rep::Kind::ReadUninitialized { value: v }, loc)));
                }
            }
            Role::Write | Role::Update => {
                if kind == Some(Kind::Borrowed) {
                    out.push(self.with_origin(v, report(rep::Kind::WriteThroughBorrow { value: v }, loc)));
                }
                if role == Role::Update && st.uninit.contains(&v) {
                    out.push(self.with_origin(v, report(rep::Kind::ReadUninitialized { value: v }, loc)));
                }
                st.uninit.remove(&v);
            }
            Role::Escape => {
                if kind == Some(Kind::Stack) {
                    out.push(self.with_origin(v, report(rep::Kind::StackEscapes { value: v, action: rep::Action::Return }, loc)));
                }
            }
            Role::Pass | Role::Consume | Role::Free => {
                let action = c.action(op, index);
                let freed = matches!(action, rep::Action::Free);
                match kind {
                    Some(Kind::Owned) => {
                        st.live.remove(&v);
                        st.moved.insert(v, Moved { op, index, action });
                        self.leave_slots(v, freed, loc, st, out);
                    }
                    // a stack slot goes along a branch inside the frame; every other way out of it is an escape
                    Some(Kind::Stack) if role == Role::Pass => {}
                    Some(Kind::Stack) if role == Role::Consume => {
                        out.push(self.with_origin(v, report(rep::Kind::StackEscapes { value: v, action }, loc)));
                    }
                    // a never-freed view is stored, returned and passed on freely; only freeing or giving it away is wrong
                    Some(Kind::Leaked) if !matches!(action, rep::Action::GiveToParam { .. } | rep::Action::Free) => {}
                    Some(k) if role != Role::Pass => {
                        out.push(self.with_origin(v, report(rep::Kind::ConsumeBorrowed { value: v, mode: k.label(), action }, loc)));
                    }
                    None if role == Role::Free => {
                        let mut r = report(rep::Kind::FreeUnowned { value: v }, loc);
                        r.labels.push((rep::Role::Given { value: v }, PassLoc::Value(v)));
                        out.push(r);
                    }
                    _ => {}
                }
            }
        }
    }
}

/// Replaces the modes by the hints a backend can use (`noalias`, `readonly`, `writeonly`, `nocapture`;
/// see [`hints_for`]): the modes say what the program may do and are checked before this runs, the
/// hints say what the code can rely on. `--lower` runs it.
#[derive(Clone, Copy, Default)]
pub struct StripOwnershipPass;

impl Pass for StripOwnershipPass {
    fn name(&self) -> &'static str {
        "strip-ownership"
    }

    fn effect(&self) -> Effect {
        Effect::Mutates
    }

    fn run(&mut self, cx: &mut PassCx<'_>, target: OpId) -> PassResult {
        // most programs name no mode: nothing to look for
        let (module, ctx) = (cx.module(), cx.ctx());
        let func = module.intern_string("func.func");
        let m = Matchers::new(module, ctx);
        let used = module.ops.iter().any(|(id, op)| {
            op.name == func && (m.attr(id, "arg_attrs").is_some() || m.attr(id, "res_attrs").is_some())
                || is_aggregate_op(module.get_string(op.name)) && MARKS.iter().any(|k| m.attr(id, k).is_some())
        });
        if !used {
            return Ok(());
        }
        let mut patterns = crate::parser::rewrite::PatternSet::new();
        patterns.on("func.func").named("strip-function-modes").run(strip_function);
        for name in ["struct.make", "union.make", "struct.insert", "struct.extract", "union.extract", "struct.unpack", "memref.load"] {
            patterns.on(name).named("strip-aggregate-modes").run(strip_marks);
        }
        crate::parser::rewrite::apply_patterns_once(cx, target, patterns)?;
        Ok(())
    }
}

/// The hints for a backend that a mode stands for, as attribute keys on the parameter (the memory
/// its buffer refers to, for a memref):
///
/// | mode | hints |
/// |---|---|
/// | `own` | `noalias`: nothing else reaches it |
/// | `borrow` | `readonly`, `nocapture`: it is only read, and not kept after the call |
/// | `mut` | `noalias`, `nocapture`: exclusive for the call, and not kept |
/// | `out` | `noalias`, `writeonly`, `nocapture`: written before it is read, and not kept |
fn hints_for(mode: &str) -> &'static [&'static str] {
    match mode {
        "own" => &["noalias"],
        "borrow" => &["readonly", "nocapture"],
        "mut" => &["noalias", "nocapture"],
        "out" => &["noalias", "writeonly", "nocapture"],
        _ => &[],
    }
}

/// The dictionaries of `list` with each mode key replaced by the hints it stands for, and whether
/// anything is left in them (hints are, so it is always true once a mode was there).
fn modes_to_hints(module: &Module, ctx: &Context, list: &AttrValue) -> Option<(AttrValue, bool)> {
    let AttrValue::List(items, span) = list else { return None };
    let mut changed = false;
    let mut left = false;
    let mut out = Vec::with_capacity(items.len());
    for item in items {
        match item {
            AttrValue::Dict(entries, s) => {
                let mut kept: Vec<_> = Vec::with_capacity(entries.len());
                let mut hints: Vec<&'static str> = Vec::new();
                for entry in entries {
                    let key = module.get_string(entry.0);
                    if Mode::KEYS.iter().any(|(name, _)| *name == key) {
                        // a mode on some fields of a struct has no hint to give: the struct is not a pointer
                        let per_field = matches!(ctx.get_attr(entry.1), Some(AttrValue::List(..) | AttrValue::Str(..)));
                        for h in hints_for(key).iter().filter(|_| !per_field) {
                            if !hints.contains(h) {
                                hints.push(h);
                            }
                        }
                        changed = true;
                    } else {
                        kept.push(entry.clone());
                    }
                }
                let unit = ctx.intern_attr(AttrValue::Unit(crate::parser::ir::loc::TokenSpanIndex::INVALID));
                for h in hints {
                    let key = module.attr_key(h);
                    if !kept.iter().any(|(k, _)| *k == key) {
                        kept.push((key, unit));
                    }
                }
                left |= !kept.is_empty();
                out.push(AttrValue::Dict(kept, *s));
            }
            other => {
                left = true;
                out.push(other.clone());
            }
        }
    }
    changed.then(|| (AttrValue::List(out, *span), left))
}

/// The attributes that say how an aggregate op holds what it is given or reads.
const MARKS: [&str; 3] = ["own", "borrow", "mut"];

fn is_aggregate_op(name: &str) -> bool {
    matches!(name, "struct.make" | "union.make" | "struct.insert" | "struct.extract" | "union.extract" | "struct.unpack" | "memref.load")
}

/// The ownership markers of an aggregate op were checked by `verify-ownership`: nothing after it reads them.
fn strip_marks(rw: &mut crate::parser::rewrite::Rewriter<'_, '_>, op: OpId) -> crate::parser::rewrite::Outcome {
    let present: Vec<&'static str> = MARKS.iter().copied().filter(|k| rw.m().attr(op, k).is_some()).collect();
    if present.is_empty() {
        return None;
    }
    rw.modify(op, |m| {
        for key in present {
            m.remove_attr(key);
        }
    })
}

fn strip_function(rw: &mut crate::parser::rewrite::Rewriter<'_, '_>, op: OpId) -> crate::parser::rewrite::Outcome {
    let mut edits: Vec<(&'static str, Option<AttrValue>)> = Vec::new();
    for key in ["arg_attrs", "res_attrs"] {
        let Some(list) = rw.m().attr(op, key) else { continue };
        if let Some((new, left)) = modes_to_hints(rw.module(), rw.ctx(), list) {
            edits.push((key, left.then_some(new)));
        }
    }
    if edits.is_empty() {
        return None;
    }
    let edits: Vec<(&'static str, Option<crate::parser::ir::ids::AttrId>)> = edits
        .into_iter()
        .map(|(k, v)| (k, v.map(|v| rw.ctx().intern_attr(v))))
        .collect();
    rw.modify(op, |m| {
        for (key, value) in edits {
            match value {
                Some(v) => m.set_attr(key, v),
                None => m.remove_attr(key),
            }
        }
    })
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use dark_lang_diagnostics::consumer::{Consumer, StringConsumer};

    use crate::{
        parser::{
            pass::{PassManager, PassRegistry, Pipeline},
            passes::register_standard,
        },
        testing::convert::run,
    };

    /// The report of `verify-ownership` (or the strict one) over `src`, and whether it passed.
    fn check(src: &str, pass: &str) -> (String, bool) {
        let mut c = run(src);
        assert!(!c.has_error, "the source itself converts: {}", c.diagnostics);
        let capture = StringConsumer::new();
        let consumer: Arc<dyn Consumer> = capture.clone();
        let codes = dark_lang_diagnostics::code_registry();
        let mut registry = PassRegistry::new();
        register_standard(&mut registry);
        let pipeline = Pipeline::parse(pass, &registry).expect("a known pipeline");
        let mut manager = PassManager::new();
        manager.set_pipeline(pipeline).keep_going(true);
        let ok = manager.run(&c.ctx, &mut c.module, &consumer, &codes).is_ok();
        (capture.take(), ok)
    }

    const DECLS: &str = "func.func private @take(memref<?xi32> {own})\n\
        func.func private @peek(memref<?xi32> {borrow}) -> i32\n\
        func.func private @fill(memref<?xi32> {mut})\n\
        func.func private @init(memref<i32> {out})\n\
        func.func private @both(memref<?xi32> {mut}, memref<?xi32> {borrow})\n";

    fn ok(body: &str) {
        let (report, ok) = check(&format!("{DECLS}{body}"), "verify-ownership");
        assert!(ok, "{report}");
    }

    fn fails(body: &str, code: &str) {
        let (report, ok) = check(&format!("{DECLS}{body}"), "verify-ownership");
        assert!(!ok && report.contains(code), "{code}: {report}");
    }

    #[test]
    fn an_owned_value_is_used_then_consumed_once() {
        ok("func.func @f(%n: index) {\n %b = memref.alloc(%n) : memref<?xi32>\n \
            %v = func.call @peek(%b) : (memref<?xi32>) -> i32\n func.call @fill(%b) : (memref<?xi32>) -> ()\n \
            func.call @take(%b) : (memref<?xi32>) -> ()\n func.return\n}");
        ok("func.func @f(%n: index) {\n %b = memref.alloc(%n) : memref<?xi32>\n memref.dealloc %b : memref<?xi32>\n func.return\n}");
    }

    #[test]
    fn use_after_a_move_and_a_second_consume_are_reported() {
        fails("func.func @f(%b: memref<?xi32> {own}) {\n func.call @take(%b) : (memref<?xi32>) -> ()\n \
            %v = func.call @peek(%b) : (memref<?xi32>) -> i32\n func.return\n}", "E163");
        fails("func.func @f(%b: memref<?xi32> {own}) {\n memref.dealloc %b : memref<?xi32>\n memref.dealloc %b : memref<?xi32>\n func.return\n}", "E163");
    }

    #[test]
    fn a_borrow_is_read_only_and_cannot_be_consumed() {
        fails("func.func @f(%b: memref<?xi32> {borrow}, %i: index, %x: i32) {\n memref.store %x, %b[%i] : memref<?xi32>\n func.return\n}", "E165");
        fails("func.func @f(%b: memref<?xi32> {borrow}) {\n memref.dealloc %b : memref<?xi32>\n func.return\n}", "E164");
        fails("func.func @f(%b: memref<?xi32> {borrow}) {\n func.call @take(%b) : (memref<?xi32>) -> ()\n func.return\n}", "E164");
        fails("func.func @f(%b: memref<?xi32> {borrow}) {\n func.call @fill(%b) : (memref<?xi32>) -> ()\n func.return\n}", "E165");
        // a mut is written and read, but not consumed
        ok("func.func @f(%b: memref<?xi32> {mut}, %i: index, %x: i32) {\n memref.store %x, %b[%i] : memref<?xi32>\n func.return\n}");
        fails("func.func @f(%b: memref<?xi32> {mut}) {\n memref.dealloc %b : memref<?xi32>\n func.return\n}", "E164");
    }

    #[test]
    fn an_exclusive_argument_cannot_be_passed_twice() {
        fails("func.func @f(%b: memref<?xi32> {own}) {\n func.call @both(%b, %b) : (memref<?xi32>, memref<?xi32>) -> ()\n \
            memref.dealloc %b : memref<?xi32>\n func.return\n}", "E166");
    }

    #[test]
    fn an_out_parameter_is_written_before_it_is_read_and_before_every_return() {
        ok("func.func @f(%s: memref<i32> {out}, %v: i32) {\n memref.store %v, %s[] : memref<i32>\n func.return\n}");
        fails("func.func @f(%s: memref<i32> {out}) {\n func.return\n}", "E167");
        fails("func.func @f(%s: memref<i32> {out}) {\n %v = memref.load %s[] : memref<i32>\n func.return\n}", "E168");
        // a call that takes it as out writes it
        ok("func.func @f(%s: memref<i32> {out}) {\n func.call @init(%s) : (memref<i32>) -> ()\n func.return\n}");
        // written on one path only
        fails("func.func @f(%s: memref<i32> {out}, %c: i1, %v: i32) {\n cf.cond_br %c, ^a, ^b\n^a:\n memref.store %v, %s[] : memref<i32>\n cf.br ^b\n^b:\n func.return\n}", "E167");
    }

    #[test]
    fn a_buffer_nobody_drops_is_a_leak_unless_it_is_leaked_on_purpose() {
        fails("func.func @f(%n: index) {\n %b = memref.alloc(%n) : memref<?xi32>\n func.return\n}", "E169");
        ok("func.func @f(%n: index) {\n %b = memref.alloc(%n) : memref<?xi32>\n memref.leak %b : memref<?xi32>\n func.return\n}");
        // consumed on one path only: the other path leaks
        fails("func.func @f(%b: memref<?xi32> {own}, %c: i1) {\n cf.cond_br %c, ^a, ^b\n^a:\n memref.dealloc %b : memref<?xi32>\n cf.br ^b\n^b:\n func.return\n}", "E169");
        // leaked on that path instead
        ok("func.func @f(%b: memref<?xi32> {own}, %c: i1) {\n cf.cond_br %c, ^a, ^b\n^a:\n memref.dealloc %b : memref<?xi32>\n func.return\n^b:\n memref.leak %b : memref<?xi32>\n func.return\n}");
    }

    #[test]
    fn leaking_gives_up_the_value_and_only_an_owner_can_leak() {
        // gone after: a use, a free, a second leak
        fails("func.func @f(%b: memref<?xi32> {own}, %i: index) -> i32 {\n memref.leak %b : memref<?xi32>\n %v = memref.load %b[%i] : memref<?xi32>\n func.return %v : i32\n}", "E163");
        fails("func.func @f(%b: memref<?xi32> {own}) {\n memref.leak %b : memref<?xi32>\n memref.dealloc %b : memref<?xi32>\n func.return\n}", "E163");
        fails("func.func @f(%b: memref<?xi32> {own}) {\n memref.leak %b : memref<?xi32>\n memref.leak %b : memref<?xi32>\n func.return\n}", "E163");
        // what is not owned is not leaked
        fails("func.func @f(%b: memref<?xi32> {borrow}) {\n memref.leak %b : memref<?xi32>\n func.return\n}", "E164");
        fails("func.func @f() {\n %s = memref.alloca() : memref<4xi32>\n memref.leak %s : memref<4xi32>\n func.return\n}", "E173");
    }

    #[test]
    fn views_taken_before_a_leak_stay_valid_and_the_view_it_returns_is_never_freed() {
        // the parent never dies, so a view of it can be used after
        ok("func.func @f(%i: index, %x: i32) {\n %s = memref.alloc() : memref<struct<a: i32, b: i32>>\n %a = memref.field %s, a : memref<struct<a: i32, b: i32>> to memref<i32>\n \
            memref.leak %s : memref<struct<a: i32, b: i32>>\n memref.store %x, %a[] : memref<i32>\n func.return\n}");
        // the result is read, written, stored and returned, and not freed or given away
        ok("func.func @f(%n: index) -> memref<?xi32> {\n %b = memref.alloc(%n) : memref<?xi32>\n %s = memref.leak %b : memref<?xi32>\n func.return %s : memref<?xi32>\n}");
        fails("func.func @f(%n: index) {\n %b = memref.alloc(%n) : memref<?xi32>\n %s = memref.leak %b : memref<?xi32>\n memref.dealloc %s : memref<?xi32>\n func.return\n}", "E164");
        fails("func.func @f(%n: index) {\n %b = memref.alloc(%n) : memref<?xi32>\n %s = memref.leak %b : memref<?xi32>\n func.call @take(%s) : (memref<?xi32>) -> ()\n func.return\n}", "E164");
    }

    #[test]
    fn an_owned_result_is_owned_by_the_caller_and_a_return_moves_it() {
        let decl = "func.func private @make(index) -> memref<?xi32> attributes {res_attrs = [{own}]}\n";
        let (report, ok1) = check(&format!("{DECLS}{decl}func.func @f(%n: index) {{\n %b = func.call @make(%n) : (index) -> memref<?xi32>\n \
            func.call @take(%b) : (memref<?xi32>) -> ()\n func.return\n}}"), "verify-ownership");
        assert!(ok1, "{report}");
        let (report, ok2) = check(&format!("{DECLS}{decl}func.func @f(%n: index) {{\n %b = func.call @make(%n) : (index) -> memref<?xi32>\n func.return\n}}"), "verify-ownership");
        assert!(!ok2 && report.contains("E169"), "{report}");
        // returned as {own}: moved out, so not a leak and not usable afterwards
        ok("func.func @g(%n: index) -> memref<?xi32> attributes {res_attrs = [{own}]} {\n %b = memref.alloc(%n) : memref<?xi32>\n func.return %b : memref<?xi32>\n}");
    }

    #[test]
    fn a_cast_moves_ownership_and_a_branch_passes_it_on() {
        ok("func.func @f(%b: memref<4xi32> {own}) {\n %c = memref.cast %b : memref<4xi32> to memref<?xi32>\n func.call @take(%c) : (memref<?xi32>) -> ()\n func.return\n}");
        fails("func.func @f(%b: memref<4xi32> {own}) {\n %c = memref.cast %b : memref<4xi32> to memref<?xi32>\n memref.dealloc %b : memref<4xi32>\n func.return\n}", "E163");
        ok("func.func @f(%b: memref<?xi32> {own}) {\n cf.br ^next(%b : memref<?xi32>)\n^next(%c: memref<?xi32>):\n memref.dealloc %c : memref<?xi32>\n func.return\n}");
    }

    #[test]
    fn a_mode_on_a_scalar_or_two_modes_are_reported() {
        let (report, ok) = check("func.func private @f(i32 {own})", "verify-ownership");
        assert!(!ok && report.contains("E171"), "{report}");
        let (report, ok) = check("func.func private @f(memref<4xi32> {own, borrow})", "verify-ownership");
        assert!(!ok && report.contains("E171"), "{report}");
    }

    const VIEWS: &str = "func.func private @two(memref<i32> {mut}, memref<i32> {mut})\nfunc.func private @mix(memref<i32> {mut}, memref<i32> {borrow})\n\
        func.func private @whole(memref<struct<a: i32, b: i32>> {mut}, memref<i32> {mut})\n";
    const S: &str = "memref<struct<a: i32, b: i32>>";
    const U: &str = "memref<union<a: i32, b: i32>>";

    #[test]
    fn two_fields_of_one_struct_are_lent_at_once_without_a_conflict() {
        ok(&format!("{VIEWS}func.func @f() {{\n %s = memref.alloc() : {S}\n %a = memref.field %s, a : {S} to memref<i32>\n %b = memref.field %s, b : {S} to memref<i32>\n \
            func.call @two(%a, %b) : (memref<i32>, memref<i32>) -> ()\n memref.dealloc %s : {S}\n func.return\n}}"));
        // the same of a struct that was given
        ok(&format!("{VIEWS}func.func @f(%s: {S} {{mut}}) {{\n %a = memref.field %s, a : {S} to memref<i32>\n %b = memref.field %s, b : {S} to memref<i32>\n \
            func.call @two(%a, %b) : (memref<i32>, memref<i32>) -> ()\n func.return\n}}"));
    }

    #[test]
    fn the_same_field_twice_or_a_field_and_its_whole_conflict() {
        fails(&format!("{VIEWS}func.func @f(%s: {S} {{mut}}) {{\n %x = memref.field %s, a : {S} to memref<i32>\n %y = memref.field %s, a : {S} to memref<i32>\n \
            func.call @mix(%x, %y) : (memref<i32>, memref<i32>) -> ()\n func.return\n}}"), "E166");
        fails(&format!("{VIEWS}func.func @f(%s: {S} {{mut}}) {{\n %x = memref.field %s, a : {S} to memref<i32>\n \
            func.call @whole(%s, %x) : ({S}, memref<i32>) -> ()\n func.return\n}}"), "E166");
    }

    #[test]
    fn the_fields_of_a_union_share_storage_so_they_conflict() {
        fails(&format!("{VIEWS}func.func @f(%u: {U} {{mut}}) {{\n %x = memref.field %u, a : {U} to memref<i32>\n %y = memref.field %u, b : {U} to memref<i32>\n \
            func.call @two(%x, %y) : (memref<i32>, memref<i32>) -> ()\n func.return\n}}"), "E166");
    }

    #[test]
    fn a_view_of_a_field_has_the_rights_of_its_whole_but_cannot_be_freed() {
        // read only whole: no write through the field
        fails(&format!("func.func @f(%s: {S} {{borrow}}, %x: i32) {{\n %a = memref.field %s, a : {S} to memref<i32>\n memref.store %x, %a[] : memref<i32>\n func.return\n}}"), "E165");
        // an owned whole: the field can be written, not freed
        ok(&format!("func.func @f(%s: {S} {{mut}}, %x: i32) {{\n %a = memref.field %s, a : {S} to memref<i32>\n memref.store %x, %a[] : memref<i32>\n func.return\n}}"));
        fails(&format!("func.func @f() {{\n %s = memref.alloc() : {S}\n %a = memref.field %s, a : {S} to memref<i32>\n memref.dealloc %a : memref<i32>\n memref.dealloc %s : {S}\n func.return\n}}"), "E164");
        // a view of a stack slot does not leave the frame
        fails(&format!("func.func @f() -> memref<i32> {{\n %s = memref.alloca() : {S}\n %a = memref.field %s, a : {S} to memref<i32>\n func.return %a : memref<i32>\n}}"), "E173");
    }

    const P: &str = "struct<a: memref<?xi32>, b: memref<?xi32>>";

    fn pair(body: &str) -> String {
        format!("func.func @f(%n: index) {{\n %x = memref.alloc(%n) : memref<?xi32>\n %y = memref.alloc(%n) : memref<?xi32>\n {body}\n}}")
    }

    #[test]
    fn a_struct_owns_the_buffers_moved_into_it_and_the_leak_check_sees_them() {
        // dropped by taking it apart
        ok(&pair(&format!("%s = struct.make %x, %y : {P}\n %a, %b = struct.unpack %s : {P}\n memref.dealloc %a : memref<?xi32>\n memref.dealloc %b : memref<?xi32>\n func.return")));
        // nobody took it apart
        fails(&pair(&format!("%s = struct.make %x, %y : {P}\n func.return")), "E169");
        // a buffer in two structs
        fails(&pair(&format!("%s = struct.make %x, %y : {P}\n %t = struct.make %x, %y : {P}\n func.return")), "E163");
        // used after it moved in
        fails(&pair(&format!("%s = struct.make %x, %y : {P}\n memref.dealloc %x : memref<?xi32>\n func.return")), "E163");
    }

    #[test]
    fn a_buffer_can_be_lent_to_a_struct_and_stays_owned() {
        ok(&pair(&format!(
            "%s = struct.make %x, %y {{borrow = [\"a\"], mut = [\"b\"]}} : {P}\n %v = struct.extract %s, a : {P}\n \
             %r = func.call @peek(%v) : (memref<?xi32>) -> i32\n memref.dealloc %x : memref<?xi32>\n memref.dealloc %y : memref<?xi32>\n func.return"
        )));
        // the lent buffer is still the owner's to free
        fails(&pair(&format!("%s = struct.make %x, %y {{borrow = [\"a\", \"b\"]}} : {P}\n func.return")), "E169");
    }

    #[test]
    fn a_view_stays_a_view_inside_a_struct() {
        let decl = format!("func.func @f(%x: memref<?xi32> {{borrow}}, %y: memref<?xi32> {{mut}}) {{\n %s = struct.make %x, %y : {P}\n ");
        // lent for the call, so it cannot be given away through the struct
        ok(&format!("{decl}%a = struct.extract %s, a : {P}\n %b = struct.extract %s, b {{mut}} : {P}\n func.call @fill(%b) : (memref<?xi32>) -> ()\n func.return\n}}"));
        fails(&format!("{decl}%a = struct.extract %s, a {{own}} : {P}\n func.return\n}}"), "E164");
        fails(&format!("{decl}%a = struct.extract %s, a : {P}\n func.call @fill(%a) : (memref<?xi32>) -> ()\n func.return\n}}"), "E165");
        fails(&format!("{decl}%a, %b = struct.unpack %s : {P}\n func.call @take(%a) : (memref<?xi32>) -> ()\n func.return\n}}"), "E164");
    }

    #[test]
    fn taking_a_field_out_leaves_the_struct_partly_moved() {
        let make = format!("%s = struct.make %x, %y : {P}\n %a = struct.extract %s, a {{own}} : {P}\n ");
        // the one left is still owned
        fails(&pair(&format!("{make}memref.dealloc %a : memref<?xi32>\n func.return")), "E169");
        // both taken
        ok(&pair(&format!("{make}%b = struct.extract %s, b {{own}} : {P}\n memref.dealloc %a : memref<?xi32>\n memref.dealloc %b : memref<?xi32>\n func.return")));
        // the same field twice, and the whole after a part
        fails(&pair(&format!("{make}%c = struct.extract %s, a : {P}\n func.return")), "E163");
        fails(&pair(&format!("{make}%p, %q = struct.unpack %s : {P}\n func.return")), "E163");
        // the other field is still there to read
        ok(&pair(&format!("{make}%v = struct.extract %s, b : {P}\n %r = func.call @peek(%v) : (memref<?xi32>) -> i32\n \
            %b = struct.extract %s, b {{own}} : {P}\n memref.dealloc %a : memref<?xi32>\n memref.dealloc %b : memref<?xi32>\n func.return")));
    }

    #[test]
    fn inserting_over_an_owned_field_leaks_it() {
        let make = format!("%s = struct.make %x, %y : {P}\n %z = memref.alloc(%n) : memref<?xi32>\n ");
        fails(&pair(&format!("{make}%t = struct.insert %z into %s, a : {P}\n func.return")), "E175");
        // taken out first, then replaced
        ok(&pair(&format!(
            "{make}%old = struct.extract %s, a {{own}} : {P}\n memref.dealloc %old : memref<?xi32>\n %t = struct.insert %z into %s, a : {P}\n \
             %p, %q = struct.unpack %t : {P}\n memref.dealloc %p : memref<?xi32>\n memref.dealloc %q : memref<?xi32>\n func.return"
        )));
    }

    #[test]
    fn a_mode_on_a_struct_applies_to_the_buffers_in_it() {
        // owned: take it apart, or give it on
        ok(&format!("func.func private @eat({P} {{own}})\nfunc.func @f(%s: {P} {{own}}) {{\n func.call @eat(%s) : ({P}) -> ()\n func.return\n}}"));
        fails(&format!("func.func @f(%s: {P} {{own}}) {{\n func.return\n}}"), "E169");
        fails(&format!("func.func private @eat({P} {{own}})\nfunc.func @f(%s: {P} {{borrow}}) {{\n func.call @eat(%s) : ({P}) -> ()\n func.return\n}}"), "E164");
        // a struct of plain data has no buffer for a mode to describe
        fails("func.func @f(%s: struct<a: i32, b: i32> {own}) {\n func.return\n}", "E171");
    }

    #[test]
    fn a_struct_cannot_carry_a_stack_slot_out_of_its_frame() {
        fails(&format!("func.func @f(%n: index) -> {P} {{\n %x = memref.alloca(%n) : memref<?xi32>\n %y = memref.alloca(%n) : memref<?xi32>\n %s = struct.make %x, %y : {P}\n func.return %s : {P}\n}}"), "E173");
    }

    #[test]
    fn a_union_owns_what_it_holds_as_a_whole() {
        let u = "union<a: memref<?xi32>, b: i32>";
        ok(&format!("func.func @f(%n: index) {{\n %x = memref.alloc(%n) : memref<?xi32>\n %u = union.make %x, a : {u}\n %v = union.extract %u, a {{own}} : {u}\n memref.dealloc %v : memref<?xi32>\n func.return\n}}"));
        fails(&format!("func.func @f(%n: index) {{\n %x = memref.alloc(%n) : memref<?xi32>\n %u = union.make %x, a : {u}\n func.return\n}}"), "E169");
    }

    const A: &str = "struct<m: memref<?xi32>>";
    const B: &str = "struct<a: struct<m: memref<?xi32>>, v: memref<?xi32>>";
    const FIELD: &str = "memref<struct<a: i32, b: i32>>";

    fn one(body: &str) -> String {
        format!("func.func @f(%n: index) {{\n %x = memref.alloc(%n) : memref<?xi32>\n {body}\n}}")
    }

    #[test]
    fn a_struct_that_holds_a_mut_loan_forbids_a_borrow_of_the_same_buffer() {
        // struct A lends x exclusively, and struct B holds A and a borrow of x
        fails(&one(&format!("%a = struct.make %x {{mut = [\"m\"]}} : {A}\n %b = struct.make %a, %x {{borrow = [\"v\"]}} : {B}\n memref.dealloc %x : memref<?xi32>\n func.return")), "E176");
        // the other way round: the borrow is held while A takes the buffer exclusively
        fails(&one(&format!(
            "%v = struct.make %x {{borrow = [\"m\"]}} : {A}\n %a = struct.make %x {{mut = [\"m\"]}} : {A}\n %r = struct.extract %v, m : {A}\n \
             %s = struct.extract %a, m : {A}\n memref.dealloc %x : memref<?xi32>\n func.return"
        )), "E176");
        // A is finished with before x is borrowed again
        ok(&one(&format!(
            "%a = struct.make %x {{mut = [\"m\"]}} : {A}\n %m = struct.extract %a, m {{mut}} : {A}\n func.call @fill(%m) : (memref<?xi32>) -> ()\n \
             %v = struct.make %x {{borrow = [\"m\"]}} : {A}\n %r = struct.extract %v, m : {A}\n %p = func.call @peek(%r) : (memref<?xi32>) -> i32\n \
             memref.dealloc %x : memref<?xi32>\n func.return"
        )));
    }

    #[test]
    fn a_loan_stops_the_owner_from_freeing_writing_or_reading_while_it_is_held() {
        let lend = format!("%s = struct.make %x {{mut = [\"m\"]}} : {A}\n ");
        let later = format!("%v = struct.extract %s, m : {A}\n %r = func.call @peek(%v) : (memref<?xi32>) -> i32\n ");
        // freed, read and written while the loan is used afterwards
        fails(&one(&format!("{lend}memref.dealloc %x : memref<?xi32>\n {later}func.return")), "E176");
        fails(&one(&format!("{lend}%p = func.call @peek(%x) : (memref<?xi32>) -> i32\n {later}memref.dealloc %x : memref<?xi32>\n func.return")), "E176");
        fails(&one(&format!("{lend}func.call @fill(%x) : (memref<?xi32>) -> ()\n {later}memref.dealloc %x : memref<?xi32>\n func.return")), "E176");
        // the same after the last use of the loan
        ok(&one(&format!("{lend}{later}func.call @fill(%x) : (memref<?xi32>) -> ()\n memref.dealloc %x : memref<?xi32>\n func.return")));
        // a loan that is only read allows reading
        ok(&one(&format!(
            "%s = struct.make %x {{borrow = [\"m\"]}} : {A}\n %p = func.call @peek(%x) : (memref<?xi32>) -> i32\n {later}memref.dealloc %x : memref<?xi32>\n func.return"
        )));
        fails(&one(&format!(
            "%s = struct.make %x {{borrow = [\"m\"]}} : {A}\n func.call @fill(%x) : (memref<?xi32>) -> ()\n {later}memref.dealloc %x : memref<?xi32>\n func.return"
        )), "E176");
    }

    #[test]
    fn a_view_of_a_buffer_a_struct_owns_is_held_until_its_last_use() {
        let make = format!("%s = struct.make %x : {A}\n %v = struct.extract %s, m : {A}\n ");
        // the struct is taken apart while the view of its field is still used
        fails(&one(&format!("{make}%q = struct.unpack %s : {A}\n %r = func.call @peek(%v) : (memref<?xi32>) -> i32\n memref.dealloc %q : memref<?xi32>\n func.return")), "E176");
        ok(&one(&format!("{make}%r = func.call @peek(%v) : (memref<?xi32>) -> i32\n %q = struct.unpack %s : {A}\n memref.dealloc %q : memref<?xi32>\n func.return")));
    }

    #[test]
    fn views_of_one_buffer_are_checked_against_each_other_by_what_they_name() {
        let head = format!("func.func @f(%s: {FIELD} {{mut}}) {{\n");
        // different fields of a struct do not conflict, however long they live
        ok(&format!("{head} %a = memref.field %s, a : {FIELD} to memref<i32>\n %b = memref.field %s, b : {FIELD} to memref<i32>\n \
            %x = memref.load %a[] : memref<i32>\n memref.store %x, %b[] : memref<i32>\n memref.store %x, %a[] : memref<i32>\n func.return\n}}"));
        // the same field twice, the first still used
        fails(&format!("{head} %a = memref.field %s, a : {FIELD} to memref<i32>\n %b = memref.field %s, a : {FIELD} to memref<i32>\n \
            %x = memref.load %b[] : memref<i32>\n memref.store %x, %a[] : memref<i32>\n func.return\n}}"), "E176");
        // the first is finished with
        ok(&format!("{head} %a = memref.field %s, a : {FIELD} to memref<i32>\n %x = memref.load %a[] : memref<i32>\n \
            %b = memref.field %s, a : {FIELD} to memref<i32>\n memref.store %x, %b[] : memref<i32>\n func.return\n}}"));
    }

    #[test]
    fn a_returned_view_must_be_of_memory_the_caller_lent() {
        let ret = "-> memref<i32> attributes {res_attrs = [{mut}]}";
        // a view of a lent struct
        ok(&format!("func.func @f(%s: {FIELD} {{mut}}) {ret} {{\n %a = memref.field %s, a : {FIELD} to memref<i32>\n func.return %a : memref<i32>\n}}"));
        // a view of what this function owns, or of its stack
        fails(&format!("func.func @f() {ret} {{\n %s = memref.alloc() : {FIELD}\n %a = memref.field %s, a : {FIELD} to memref<i32>\n func.return %a : memref<i32>\n}}"), "E177");
        fails(&format!("func.func @f() {ret} {{\n %s = memref.alloca() : {FIELD}\n %a = memref.field %s, a : {FIELD} to memref<i32>\n func.return %a : memref<i32>\n}}"), "E177");
        fails(&format!("func.func @f(%s: {FIELD} {{own}}) {ret} {{\n %a = memref.field %s, a : {FIELD} to memref<i32>\n func.return %a : memref<i32>\n}}"), "E177");
        // a struct that holds a view of a local carries the same problem out
        fails(&format!("func.func @f(%n: index) -> {A} {{\n %x = memref.alloc(%n) : memref<?xi32>\n %s = struct.make %x {{borrow = [\"m\"]}} : {A}\n func.return %s : {A}\n}}"), "E177");
        // the buffer itself, given away, is not a view
        ok("func.func @f(%n: index) -> memref<?xi32> attributes {res_attrs = [{own}]} {\n %x = memref.alloc(%n) : memref<?xi32>\n func.return %x : memref<?xi32>\n}");
    }

    #[test]
    fn a_view_a_call_returns_holds_a_loan_of_what_it_was_lent() {
        let pick = "func.func private @pick(memref<?xi32> {mut}) -> memref<?xi32> attributes {res_attrs = [{mut}]}\n";
        let call = "%v = func.call @pick(%x) : (memref<?xi32>) -> memref<?xi32>\n ";
        // freed while the returned view is still used
        fails(&format!("{pick}{}", one(&format!("{call}memref.dealloc %x : memref<?xi32>\n func.call @fill(%v) : (memref<?xi32>) -> ()\n func.return"))), "E176");
        ok(&format!("{pick}{}", one(&format!("{call}func.call @fill(%v) : (memref<?xi32>) -> ()\n memref.dealloc %x : memref<?xi32>\n func.return"))));
    }

    const W: &str = "memref<4xi32, strided<[1], offset: ?>>";
    const WIN: &str = "func.func private @poke(memref<4xi32, strided<[1], offset: ?>> {mut})\n\
        func.func private @two(memref<4xi32, strided<[1], offset: ?>> {mut}, memref<4xi32, strided<[1], offset: ?>> {mut})\n";

    /// A function over a buffer of eight, with `body` after the windows it names.
    fn windows(body: &str) -> String {
        format!("{WIN}func.func @f(%i: index) {{\n %x = memref.alloc() : memref<8xi32>\n {body}\n memref.dealloc %x : memref<8xi32>\n func.return\n}}")
    }

    fn view(name: &str, offset: &str, size: &str, stride: &str) -> String {
        let ty = if size == "4" { W.to_owned() } else { format!("memref<{size}xi32, strided<[{stride}], offset: ?>>") };
        format!("%{name} = memref.subview %x[{offset}][{size}][{stride}] : memref<8xi32> to {ty}\n ")
    }

    fn poke(names: &[&str]) -> String {
        names.iter().map(|n| format!("func.call @poke(%{n}) : ({W}) -> ()\n ")).collect()
    }

    #[test]
    fn windows_onto_one_buffer_conflict_only_where_they_share_an_element() {
        let (lo, hi) = (view("lo", "0", "4", "1"), view("hi", "4", "4", "1"));
        // apart: both lent exclusively at once
        ok(&windows(&format!("{lo}{hi}{}", poke(&["lo", "hi", "lo"]))));
        ok(&windows(&format!("{lo}{hi}func.call @two(%lo, %hi) : ({W}, {W}) -> ()")));
        // overlapping: the first is still used when the second is taken
        let mid = view("mid", "2", "4", "1");
        fails(&windows(&format!("{lo}{mid}{}", poke(&["mid", "lo"]))), "E176");
        // the first is finished with
        ok(&windows(&format!("{lo}{}{mid}{}", poke(&["lo"]), poke(&["mid"]))));
        // the same elements twice
        fails(&windows(&format!("{lo}{hi}{mid}{}", poke(&["hi", "mid", "lo"]))), "E176");
    }

    #[test]
    fn windows_that_step_over_each_other_do_not_conflict() {
        // elements 0, 2, 4, 6 and 1, 3, 5, 7
        let (even, odd) = (view("even", "0", "4", "2"), view("odd", "1", "4", "2"));
        ok(&windows(&format!("{even}{odd}func.call @two(%even, %odd) : ({W}, {W}) -> ()")).replace("strided<[1]", "strided<[2]"));
        // elements 0, 2, 4, 6 and 2, 5, 8..: they meet at 2
        let (a, b) = (view("a", "0", "4", "2"), view("b", "2", "4", "2"));
        fails(&windows(&format!("{a}{b}func.call @two(%a, %b) : ({W}, {W}) -> ()")).replace("strided<[1]", "strided<[2]"), "E166");
    }

    #[test]
    fn a_window_whose_place_is_only_known_at_run_time_may_be_anywhere() {
        let (lo, dynamic) = (view("lo", "0", "4", "1"), view("any", "%i", "4", "1"));
        fails(&windows(&format!("{lo}{dynamic}{}", poke(&["any", "lo"]))), "E176");
    }

    #[test]
    fn a_window_onto_a_window_is_a_window_onto_the_buffer() {
        let small = "memref<2xi32, strided<[1], offset: ?>>";
        let decls = format!("func.func private @poke2({small} {{mut}})\n");
        let head = format!("{}{}", view("lo", "0", "4", "1"), format!("%two = memref.subview %lo[2][2][1] : {W} to {small}\n "));
        let tail = |win: &str| format!("{decls}{}", windows(&format!("{head}{win}func.call @poke2(%two) : ({small}) -> ()")));
        // elements 2 and 3 of the buffer are apart from 4 to 7
        ok(&tail(&format!("{}func.call @poke(%hi) : ({W}) -> ()\n ", view("hi", "4", "4", "1"))));
        // but not from 3 to 6
        fails(&tail(&format!("{}func.call @poke(%mid) : ({W}) -> ()\n ", view("mid", "3", "4", "1"))), "E176");
    }

    #[test]
    fn a_window_is_never_freed_and_keeps_its_buffer_alive() {
        let lo = view("lo", "0", "4", "1");
        // freed while the window is still used
        fails(&format!("{WIN}func.func @f() {{\n %x = memref.alloc() : memref<8xi32>\n {lo}memref.dealloc %x : memref<8xi32>\n {}func.return\n}}", poke(&["lo"])), "E176");
        fails(&windows(&format!("{lo}memref.dealloc %lo : {W}")), "E164");
        // returned: a window onto what this function owns
        fails(&format!("func.func @f() -> {W} attributes {{res_attrs = [{{mut}}]}} {{\n %x = memref.alloc() : memref<8xi32>\n {}func.return %lo : {W}\n}}", view("lo", "0", "4", "1")), "E177");
        // a window onto something that was lent may be returned
        ok(&format!("func.func @f(%x: memref<8xi32> {{mut}}) -> {W} attributes {{res_attrs = [{{mut}}]}} {{\n {}func.return %lo : {W}\n}}", view("lo", "0", "4", "1")));
    }

    #[test]
    fn windows_that_start_at_the_same_value_are_compared_by_their_constants() {
        let w2 = "memref<2xi32, strided<[1], offset: ?>>";
        let decl = format!("func.func private @poke2({w2} {{mut}})\nfunc.func private @pair({w2} {{mut}}, {w2} {{mut}})\n");
        let at = |name: &str, offset: &str| format!("%{name} = memref.subview %x[{offset}][2][1] : memref<8xi32> to {w2}\n ");
        let head = "%c1 = arith.constant 1 : index\n %c2 = arith.constant 2 : index\n %j = arith.addi %i, %c2 : index\n ";
        let call = |names: &[&str]| names.iter().map(|n| format!("func.call @poke2(%{n}) : ({w2}) -> ()\n ")).collect::<String>();
        let body = |wins: String, names: &[&str]| format!("{decl}{}", windows(&format!("{head}{wins}{}", call(names))));
        // %i and %i + 2 are two apart, whatever %i is
        ok(&body(format!("{}{}", at("a", "%i"), at("b", "%j")), &["a", "b"]));
        // %i and %i + 1 are not
        fails(&body(format!("{}{}", at("a", "%i"), at("c", "%j").replace("%j", "%k")).replace("%k", "%i"), &["a", "c"]), "E176");
        // a constant held in a value is the constant
        ok(&body(format!("{}{}", at("a", "0"), at("b", "%c2")), &["a", "b"]));
        // a value of unknown relation to the other
        fails(&format!("{decl}func.func @f(%i: index, %j: index) {{\n %x = memref.alloc() : memref<8xi32>\n {}{}{}memref.dealloc %x : memref<8xi32>\n func.return\n}}", at("a", "%i"), at("b", "%j"), call(&["a", "b"])), "E176");
    }

    #[test]
    fn a_window_that_steps_backwards_covers_the_elements_it_visits() {
        // the source has no negative numbers in a layout, but a front end can build one
        let dims = |text: &str| super::window_dims(text).expect("a window");
        // 1, 0 and 5, 4
        assert!(super::windows_disjoint(&dims("#1:2:-1"), &dims("#5:2:-1")));
        // 1, 0 and 2, 1
        assert!(!super::windows_disjoint(&dims("#1:2:-1"), &dims("#2:2:-1")));
        // 6, 4, 2, 0 and 5, 3, 1: interleaved
        assert!(super::windows_disjoint(&dims("#6:4:-2"), &dims("#5:3:-2")));
        // 0, 2 and 1: the ranges meet, the cells do not
        assert!(super::windows_disjoint(&dims("#0:2:2"), &dims("#1:1:1")));
        // 4, 6 and 5
        assert!(super::windows_disjoint(&dims("#4:2:2"), &dims("#5:1:1")));
        // 0, 2 and 2
        assert!(!super::windows_disjoint(&dims("#0:2:2"), &dims("#2:1:1")));
        // a step of zero is unknown
        assert!(!super::windows_disjoint(&dims("#0:2:0"), &dims("#5:2:1")));
    }

    #[test]
    fn views_that_are_only_read_do_not_exclude_each_other() {
        let head = format!("func.func @f(%s: {FIELD} {{mut}}) {{\n");
        let read = |name: &str| format!("%{name} = memref.field %s, a : {FIELD} to memref<i32>\n ");
        // both are loaded from
        ok(&format!("{head} {}{}%x = memref.load %a[] : memref<i32>\n %y = memref.load %b[] : memref<i32>\n %z = memref.load %a[] : memref<i32>\n func.return\n}}", read("a"), read("b")));
        // one of them is written
        fails(&format!("{head} {}{}%x = memref.load %b[] : memref<i32>\n memref.store %x, %a[] : memref<i32>\n %y = memref.load %b[] : memref<i32>\n func.return\n}}", read("a"), read("b")), "E176");
        // reading the whole while a view is only read
        ok(&format!("func.func @f(%s: {FIELD} {{mut}}) {{\n {}%x = memref.load %a[] : memref<i32>\n func.call @whole(%s, %a) : ({FIELD}, memref<i32>) -> ()\n func.return\n}}", read("a")).replace("func.func @f", &format!("{VIEWS}func.func @f")).replace("@whole(%s, %a) : (memref<struct<a: i32, b: i32>>, memref<i32>)", "@peek1(%a) : (memref<i32>)").replace(&format!("{VIEWS}"), "func.func private @peek1(memref<i32> {borrow})\n"));
    }

    #[test]
    fn a_result_can_say_which_parameters_it_is_a_view_of() {
        let w = "memref<?xi32>";
        let pick = format!("func.func private @pick({w} {{mut}}, {w} {{borrow}}) -> {w} attributes {{res_attrs = [{{mut, from = [0]}}]}}\n");
        let call = |tail: &str| format!("{pick}func.func @f(%n: index) {{\n %x = memref.alloc(%n) : {w}\n %y = memref.alloc(%n) : {w}\n %v = func.call @pick(%x, %y) : ({w}, {w}) -> {w}\n {tail}\n func.return\n}}");
        // only %x is lent to the result: %y may go while the result is used
        ok(&call(&format!("memref.dealloc %y : {w}\n func.call @fill(%v) : ({w}) -> ()\n memref.dealloc %x : {w}")));
        fails(&call(&format!("memref.dealloc %x : {w}\n func.call @fill(%v) : ({w}) -> ()\n memref.dealloc %y : {w}")), "E176");
        // the callee keeps to what it says
        let decl = format!("func.func @g(%a: {w} {{mut}}, %b: {w} {{mut}}) -> {w} attributes {{res_attrs = [{{mut, from = [0]}}]}} {{\n func.return %{{}} : {w}\n}}");
        ok(&decl.replace("%{}", "%a"));
        ok(&decl.replace("%{}", "%b").replace("func.return %b", "func.return %b").replace(&format!("{{mut, from = [0]}}"), "{mut}"));
        let views = |p: &str| format!("func.func @g(%a: memref<8xi32> {{mut}}, %b: memref<8xi32> {{mut}}) -> {W} attributes {{res_attrs = [{{mut, from = [0]}}]}} {{\n %x = memref.subview %{p}[0][4][1] : memref<8xi32> to {W}\n func.return %x : {W}\n}}");
        ok(&views("a"));
        fails(&views("b"), "E178");
    }

    #[test]
    fn strip_removes_the_markers_of_aggregate_ops() {
        let src = one(&format!("%s = struct.make %x {{mut = [\"m\"]}} : {A}\n %v = struct.extract %s, m {{mut}} : {A}\n func.call @fill(%v) : (memref<?xi32>) -> ()\n memref.dealloc %x : memref<?xi32>\n func.return"));
        let (report, passed) = check(&format!("{DECLS}{src}"), "verify-ownership, strip-ownership");
        assert!(passed, "{report}");
        let mut c = run(&format!("{DECLS}{src}"));
        let capture = StringConsumer::new();
        let consumer: Arc<dyn Consumer> = capture.clone();
        let codes = dark_lang_diagnostics::code_registry();
        let mut registry = PassRegistry::new();
        register_standard(&mut registry);
        let mut manager = PassManager::new();
        manager.set_pipeline(Pipeline::parse("verify-ownership, strip-ownership", &registry).expect("known")).keep_going(true);
        manager.run(&c.ctx, &mut c.module, &consumer, &codes).expect("passes");
        let mut text = String::new();
        crate::parser::ir::dumper::Writer::new(&mut text).write_module(&c.ctx, &c.module).expect("prints");
        assert!(text.contains("struct.make") && !text.contains("mut = ") && !text.contains("{mut}"), "{text}");
    }

    const SLOT: &str = "memref<memref<?xi32>>";
    const HOLDER: &str = "memref<struct<a: memref<?xi32>, k: i32>>";

    fn slot(body: &str) -> String {
        format!("func.func @f(%n: index) {{\n %b = memref.alloc(%n) : memref<?xi32>\n %c = memref.alloc() : {SLOT}\n {body}\n}}")
    }

    #[test]
    fn a_buffer_stored_in_memory_is_owned_by_it_until_it_is_moved_out() {
        let put = format!("memref.store %b, %c[] : {SLOT}\n ");
        let free = format!("memref.dealloc %c : {SLOT}\n func.return");
        // moved out, freed, then the memory
        ok(&slot(&format!("{put}%got = memref.load %c[] {{own}} : {SLOT}\n memref.dealloc %got : memref<?xi32>\n {free}")));
        // the memory is freed with the buffer still in it
        fails(&slot(&format!("{put}{free}")), "E180");
        // read through a borrow in between
        ok(&slot(&format!("{put}%v = memref.load %c[] : {SLOT}\n %r = func.call @peek(%v) : (memref<?xi32>) -> i32\n %got = memref.load %c[] {{own}} : {SLOT}\n memref.dealloc %got : memref<?xi32>\n {free}")));
        // a buffer that was moved out is not in the slot any more, and not freed twice
        fails(&slot(&format!("{put}%got = memref.load %c[] {{own}} : {SLOT}\n %again = memref.load %c[] : {SLOT}\n memref.dealloc %got : memref<?xi32>\n {free}")), "E179");
        // nothing was stored
        fails(&slot(&format!("%got = memref.load %c[] : {SLOT}\n memref.dealloc %b : memref<?xi32>\n {free}")), "E179");
        // a second buffer over the first
        fails(&slot(&format!("{put}%d = memref.alloc(%n) : memref<?xi32>\n memref.store %d, %c[] : {SLOT}\n {free}")), "E175");
    }

    #[test]
    fn a_borrow_of_what_memory_owns_is_held_until_its_last_use() {
        let put = format!("memref.store %b, %c[] : {SLOT}\n %v = memref.load %c[] : {SLOT}\n ");
        // the memory is freed, and the buffer lost, while the view is used
        fails(&slot(&format!("{put}memref.dealloc %c : {SLOT}\n %r = func.call @peek(%v) : (memref<?xi32>) -> i32\n func.return")), "E176");
        // moved out under a view
        fails(&slot(&format!("{put}%got = memref.load %c[] {{own}} : {SLOT}\n %r = func.call @peek(%v) : (memref<?xi32>) -> i32\n memref.dealloc %got : memref<?xi32>\n memref.dealloc %c : {SLOT}\n func.return")), "E176");
    }

    #[test]
    fn the_fields_of_a_struct_in_memory_are_slots_of_their_own() {
        let head = format!("func.func @f(%n: index) {{\n %b = memref.alloc(%n) : memref<?xi32>\n %s = memref.alloc() : {HOLDER}\n %a = memref.field %s, a : {HOLDER} to {SLOT}\n ");
        let put = format!("memref.store %b, %a[] : {SLOT}\n ");
        ok(&format!("{head}{put}%got = memref.load %a[] {{own}} : {SLOT}\n memref.dealloc %got : memref<?xi32>\n memref.dealloc %s : {HOLDER}\n func.return\n}}"));
        fails(&format!("{head}{put}memref.dealloc %s : {HOLDER}\n func.return\n}}"), "E180");
        fails(&format!("{head}%got = memref.load %a[] : {SLOT}\n memref.dealloc %b : memref<?xi32>\n memref.dealloc %s : {HOLDER}\n func.return\n}}"), "E179");
    }

    #[test]
    fn a_struct_stored_in_memory_is_taken_out_whole() {
        let st = "struct<a: memref<?xi32>, k: i32>";
        let head = format!("func.func @f(%n: index, %k: i32) {{\n %b = memref.alloc(%n) : memref<?xi32>\n %t = struct.make %b, %k : {st}\n %m = memref.alloc() : {HOLDER}\n memref.store %t, %m[] : {HOLDER}\n ");
        // the struct came out owning the buffer again
        ok(&format!("{head}%u = memref.load %m[] {{own}} : {HOLDER}\n %x, %y = struct.unpack %u : {st}\n memref.dealloc %x : memref<?xi32>\n memref.dealloc %m : {HOLDER}\n func.return\n}}"));
        // still in the memory when it is freed
        fails(&format!("{head}memref.dealloc %m : {HOLDER}\n func.return\n}}"), "E180");
        // loaded without moving it: a borrow, which cannot be taken apart into owners
        fails(&format!("{head}%u = memref.load %m[] : {HOLDER}\n %x, %y = struct.unpack %u : {st}\n memref.dealloc %x : memref<?xi32>\n func.return\n}}"), "E164");
    }

    #[test]
    fn memory_on_the_stack_cannot_take_what_it_owns_with_it() {
        fails("func.func @f(%n: index) {\n %b = memref.alloc(%n) : memref<?xi32>\n %c = memref.alloca() : memref<memref<?xi32>>\n memref.store %b, %c[] : memref<memref<?xi32>>\n func.return\n}", "E180");
        ok("func.func @f(%n: index) {\n %b = memref.alloc(%n) : memref<?xi32>\n %c = memref.alloca() : memref<memref<?xi32>>\n memref.store %b, %c[] : memref<memref<?xi32>>\n \
            %got = memref.load %c[] {own} : memref<memref<?xi32>>\n memref.dealloc %got : memref<?xi32>\n func.return\n}");
    }

    #[test]
    fn memory_given_to_a_callee_that_may_change_it_is_not_followed() {
        let fill = format!("func.func private @fill_slot({SLOT} {{mut}})\n");
        // the callee may store a buffer in it, so loading from it is not known to be empty
        ok(&format!("{fill}{}", slot(&format!("func.call @fill_slot(%c) : ({SLOT}) -> ()\n %got = memref.load %c[] {{own}} : {SLOT}\n memref.dealloc %got : memref<?xi32>\n memref.dealloc %b : memref<?xi32>\n memref.dealloc %c : {SLOT}\n func.return"))));
    }

    #[test]
    fn unpack_takes_the_struct_unless_it_is_asked_to_only_lend_the_fields() {
        let make = format!("%s = struct.make %x, %y : {P}\n ");
        // the default: the fields are owners, the struct is gone
        fails(&pair(&format!("{make}%a, %b = struct.unpack %s : {P}\n %c, %d = struct.unpack %s : {P}\n func.return")), "E163");
        // {borrow}: views, and the struct is still there to take apart
        ok(&pair(&format!(
            "{make}%a, %b = struct.unpack %s {{borrow}} : {P}\n %r = func.call @peek(%a) : (memref<?xi32>) -> i32\n \
             %p, %q = struct.unpack %s : {P}\n memref.dealloc %p : memref<?xi32>\n memref.dealloc %q : memref<?xi32>\n func.return"
        )));
        // views cannot be freed, and what the struct owns is still its to drop
        fails(&pair(&format!("{make}%a, %b = struct.unpack %s {{borrow}} : {P}\n memref.dealloc %a : memref<?xi32>\n func.return")), "E164");
        fails(&pair(&format!("{make}%a, %b = struct.unpack %s {{borrow}} : {P}\n func.return")), "E169");
    }

    const BUF: &str = "memref<?xi32>";

    /// A function over `%n`, a bound and a buffer `%x`, with `body` between the constants and the free.
    fn looped(body: &str, tail: &str) -> String {
        format!(
            "func.func @f(%n: index, %go: i1) {{\n %c0 = arith.constant 0 : index\n %c1 = arith.constant 1 : index\n %x = memref.alloc(%n) : {BUF}\n {body}\n {tail}\n func.return\n}}"
        )
    }

    #[test]
    fn a_loop_body_runs_again_so_what_it_moves_it_moves_twice() {
        let free_x = format!("memref.dealloc %x : {BUF}");
        // read in the body, freed after the loop
        ok(&looped(&format!("scf.for %i = %c0 to %n step %c1 {{\n %r = func.call @peek(%x) : ({BUF}) -> i32\n }}"), &free_x));
        // freed in the body: the second pass frees it again
        fails(&looped(&format!("scf.for %i = %c0 to %n step %c1 {{\n {free_x}\n }}"), ""), "E163");
        // freed after the loop, and used after it is gone
        fails(&looped(&format!("scf.for %i = %c0 to %n step %c1 {{\n }}\n {free_x}"), &format!("func.call @fill(%x) : ({BUF}) -> ()")), "E163");
    }

    #[test]
    fn what_a_loop_body_allocates_is_dropped_by_the_end_of_the_body() {
        let free_x = format!("memref.dealloc %x : {BUF}");
        let each = |inside: &str| format!("scf.for %i = %c0 to %n step %c1 {{\n %t = memref.alloc(%n) : {BUF}\n {inside}\n }}");
        ok(&looped(&each(&format!("memref.dealloc %t : {BUF}")), &free_x));
        fails(&looped(&each(""), &free_x), "E169");
    }

    #[test]
    fn a_buffer_a_loop_carries_is_the_loops_value_afterwards() {
        let carry = |body: &str| {
            format!("%r = scf.for %i = %c0 to %n step %c1 iter_args(%acc = %x) -> ({BUF}) {{\n {body}\n }}")
        };
        // filled each time round, yielded, and freed as the loop's result
        ok(&looped(&carry(&format!("func.call @fill(%acc) : ({BUF}) -> ()\n scf.yield %acc : {BUF}")), &format!("memref.dealloc %r : {BUF}")));
        // the initial value moved into the loop
        fails(&looped(&carry(&format!("scf.yield %acc : {BUF}")), &format!("memref.dealloc %x : {BUF}")), "E163");
        // replaced each time: the old one is freed, a new one yielded
        ok(&looped(&carry(&format!("memref.dealloc %acc : {BUF}\n %new = memref.alloc(%n) : {BUF}\n scf.yield %new : {BUF}")), &format!("memref.dealloc %r : {BUF}")));
        // the result is owned, so it is a leak when nobody frees it
        fails(&looped(&carry(&format!("scf.yield %acc : {BUF}")), ""), "E169");
    }

    #[test]
    fn a_while_loop_forwards_what_it_owns_through_its_condition() {
        let run = |tail: &str| {
            looped(
                &format!("%r = scf.while (%a = %x) : ({BUF}) -> {BUF} {{\n scf.condition(%go) %a : {BUF}\n }} do {{\n ^bb0(%b: {BUF}):\n func.call @fill(%b) : ({BUF}) -> ()\n scf.yield %b : {BUF}\n }}"),
                tail,
            )
        };
        ok(&run(&format!("memref.dealloc %r : {BUF}")));
        fails(&run(""), "E169");
        fails(&run(&format!("memref.dealloc %x : {BUF}")), "E163");
    }

    #[test]
    fn a_loan_used_inside_a_loop_is_held_through_all_of_it() {
        let lend = format!("%s = struct.make %x {{mut = [\"m\"]}} : {A}\n ");
        let use_s = format!("%v = struct.extract %s, m : {A}\n %r = func.call @peek(%v) : ({BUF}) -> i32\n ");
        let write_x = format!("func.call @fill(%x) : ({BUF}) -> ()\n ");
        let free_x = format!("memref.dealloc %x : {BUF}");
        let in_loop = |body: &str| format!("scf.for %i = %c0 to %n step %c1 {{\n {body}\n }}");
        // the loan is used in the body, so it is still held when the next pass writes the buffer
        fails(&looped(&format!("{lend}{}", in_loop(&format!("{write_x}{use_s}"))), &free_x), "E176");
        // finished with before the loop
        ok(&looped(&format!("{lend}{use_s}{}", in_loop(&write_x)), &free_x));
        // taken inside the body and finished with there
        ok(&looped(&in_loop(&format!("{lend}{use_s}")), &format!("{write_x}{free_x}")));
        // held across the loop and used after it
        fails(&looped(&format!("{lend}{}", in_loop(&write_x)), &format!("{use_s}{free_x}")), "E176");
    }

    #[test]
    fn a_region_of_several_blocks_is_followed_along_all_its_paths() {
        let body = |free_in_keep: &str| {
            format!(
                "scf.for %i = %c0 to %n step %c1 {{\n %t = memref.alloc(%n) : {BUF}\n cf.cond_br %go, ^free, ^keep\n ^free:\n memref.dealloc %t : {BUF}\n cf.br ^done\n \
                 ^keep:\n {free_in_keep}\n cf.br ^done\n ^done:\n scf.yield\n }}"
            )
        };
        let free_x = format!("memref.dealloc %x : {BUF}");
        // freed on both paths
        ok(&looped(&body(&format!("memref.dealloc %t : {BUF}")), &free_x));
        // one path leaves it
        fails(&looped(&body(""), &free_x), "E169");
        // an outer buffer freed on one path of the body is freed again by the next pass
        fails(
            &looped(
                &format!("scf.for %i = %c0 to %n step %c1 {{\n cf.cond_br %go, ^free, ^done\n ^free:\n {free_x}\n cf.br ^done\n ^done:\n scf.yield\n }}"),
                "",
            ),
            "E163",
        );
    }

    #[test]
    fn a_loan_carried_round_a_loop_is_held_while_the_carrier_is_used() {
        let lend = format!("%s = struct.make %x {{mut = [\"m\"]}} : {A}\n ");
        let write_x = format!("func.call @fill(%x) : ({BUF}) -> ()\n ");
        let carry = |body: &str| format!("%r = scf.for %i = %c0 to %n step %c1 iter_args(%acc = %s) -> ({A}) {{\n {body}\n }}\n ");
        let use_r = format!("%v = struct.extract %r, m : {A}\n %p = func.call @peek(%v) : ({BUF}) -> i32\n ");
        let free_x = format!("memref.dealloc %x : {BUF}");
        // the carrier is used after the loop, so the buffer cannot be written in between
        fails(&looped(&format!("{lend}{}{write_x}{use_r}", carry("scf.yield %acc : struct<m: memref<?xi32>>")), &free_x), "E176");
        fails(&looped(&format!("{lend}{}", carry(&format!("{write_x}%v = struct.extract %acc, m : {A}\n scf.yield %acc : {A}"))), &free_x), "E176");
        // finished with before it is written
        ok(&looped(&format!("{lend}{}{use_r}{write_x}", carry(&format!("scf.yield %acc : {A}"))), &free_x));
    }

    #[test]
    fn a_slot_that_may_be_empty_on_some_path_cannot_be_loaded() {
        let c = |join: &str| {
            format!(
                "func.func @f(%n: index, %go: i1) {{\n %b = memref.alloc(%n) : {BUF}\n %c = memref.alloc() : {SLOT}\n cf.cond_br %go, ^put, ^join\n ^put:\n \
                 memref.store %b, %c[] : {SLOT}\n cf.br ^join\n ^join:\n {join}\n func.return\n}}"
            )
        };
        let load = format!("%v = memref.load %c[] : {SLOT}\n memref.dealloc %c : {SLOT}");
        let (report, passed) = check(&format!("{DECLS}{}", c(&load)), "verify-ownership");
        assert!(!passed && report.contains("E179") && report.contains("may hold no buffer"), "{report}");
        // stored on both paths
        let both = format!(
            "func.func @f(%n: index, %go: i1) {{\n %b = memref.alloc(%n) : {BUF}\n %c = memref.alloc() : {SLOT}\n cf.cond_br %go, ^put, ^other\n ^put:\n \
             memref.store %b, %c[] : {SLOT}\n cf.br ^join\n ^other:\n memref.store %b, %c[] : {SLOT}\n cf.br ^join\n ^join:\n \
             %v = memref.load %c[] {{own}} : {SLOT}\n memref.dealloc %v : {BUF}\n memref.dealloc %c : {SLOT}\n func.return\n}}"
        );
        ok(&both);
    }

    #[test]
    fn a_callee_is_the_one_its_path_names_from_where_the_call_is_made() {
        // two modules with a `take` each, taking and borrowing: each call means its own
        ok(&format!(
            "module @a {{\n func.func private @take({BUF} {{own}})\n func.func @f(%n: index) {{\n %x = memref.alloc(%n) : {BUF}\n func.call @take(%x) : ({BUF}) -> ()\n func.return\n }}\n}}\n\
             module @b {{\n func.func private @take({BUF} {{borrow}})\n func.func @g(%n: index) {{\n %x = memref.alloc(%n) : {BUF}\n func.call @take(%x) : ({BUF}) -> ()\n memref.dealloc %x : {BUF}\n func.return\n }}\n}}"
        ));
        // a module inside this one, by its path: its `take` owns what it is given
        fails(
            &format!(
                "module @inner {{\n func.func private @take({BUF} {{own}})\n}}\nfunc.func @g(%n: index) {{\n %x = memref.alloc(%n) : {BUF}\n \
                 func.call @inner::@take(%x) : ({BUF}) -> ()\n memref.dealloc %x : {BUF}\n func.return\n}}"
            ),
            "E163",
        );
    }

    #[test]
    fn the_fields_of_a_struct_can_have_modes_of_their_own() {
        let both = format!("func.func private @eat(struct<a: {BUF}, b: {BUF}> {{own = [\"a\"], borrow = [\"b\"]}})\n");
        let st = format!("struct<a: {BUF}, b: {BUF}>");
        let make = format!("%s = struct.make %x, %y : {st}\n ");
        // `a` goes to the callee; `b` is only lent, so it is still the caller's to drop
        ok(&format!("{both}{}", pair(&format!(
            "{make}func.call @eat(%s) : ({st}) -> ()\n %b = struct.extract %s, b {{own}} : {st}\n memref.dealloc %b : {BUF}\n func.return"
        ))));
        fails(&format!("{both}{}", pair(&format!("{make}func.call @eat(%s) : ({st}) -> ()\n func.return"))), "E169");
        fails(&format!("{both}{}", pair(&format!("{make}func.call @eat(%s) : ({st}) -> ()\n %a = struct.extract %s, a : {st}\n func.return"))), "E163");
        // inside the callee: a is owned, b is a borrow
        let callee = |body: &str| format!("func.func @g(%s: {st} {{own = [\"a\"], borrow = [\"b\"]}}) {{\n {body}\n func.return\n}}");
        ok(&callee(&format!("%a = struct.extract %s, a {{own}} : {st}\n memref.dealloc %a : {BUF}")));
        fails(&callee(""), "E169");
        fails(&callee(&format!("%a = struct.extract %s, a {{own}} : {st}\n %b = struct.extract %s, b {{own}} : {st}\n memref.dealloc %a : {BUF}")), "E164");
        // a field the struct does not have
        fails(&format!("func.func private @bad(struct<a: {BUF}, b: i32> {{own = [\"zzz\"]}})"), "E171");
        fails(&format!("func.func private @bad(struct<a: {BUF}, b: i32> {{own = [\"b\"]}})"), "E171");
    }

    #[test]
    fn a_struct_result_can_own_some_fields_and_lend_others() {
        let st = format!("struct<a: {BUF}, b: {BUF}>");
        let res = "attributes {res_attrs = [{own = [\"a\"], borrow = [\"b\"]}]}";
        // returned as it came in: the owned field leaves with it
        ok(&format!("func.func @f(%s: {st} {{own = [\"a\"], borrow = [\"b\"]}}) -> {st} {res} {{\n func.return %s : {st}\n}}"));
        // a field the result says it owns, that the function only borrowed
        fails(&format!("func.func @f(%s: {st} {{borrow}}) -> {st} {res} {{\n func.return %s : {st}\n}}"), "E164");
        // what the caller gets: an owned `a` to drop, and a `b` it cannot free
        let make = format!("func.func private @mk() -> {st} {res}\n");
        ok(&format!("{make}func.func @f() {{\n %s = func.call @mk() : () -> {st}\n %a = struct.extract %s, a {{own}} : {st}\n memref.dealloc %a : {BUF}\n func.return\n}}"));
        fails(&format!("{make}func.func @f() {{\n %s = func.call @mk() : () -> {st}\n func.return\n}}"), "E169");
    }

    const ARR: &str = "memref<4xmemref<?xi32>>";

    fn array(body: &str, tail: &str) -> String {
        format!(
            "func.func @f(%n: index, %i: index) {{\n %c0 = arith.constant 0 : index\n %c1 = arith.constant 1 : index\n %b = memref.alloc(%n) : {BUF}\n %d = memref.alloc(%n) : {BUF}\n \
             %a = memref.alloc() : {ARR}\n {body}\n {tail}\n func.return\n}}"
        )
    }

    #[test]
    fn a_store_at_a_run_time_index_over_a_full_array_may_overwrite_an_owner() {
        let put = |buf: &str, at: &str| format!("memref.store %{buf}, %a[%{at}] : {ARR}\n ");
        let free_a = format!("memref.dealloc %a : {ARR}");
        // element 0 is full, and %i may be 0
        fails(&array(&format!("{}{}", put("b", "c0"), put("d", "i")), &free_a), "E175");
    }

    #[test]
    fn the_elements_of_an_array_of_buffers_are_slots_of_their_own() {
        let put = |buf: &str, at: &str| format!("memref.store %{buf}, %a[%{at}] : {ARR}\n ");
        let take = |at: &str, name: &str| format!("%{name} = memref.load %a[%{at}] {{own}} : {ARR}\n memref.dealloc %{name} : {BUF}\n ");
        let free_a = format!("memref.dealloc %a : {ARR}");
        let free_d = format!("memref.dealloc %d : {BUF}");
        // two elements, both moved out again; the others were never filled
        ok(&array(&format!("{}{}{}{}{free_d}", put("b", "c0"), put("d", "c1"), take("c0", "x"), take("c1", "y")).replace(&format!("{free_d}"), ""), &free_a));
        // an element left in the array when it is freed
        fails(&array(&put("b", "c0"), &free_a), "E180");
        // the same element twice
        fails(&array(&format!("{}{}", put("b", "c0"), put("d", "c0")), &free_a), "E175");
        // an element nothing was stored in
        fails(&array(&format!("%v = memref.load %a[%c1] : {ARR}"), &format!("{free_a}\n memref.dealloc %b : {BUF}\n {free_d}")), "E179");
        // an element that is empty on no path is loaded without a complaint
        ok(&array(&format!("{}{}", put("b", "c0"), take("c0", "x")), &format!("{free_a}\n {free_d}")));
    }

    #[test]
    fn an_element_at_an_index_only_known_at_run_time_may_be_any() {
        let put = format!("memref.store %b, %a[%i] : {ARR}\n ");
        // it may still be there: the array is freed with something in it
        fails(&array(&put, &format!("memref.dealloc %a : {ARR}\n memref.dealloc %d : {BUF}")), "E180");
        // handed to a function that takes it, which drops what it holds
        let drop = format!("func.func private @drop_all({ARR} {{own}})\n");
        ok(&format!("{drop}{}", array(&put, &format!("func.call @drop_all(%a) : ({ARR}) -> ()\n memref.dealloc %d : {BUF}"))));
    }

    #[test]
    fn a_view_of_one_element_does_not_hold_the_others() {
        let put = |buf: &str, at: &str| format!("memref.store %{buf}, %a[%{at}] : {ARR}\n ");
        let rest = format!("%u = memref.load %a[%c0] {{own}} : {ARR}\n memref.dealloc %u : {BUF}\n %w = memref.load %a[%c1] {{own}} : {ARR}\n memref.dealloc %w : {BUF}\n memref.dealloc %a : {ARR}");
        let view = format!("%v = memref.load %a[%c0] : {ARR}\n ");
        let read = format!("%r = func.call @peek(%v) : ({BUF}) -> i32\n ");
        // another element is stored while the view of the first is used
        ok(&array(&format!("{}{view}{}{read}", put("b", "c0"), put("d", "c1")), &rest));
        // the same element
        fails(&array(&format!("{}{view}{}{read}", put("b", "c0"), "memref.dealloc %d : memref<?xi32>\n %e = memref.alloc(%n) : memref<?xi32>\n memref.store %e, %a[%c0] : memref<4xmemref<?xi32>>\n "), &rest), "E176");
    }

    #[test]
    fn memory_that_is_someone_elses_can_be_read_and_neither_emptied_nor_changed() {
        let head = |mode: &str| format!("func.func @f(%c: {SLOT} {{{mode}}}) {{\n");
        let view = format!("%v = memref.load %c[] : {SLOT}\n %r = func.call @peek(%v) : ({BUF}) -> i32\n func.return\n}}");
        ok(&format!("{}{view}", head("borrow")));
        ok(&format!("{}{view}", head("mut")));
        // moving the buffer out of memory the caller keeps
        fails(&format!("{}%v = memref.load %c[] {{own}} : {SLOT}\n memref.dealloc %v : {BUF}\n func.return\n}}", head("mut")), "E164");
        // a buffer lent exclusively out of memory that is only borrowed
        fails(&format!("{}%v = memref.load %c[] {{mut}} : {SLOT}\n func.call @fill(%v) : ({BUF}) -> ()\n func.return\n}}", head("borrow")), "E165");
        ok(&format!("{}%v = memref.load %c[] {{mut}} : {SLOT}\n func.call @fill(%v) : ({BUF}) -> ()\n func.return\n}}", head("mut")));
        // memory that was given: its buffer can be taken
        ok(&format!("{}%v = memref.load %c[] {{own}} : {SLOT}\n memref.dealloc %v : {BUF}\n memref.dealloc %c : {SLOT}\n func.return\n}}", head("own")));
    }

    #[test]
    fn a_view_stored_in_memory_is_held_as_long_as_the_memory_lives() {
        let st = format!("struct<a: {BUF}>");
        let head = format!("%x = memref.alloc(%n) : {BUF}\n %s = struct.make %x : {st}\n %v = struct.extract %s, a : {st}\n ");
        // in memory this function does not own: the view would outlive what it views
        fails(&format!("func.func @f(%c: {SLOT} {{mut}}, %n: index) {{\n {head}memref.store %v, %c[] : {SLOT}\n %q = struct.unpack %s : {st}\n memref.dealloc %q : {BUF}\n func.return\n}}"), "E181");
        // a view of what the caller lent is fine
        ok(&format!("func.func @f(%c: {SLOT} {{mut}}, %v: {BUF} {{borrow}}) {{\n memref.store %v, %c[] : {SLOT}\n func.return\n}}"));
        // in local memory, the struct is held while the memory is read
        fails(&format!("func.func @f(%n: index) {{\n {head}%m = memref.alloc() : {SLOT}\n memref.store %v, %m[] : {SLOT}\n %q = struct.unpack %s : {st}\n memref.dealloc %q : {BUF}\n %w = memref.load %m[] : {SLOT}\n %t = func.call @peek(%w) : ({BUF}) -> i32\n memref.dealloc %m : {SLOT}\n func.return\n}}"), "E176");
        // freeing the memory does not read the view in it
        ok(&format!("func.func @f(%n: index) {{\n {head}%m = memref.alloc() : {SLOT}\n memref.store %v, %m[] : {SLOT}\n %q = struct.unpack %s : {st}\n memref.dealloc %q : {BUF}\n memref.dealloc %m : {SLOT}\n func.return\n}}"));
        // the memory is finished with first
        ok(&format!("func.func @f(%n: index) {{\n {head}%m = memref.alloc() : {SLOT}\n memref.store %v, %m[] : {SLOT}\n memref.dealloc %m : {SLOT}\n %q = struct.unpack %s : {st}\n memref.dealloc %q : {BUF}\n func.return\n}}"));
        // and a view of local memory cannot leave in a container that is returned
        fails(&format!("func.func @f(%n: index) -> {SLOT} attributes {{res_attrs = [{{own}}]}} {{\n {head}%m = memref.alloc() : {SLOT}\n memref.store %v, %m[] : {SLOT}\n func.return %m : {SLOT}\n}}"), "E177");
    }

    #[test]
    fn an_element_of_a_buffer_is_checked_against_the_windows_that_are_held() {
        let (lo, poke) = (view("lo", "0", "4", "1"), format!("func.call @poke(%lo) : ({W}) -> ()\n "));
        let store = |at: &str| format!("%c2 = arith.constant 2 : index\n %c6 = arith.constant 6 : index\n %z = arith.constant 0 : i32\n memref.store %z, %x[%{at}] : memref<8xi32>\n ");
        // outside the window: the elements 0 to 3 are not touched
        ok(&windows(&format!("{lo}{}{poke}", store("c6"))));
        // inside it
        fails(&windows(&format!("{lo}{}{poke}", store("c2"))), "E176");
        // somewhere only known at run time
        fails(&windows(&format!("{lo}{}{poke}", store("i"))), "E176");
        // an element of the window is an element of the buffer
        let inner = format!("%z = arith.constant 0 : i32\n %c1 = arith.constant 1 : index\n memref.store %z, %lo[%c1] : {W}\n ");
        ok(&windows(&format!("{lo}{inner}{poke}")));
    }

    #[test]
    fn offsets_that_differ_by_a_subtraction_are_compared_by_the_difference() {
        let w2 = "memref<2xi32, strided<[1], offset: ?>>";
        let decl = format!("func.func private @poke2({w2} {{mut}})\n");
        let at = |name: &str, offset: &str| format!("%{name} = memref.subview %x[{offset}][2][1] : memref<8xi32> to {w2}\n ");
        let call = |names: &[&str]| names.iter().map(|n| format!("func.call @poke2(%{n}) : ({w2}) -> ()\n ")).collect::<String>();
        let head = "%c4 = arith.constant 4 : index\n %j = arith.subi %i, %c4 : index\n ";
        // %i - 4 and %i are four apart
        ok(&format!("{decl}{}", windows(&format!("{head}{}{}{}", at("a", "%j"), at("b", "%i"), call(&["a", "b"])))));
    }

    #[test]
    fn strip_gives_no_hints_for_modes_on_fields_of_a_struct() {
        let src = format!("func.func private @f(struct<a: {BUF}, b: {BUF}> {{own = [\"a\"], borrow = [\"b\"]}}, {BUF} {{borrow}})");
        let mut c = run(&src);
        assert!(!c.has_error, "{}", c.diagnostics);
        let capture = StringConsumer::new();
        let consumer: Arc<dyn Consumer> = capture.clone();
        let codes = dark_lang_diagnostics::code_registry();
        let mut registry = PassRegistry::new();
        register_standard(&mut registry);
        let mut manager = PassManager::new();
        manager.set_pipeline(Pipeline::parse("strip-ownership", &registry).expect("known")).keep_going(true);
        manager.run(&c.ctx, &mut c.module, &consumer, &codes).expect("passes");
        let mut text = String::new();
        crate::parser::ir::dumper::Writer::new(&mut text).write_module(&c.ctx, &c.module).expect("prints");
        // the borrowed buffer is readonly; the struct, which is not a pointer, has nothing to claim
        assert_eq!(text.matches("readonly").count(), 1, "{text}");
        assert!(!text.contains("noalias") && !text.contains("own") && !text.contains("borrow"), "{text}");
    }

    #[test]
    fn an_alias_parameter_may_be_the_same_memory_as_another_argument() {
        let decl = format!("func.func private @both_alias({BUF} {{alias}}, {BUF} {{alias}})\nfunc.func private @alias_and_mut({BUF} {{alias}}, {BUF} {{mut}})\n");
        let call = |name: &str, x: &str| format!("func.call @{name}(%{x}, %{x}) : ({BUF}, {BUF}) -> ()\n memref.dealloc %x : {BUF}");
        // the same buffer twice, to aliases, and to an alias and an exclusive one
        ok(&format!("{decl}{}", looped("", &call("both_alias", "x"))));
        ok(&format!("{decl}{}", looped("", &call("alias_and_mut", "x"))));
        // two exclusive ones are still two ways to change it
        fails(&format!("func.func private @two_mut({BUF} {{mut}}, {BUF} {{mut}})\n{}", looped("", &call("two_mut", "x"))), "E166");
        // in the function: read and written, never freed or given away
        let body = |text: &str| format!("func.func @g(%a: {BUF} {{alias}}) {{\n {text}\n func.return\n}}");
        ok(&body(&format!("%r = func.call @peek(%a) : ({BUF}) -> i32\n func.call @fill(%a) : ({BUF}) -> ()")));
        fails(&body(&format!("memref.dealloc %a : {BUF}")), "E164");
        fails(&body(&format!("func.call @take(%a) : ({BUF}) -> ()")), "E164");
        // a view of it is not held against anything: the memory may be reached some other way
        ok(&body(&format!("%r = func.call @peek(%a) : ({BUF}) -> i32\n %s = memref.cast %a : {BUF} to {BUF}\n func.call @fill(%a) : ({BUF}) -> ()\n %t = func.call @peek(%s) : ({BUF}) -> i32")));
    }

    #[test]
    fn an_unchecked_op_is_trusted() {
        let free_borrowed = |attr: &str| format!("func.func @g(%a: {BUF} {{borrow}}) {{\n memref.dealloc %a {attr}: {BUF}\n func.return\n}}");
        fails(&free_borrowed(""), "E164");
        ok(&free_borrowed("{unchecked} "));
        // given to an {own} parameter without owning it
        let give = |attr: &str| format!("func.func @g(%a: {BUF} {{borrow}}) {{\n func.call @take(%a) {attr}: ({BUF}) -> ()\n func.return\n}}");
        fails(&give(""), "E164");
        ok(&give("{unchecked} "));
        // written through a borrow, and held against a loan
        let write = |attr: &str| format!("func.func @g(%a: {BUF} {{borrow}}) {{\n func.call @fill(%a) {attr}: ({BUF}) -> ()\n func.return\n}}");
        fails(&write(""), "E165");
        ok(&write("{unchecked} "));
        let lend = format!("%s = struct.make %x {{mut = [\"m\"]}} : {A}\n %v = struct.extract %s, m : {A}\n ");
        let touch = |attr: &str| format!("func.call @fill(%x) {attr}: ({BUF}) -> ()\n %w = struct.extract %s, m : {A}\n %r = func.call @peek(%w) : ({BUF}) -> i32\n ");
        let free = format!("memref.dealloc %x : {BUF}");
        fails(&looped(&format!("{lend}{}", touch("")), &free), "E176");
        ok(&looped(&format!("{lend}{}", touch("{unchecked} ")), &free));
        // what an unchecked free moves is moved: the buffer is not also leaked, and not freed twice
        ok(&looped("", &format!("memref.dealloc %x {{unchecked}} : {BUF}")));
        fails(&looped(&format!("memref.dealloc %x {{unchecked}} : {BUF}"), &format!("memref.dealloc %x : {BUF}")), "E163");
    }

    #[test]
    fn loops_nested_deeply_cost_what_they_do_once() {
        // each level used to run its body again for every pass of the level outside it: nine times a
        // level, so twelve levels did not finish
        let mut inner = format!("%r = func.call @peek(%x) : ({BUF}) -> i32");
        let mut with_alloc = inner.clone();
        for k in 0..12 {
            inner = format!("scf.for %i{k} = %c0 to %n step %c1 {{\n {inner}\n }}");
            with_alloc = format!("scf.for %i{k} = %c0 to %n step %c1 {{\n %t{k} = memref.alloc(%n) : {BUF}\n {with_alloc}\n memref.dealloc %t{k} : {BUF}\n }}");
        }
        let free = format!("memref.dealloc %x : {BUF}");
        let started = std::time::Instant::now();
        ok(&looped(&inner, &free));
        ok(&looped(&with_alloc, &free));
        // a mistake at the bottom of the nest is still found, once
        let bad = looped(&inner.replace("%r = func.call @peek(%x) : (memref<?xi32>) -> i32", &format!("memref.dealloc %x : {BUF}")), "");
        fails(&bad, "E163");
        assert!(started.elapsed() < std::time::Duration::from_secs(20), "took {:?}", started.elapsed());
    }

    #[test]
    fn many_loans_held_at_once_are_found_without_looking_at_each_one() {
        // windows of every other element of a buffer, held at once, none of them meeting another
        let n = 300;
        let w = "memref<1xi32, strided<[1], offset: ?>>";
        let program = |extra: &str| {
            let mut text = format!("func.func private @poke({w} {{borrow}}) -> i32\nfunc.func @wins() {{\n %x = memref.alloc() : memref<{n}xi32>\n");
            for i in (0..n).step_by(2) {
                text += &format!(" %w{i} = memref.subview %x[{i}][1][1] : memref<{n}xi32> to {w}\n");
            }
            text += extra;
            for i in (0..n).step_by(2) {
                text += &format!(" %r{i} = func.call @poke(%w{i}) : ({w}) -> i32\n");
            }
            text + &format!(" memref.dealloc %x : memref<{n}xi32>\n func.return\n}}")
        };
        let store = |at: usize| format!(" %c = arith.constant {at} : index\n %z = arith.constant 0 : i32\n memref.store %z, %x[%c] : memref<{n}xi32>\n");
        let started = std::time::Instant::now();
        ok(&program(""));
        // an element between the windows is free to write; one a window visits is held
        ok(&program(&store(77)));
        fails(&program(&store(78)), "E176");
        // one only known at run time may be any of them
        fails(&program(" %z = arith.constant 0 : i32\n memref.store %z, %x[%i] : memref<300xi32>\n").replace("@wins() {", "@wins(%i: index) {"), "E176");
        assert!(started.elapsed() < std::time::Duration::from_secs(20), "took {:?}", started.elapsed());
        // the same, of fields: three hundred views of one field held at once
        let f = "memref<struct<a: i32, b: i32>>";
        let views = |more: &str| {
            let mut text = format!("func.func private @p(memref<i32> {{borrow}}) -> i32\nfunc.func private @m(memref<i32> {{mut}})\nfunc.func @views() {{\n %s = memref.alloc() : {f}\n");
            for i in 0..n {
                text += &format!(" %v{i} = memref.field %s, a : {f} to memref<i32>\n");
            }
            text += more;
            for i in 0..n {
                text += &format!(" %r{i} = func.call @p(%v{i}) : (memref<i32>) -> i32\n");
            }
            text + &format!(" memref.dealloc %s : {f}\n func.return\n}}")
        };
        ok(&views(""));
        // another field is apart from all of them; the same field lent mutably is not
        ok(&views(&format!(" %q = memref.field %s, b : {f} to memref<i32>\n func.call @m(%q) : (memref<i32>) -> ()\n")));
        fails(&views(&format!(" %q = memref.field %s, a : {f} to memref<i32>\n func.call @m(%q) : (memref<i32>) -> ()\n")), "E176");
    }

    #[test]
    fn loans_held_across_deeply_nested_loops_are_still_found() {
        let lend = format!("%s = struct.make %x {{mut = [\"m\"]}} : {A}\n ");
        let use_s = format!("%v = struct.extract %s, m : {A}\n %r = func.call @peek(%v) : ({BUF}) -> i32\n ");
        let write_x = format!("func.call @fill(%x) : ({BUF}) -> ()\n ");
        let free = format!("memref.dealloc %x : {BUF}");
        let nest = |body: &str| {
            let mut text = body.to_owned();
            for k in 0..30 {
                text = format!("scf.for %i{k} = %c0 to %n step %c1 {{\n {text}\n }}");
            }
            text
        };
        let started = std::time::Instant::now();
        // the loan is used at the bottom, the write is at the top of the nest: held through all of it
        fails(&looped(&format!("{lend}{}", nest(&format!("{write_x}{use_s}"))), &free), "E176");
        ok(&looped(&format!("{lend}{use_s}{}", nest(&write_x)), &free));
        assert!(started.elapsed() < std::time::Duration::from_secs(20), "took {:?}", started.elapsed());
    }

    #[test]
    fn a_parameter_can_say_which_region_its_views_are_of() {
        let st = format!("struct<a: {BUF}, b: {BUF}>");
        let sig = format!("%x: {BUF} {{mut, region = \"a\"}}, %s: {st} {{borrow, holds = [\"a\"]}}");
        let callee = |body: &str| format!("func.func @g({sig}) {{\n {body}\n func.return\n}}");
        let read_s = format!("%v = struct.extract %s, a : {st}\n %r = func.call @peek(%v) : ({BUF}) -> i32\n ");
        let write_x = format!("func.call @fill(%x) : ({BUF}) -> ()\n ");
        // inside: the struct is a view of the memory %x is, so %x cannot be written while it is used
        fails(&callee(&format!("{write_x}{read_s}")), "E176");
        ok(&callee(&format!("{read_s}{write_x}")));
        // the same with no region: the callee cannot know, and the call is rejected on its own terms
        ok(&format!("func.func @g(%x: {BUF} {{mut}}, %s: {st} {{borrow}}) {{\n {write_x}{read_s}\n func.return\n}}"));
    }

    #[test]
    fn a_call_passes_the_memory_a_region_names() {
        let st = format!("struct<a: {BUF}, b: {BUF}>");
        let decl = format!("func.func private @use({BUF} {{mut, region = \"a\"}}, {st} {{borrow, holds = [\"a\"]}})\n");
        let make = |of: &str| format!("%s = struct.make %{of}, %{of} {{borrow = [\"a\", \"b\"]}} : {st}\n ");
        let body = |of: &str| {
            format!(
                "{decl}func.func @f(%n: index) {{\n %x = memref.alloc(%n) : {BUF}\n %y = memref.alloc(%n) : {BUF}\n %o = memref.alloc(%n) : {BUF}\n {}\
                 func.call @use(%x, %s) : ({BUF}, {st}) -> ()\n memref.dealloc %x : {BUF}\n memref.dealloc %y : {BUF}\n memref.dealloc %o : {BUF}\n func.return\n}}",
                make(of)
            )
        };
        // views of the memory that is passed for the region: the callee may write it, and read them
        ok(&body("x"));
        // views of other memory
        fails(&body("y"), "E183");
    }

    #[test]
    fn a_result_can_hold_a_region() {
        let sig = format!("%x: {BUF} {{mut, region = \"a\"}}, %y: {BUF} {{mut}}");
        let res = "attributes {res_attrs = [{mut, holds = [\"a\"]}]}";
        let f = |returned: &str| format!("func.func @f({sig}) -> {BUF} {res} {{\n func.return %{returned} : {BUF}\n}}");
        ok(&f("x"));
        fails(&f("y"), "E178");
        // the caller holds only the region's argument against the result
        let pick = format!("func.func private @pick({BUF} {{mut, region = \"a\"}}, {BUF} {{mut}}) -> {BUF} {res}\n");
        let call = |tail: &str| {
            format!(
                "{pick}func.func @c(%n: index) {{\n %x = memref.alloc(%n) : {BUF}\n %y = memref.alloc(%n) : {BUF}\n %v = func.call @pick(%x, %y) : ({BUF}, {BUF}) -> {BUF}\n {tail}\n func.return\n}}"
            )
        };
        ok(&call(&format!("memref.dealloc %y : {BUF}\n func.call @fill(%v) : ({BUF}) -> ()\n memref.dealloc %x : {BUF}")));
        fails(&call(&format!("memref.dealloc %x : {BUF}\n func.call @fill(%v) : ({BUF}) -> ()\n memref.dealloc %y : {BUF}")), "E176");
    }

    #[test]
    fn a_region_has_to_be_named_once_and_held_only_if_named() {
        fails(&format!("func.func private @f({BUF} {{mut, region = \"a\"}}, {BUF} {{borrow, holds = [\"b\"]}})"), "E171");
        fails(&format!("func.func private @f({BUF} {{mut, region = \"a\"}}, {BUF} {{mut, region = \"a\"}})"), "E171");
        ok(&format!("func.func private @f({BUF} {{mut, region = \"a\"}}, {BUF} {{borrow, holds = [\"a\"]}})"));
    }

    // What the fuzz tests against the reference interpreter (`testing::ownership_fuzz`) found, kept as cases.

    #[test]
    fn one_buffer_cannot_be_put_in_a_struct_twice_if_one_of_them_can_change_it() {
        let st = format!("struct<a: {BUF}, b: {BUF}>");
        let make = |attrs: &str| one(&format!("%s = struct.make %x, %x {attrs}: {st}\n %p, %q = struct.unpack %s : {st}\n func.return"));
        // moved in and lent mutably, or lent mutably and read only
        fails(&make("{mut = [\"a\"]} "), "E182");
        fails(&make("{borrow = [\"a\"], mut = [\"b\"]} "), "E182");
        // read only twice is two readers
        let twice = one(&format!("%s = struct.make %x, %x {{borrow = [\"a\", \"b\"]}} : {st}\n %v = struct.extract %s, a : {st}\n %r = func.call @peek(%v) : ({BUF}) -> i32\n memref.dealloc %x : {BUF}\n func.return"));
        ok(&twice);
    }

    #[test]
    fn a_call_cannot_use_a_buffer_and_an_exclusive_view_of_it_together() {
        let lend = format!("%s = struct.make %x {{mut = [\"a\"]}} : struct<a: {BUF}>\n %v = struct.extract %s, a {{mut}} : struct<a: {BUF}>\n ");
        let both = |args: &str| {
            format!(
                "func.func private @peek2({BUF} {{borrow}}, {BUF} {{borrow}}) -> i32\n{}",
                one(&format!("{lend}%r = func.call @peek2({args}) : ({BUF}, {BUF}) -> i32\n memref.dealloc %x : {BUF}\n func.return"))
            )
        };
        // the view may be changed through, so the buffer cannot be read beside it
        fails(&both("%x, %v"), "E176");
        // a view that is only read leaves the buffer free to be read
        let shared = format!("%s = struct.make %x {{borrow = [\"a\"]}} : struct<a: {BUF}>\n %v = struct.extract %s, a : struct<a: {BUF}>\n ");
        ok(&format!(
            "func.func private @peek2({BUF} {{borrow}}, {BUF} {{borrow}}) -> i32\n{}",
            one(&format!("{shared}%r = func.call @peek2(%x, %v) : ({BUF}, {BUF}) -> i32\n memref.dealloc %x : {BUF}\n func.return"))
        ));
    }

    #[test]
    fn a_buffer_moved_out_of_a_slot_cannot_be_borrowed_after() {
        let slot = format!("%c = memref.alloc() : {SLOT}\n memref.store %x, %c[] : {SLOT}\n %v = memref.load %c[] : {SLOT}\n ");
        let take = format!("%t = memref.load %c[] {{own}} : {SLOT}\n ");
        let read = format!("%r = func.call @peek(%v) : ({BUF}) -> i32\n ");
        let end = format!("memref.dealloc %t : {BUF}\n memref.dealloc %c : {SLOT}\n func.return");
        fails(&one(&format!("{slot}{take}{read}{end}")), "E176");
        ok(&one(&format!("{slot}{read}{take}{end}")));
    }

    #[test]
    fn a_region_holder_used_after_the_callee_may_have_changed_its_region_is_a_conflict() {
        let st = format!("struct<a: {BUF}, b: {BUF}>");
        let decl = format!("func.func private @use({BUF} {{mut, region = \"a\"}}, {st} {{borrow, holds = [\"a\"]}})\n");
        let body = |after: &str| {
            format!(
                "{decl}{}",
                one(&format!(
                    "%s = struct.make %x, %x {{borrow = [\"a\", \"b\"]}} : {st}\n func.call @use(%x, %s) : ({BUF}, {st}) -> ()\n {after}memref.dealloc %x : {BUF}\n func.return"
                ))
            )
        };
        ok(&body(""));
        fails(&body(&format!("%v = struct.extract %s, a : {st}\n %r = func.call @peek(%v) : ({BUF}) -> i32\n ")), "E176");
    }

    #[test]
    fn a_result_that_names_a_region_cannot_return_another_parameter() {
        let f = |returned: &str| format!("func.func @f(%x: {BUF} {{mut, region = \"a\"}}, %y: {BUF} {{mut}}) -> {BUF} attributes {{res_attrs = [{{mut, holds = [\"a\"]}}]}} {{\n func.return %{returned} : {BUF}\n}}");
        ok(&f("x"));
        fails(&f("y"), "E178");
    }

    #[test]
    fn each_field_of_a_struct_can_hold_a_region_of_its_own() {
        let st = format!("struct<a: {BUF}, b: {BUF}>");
        let sig = format!("%x: {BUF} {{mut, region = \"a\"}}, %y: {BUF} {{mut, region = \"b\"}}, %s: {st} {{borrow, holds = {{a = [\"a\"], b = [\"b\"]}}}}");
        let callee = |body: &str| format!("func.func @g({sig}) {{\n {body}\n func.return\n}}");
        let read_s = format!("%v = struct.extract %s, a : {st}\n %r = func.call @peek(%v) : ({BUF}) -> i32\n ");
        // y is the region of the field b: it is free once the struct is no longer used
        ok(&callee(&format!("{read_s}func.call @fill(%y) : ({BUF}) -> ()")));
        fails(&callee(&format!("func.call @fill(%y) : ({BUF}) -> ()\n {read_s}")), "E176");
        // the call: the views in a are of what is passed for a, those in b of what is passed for b
        let decl = format!("func.func private @two({BUF} {{mut, region = \"a\"}}, {BUF} {{mut, region = \"b\"}}, {st} {{borrow, holds = {{a = [\"a\"], b = [\"b\"]}}}})\n");
        let call = |first: &str, second: &str| {
            format!(
                "{decl}func.func @c(%n: index) {{\n %x = memref.alloc(%n) : {BUF}\n %y = memref.alloc(%n) : {BUF}\n %s = struct.make %{first}, %{second} {{borrow = [\"a\", \"b\"]}} : {st}\n \
                 func.call @two(%x, %y, %s) : ({BUF}, {BUF}, {st}) -> ()\n memref.dealloc %x : {BUF}\n memref.dealloc %y : {BUF}\n func.return\n}}"
            )
        };
        ok(&call("x", "y"));
        fails(&call("y", "x"), "E183");
        fails(&call("x", "x"), "E183");
    }

    #[test]
    fn views_stored_in_memory_a_parameter_is_can_be_of_a_region() {
        let sig = format!("%x: {BUF} {{mut, region = \"a\"}}, %c: {SLOT} {{borrow, holds = [\"a\"]}}");
        let callee = |body: &str| format!("func.func @g({sig}) {{\n {body}\n func.return\n}}");
        let view = format!("%v = memref.load %c[] : {SLOT}\n ");
        let read = format!("%r = func.call @peek(%v) : ({BUF}) -> i32\n ");
        let write = format!("func.call @fill(%x) : ({BUF}) -> ()\n ");
        // what is loaded from it is a view of x
        fails(&callee(&format!("{view}{write}{read}")), "E176");
        ok(&callee(&format!("{view}{read}{write}")));
        // what the callee stores into memory that holds a region is a view of it
        let store = format!("func.func @h(%x: {BUF} {{mut, region = \"a\"}}, %z: {BUF} {{mut}}, %c: {SLOT} {{mut, holds = [\"a\"]}}, %v: {BUF} {{borrow}}) {{\n memref.store %v, %c[] : {SLOT}\n func.return\n}}");
        let _ = store;
        let into = |viewed: &str| format!("func.func @h(%x: {BUF} {{mut, region = \"a\"}}, %z: {BUF} {{mut}}, %c: {SLOT} {{mut, holds = [\"a\"]}}) {{\n %s = struct.make %{viewed} {{borrow = [\"a\"]}} : struct<a: {BUF}>\n %v = struct.extract %s, a : struct<a: {BUF}>\n memref.store %v, %c[] : {SLOT}\n func.return\n}}");
        ok(&into("x"));
        fails(&into("z"), "E183");
        // the call: what is stored in the memory passed has to be of what is passed for the region
        let decl = format!("func.func private @use({BUF} {{mut, region = \"a\"}}, {SLOT} {{borrow, holds = [\"a\"]}})\n");
        let caller = |viewed: &str| {
            format!(
                "{decl}func.func @c(%n: index) {{\n %x = memref.alloc(%n) : {BUF}\n %y = memref.alloc(%n) : {BUF}\n %s = struct.make %{viewed} {{borrow = [\"a\"]}} : struct<a: {BUF}>\n \
                 %v = struct.extract %s, a : struct<a: {BUF}>\n %c = memref.alloc() : {SLOT}\n memref.store %v, %c[] : {SLOT}\n func.call @use(%x, %c) : ({BUF}, {SLOT}) -> ()\n \
                 memref.dealloc %c : {SLOT}\n memref.dealloc %x : {BUF}\n memref.dealloc %y : {BUF}\n func.return\n}}"
            )
        };
        ok(&caller("x"));
        fails(&caller("y"), "E183");
    }

    #[test]
    fn each_field_of_a_result_can_be_a_view_of_a_region() {
        let st = format!("struct<a: {BUF}, b: {BUF}>");
        let res = "attributes {res_attrs = [{borrow, holds = {a = [\"a\"], b = [\"b\"]}}]}";
        let sig = format!("%x: {BUF} {{mut, region = \"a\"}}, %y: {BUF} {{mut, region = \"b\"}}");
        let f = |first: &str, second: &str| {
            format!("func.func @f({sig}) -> {st} {res} {{\n %s = struct.make %{first}, %{second} {{borrow = [\"a\", \"b\"]}} : {st}\n func.return %s : {st}\n}}")
        };
        ok(&f("x", "y"));
        fails(&f("y", "x"), "E178");
        // the caller holds each field of the result against its own region
        let decl = format!("func.func private @pair_of({BUF} {{mut, region = \"a\"}}, {BUF} {{mut, region = \"b\"}}) -> {st} {res}\n");
        let caller = |tail: &str| {
            format!(
                "{decl}func.func @c(%n: index) {{\n %x = memref.alloc(%n) : {BUF}\n %y = memref.alloc(%n) : {BUF}\n %r = func.call @pair_of(%x, %y) : ({BUF}, {BUF}) -> {st}\n {tail}\n func.return\n}}"
            )
        };
        let use_r = format!("%v = struct.extract %r, a : {st}\n %p = func.call @peek(%v) : ({BUF}) -> i32\n ");
        ok(&caller(&format!("{use_r}memref.dealloc %x : {BUF}\n memref.dealloc %y : {BUF}")));
        fails(&caller(&format!("memref.dealloc %x : {BUF}\n {use_r}memref.dealloc %y : {BUF}")), "E176");
    }

    #[test]
    fn a_field_that_holds_regions_has_to_be_a_field_and_name_regions() {
        let st = format!("struct<a: {BUF}, b: {BUF}>");
        fails(&format!("func.func private @f({BUF} {{mut, region = \"a\"}}, {st} {{borrow, holds = {{zzz = [\"a\"]}}}})"), "E171");
        fails(&format!("func.func private @f({BUF} {{mut, region = \"a\"}}, {st} {{borrow, holds = {{a = [\"q\"]}}}})"), "E171");
        ok(&format!("func.func private @f({BUF} {{mut, region = \"a\"}}, {st} {{borrow, holds = {{a = [\"a\"]}}}})"));
    }

    #[test]
    fn generic_code_is_checked_again_once_its_types_are_known() {
        // in the body `T` is not known to hold a buffer, so what is taken out of the struct is not followed
        let drops = |dropped: &str| {
            format!(
                "func.func private @sink_t<T>(T {{own}})\n\
                 func.func @unwrap<T>(%s: struct<a: T> {{own}}) {{\n %y = struct.unpack %s : struct<a: T>\n {dropped}func.return\n}}\n\
                 func.func @main(%n: index) {{\n %b = memref.alloc(%n) : {BUF}\n %s = struct.make %b : struct<a: {BUF}>\n func.call @unwrap<{BUF}>(%s) : (struct<a: {BUF}>) -> ()\n func.return\n}}"
            )
        };
        let before = "verify-structure, verify-types, verify-ownership";
        let after = "verify-structure, verify-types, verify-ownership, specialize, verify-ownership-instances";
        // the field is never dropped: the generic body cannot tell, the instance can
        let bad = drops("");
        let (report, passed) = check(&bad, before);
        assert!(passed, "{report}");
        let (report, passed) = check(&bad, after);
        assert!(!passed && report.contains("E169"), "{report}");
        // dropped by a generic callee that takes it
        let good = drops("func.call @sink_t<T>(%y) : (T) -> ()\n ");
        let (report, passed) = check(&good, after);
        assert!(passed, "{report}");
    }

    /// What `pipeline` says (the text of `explain-ownership` or `audit-ownership`) about `src`.
    fn said(src: &str, pipeline: &str) -> String {
        super::EXPLAINED.with(|c| *c.borrow_mut() = Some(String::new()));
        let _ = check(src, pipeline);
        super::EXPLAINED.with(|c| c.borrow_mut().take().unwrap_or_default())
    }

    #[test]
    fn explain_says_what_the_check_made_of_each_value() {
        let st = format!("struct<a: {BUF}>");
        let src = format!(
            "{DECLS}func.func @f(%n: index) {{\n %x = memref.alloc(%n) : {BUF}\n %s = struct.make %x {{mut = [\"a\"]}} : {st}\n %v = struct.extract %s, a : {st}\n \
             %r = func.call @peek(%v) : ({BUF}) -> i32\n memref.dealloc %x : {BUF}\n func.return\n}}"
        );
        let text = said(&src, "explain-ownership");
        assert!(text.contains("@f"), "{text}");
        // the owner, the struct that lends it, and the view
        assert!(text.contains("%x") && text.contains("own") && text.contains("memref.alloc"), "{text}");
        assert!(text.contains("%s") && text.contains("exclusive loan of %x"), "{text}");
        assert!(text.contains("%v") && text.contains("borrow"), "{text}");
    }

    #[test]
    fn audit_lists_where_the_program_says_it_knows_better() {
        let src = format!(
            "{DECLS}func.func private @shared({BUF} {{alias}})\nfunc.func @f(%n: index) {{\n %x = memref.alloc(%n) : {BUF}\n %y = memref.alloc(%n) : {BUF}\n \
             func.call @fill(%x) {{unchecked}} : ({BUF}) -> ()\n memref.leak %y : {BUF}\n memref.dealloc %x : {BUF}\n func.return\n}}"
        );
        let text = said(&src, "audit-ownership");
        assert!(text.contains("alias      @shared: parameter 1"), "{text}");
        assert!(text.contains("unchecked  @f: func.call"), "{text}");
        assert!(text.contains("leak       @f: memref.leak %y"), "{text}");
        assert!(text.contains("1 unchecked, 1 alias, 1 leak"), "{text}");
    }

    #[test]
    fn a_slot_that_holds_a_view_cannot_give_it_away_as_an_owner() {
        let slot = format!("%c = memref.alloc() : {SLOT}\n %y = memref.alloc(%n) : {BUF}\n %v = func.call @pick(%y) : ({BUF}) -> {BUF}\n memref.store %v, %c[] : {SLOT}\n ");
        let decl = format!("func.func private @pick({BUF} {{mut, region = \"a\"}}) -> {BUF} attributes {{res_attrs = [{{mut, holds = [\"a\"]}}]}}\n");
        let body = |take: &str| {
            format!("{decl}{}", one(&format!("{slot}{take}memref.dealloc %c : {SLOT}\n memref.dealloc %y : {BUF}\n memref.dealloc %x : {BUF}\n func.return")))
        };
        // taken out as an owner and freed: it is a view of %y
        fails(&body(&format!("%t = memref.load %c[] {{own}} : {SLOT}\n memref.dealloc %t : {BUF}\n ")), "E164");
        // read through, or lent, it is fine
        ok(&body(&format!("%t = memref.load %c[] : {SLOT}\n %r = func.call @peek(%t) : ({BUF}) -> i32\n ")));
    }

    #[test]
    fn strip_turns_the_modes_into_hints_and_leaves_other_attributes() {
        let src = "func.func private @f(memref<?xi32> {own, alignment = 16}, memref<?xi32> {borrow}, memref<?xi32> {mut}, memref<i32> {out}) -> memref<?xi32> attributes {res_attrs = [{own}]}";
        let mut c = run(src);
        assert!(!c.has_error, "{}", c.diagnostics);
        let capture = StringConsumer::new();
        let consumer: Arc<dyn Consumer> = capture.clone();
        let codes = dark_lang_diagnostics::code_registry();
        let mut registry = PassRegistry::new();
        register_standard(&mut registry);
        let pipeline = Pipeline::parse("strip-ownership, verify-structure", &registry).unwrap();
        let mut manager = PassManager::new();
        manager.set_pipeline(pipeline);
        manager.run(&c.ctx, &mut c.module, &consumer, &codes).unwrap();
        let mut text = String::new();
        crate::parser::ir::dumper::Writer::new(&mut text).write_module(&c.ctx, &c.module).expect("prints");
        assert!(!text.contains("{own") && !text.contains("borrow") && !text.contains("{mut") && !text.contains("{out"), "{text}");
        assert!(text.contains("alignment = 16"), "{text}");
        // own: noalias; borrow: readonly, nocapture; mut: noalias, nocapture; out: noalias, writeonly, nocapture
        assert!(text.contains("noalias") && text.contains("readonly, nocapture"), "{text}");
        assert!(text.contains("noalias, writeonly, nocapture"), "{text}");
        // the result of a function that gives its caller a buffer is fresh
        assert!(text.contains("res_attrs = [{noalias}]"), "{text}");
        // a second run finds no mode and leaves the hints alone
        let before = text.clone();
        manager.run(&c.ctx, &mut c.module, &consumer, &codes).unwrap();
        let mut again = String::new();
        crate::parser::ir::dumper::Writer::new(&mut again).write_module(&c.ctx, &c.module).expect("prints");
        assert_eq!(before, again);
    }

    #[test]
    fn code_with_no_mode_is_not_looked_at() {
        let (report, ok) = check("func.func @f(%b: memref<4xi32>) {\n memref.dealloc %b : memref<4xi32>\n memref.dealloc %b : memref<4xi32>\n func.return\n}", "verify-ownership");
        assert!(ok, "{report}");
    }
}
