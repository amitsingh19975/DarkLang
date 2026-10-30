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
//! # Buffers in memory
//!
//! Memory this function allocates (`memref.alloc`, `memref.alloca`) can hold buffers: a rank 0
//! `memref<memref<…>>`, one field of a `memref<struct<…>>` (through `memref.field`), or a whole struct of
//! them. Each such slot is full or empty. `memref.store` moves an owned buffer in (over a full slot is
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
use dark_lang_common::{index::Index, value_store::IdentifierId};
use crate::parser::report as rep;

use crate::parser::{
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
    /// Also report an owned value that a path ends without consuming. On unless a test turns it off:
    /// the IR checks that everything was dropped, moved or leaked on purpose (`memref.leak`).
    pub leaks: bool,
}

impl Default for OwnershipVerifyPass {
    fn default() -> Self {
        OwnershipVerifyPass { leaks: true }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Mode {
    Own,
    Borrow,
    Mut,
    Out,
}

impl Mode {
    const KEYS: [(&'static str, Mode); 4] = [
        ("own", Mode::Own),
        ("borrow", Mode::Borrow),
        ("mut", Mode::Mut),
        ("out", Mode::Out),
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
        }
    }

    fn label(self) -> &'static str {
        match self {
            Kind::Owned => "own",
            Kind::Borrowed => "borrow",
            Kind::Exclusive => "mut",
            Kind::Out => "out",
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
}

/// The one mode a dictionary names, or why it names several.
fn mode_of(module: &Module, dict: &AttrValue) -> Result<Option<Mode>, rep::BadMode> {
    let AttrValue::Dict(items, _) = dict else {
        return Ok(None);
    };
    let mut found: Option<Mode> = None;
    for (key, _) in items {
        let text = module.get_string(*key);
        if let Some(&(_, mode)) = Mode::KEYS.iter().find(|(k, _)| *k == text) {
            if let Some(first) = found {
                return Err(rep::BadMode::Both(first.name(), mode.name()));
            }
            found = Some(mode);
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

fn modes(module: &Module, list: Option<&AttrValue>, len: usize, bad: &mut Vec<rep::BadMode>) -> Vec<Option<Mode>> {
    let mut out = vec![None; len];
    if let Some(AttrValue::List(items, _)) = list {
        for (i, item) in items.iter().enumerate().take(len) {
            match mode_of(module, item) {
                Ok(m) => out[i] = m,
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
    let modes = modes(module, m.attr(func, "arg_attrs"), sig.inputs.len(), &mut ignored);
    Some(modes.into_iter().map(|m| m.map(Mode::name)).collect())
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
            if module.get_string(d.name) == "arith.addi" {
                if let [a, b] = d.operands.as_slice() {
                    let (x, c) = match (m.const_int(a.value), m.const_int(b.value)) {
                        (_, Some(c)) => (a.value, c),
                        (Some(c), _) => (b.value, c),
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

/// A window onto a window is one window onto the buffer: the inner offsets count in the outer steps.
fn compose_windows(path: Path) -> Path {
    let mut out: Path = Vec::with_capacity(path.len());
    for seg in path {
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
        if x.0.starts_with('#') || y.0.starts_with('#') {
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
#[derive(Clone, PartialEq, Eq, Debug)]
struct Loan {
    root: ValueId,
    path: Path,
    exclusive: bool,
}

/// The loans a value holds, each with the path of the leaf that holds it (`""` for a view itself).
type Loans = Vec<(String, Loan)>;

/// How a message names a slot: `its slot` for the memory itself, else the field.
fn place_text(key: &str) -> String {
    if key.is_empty() { "its slot".to_owned() } else { format!("its field {key}") }
}

/// The fields of a path, as the text a slot is known by.
fn path_text(path: &Path) -> String {
    path.iter().map(|(n, _)| n.as_str()).collect::<Vec<_>>().join(".")
}

fn segments(path: &str) -> Path {
    path.split('.').filter(|s| !s.is_empty()).map(|s| (s.to_owned(), false)).collect()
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
        (Kind::Owned, Some(Mode::Borrow)) => Kind::Borrowed,
        (Kind::Owned, Some(Mode::Mut)) => Kind::Exclusive,
        (k, _) => k,
    }
}

struct Checks<'a> {
    module: &'a Module,
    ctx: &'a Context,
    sigs: AHashMap<IdentifierId, Sig>,
    /// The functions by name, for the callee a message names.
    funcs: AHashMap<IdentifierId, OpId>,
    leaks: bool,
}

impl Pass for OwnershipVerifyPass {
    fn name(&self) -> &'static str {
        "verify-ownership"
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
        let ops = ops_under(module, target);
        let functions: Vec<OpId> = ops.iter().copied().filter(|&o| module.op(o).name == func).collect();

        let mut found: Vec<rep::Report> = Vec::new();
        let mut sigs = AHashMap::new();
        for &f in &functions {
            let data = module.op(f);
            if !data.sym_name.is_valid() {
                continue;
            }
            let Some(AttrValue::Type(ty, _)) = m.attr(f, "function_type") else { continue };
            let Some(Type::Func(sig)) = ctx.get_type(ty.base()) else { continue };
            let mut bad = Vec::new();
            let params = modes(module, m.attr(f, "arg_attrs"), sig.inputs.len(), &mut bad);
            let results = modes(module, m.attr(f, "res_attrs"), sig.outputs.len(), &mut bad);
            for (mode, ty) in params.iter().zip(&sig.inputs).chain(results.iter().zip(&sig.outputs)) {
                let fits = match mode {
                    Some(Mode::Out) => ownable(ctx, ty.base()),
                    Some(_) => ownable(ctx, ty.base()) || holds(module, ctx, ty.base()),
                    None => true,
                };
                if !fits {
                    bad.push(rep::BadMode::NotOwnable);
                }
            }
            for why in bad {
                found.push(rep::Report { kind: rep::Kind::BadMode(why), primary: PassLoc::Op(f), labels: Vec::new() });
            }
            if params.iter().chain(&results).any(Option::is_some) {
                let result_from = froms(module, ctx, m.attr(f, "res_attrs"), sig.outputs.len());
                sigs.insert(data.sym_name, Sig { params, results, result_from });
            }
        }

        let funcs: AHashMap<IdentifierId, OpId> =
            functions.iter().filter(|&&f| module.op(f).sym_name.is_valid()).map(|&f| (module.op(f).sym_name, f)).collect();
        let checks = Checks { module, ctx, sigs, funcs, leaks: self.leaks };
        for &f in &functions {
            checks.function(f, &mut found);
        }
        let failed = !found.is_empty();
        for report in &found {
            cx.diagnostics().report(report);
        }
        if failed { Err(PassFailure) } else { Ok(()) }
    }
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
                    let mode = self.callee(op).and_then(|c| self.sigs.get(&c)).and_then(|s| s.params.get(i).copied().flatten());
                    mode == Some(Mode::Borrow)
                }
                "memref.cast" | "memref.field" | "memref.subview" => {
                    i == 0 && d.results.first().is_some_and(|&(r, _)| self.only_read(r, uses, depth + 1))
                }
                _ => false,
            }
        })
    }

    /// The values that flow from one place to another through a structured op: what a loop is given
    /// to what its body receives, what the body yields to what the loop returns and receives next time.
    fn region_flow(&self, op: OpId) -> Vec<(ValueId, ValueId)> {
        let module = self.module;
        let data = module.op(op);
        let first = |region: usize| data.regions.get(region).and_then(|r| module.region(*r).blocks.first().copied());
        let tail_operands = |b: BlockId| -> Vec<ValueId> {
            let t = module.block_tail(b);
            if t.is_valid() { module.op(t).operands.iter().map(|u| u.value).collect() } else { Vec::new() }
        };
        let mut pairs = Vec::new();
        match module.get_string(data.name) {
            "scf.for" | "affine.for" => {
                let (Some(body), n) = (first(0), data.results.len()) else { return pairs };
                let args = &module.block(body).args;
                let inits = data.operands.len().saturating_sub(n);
                let yielded = tail_operands(body);
                for i in 0..n {
                    let (Some(init), Some(arg), Some(&(res, _))) = (data.operands.get(inits + i), args.get(1 + i), data.results.get(i)) else { continue };
                    pairs.push((init.value, *arg));
                    pairs.push((init.value, res));
                    if let Some(&y) = yielded.get(i) {
                        pairs.push((y, res));
                        pairs.push((y, *arg));
                    }
                }
            }
            "scf.while" => {
                let (Some(before), Some(after)) = (first(0), first(1)) else { return pairs };
                let (bargs, aargs) = (&module.block(before).args, &module.block(after).args);
                for (init, arg) in data.operands.iter().zip(bargs) {
                    pairs.push((init.value, *arg));
                }
                let forwarded = tail_operands(before);
                for (i, f) in forwarded.iter().skip(1).enumerate() {
                    if let Some(a) = aargs.get(i) {
                        pairs.push((*f, *a));
                    }
                    if let Some(&(r, _)) = data.results.get(i) {
                        pairs.push((*f, r));
                    }
                }
                for (y, arg) in tail_operands(after).iter().zip(bargs) {
                    pairs.push((*y, *arg));
                }
            }
            _ => {}
        }
        pairs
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

    /// A rank 0 slot that holds a buffer, or a struct of them, in memory this function allocated: that
    /// memory and the fields to the slot, and the type held. Memory from anywhere else is not followed.
    fn slot_place(&self, v: ValueId) -> Option<(ValueId, Path, TypeId)> {
        let module = self.module;
        let Some(Type::Memref { elem, dims, .. }) = self.ctx.get_type(module.value(v).ty.base()) else { return None };
        if !dims.is_empty() || !(ownable(self.ctx, elem.base()) || holds(module, self.ctx, *elem)) {
            return None;
        }
        let (root, path) = place_of(module, self.ctx, v);
        let def = Matchers::new(module, self.ctx).defining_op(root)?;
        matches!(module.get_string(module.op(def).name), "memref.alloc" | "memref.alloca").then_some((root, path, *elem))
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
                                let exclusive = mode == Some(Mode::Mut) || k == Kind::Exclusive;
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

    fn callee(&self, op: OpId) -> Option<IdentifierId> {
        match Matchers::new(self.module, self.ctx).attr(op, "callee")? {
            AttrValue::SymbolRef(path, _) => path.last().copied(),
            _ => None,
        }
    }

    /// The function a call names, when it is defined here.
    fn callee_op(&self, op: OpId) -> Option<OpId> {
        self.callee(op).and_then(|name| self.funcs.get(&name).copied())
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
        let sig = self.sigs.get(&data.sym_name).cloned().unwrap_or_default();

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
        for (arg, (mode, ty)) in module.block(entry).args.iter().zip(sig.params.iter().zip(self.param_types(f))) {
            if let Some(mode) = mode {
                let kind = Kind::of(*mode);
                flow.kinds.insert(*arg, kind);
                flow.origin.insert(*arg, (PassLoc::Value(*arg), rep::Origin::Param { mode: mode.name(), func: f }));
                if let Some(ty) = ty {
                    let mut paths = Vec::new();
                    leaf_paths(module, self.ctx, ty, "", &mut paths, 0);
                    if holds(module, self.ctx, ty) {
                        flow.leaves.insert(*arg, paths.into_iter().map(|p| (p, kind)).collect());
                    }
                }
            }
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
                            let sig = self.callee(op).and_then(|c| self.sigs.get(&c));
                            for (i, &(r, _)) in d.results.iter().enumerate() {
                                if let Some(Some(mode)) = sig.map(|s| s.results.get(i).copied().flatten()) {
                                    let why = rep::Origin::CallResult { callee: self.callee_op(op), mode: mode.name() };
                                    flow.kind(r, Kind::of(mode), PassLoc::Op(op), why);
                                    // a view the callee returns is taken from what it was lent
                                    if matches!(mode, Mode::Borrow | Mode::Mut) {
                                        let params = sig.map(|s| s.params.clone()).unwrap_or_default();
                                        let from = sig.and_then(|s| s.result_from.get(i).cloned().flatten());
                                        let mut held: Loans = Vec::new();
                                        for (j, u) in d.operands.iter().enumerate() {
                                            // a result that says which parameters it is a view of holds only those
                                            if from.as_ref().is_some_and(|f| !f.contains(&j)) {
                                                continue;
                                            }
                                            let pm = params.get(j).copied().flatten();
                                            let vty = module.value(u.value).ty;
                                            if matches!(pm, Some(Mode::Own | Mode::Out)) || !(ownable(self.ctx, vty.base()) || holds(module, self.ctx, vty)) {
                                                continue;
                                            }
                                            let loan = match flow.loans.get(&u.value).and_then(|l| l.first()) {
                                                Some((_, l)) => l.clone(),
                                                None => {
                                                    let (root, path) = flow.place(module, self.ctx, u.value);
                                                    Loan { root, path, exclusive: pm == Some(Mode::Mut) && mode == Mode::Mut }
                                                }
                                            };
                                            held.push((String::new(), loan));
                                        }
                                        let from = d.operands.first().map(|u| u.value);
                                        flow.set_loans(r, from, held);
                                    }
                                    let ty = self.module.value(r).ty;
                                    if holds(module, self.ctx, ty) {
                                        let mut paths = Vec::new();
                                        leaf_paths(module, self.ctx, ty, "", &mut paths, 0);
                                        flow.set_leaves(r, paths.into_iter().map(|p| (p, Kind::of(mode))).collect());
                                    }
                                }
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
                                    flow.set_loans(r, Some(u.value), vec![(String::new(), Loan { root, path, exclusive })]);
                                }
                            }
                        }
                        // a buffer loaded from a slot of memory allocated here: borrowed from the slot, or moved out
                        "memref.load" => {
                            let (Some(u), Some(&(r, _))) = (d.operands.first(), d.results.first()) else { continue };
                            let Some((root, base, _)) = self.slot_place(u.value) else { continue };
                            if !matches!(flow.kinds.get(&root), Some(Kind::Owned | Kind::Stack)) {
                                continue;
                            }
                            let mode = self.load_mode(op);
                            let kind = match mode {
                                Mode::Own => Kind::Owned,
                                Mode::Mut => Kind::Exclusive,
                                _ => Kind::Borrowed,
                            };
                            let why = rep::Origin::Slot { from: u.value, mode: kind.label() };
                            let rty = module.value(r).ty;
                            let exclusive = mode == Mode::Mut;
                            if ownable(self.ctx, rty.base()) {
                                flow.kind(r, kind, PassLoc::Op(op), why);
                                if mode != Mode::Own {
                                    flow.set_loans(r, Some(u.value), vec![(String::new(), Loan { root, path: base, exclusive })]);
                                }
                            } else if holds(module, self.ctx, rty) {
                                let paths = self.slot_leaves(rty);
                                if kind == Kind::Owned {
                                    flow.kind(r, Kind::Owned, PassLoc::Op(op), why);
                                }
                                flow.set_leaves(r, paths.iter().map(|p| (p.clone(), kind)).collect());
                                if mode != Mode::Own {
                                    let held = paths
                                        .iter()
                                        .map(|p| (p.clone(), Loan { root, path: base.iter().cloned().chain(segments(p)).collect(), exclusive }))
                                        .collect();
                                    flow.set_loans(r, Some(u.value), held);
                                }
                            }
                        }
                        "memref.cast" => {
                            if let (Some(u), Some(&(r, _))) = (d.operands.first(), d.results.first()) {
                                if let Some(&k) = flow.kinds.get(&u.value) {
                                    flow.kind(r, k, PassLoc::Op(op), rep::Origin::Cast { from: u.value, mode: k.label() });
                                    // the same object: what the operand holds, the result holds
                                    let held = flow.loans.get(&u.value).cloned().unwrap_or_default();
                                    flow.set_loans(r, Some(u.value), held);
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

        // where the blocks lead
        let mut preds: AHashMap<BlockId, Vec<BlockId>> = AHashMap::new();
        for &b in &blocks {
            let tail = module.block_tail(b);
            if tail.is_valid() {
                for succ in &module.op(tail).successors {
                    preds.entry(succ.block).or_default().push(b);
                }
            }
        }

        let mut start = State::default();
        for (arg, mode) in module.block(entry).args.iter().zip(&sig.params) {
            match mode {
                Some(Mode::Own) => {
                    start.live.insert(*arg);
                }
                Some(Mode::Out) => {
                    start.uninit.insert(*arg);
                }
                _ => {}
            }
        }

        let env = Env { checks: self, kinds: &kinds, leaves: &leaves, origin: &origin, sig: &sig };
        let mut outs: AHashMap<BlockId, State> = AHashMap::new();
        let mut ins: AHashMap<BlockId, State> = AHashMap::new();
        let mut changed = true;
        let mut rounds = 0;
        while changed && rounds < 64 {
            changed = false;
            rounds += 1;
            for &b in &blocks {
                let mut state = State::default();
                let mut reached = b == entry;
                if b == entry {
                    state = start.clone();
                }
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
                    if kinds.get(arg) == Some(&Kind::Owned) {
                        state.live.insert(*arg);
                    }
                }
                ins.insert(b, state.clone());
                let mut scratch = Vec::new();
                for op in module.block_ops(b) {
                    env.step(op, &mut state, &mut scratch);
                }
                if outs.get(&b) != Some(&state) {
                    outs.insert(b, state);
                    changed = true;
                }
            }
        }

        // report once, with the states that settled
        for &b in &blocks {
            let Some(mut state) = ins.remove(&b) else { continue };
            for op in module.block_ops(b) {
                env.step(op, &mut state, out);
            }
        }
        // a block that takes an owned value must be given one on every path into it
        for &b in &blocks {
            let tail = module.block_tail(b);
            if !tail.is_valid() || !ins.contains_key(&b) && b != entry {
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
        self.check_loans(&blocks, &kinds, &loans, &parent, &origin, &sig, &module.block(entry).args, out);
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
        out: &mut Vec<rep::Report>,
    ) {
        if loans.is_empty() {
            return;
        }
        let module = self.module;
        let scan = LoanScan { c: self, kinds, loans, parent, origin, sig, params };
        let live_out = |b: BlockId, live_in: &AHashMap<BlockId, AHashSet<ValueId>>| -> AHashSet<ValueId> {
            let tail = module.block_tail(b);
            let mut live = AHashSet::new();
            if tail.is_valid() {
                for succ in &module.op(tail).successors {
                    if let Some(l) = live_in.get(&succ.block) {
                        live.extend(l.iter().copied());
                    }
                }
            }
            live
        };
        let mut live_in: AHashMap<BlockId, AHashSet<ValueId>> = AHashMap::new();
        for _ in 0..64 {
            let mut changed = false;
            for &b in blocks.iter().rev() {
                let mut live = live_out(b, &live_in);
                let ops: Vec<OpId> = module.block_ops(b).collect();
                scan.ops(&ops, &mut live, None);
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
        for &b in blocks {
            let ops: Vec<OpId> = module.block_ops(b).collect();
            let mut live = live_out(b, &live_in);
            let mut found: Vec<rep::Report> = Vec::new();
            scan.ops(&ops, &mut live, Some(&mut found));
            found.reverse();
            out.extend(found);
        }
    }

    /// The memory `op` uses, and how: shared (read, borrowed) or exclusive (written, moved, freed, lent mutably).
    fn accesses(&self, op: OpId, kinds: &AHashMap<ValueId, Kind>, loans: &AHashMap<ValueId, Loans>) -> Vec<Access> {
        let module = self.module;
        let data = module.op(op);
        let name = module.get_string(data.name);
        let operands: Vec<ValueId> = data.operands.iter().map(|u| u.value).collect();
        let at = |index: usize, exclusive: bool, what: &'static str| -> Option<Access> {
            let value = *operands.get(index)?;
            Some(Access { value, index, place: place_with(loans, module, self.ctx, value), exclusive, what })
        };
        let owned = |i: usize| operands.get(i).is_some_and(|v| kinds.get(v) == Some(&Kind::Owned));
        let mut found: Vec<Option<Access>> = Vec::new();
        match name {
            "func.call" => {
                let sig = self.callee(op).and_then(|c| self.sigs.get(&c));
                for i in 0..operands.len() {
                    found.push(match sig.and_then(|s| s.params.get(i).copied().flatten()) {
                        Some(Mode::Own) => at(i, true, "moved"),
                        Some(Mode::Mut | Mode::Out) => at(i, true, "written"),
                        Some(Mode::Borrow) | None => at(i, false, "read"),
                    });
                }
            }
            "memref.load" => found.push(match self.load_mode(op) {
                Mode::Own => at(0, true, "moved"),
                Mode::Mut => at(0, true, "lent mutably"),
                _ => at(0, false, "read"),
            }),
            "memref.store" => {
                found.push(if owned(0) { at(0, true, "moved") } else { at(0, false, "read") });
                found.push(at(1, true, "written"));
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
}

impl LoanScan<'_, '_> {
    /// What an op that has no regions does to the holders that are live: its results are defined here,
    /// and the holders it uses are live before it.
    fn transfer(&self, op: OpId, live: &mut AHashSet<ValueId>) {
        let d = self.c.module.op(op);
        for &(r, _) in &d.results {
            live.remove(&r);
        }
        for u in d.operands.iter().chain(d.successors.iter().flat_map(|s| s.args.iter())) {
            if self.loans.contains_key(&u.value) {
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

    fn block_ops(&self, region: usize, op: OpId) -> Option<(Vec<OpId>, Vec<ValueId>)> {
        let module = self.c.module;
        let b = module.region(*module.op(op).regions.get(region)?).blocks.first().copied()?;
        Some((module.block_ops(b).collect(), module.block(b).args.to_vec()))
    }

    fn op(&self, op: OpId, later: &[OpId], live: &mut AHashSet<ValueId>, mut found: Option<&mut Vec<rep::Report>>) {
        let module = self.c.module;
        if let Some(found) = found.as_deref_mut() {
            self.check(op, later, live, found);
        }
        match module.get_string(module.op(op).name) {
            // a body runs again: what it uses of the holders from outside is live all through it
            "scf.for" | "affine.for" => {
                if let Some((body, args)) = self.block_ops(0, op) {
                    let after = live.clone();
                    let mut head: AHashSet<ValueId> = AHashSet::new();
                    for _ in 0..8 {
                        let mut l = after.clone();
                        l.extend(head.iter().copied());
                        self.ops(&body, &mut l, None);
                        args.iter().for_each(|a| _ = l.remove(a));
                        if l == head {
                            break;
                        }
                        head = l;
                    }
                    let mut l = after.clone();
                    l.extend(head.iter().copied());
                    self.ops(&body, &mut l, found.as_deref_mut());
                    *live = after;
                    live.extend(head);
                }
                self.transfer(op, live);
            }
            "scf.while" => {
                if let (Some((before, bargs)), Some((after, aargs))) = (self.block_ops(0, op), self.block_ops(1, op)) {
                    let exit = live.clone();
                    let pass = |head: &AHashSet<ValueId>, found: Option<&mut Vec<rep::Report>>, first: Option<&mut Vec<rep::Report>>| {
                        let mut la = head.clone();
                        self.ops(&after, &mut la, found);
                        aargs.iter().for_each(|a| _ = la.remove(a));
                        let mut lb = exit.clone();
                        lb.extend(la);
                        self.ops(&before, &mut lb, first);
                        bargs.iter().for_each(|a| _ = lb.remove(a));
                        lb
                    };
                    let mut head: AHashSet<ValueId> = AHashSet::new();
                    for _ in 0..8 {
                        let next = pass(&head, None, None);
                        if next == head {
                            break;
                        }
                        head = next;
                    }
                    if let Some(f) = found.as_deref_mut() {
                        let mut la = head.clone();
                        self.ops(&after, &mut la, Some(&mut *f));
                        let mut lb = exit.clone();
                        lb.extend(la.iter().filter(|v| !aargs.contains(v)).copied());
                        self.ops(&before, &mut lb, Some(f));
                    }
                    *live = exit;
                    live.extend(head);
                }
                self.transfer(op, live);
            }
            "target.if" => {
                let after = live.clone();
                let mut all = after.clone();
                for region in 0..module.op(op).regions.len() {
                    if let Some((body, _)) = self.block_ops(region, op) {
                        let mut l = after.clone();
                        self.ops(&body, &mut l, found.as_deref_mut());
                        all.extend(l);
                    }
                }
                *live = all;
                self.transfer(op, live);
            }
            _ => self.transfer(op, live),
        }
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
                // a result that names the parameters it is a view of is a view of those
                let other = self.sig.result_from.get(index).cloned().flatten().and_then(|from| {
                    loans.get(&u.value).into_iter().flatten().find_map(|(_, l)| {
                        let at = self.params.iter().position(|p| *p == l.root)?;
                        (!from.contains(&at)).then(|| {
                            let n: Vec<String> = from.iter().map(|i| (i + 1).to_string()).collect();
                            (l.root, format!("parameter {}", n.join(" and ")))
                        })
                    })
                });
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
        let mut holders: Vec<ValueId> = live.iter().copied().collect();
        holders.extend(d.operands.iter().map(|u| u.value).filter(|v| loans.contains_key(v)));
        holders.sort_by_key(|v| module.value(*v).name_span);
        holders.dedup();
        holders.retain(|h| !d.results.iter().any(|(r, _)| r == h));
        let is_call = module.get_string(d.name) == "func.call";
        for acc in c.accesses(op, kinds, loans) {
            let own = loans.get(&acc.value);
            let hit = holders.iter().find_map(|&h| {
                if h == acc.value || (is_call && d.operands.iter().any(|u| u.value == h)) {
                    return None;
                }
                // taken from what it is used through: not another party
                let mut up = parent.get(&acc.value).copied();
                for _ in 0..16 {
                    match up {
                        Some(p) if p == h => return None,
                        Some(p) => up = parent.get(&p).copied(),
                        None => break,
                    }
                }
                loans[&h].iter().find_map(|(_, l)| {
                    let same = own.is_some_and(|o| o.iter().any(|(_, m)| m == l));
                    let clash = l.root == acc.place.0 && paths_overlap(&l.path, &acc.place.1) && (l.exclusive || acc.exclusive);
                    (clash && !same).then_some((h, l.exclusive))
                })
            });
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

/// A use of memory: through which operand, of which part of which root.
struct Access {
    value: ValueId,
    index: usize,
    place: (ValueId, Path),
    exclusive: bool,
    what: &'static str,
}

struct Env<'a, 'b> {
    checks: &'b Checks<'a>,
    kinds: &'b AHashMap<ValueId, Kind>,
    leaves: &'b AHashMap<ValueId, Leaves>,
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
                let sig = c.callee(op).and_then(|f| c.sigs.get(&f));
                let mut exclusive: Vec<(usize, ValueId)> = Vec::new();
                for (i, &v) in operands.iter().enumerate() {
                    let role = match sig.and_then(|s| s.params.get(i).copied().flatten()) {
                        Some(Mode::Own) => Role::Consume,
                        Some(Mode::Mut) => {
                            exclusive.push((i, v));
                            Role::Update
                        }
                        Some(Mode::Out) => {
                            exclusive.push((i, v));
                            Role::Write
                        }
                        Some(Mode::Borrow) | None => Role::Read,
                    };
                    roles[i] = role;
                }
                let callee = c.callee_op(op);
                // two arguments that are the same memory, one of them exclusive: the other cannot be
                // reached through the exclusive one. Views of different fields of a struct are not.
                for i in 1..operands.len() {
                    for first in 0..i {
                        let exclusive_pair = exclusive.iter().any(|(k, _)| *k == i || *k == first);
                        if exclusive_pair && places_overlap(module, c.ctx, operands[first], operands[i]) {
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
                set(&mut roles, 0, Role::Consume);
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
                    roles[i] = if own { Role::Consume } else { Role::Escape };
                }
            }
            _ => {}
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
            "struct.extract" | "union.extract" => self.extract_effects(op, st, out),
            "struct.insert" => self.insert_effects(op, st, out),
            "memref.store" => self.store_effects(op, st, out),
            "memref.load" => self.load_effects(op, st, out),
            "func.call" => self.call_effects(op, st),
            _ => {}
        }
        for &(r, _) in &data.results {
            if self.kinds.get(&r) == Some(&Kind::Owned) {
                st.live.insert(r);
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

    fn run_block(&self, b: BlockId, st: &mut State, out: &mut Vec<rep::Report>) {
        for op in self.checks.module.block_ops(b) {
            self.step(op, st, out);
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

    /// A structured op: its regions run from the state before it. A loop's body runs again and again,
    /// so what it moved the first time is moved the second; what it allocated must be gone by its end.
    fn region_op(&self, op: OpId, st: &mut State, out: &mut Vec<rep::Report>) {
        let c = self.checks;
        let module = c.module;
        let data = module.op(op);
        let name = module.get_string(data.name);
        let first_block = |region: usize| data.regions.get(region).and_then(|r| module.region(*r).blocks.first().copied());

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

        match name {
            "scf.for" | "affine.for" => {
                let (Some(body), Some(&region)) = (first_block(0), data.regions.first()) else { return };
                let inner = self.defs_in(region);
                let args = module.block(body).args.clone();
                let entry = st.clone();
                let mut head = entry.clone();
                for _ in 0..16 {
                    let mut s = head.clone();
                    self.fresh(&mut s, &inner, &args);
                    self.run_block(body, &mut s, &mut Vec::new());
                    self.forget(&mut s, &inner);
                    let mut next = head.clone();
                    next.join(&s);
                    if next == head {
                        break;
                    }
                    head = next;
                }
                let mut s = head;
                self.fresh(&mut s, &inner, &args);
                self.run_block(body, &mut s, out);
                self.leak_inner(body, &inner, &s, out);
                self.forget(&mut s, &inner);
                *st = entry;
                st.join(&s);
            }
            "scf.while" => {
                let (Some(before), Some(after), Some(&r0), Some(&r1)) = (first_block(0), first_block(1), data.regions.first(), data.regions.get(1)) else { return };
                let (ib, ia) = (self.defs_in(r0), self.defs_in(r1));
                let all: AHashSet<ValueId> = ib.union(&ia).copied().collect();
                let (bargs, aargs) = (module.block(before).args.clone(), module.block(after).args.clone());
                // one pass: the condition block, then (if it goes on) the body; the state where it stops
                let pass = |s: &mut State, out: &mut Vec<rep::Report>| -> State {
                    self.fresh(s, &ib, &bargs);
                    self.run_block(before, s, out);
                    self.leak_inner(before, &ib, s, out);
                    let exit = s.clone();
                    self.fresh(s, &ia, &aargs);
                    self.run_block(after, s, out);
                    self.leak_inner(after, &ia, s, out);
                    exit
                };
                let entry = st.clone();
                let mut head = entry.clone();
                for _ in 0..16 {
                    let mut s = head.clone();
                    pass(&mut s, &mut Vec::new());
                    self.forget(&mut s, &all);
                    let mut next = head.clone();
                    next.join(&s);
                    if next == head {
                        break;
                    }
                    head = next;
                }
                let mut s = head;
                let mut exit = pass(&mut s, out);
                self.forget(&mut exit, &all);
                *st = exit;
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
                for &region in &data.regions {
                    let Some(b) = module.region(region).blocks.first().copied() else { continue };
                    let inner = self.defs_in(region);
                    let mut s = entry.clone();
                    self.fresh(&mut s, &inner, &[]);
                    self.run_block(b, &mut s, out);
                    self.leak_inner(b, &inner, &s, out);
                    self.forget(&mut s, &inner);
                    match result.as_mut() {
                        Some(r) => r.join(&s),
                        None => result = Some(s),
                    }
                }
                if let Some(r) = result {
                    *st = r;
                }
            }
        }
    }

    /// The slot of memory allocated here that `v` names, when it is still followed: the memory, the
    /// text of the path to the slot, and the type held.
    fn tracked(&self, v: ValueId, st: &State) -> Option<(ValueId, String, TypeId)> {
        let (root, path, elem) = self.checks.slot_place(v)?;
        (matches!(self.kinds.get(&root), Some(Kind::Owned | Kind::Stack)) && !st.opaque.contains(&root)).then(|| (root, path_text(&path), elem))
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
        st.opaque.insert(v);
    }

    /// `memref.store %b, %slot[]`: an owned buffer moves into the slot, and one the slot already owns is lost.
    fn store_effects(&self, op: OpId, st: &mut State, out: &mut Vec<rep::Report>) {
        let c = self.checks;
        let data = c.module.op(op);
        let (Some(v), Some(slot)) = (data.operands.first().map(|u| u.value), data.operands.get(1).map(|u| u.value)) else { return };
        let Some((root, base, elem)) = self.tracked(slot, st) else { return };
        let leaves = c.slot_leaves(elem);
        let owned: Vec<String> = match self.leaves.get(&v) {
            Some(ls) => ls.iter().filter(|(_, k)| *k == Kind::Owned).map(|(p, _)| p.clone()).collect(),
            None if self.kinds.get(&v) == Some(&Kind::Owned) => vec![String::new()],
            None => Vec::new(),
        };
        if let Some(key) = leaves.iter().map(|p| join(&base, p)).find(|k| st.slots.contains_key(&(root, k.clone()))) {
            let field = if key.is_empty() { "slot".to_owned() } else { key };
            out.push(self.with_origin(root, report(rep::Kind::OverwriteOwned { value: root, field }, PassLoc::Operand { op, index: 1 })));
        }
        for p in &leaves {
            st.slots.remove(&(root, join(&base, p)));
        }
        for p in owned {
            st.slots.insert((root, join(&base, &p)), Moved { op, index: Some(0), action: rep::Action::Store("memref.store".to_owned()) });
        }
    }

    /// `memref.load %slot[]`: the slot has to hold a buffer on some path to here; `{own}` takes it out.
    fn load_effects(&self, op: OpId, st: &mut State, out: &mut Vec<rep::Report>) {
        let c = self.checks;
        let data = c.module.op(op);
        let Some(slot) = data.operands.first().map(|u| u.value) else { return };
        let Some((root, base, elem)) = self.tracked(slot, st) else { return };
        let keys: Vec<String> = c.slot_leaves(elem).iter().map(|p| join(&base, p)).collect();
        if let Some(key) = keys.iter().find(|k| !st.slots.contains_key(&(root, (*k).clone()))) {
            let kind = rep::Kind::EmptySlot { value: root, place: place_text(key) };
            out.push(self.with_origin(root, report(kind, PassLoc::Operand { op, index: 0 })));
        }
        if c.load_mode(op) == Mode::Own {
            for key in keys {
                st.slots.remove(&(root, key));
            }
        }
    }

    /// A callee that is given memory it may change, or take, can fill or empty its slots: they are not followed after.
    fn call_effects(&self, op: OpId, st: &mut State) {
        let c = self.checks;
        let sig = c.callee(op).and_then(|f| c.sigs.get(&f));
        for (i, u) in c.module.op(op).operands.iter().enumerate() {
            if matches!(sig.and_then(|s| s.params.get(i).copied().flatten()), Some(Mode::Own | Mode::Mut | Mode::Out)) {
                let root = place_of(c.module, c.ctx, u.value).0;
                if matches!(self.kinds.get(&root), Some(Kind::Owned | Kind::Stack)) {
                    st.slots.retain(|k, _| k.0 != root);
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
                        for h in hints_for(key) {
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
