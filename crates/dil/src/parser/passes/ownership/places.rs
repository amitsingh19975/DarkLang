use super::*;

/// The name of the field a `memref.field` views.
pub(super) fn field_name(module: &Module, ctx: &Context, op: OpId) -> Option<String> {
    match Matchers::new(module, ctx).attr(op, "field")? {
        AttrValue::Str(s, _) => Some(module.get_string(*s).to_owned()),
        _ => None,
    }
}

/// Where a memref points: the memref it is a view of (through `cast` and `field`), and the fields it
/// goes through.
pub(super) fn place_of(
    module: &Module,
    ctx: &Context,
    mut v: ValueId,
) -> (ValueId, Path) {
    let mut path = Vec::new();
    loop {
        let crate::parser::ir::value::ValueDef::OpResult { op } = module.value(v).def else {
            break;
        };
        let data = module.op(op);
        let Some(src) = data.operands.first().map(|u| u.value) else {
            break;
        };
        match module.get_string(data.name) {
            // a view over the same memory with another shape: the place is the whole of it
            "memref.cast"
            | "memref.collapse_shape"
            | "memref.expand_shape"
            | "memref.transpose"
            | "memref.reshape"
            | "memref.reinterpret_cast"
            | "memref.view"
            | "memref.assume_alignment"
            | "memref.extract_strided_metadata"
            | "memref.as_ptr"
            | "llvm.getelementptr"
            | "llvm.bitcast"
            | "llvm.addrspacecast" => v = src,
            // a window onto part of the buffer: which part, when it is written in the op
            "memref.subview" => {
                path.push(window_segment(module, ctx, op));
                v = src;
            }
            "memref.field" => {
                path.push(field_name(module, ctx, op).unwrap_or_default());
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
pub(in crate::parser::passes) struct Off {
    pub(in crate::parser::passes) base: u64,
    pub(in crate::parser::passes) k: i64,
}

/// One dimension of a window: where it starts, how many it has and the step, each when it is known.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(in crate::parser::passes) struct Dim {
    pub(in crate::parser::passes) offset: Option<Off>,
    pub(in crate::parser::passes) size: Option<i64>,
    pub(in crate::parser::passes) size_sym: Option<Off>,
    pub(in crate::parser::passes) stride: Option<i64>,
}

/// An `index` value as a base and a constant: a constant, `x + constant`, or the value itself.
pub(super) fn symbolic(m: &Matchers<'_>, module: &Module, v: ValueId, depth: u32) -> Off {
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
                            return Off {
                                base: inner.base,
                                k,
                            };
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
        Off {
            base: h.finish() | 1,
            k: 0,
        }
    }
}

/// The name of the path segment for the window `memref.subview` takes: `#` and the dimensions as
/// `offset:size:stride` joined by `;`, with `?` for what is only known at run time. An offset that is
/// a run-time value plus a constant is `b<value>+<constant>`.
pub(super) fn window_segment(module: &Module, ctx: &Context, op: OpId) -> String {
    let m = Matchers::new(module, ctx);
    let data = module.op(op);
    // the entries that are values are the operands after the source, offsets first
    let mut dynamic = data.operands.iter().skip(1).map(|u| u.value);
    let mut list = |key: &str| -> Vec<Option<(Option<i64>, Option<ValueId>)>> {
        match m.attr(op, key) {
            Some(AttrValue::List(items, _)) => items
                .iter()
                .map(|i| match i {
                    AttrValue::Int(id, _) => {
                        Some((module.integer(*id).and_then(|n| n.to_i64()), None))
                    }
                    _ => Some((None, dynamic.next())),
                })
                .collect(),
            _ => Vec::new(),
        }
    };
    let (o, s, t) = (
        list("static_offsets"),
        list("static_sizes"),
        list("static_strides"),
    );
    let number = |e: Option<&Option<(Option<i64>, Option<ValueId>)>>| match e.copied().flatten() {
        Some((Some(n), _)) => Some(n),
        Some((None, Some(v))) => m.const_int(v).and_then(|k| i64::try_from(k).ok()),
        _ => None,
    };
    let dims: Vec<Dim> = (0..o.len().max(s.len()).max(t.len()))
        .map(|i| {
            let (size, size_sym) = match s.get(i).copied().flatten() {
                Some((Some(n), _)) => (Some(n), None),
                Some((None, Some(v))) => {
                    let sym = symbolic(&m, module, v, 0);
                    if sym.base == 0 {
                        (Some(sym.k), None)
                    } else {
                        (None, Some(sym))
                    }
                }
                _ => (None, None),
            };
            Dim {
                offset: match o.get(i).copied().flatten() {
                    Some((Some(k), _)) => Some(Off { base: 0, k }),
                    Some((None, Some(v))) => Some(symbolic(&m, module, v, 0)),
                    _ => None,
                },
                size,
                size_sym,
                stride: number(t.get(i)),
            }
        })
        .collect();
    window_text(&dims)
}

/// Byte-range window segment `#{offset}:{size}:1` for static pointer GEPs/loads/stores.
pub(super) fn byte_window_segment(offset: i64, size: i64) -> String {
    window_text(&[Dim {
        offset: Some(Off { base: 0, k: offset }),
        size: Some(size),
        size_sym: None,
        stride: Some(1),
    }])
}

/// Byte offset added by a single static 1-index `llvm.getelementptr` op (`operands.len() == 1`).
pub(super) fn gep_step_bytes(module: &Module, ctx: &Context, op: OpId) -> Option<i64> {
    use crate::parser::ir::layout::{Rules, layout_for};
    let data = module.op(op);
    if data.operands.len() != 1 {
        return None;
    }
    let m = Matchers::new(module, ctx);
    let (AttrValue::List(indices, _) | AttrValue::DenseArray { values: indices, .. }) = m.attr(op, "rawConstantIndices")? else {
        return None;
    };
    if indices.len() != 1 {
        return None;
    }
    let AttrValue::Int(id, _) = indices[0] else {
        return None;
    };
    let k = module.integer(id)?.to_i64()?;
    if k == i64::from(i32::MIN) || k < 0 {
        return None;
    }
    let AttrValue::Type(elem_ty, _) = m.attr(op, "elem_type")? else {
        return None;
    };
    let elem_sz = i64::try_from(layout_for(Rules::of(&module.target), ctx, elem_ty.base())?.size).ok()?;
    k.checked_mul(elem_sz)
}

/// If `v` is derived from a root pointer solely by static single-index `llvm.getelementptr` /
/// `llvm.bitcast` / `llvm.addrspacecast`, returns `(base, total_byte_offset)`.
pub(super) fn static_gep_offset(
    module: &Module,
    ctx: &Context,
    mut v: ValueId,
) -> Option<(ValueId, i64)> {
    let mut total: i64 = 0;
    loop {
        let crate::parser::ir::value::ValueDef::OpResult { op } = module.value(v).def else {
            return Some((v, total));
        };
        let data = module.op(op);
        let Some(src) = data.operands.first().map(|u| u.value) else {
            return Some((v, total));
        };
        match module.get_string(data.name) {
            "llvm.bitcast" | "llvm.addrspacecast" => {
                v = src;
            }
            "llvm.getelementptr" => {
                total = total.checked_add(gep_step_bytes(module, ctx, op)?)?;
                v = src;
            }
            _ => return Some((v, total)),
        }
    }
}

pub(in crate::parser::passes) fn window_dims(segment: &str) -> Option<Vec<Dim>> {
    let body = segment.strip_prefix('#')?;
    let num = |t: &str| t.parse::<i64>().ok();
    let off = |t: &str| match t.strip_prefix('b') {
        Some(rest) => {
            let (base, k) = rest.split_once('+')?;
            Some(Off {
                base: u64::from_str_radix(base, 16).ok()?,
                k: k.parse().ok()?,
            })
        }
        None => num(t).map(|k| Off { base: 0, k }),
    };
    Some(
        body.split(';')
            .map(|d| {
                let mut p = d.split(':');
                let offset = p.next().and_then(off);
                let raw_size = p.next().and_then(off);
                let (size, size_sym) = match raw_size {
                    Some(Off { base: 0, k }) => (Some(k), None),
                    Some(sym) => (None, Some(sym)),
                    None => (None, None),
                };
                Dim {
                    offset,
                    size,
                    size_sym,
                    stride: p.next().and_then(num),
                }
            })
            .collect(),
    )
}

pub(super) fn window_text(dims: &[Dim]) -> String {
    let show = |n: Option<i64>| n.map_or("?".to_owned(), |n| n.to_string());
    let at = |o: Option<Off>| match o {
        Some(Off { base: 0, k }) => k.to_string(),
        Some(Off { base, k }) => format!("b{base:x}+{k}"),
        None => "?".to_owned(),
    };
    let size_txt = |d: &Dim| match (d.size, d.size_sym) {
        (Some(n), _) => n.to_string(),
        (None, Some(sym)) => format!("b{:x}+{}", sym.base, sym.k),
        (None, None) => "?".to_owned(),
    };
    format!(
        "#{}",
        dims.iter()
            .map(|d| format!("{}:{}:{}", at(d.offset), size_txt(d), show(d.stride)))
            .collect::<Vec<_>>()
            .join(";")
    )
}

/// The indices of an element segment (`[1,2]`), with `None` for one only known at run time (`[*]`).
pub(in crate::parser::passes) fn index_of(segment: &str) -> Option<Vec<i64>> {
    let body = segment.strip_prefix('[')?.strip_suffix(']')?;
    body.split(',')
        .map(|t| t.trim().parse::<i64>().ok())
        .collect()
}

/// An element index that is a number of cells past a base only known at run time (`[b1f+3]`).
pub(super) fn sym_of(segment: &str) -> Option<(u64, i64)> {
    let body = segment.strip_prefix("[b")?.strip_suffix(']')?;
    let (base, k) = body.split_once('+')?;
    Some((u64::from_str_radix(base, 16).ok()?, k.parse().ok()?))
}

/// Whether the element at `index` is one the window visits: `Some(false)` when it is certainly not.
pub(super) fn window_has(dims: &[Dim], index: &[i64]) -> bool {
    if dims.len() != index.len() {
        return true;
    }
    dims.iter().zip(index).all(|(d, &i)| {
        let (Some(o), Some(s), Some(t)) = (d.offset, d.size, d.stride) else {
            return true;
        };
        if o.base != 0 || t == 0 || s < 0 {
            return true;
        }
        let rel = i - o.k;
        rel % t == 0 && (0..s).contains(&(rel / t))
    })
}

/// A window onto a window is one window onto the buffer: the inner offsets count in the outer steps.
/// An index into a window is the index into the buffer when the window is known.
pub(super) fn compose_windows(path: Path) -> Path {
    let mut out: Path = Vec::with_capacity(path.len());
    for seg in path {
        if seg.starts_with('[') {
            if let Some(window) = out.last().and_then(|l| window_dims(&l)) {
                // a window that starts past a base known only at run time: the index stays past that base
                if let (
                    Some(idx),
                    [
                        Dim {
                            offset: Some(Off { base, k }),
                            stride: Some(t),
                            ..
                        },
                    ],
                ) = (index_of(&seg), window.as_slice())
                {
                    if *base != 0 && idx.len() == 1 {
                        if let Some(at) = idx[0].checked_mul(*t).and_then(|d| d.checked_add(*k)) {
                            *out.last_mut().expect("there is a last") =
                                format!("[b{base:x}+{at}]");
                            continue;
                        }
                    }
                }
                let absolute = index_of(&seg).and_then(|idx| {
                    (idx.len() == window.len())
                        .then(|| {
                            window
                                .iter()
                                .zip(&idx)
                                .map(|(d, &i)| {
                                    d.offset
                                        .filter(|o| o.base == 0)
                                        .zip(d.stride)
                                        .and_then(|(o, t)| i.checked_mul(t)?.checked_add(o.k))
                                })
                                .collect::<Option<Vec<i64>>>()
                        })
                        .flatten()
                });
                *out.last_mut().expect("there is a last") = match absolute {
                    Some(idx) => format!(
                        "[{}]",
                        idx.iter().map(i64::to_string).collect::<Vec<_>>().join(",")
                    ),
                    None => "[*]".to_owned(),
                };
                continue;
            }
        }
        if let (Some(last), Some(inner)) = (out.last(), window_dims(&seg)) {
            if let Some(outer) = window_dims(&last) {
                let dims: Vec<Dim> = outer
                    .iter()
                    .zip(&inner)
                    .map(|(o, i)| Dim {
                        offset: (|| {
                            let (start, step, at) = (o.offset?, o.stride?, i.offset?);
                            // the inner offset counts in outer steps: a run-time part stays only if the step is one
                            let scaled = match at.base {
                                0 => Off {
                                    base: 0,
                                    k: at.k.checked_mul(step)?,
                                },
                                _ if step == 1 => at,
                                _ => return None,
                            };
                            let base = match (start.base, scaled.base) {
                                (0, b) | (b, 0) => b,
                                _ => return None,
                            };
                            Some(Off {
                                base,
                                k: start.k.checked_add(scaled.k)?,
                            })
                        })(),
                        size: i.size,
                        size_sym: i.size_sym,
                        stride: o.stride.zip(i.stride).and_then(|(a, b)| a.checked_mul(b)),
                    })
                    .collect();
                *out.last_mut().expect("there is a last") = window_text(&dims);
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
pub(super) fn windows_disjoint(a: &[Dim], b: &[Dim]) -> bool {
    let sym_split = |left: &Dim, right: &Dim| -> bool {
        // `[xk .. sym + xk + xs)` vs `[sym + yk ..)` with unit stride: disjoint when `xk + xs <= yk`.
        let (
            Some(Off { base: 0, k: xk }),
            Some(Off { base: sym, k: xs }),
            Some(1),
            Some(Off { base: ybase, k: yk }),
            Some(1),
        ) = (left.offset, left.size_sym, left.stride, right.offset, right.stride)
        else {
            return false;
        };
        sym != 0 && sym == ybase && xk.checked_add(xs).is_some_and(|end_off| end_off <= yk)
    };
    a.iter().zip(b).any(|(x, y)| {
        if sym_split(x, y) || sym_split(y, x) {
            return true;
        }
        let (Some(xo), Some(yo), Some(xs), Some(ys), Some(xt), Some(yt)) =
            (x.offset, y.offset, x.size, y.size, x.stride, y.stride)
        else {
            return false;
        };
        if xo.base != yo.base || xs < 1 || ys < 1 || xt == 0 || yt == 0 {
            return false;
        }
        // small enough to look at the cells: the ranges may meet where the cells do not (0, 2 and 1)
        if xs <= 512 && ys <= 512 {
            let cells: AHashSet<i64> = (0..xs)
                .filter_map(|k| k.checked_mul(xt)?.checked_add(xo.k))
                .collect();
            return !(0..ys)
                .filter_map(|k| k.checked_mul(yt)?.checked_add(yo.k))
                .any(|c| cells.contains(&c));
        }
        // the first and last element, whichever way it steps
        let span = |o: i64, s: i64, t: i64| -> Option<(i64, i64)> {
            let end = (s - 1).checked_mul(t)?.checked_add(o)?;
            Some((o.min(end), o.max(end)))
        };
        let (Some((xl, xh)), Some((yl, yh))) = (span(xo.k, xs, xt), span(yo.k, ys, yt)) else {
            return false;
        };
        xh < yl
            || yh < xl
            || (xt.abs() == yt.abs() && xt.abs() > 1 && (xo.k - yo.k).rem_euclid(xt.abs()) != 0)
    })
}

/// Whether two memrefs may be (parts of) the same memory: views of one memref overlap unless they
/// go through different fields of a struct.
pub(super) fn places_overlap(module: &Module, ctx: &Context, a: ValueId, b: ValueId) -> bool {
    let ((ra, pa), (rb, pb)) = (place_of(module, ctx, a), place_of(module, ctx, b));
    ra == rb && paths_overlap(&pa, &pb)
}

/// The fields (and elements and windows) from a root to a part of it.
pub(in crate::parser::passes) type Path = Vec<String>;

/// Whether two parts of one root can be the same memory.
pub(in crate::parser::passes) fn paths_overlap(pa: &Path, pb: &Path) -> bool {
    for (x, y) in pa.iter().zip(pb) {
        // windows onto the same buffer: apart when no element is in both
        if let (Some(a), Some(b)) = (window_dims(&x), window_dims(&y)) {
            if windows_disjoint(&a, &b) {
                return false;
            }
            continue;
        }
        // element against element: apart when both are known and differ, or past the same base by different amounts
        if x.starts_with('[') && y.starts_with('[') {
            if let (Some(a), Some(b)) = (index_of(&x), index_of(&y)) {
                if a != b {
                    return false;
                }
            }
            if let (Some((bx, kx)), Some((by, ky))) = (sym_of(&x), sym_of(&y)) {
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
                [
                    Dim {
                        offset: Some(o),
                        size: Some(n),
                        stride: Some(t),
                        ..
                    },
                ] if o.base == base && *t != 0 && *n >= 0 => {
                    let rel = k - o.k;
                    rel % t == 0 && (0..*n).contains(&(rel / t))
                }
                _ => true,
            },
            _ => true,
        };
        if (x.starts_with('#') && y.starts_with('[') && !element_in(&x, &y))
            || (y.starts_with('#') && x.starts_with('[') && !element_in(&y, &x))
        {
            return false;
        }
        if x.starts_with('#')
            || y.starts_with('#')
            || x.starts_with('[')
            || y.starts_with('[')
        {
            continue;
        }
        if x != y {
            // they leave each other at a struct: apart
            return false;
        }
    }
    // one is the whole of the other, or the same
    true
}

/// The part of the memory `v` is: the root it was taken from and the fields to it, through the loan
/// it holds when it is a view of a field of a struct.
pub(in crate::parser::passes) fn place_with(
    loans: &AHashMap<ValueId, Loans>,
    module: &Module,
    ctx: &Context,
    v: ValueId,
) -> (ValueId, Path) {
    let (root, path) = place_of(module, ctx, v);
    match loans
        .get(&root)
        .and_then(|l| l.iter().find(|(p, _)| p.is_empty()))
    {
        Some((_, loan)) => (
            loan.root,
            compose_windows(loan.path.iter().cloned().chain(path).collect()),
        ),
        None => (root, path),
    }
}

/// What a view or a struct field holds on the memory it was taken from, for as long as the view or the
/// struct lives.
#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub(in crate::parser::passes) struct Loan {
    pub(in crate::parser::passes) root: ValueId,
    pub(in crate::parser::passes) path: Path,
    pub(in crate::parser::passes) exclusive: bool,
    /// A borrowing closure's loan: objects only when the borrowed place ends (drop, move, free,
    /// region end, reset), not to reads or writes.
    pub(in crate::parser::passes) ends_only: bool,
}

/// The loans a value holds, each with the path of the leaf that holds it (`""` for a view itself).
pub(in crate::parser::passes) type Loans = Vec<(String, Loan)>;

/// How a message names a slot: `its slot` for the memory itself, else the field.
pub(super) fn place_text(key: &str) -> String {
    if key.is_empty() {
        "its slot".to_owned()
    } else if key.starts_with('[') {
        format!("its element {key}")
    } else {
        format!("its field {key}")
    }
}

/// The fields of a path, as the text a slot is known by.
pub(super) fn path_text(path: &Path) -> String {
    path.iter()
        .map(String::as_str)
        .collect::<Vec<_>>()
        .join(".")
}

pub(super) fn segments(path: &str) -> Path {
    path.split('.')
        .filter(|s| !s.is_empty())
        .map(str::to_owned)
        .collect()
}
