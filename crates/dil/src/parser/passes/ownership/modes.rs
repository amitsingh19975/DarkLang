use super::*;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(in crate::parser::passes) enum Mode {
    Own,
    Borrow,
    Mut,
    Out,
    /// May be the same memory as another argument: nothing is promised, and nothing is checked of it.
    Alias,
}

impl Mode {
    pub(super) const KEYS: [(&'static str, Mode); 5] = [
        ("own", Mode::Own),
        ("borrow", Mode::Borrow),
        ("mut", Mode::Mut),
        ("out", Mode::Out),
        ("alias", Mode::Alias),
    ];

    pub(super) fn name(self) -> &'static str {
        Mode::KEYS
            .iter()
            .find(|(_, m)| *m == self)
            .map_or("", |(k, _)| k)
    }
}

/// What a value is, for the checks.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(in crate::parser::passes) enum Kind {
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
    pub(super) fn of(mode: Mode) -> Kind {
        match mode {
            Mode::Own => Kind::Owned,
            Mode::Borrow => Kind::Borrowed,
            Mode::Mut => Kind::Exclusive,
            Mode::Out => Kind::Out,
            Mode::Alias => Kind::Alias,
        }
    }

    pub(super) fn label(self) -> &'static str {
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
pub(in crate::parser::passes) struct Sig {
    pub(in crate::parser::passes) params: Vec<Option<Mode>>,
    pub(super) results: Vec<Option<Mode>>,
    /// For a result that is a view: the parameters it is a view of (`{borrow, from = [0]}`), when written.
    pub(in crate::parser::passes) result_from: Vec<Option<Vec<usize>>>,
    /// The modes of fields of a struct parameter or result (`{own = ["a"], borrow = ["b"]}`): the
    /// field and its mode. A field not listed has the mode of the whole, if there is one.
    pub(super) param_paths: Vec<Vec<(String, Mode)>>,
    pub(super) result_paths: Vec<Vec<(String, Mode)>>,
    /// The region each parameter is, and the regions each parameter's views are of.
    pub(in crate::parser::passes) param_region: Vec<Option<String>>,
    pub(super) param_holds: Vec<Vec<String>>,
    pub(super) param_holds_paths: Vec<Vec<(String, Vec<String>)>>,
    pub(super) result_holds: Vec<Vec<String>>,
    pub(super) result_holds_paths: Vec<Vec<(String, Vec<String>)>>,
    /// `loans = "keep"` (`@loans(keep)`): the call changes what it is given and loans of it stay valid. A claim the compiler does not check.
    pub(super) keeps_loans: bool,
    /// `loans = "end"` (`@loans(end)`): the call ends loans of what it is given (e.g. `reset`, `rewind`).
    pub(super) ends_loans: bool,
    /// `may_overlap = "i,j;..."` (`@contract(may_overlap(a, b))`): parameter pairs the caller may pass aliasing; the body handles it.
    pub(super) may_overlap: Vec<(usize, usize)>,
    /// `no_resize = "i,j"` (`@contract(no_resize(a))`): parameters whose storage the function never moves or frees, so loans of them stay valid.
    pub(super) no_resize: Vec<usize>,
    /// For each parameter: it is a result slot `rls` added (written by the callee, with no mode).
    pub(super) result_slot: Vec<bool>,
    /// For each parameter: a value that is copied, passed by address only for its size. A view in a result that names
    /// it is a view of what the value holds, never of the memory at the address.
    pub(super) copied: Vec<bool>,
}

/// The regions that name the leaf `leaf`: the most specific field that names it, else the whole.
pub(super) fn holds_for<'a>(
    whole: &'a [String],
    paths: &'a [(String, Vec<String>)],
    leaf: &str,
) -> &'a [String] {
    paths
        .iter()
        .filter(|(p, _)| is_under(leaf, p))
        .max_by_key(|(p, _)| p.len())
        .map_or(whole, |(_, names)| names.as_slice())
}

impl Sig {
    /// The parameters that are one of the regions `names`.
    pub(super) fn region_params(&self, names: &[String]) -> Vec<usize> {
        self.param_region
            .iter()
            .enumerate()
            .filter(|(_, r)| r.as_ref().is_some_and(|r| names.contains(r)))
            .map(|(j, _)| j)
            .collect()
    }

    /// Every region parameter `i` holds anything of.
    pub(in crate::parser::passes) fn holds_any(&self, i: usize) -> Vec<String> {
        let mut found: Vec<String> = self.param_holds.get(i).cloned().unwrap_or_default();
        found.extend(
            self.param_holds_paths
                .get(i)
                .into_iter()
                .flatten()
                .flat_map(|(_, n)| n.iter().cloned()),
        );
        found
    }

    /// The parameters the leaf `leaf` of result `i` is a view of: those its regions name, else those `from` says,
    /// else (when there are none) all of them.
    pub(in crate::parser::passes) fn result_sources(&self, i: usize, leaf: &str) -> Option<Vec<usize>> {
        let names = holds_for(
            self.result_holds.get(i).map_or(&[], |h| h.as_slice()),
            self.result_holds_paths.get(i).map_or(&[], |h| h.as_slice()),
            leaf,
        );
        if names.is_empty() {
            return self.result_from.get(i).cloned().flatten();
        }
        Some(self.region_params(names))
    }
}

/// The mode of the leaf `leaf` of a struct: the most specific field that names it, else the whole.
pub(super) fn leaf_mode(paths: &[(String, Mode)], whole: Option<Mode>, leaf: &str) -> Option<Mode> {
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
pub(super) struct Declared {
    pub(super) whole: Option<Mode>,
    pub(super) paths: Vec<(String, Mode)>,
    /// `region = "a"`: this parameter is the memory called `a`, which others can say they hold views of.
    pub(super) region: Option<String>,
    /// `holds = ["a"]`: the views in this parameter or result are views of those regions.
    pub(super) holds: Vec<String>,
    /// `holds = {f = ["a"], g = ["b"]}`: the views in the field `f` are views of a, those in `g` of b.
    pub(super) holds_paths: Vec<(String, Vec<String>)>,
    /// `result_slot`: the pointer `rls` added for the callee to write its result into.
    pub(super) result_slot: bool,
    /// `copied`: see [`Sig::copied`].
    pub(super) copied: bool,
}

/// The mode a dictionary names, or why it names several for the whole.
pub(super) fn declared_of(
    module: &Module,
    ctx: &Context,
    dict: &AttrValue,
) -> Result<Declared, rep::BadMode> {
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
                Some(AttrValue::List(names, _)) => {
                    found.holds.extend(names.iter().filter_map(name))
                }
                Some(single @ AttrValue::Str(..)) => found.holds.extend(name(single)),
                // a field and the regions its views are of
                Some(AttrValue::Dict(entries, _)) => {
                    for (field, regions) in entries {
                        let names: Vec<String> = match ctx.get_attr(*regions) {
                            Some(AttrValue::List(items, _)) => {
                                items.iter().filter_map(name).collect()
                            }
                            Some(single @ AttrValue::Str(..)) => name(single).into_iter().collect(),
                            _ => Vec::new(),
                        };
                        found
                            .holds_paths
                            .push((module.get_string(*field).to_owned(), names));
                    }
                }
                _ => {}
            }
            continue;
        }
        let Some(&(_, mode)) = Mode::KEYS.iter().find(|(k, _)| *k == text) else {
            continue;
        };
        match ctx.get_attr(*value) {
            Some(AttrValue::List(names, _)) => found
                .paths
                .extend(names.iter().filter_map(name).map(|n| (n, mode))),
            Some(single @ AttrValue::Str(..)) => {
                found.paths.extend(name(single).map(|n| (n, mode)))
            }
            _ => {
                if let Some(first) = found.whole {
                    return Err(rep::BadMode::Both(first.name(), mode.name()));
                }
                found.whole = Some(mode);
            }
        }
    }
    // the result slot `rls` adds to a function is written by the callee: that initializes it, but it is no argument lent for the call
    found.result_slot = items.iter().any(|(k, _)| module.get_string(*k) == "result_slot");
    found.copied = items.iter().any(|(k, _)| module.get_string(*k) == "copied");
    Ok(found)
}

/// The `from = [i, …]` of each dictionary of a list: the parameters a returned view is of.
pub(super) fn froms(
    module: &Module,
    ctx: &Context,
    list: Option<&AttrValue>,
    len: usize,
) -> Vec<Option<Vec<usize>>> {
    let mut out = vec![None; len];
    let Some(AttrValue::List(items, _)) = list else {
        return out;
    };
    for (i, item) in items.iter().enumerate().take(len) {
        let AttrValue::Dict(entries, _) = item else {
            continue;
        };
        for (key, value) in entries {
            if module.get_string(*key) != "from" {
                continue;
            }
            let number = |a: &AttrValue| match a {
                AttrValue::Int(id, _) => module
                    .integer(*id)
                    .and_then(|n| n.to_i64())
                    .and_then(|n| usize::try_from(n).ok()),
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

pub(super) fn declared(
    module: &Module,
    ctx: &Context,
    list: Option<&AttrValue>,
    len: usize,
    bad: &mut Vec<rep::BadMode>,
) -> Vec<Declared> {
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
pub(in crate::parser::passes) fn parameter_modes(
    module: &Module,
    ctx: &Context,
    func: OpId,
) -> Option<Vec<Option<&'static str>>> {
    let m = Matchers::new(module, ctx);
    let Some(AttrValue::Type(ty, _)) = m.attr(func, "function_type") else {
        return None;
    };
    let Some(Type::Func(sig)) = ctx.get_type(ty.base()) else {
        return None;
    };
    let mut ignored = Vec::new();
    let arg_attrs = m.attr(func, "arg_attrs");
    let modes = declared(module, ctx, arg_attrs, sig.inputs.len(), &mut ignored);
    let mut out: Vec<Option<&'static str>> = modes.into_iter().map(|d| d.whole.map(Mode::name)).collect();
    // Also recognize Dark's LLVM-style pointer/memref `arg_attrs` (`noalias`, `readonly`, `writeonly`, `nocapture`)
    // when no explicit ownership mode (`own`/`borrow`/`mut`/`out`) is present.
    if let Some(AttrValue::List(items, _)) = arg_attrs {
        let nocapture_k = module.attr_key("nocapture");
        let noalias_k = module.attr_key("noalias");
        let readonly_k = module.attr_key("readonly");
        let writeonly_k = module.attr_key("writeonly");
        for (slot, item) in out.iter_mut().zip(items.iter()) {
            if slot.is_some() {
                continue;
            }
            let AttrValue::Dict(entries, _) = item else { continue };
            let has = |k| entries.iter().any(|(ek, _)| *ek == k);
            if has(nocapture_k) {
                if has(noalias_k) && has(writeonly_k) {
                    *slot = Some("out");
                } else if has(noalias_k) {
                    *slot = Some("mut");
                } else if has(readonly_k) {
                    *slot = Some("borrow");
                }
            }
        }
    }
    Some(out)
}
