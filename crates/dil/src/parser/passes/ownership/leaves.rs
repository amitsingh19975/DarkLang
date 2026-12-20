use super::*;

/// Whether a type is, or has a field that is, a type parameter: what it holds is not known until it is specialized.
pub(super) fn mentions_generic(ctx: &Context, ty: TypeId, depth: u32) -> bool {
    match ctx.get_type(ty.base()) {
        Some(Type::Generic(_)) => true,
        Some(Type::Struct { fields, .. }) if depth < 8 => fields
            .iter()
            .any(|f| mentions_generic(ctx, f.ty, depth + 1)),
        _ => false,
    }
}

/// A type that has an owner: a `memref`, a `ptr`, or a resource (`!res.fd`: an opaque handle that some
/// function releases; the program says which by taking it as `{own}`).
pub(super) fn ownable(module: &Module, ctx: &Context, ty: TypeId) -> bool {
    match ctx.get_type(ty) {
        Some(Type::Memref { .. } | Type::Unranked { memref: true, .. } | Type::Ptr) => true,
        Some(Type::Dialect { kind, .. }) => is_resource(module.get_string(*kind)),
        _ => false,
    }
}

/// A resource type is spelled `!res.name`.
pub(super) fn is_resource(kind: &str) -> bool {
    kind.starts_with("res.")
}

/// The buffers inside a value, each with the kind it has there: its *leaves*. A path is the fields to
/// the buffer, joined by `.`; the empty path is a value that is a buffer itself.
pub(super) type Leaves = Vec<(String, Kind)>;

pub(super) fn join(prefix: &str, name: &str) -> String {
    match (prefix.is_empty(), name.is_empty()) {
        (_, true) => prefix.to_owned(),
        (true, false) => name.to_owned(),
        (false, false) => format!("{prefix}.{name}"),
    }
}

/// The fields of a struct type, in order.
pub(super) fn fields_of(
    module: &Module,
    ctx: &Context,
    ty: TypeId,
) -> Option<((), Vec<(String, TypeId)>)> {
    let Some(Type::Struct { fields, .. }) = ctx.get_type(ty.base()) else {
        return None;
    };
    Some((
        (),
        fields
            .iter()
            .map(|f| (module.get_string(f.name).to_owned(), f.ty))
            .collect(),
    ))
}

/// The paths of the buffers a type holds, below `prefix`.
pub(super) fn leaf_paths(
    module: &Module,
    ctx: &Context,
    ty: TypeId,
    prefix: &str,
    out: &mut Vec<String>,
    depth: u32,
) {
    if ownable(module, ctx, ty.base()) {
        out.push(prefix.to_owned());
        return;
    }
    if depth > 16 {
        return;
    }
    let Some(Type::Struct { fields, .. }) = ctx.get_type(ty.base()) else {
        return;
    };
    for f in fields {
        let name = module.get_string(f.name);
        leaf_paths(module, ctx, f.ty, &join(prefix, name), out, depth + 1);
    }
}

fn contains_ownable(module: &Module, ctx: &Context, ty: TypeId, depth: u32) -> bool {
    if ownable(module, ctx, ty.base()) {
        return true;
    }
    if depth > 16 {
        return false;
    }
    let Some(Type::Struct { fields, .. }) = ctx.get_type(ty.base()) else {
        return false;
    };
    fields
        .iter()
        .any(|f| contains_ownable(module, ctx, f.ty, depth + 1))
}

/// A struct that holds a buffer.
pub(super) fn holds(module: &Module, ctx: &Context, ty: TypeId) -> bool {
    let Some(Type::Struct { fields, .. }) = ctx.get_type(ty.base()) else {
        return false;
    };
    fields
        .iter()
        .any(|f| contains_ownable(module, ctx, f.ty, 1))
}

/// Whether `path` is the field `name` or inside it.
pub(super) fn is_under(path: &str, name: &str) -> bool {
    path == name
        || path
            .strip_prefix(name)
            .is_some_and(|rest| rest.starts_with('.'))
}

/// The leaves inside the field `name` of a struct, as paths from that field.
pub(super) fn under(leaves: &[(String, Kind)], name: &str) -> Leaves {
    leaves
        .iter()
        .filter(|(p, _)| is_under(p, name))
        .map(|(p, k)| {
            (
                p.strip_prefix(name)
                    .unwrap_or("")
                    .trim_start_matches('.')
                    .to_owned(),
                *k,
            )
        })
        .collect()
}

/// One kind for a set of leaves: owned if any is.
pub(super) fn collapse(parts: &[(String, Kind)]) -> Option<Kind> {
    parts
        .iter()
        .map(|(_, k)| *k)
        .find(|k| *k == Kind::Owned)
        .or_else(|| parts.first().map(|(_, k)| *k))
}

/// What a value stored in an aggregate (or taken out of one) is lent as.
pub(super) fn lent_as(k: Kind, mode: Option<Mode>) -> Kind {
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
pub(super) struct Slot {
    pub(super) root: ValueId,
    pub(super) path: Path,
    pub(super) elem: TypeId,
    /// The memory was allocated by this function: its slots start empty and can be followed.
    pub(super) local: bool,
}

impl Slot {
    pub(super) fn text(&self) -> String {
        path_text(&self.path)
    }

    /// An element of an array.
    pub(super) fn element(&self) -> bool {
        self.path.last().is_some_and(|n| n.starts_with('['))
    }

    /// An element whose index is only known at run time: any of them.
    pub(super) fn dynamic(&self) -> bool {
        self.path
            .last()
            .is_some_and(|n| n.starts_with('[') && n.contains('*'))
    }

    /// The key that stands for every element of the array this is one of.
    pub(super) fn summary(&self) -> String {
        let mut path = self.path.clone();
        if let Some(last) = path.last_mut() {
            *last = "[*]".to_owned();
        }
        path_text(&path)
    }
}

/// Whether two slot keys can be the same place: they differ at a field, or at two elements that are
/// both known.
pub(super) fn keys_overlap(a: &str, b: &str) -> bool {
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
