use super::*;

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
            op.name == func
                && (m.attr(id, "arg_attrs").is_some() || m.attr(id, "res_attrs").is_some())
                || is_aggregate_op(module.get_string(op.name))
                    && MARKS.iter().any(|k| m.attr(id, k).is_some())
        });
        if !used {
            return Ok(());
        }
        let mut patterns = crate::parser::rewrite::PatternSet::new();
        patterns
            .on("func.func")
            .named("strip-function-modes")
            .run(strip_function);
        for name in [
            "struct.make",
            "union.make",
            "struct.insert",
            "struct.extract",
            "union.extract",
            "struct.unpack",
            "memref.load",
        ] {
            patterns
                .on(name)
                .named("strip-aggregate-modes")
                .run(strip_marks);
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
pub(in crate::parser::passes) fn hints_for(mode: &str) -> &'static [&'static str] {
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
pub(super) fn modes_to_hints(
    module: &Module,
    ctx: &Context,
    list: &AttrValue,
) -> Option<(AttrValue, bool)> {
    let AttrValue::List(items, span) = list else {
        return None;
    };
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
                        let per_field = matches!(
                            ctx.get_attr(entry.1),
                            Some(AttrValue::List(..) | AttrValue::Str(..))
                        );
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
                let unit = ctx.intern_attr(AttrValue::Unit(
                    crate::parser::ir::loc::TokenSpanIndex::INVALID,
                ));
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
pub(super) const MARKS: [&str; 3] = ["own", "borrow", "mut"];

pub(super) fn is_aggregate_op(name: &str) -> bool {
    matches!(
        name,
        "struct.make"
            | "union.make"
            | "struct.insert"
            | "struct.extract"
            | "union.extract"
            | "struct.unpack"
            | "memref.load"
    )
}

/// The ownership markers of an aggregate op were checked by `verify-ownership`: nothing after it reads them.
pub(super) fn strip_marks(
    rw: &mut crate::parser::rewrite::Rewriter<'_, '_>,
    op: OpId,
) -> crate::parser::rewrite::Outcome {
    let present: Vec<&'static str> = MARKS
        .iter()
        .copied()
        .filter(|k| rw.m().attr(op, k).is_some())
        .collect();
    if present.is_empty() {
        return None;
    }
    rw.modify(op, |m| {
        for key in present {
            m.remove_attr(key);
        }
    })
}

pub(super) fn strip_function(
    rw: &mut crate::parser::rewrite::Rewriter<'_, '_>,
    op: OpId,
) -> crate::parser::rewrite::Outcome {
    let mut edits: Vec<(&'static str, Option<AttrValue>)> = Vec::new();
    for key in ["arg_attrs", "res_attrs"] {
        let Some(list) = rw.m().attr(op, key) else {
            continue;
        };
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
