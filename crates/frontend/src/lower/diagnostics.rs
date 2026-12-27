//! Maps DIL analysis reports (primarily ownership/borrow errors `E163`–`E183`) into Dark's own
//! user-facing terminology so compiler IR details (`%17`, `%22`, `{borrow}`, `memref.alloc`,
//! `@__$37$127`) never leak into Dark diagnostics.

use dark_lang_common::index::Index;
use dark_lang_diagnostics::diag_msg;
use dark_lang_dil::parser::{
    ir::{ids::ValueId, loc::Loc, value::ValueDef},
    report::{Action, DiagnosticMapper, Kind, MapCx, Mapped, Origin, Report, Role, Tone},
};

/// Frontend [`DiagnosticMapper`] installed on the session's DIL [`Context`].
pub struct DarkDiagnosticMapper;

impl DiagnosticMapper for DarkDiagnosticMapper {
    fn map(&self, cx: &MapCx<'_>, report: &Report) -> Option<Mapped> {
        let mut mapped = match &report.kind {
            Kind::LoanConflict {
                value,
                exclusive,
                access,
                via,
                ..
            } => {
                // Rust's shape: what cannot be done, then the borrow, the access and the later use, each at its place
                let target = describe_value(cx, *value).unwrap_or_else(|| "this value".to_owned());
                let borrowed = if *exclusive { "mutably borrowed" } else { "borrowed" };
                let verb = match *access {
                    "written" => "assign to",
                    "moved" => "move out of",
                    _ => "use",
                };
                // a callee that may move or free what it is given (inferred by place_infer, or `@semantics(invalidates_views)`): say why it conflicts
                let invalidates = *access == "reallocated"
                    || via.is_some_and(|f| {
                        dark_lang_dil::parser::rewrite::Matchers::new(cx.module, cx.ctx)
                            .attr(f, "semantics")
                            .is_some_and(|a| matches!(a, dark_lang_dil::parser::ir::attr::AttrValue::Str(s, _)
                                if cx.module.get_string(*s).split(',').any(|w| w == "invalidates_views")))
                    });
                // names are styled (`ident`) and the verb and reason stay plain, so a terminal shows what is being talked about
                match (invalidates, dark_symbol_name(cx, *via)) {
                    (true, Some(callee)) => Mapped {
                        code: Some("E176"),
                        message: diag_msg!(
                            "cannot call " ident(&callee) " on " ident(&target) " because it may reallocate, and "
                            ident(&target) " is " val(borrowed)
                        ),
                        helps: vec![diag_msg!(
                            "finish using the borrow of " ident(&target) " before " ident(&callee)
                            ", or borrow again after it"
                        )],
                        ..Mapped::default()
                    },
                    (false, Some(callee)) => Mapped {
                        code: Some("E176"),
                        message: diag_msg!(
                            "cannot call " ident(&callee) " on " ident(&target) " because "
                            ident(&target) " is " val(borrowed)
                        ),
                        helps: vec![diag_msg!(
                            "finish using the borrow of " ident(&target) " before " ident(&callee)
                            ", or borrow again after it"
                        )],
                        ..Mapped::default()
                    },
                    _ => Mapped {
                        code: Some("E176"),
                        message: diag_msg!("cannot " val(verb) " " ident(&target) " because it is " val(borrowed)),
                        ..Mapped::default()
                    },
                }
            }
            Kind::UseAfterMove { value, moved_by } => {
                let v = value_or(cx, *value, "this value");
                let (how, fix) = dark_action_how(cx, moved_by);
                Mapped {
                    code: Some("E163"),
                    message: (format!("{v} is used after it was moved")).into(),
                    helps: vec![format!("{v} was moved when {how}\n{fix}")].into_iter().map(Into::into).collect(),
                    ..Mapped::default()
                }
            }
            Kind::ConsumeBorrowed {
                value,
                mode,
                action,
            } => {
                let v = value_or(cx, *value, "this value");
                let mode_desc = dark_mode_noun(mode);
                let act = dark_action_verb(cx, action);
                let why = match *mode {
                    "stack" => "stack-allocated values live only until this function returns",
                    "borrow" => "an `in` parameter is borrowed read-only: the caller keeps ownership",
                    "mut" => "an `inout` parameter is borrowed mutably: the caller keeps ownership",
                    "alias" => "a shared reference is borrowed: the caller keeps ownership",
                    "view" => "this holds a borrowed view, not an owned value",
                    _ => "an `out` parameter belongs to the caller",
                };
                let fix = match *mode {
                    "view" => "store an owned value instead of a borrowed view",
                    "stack" => "allocate or copy the value if it needs to outlive this function",
                    _ => "take the parameter with `move` if this function should own it, or copy it first",
                };
                Mapped {
                    code: Some("E164"),
                    message: (format!("{v} is {mode_desc}, so it cannot {act}")).into(),
                    helps: vec![format!("{why}\n{fix}")].into_iter().map(Into::into).collect(),
                    ..Mapped::default()
                }
            }
            Kind::WriteThroughBorrow { value } => {
                let v = value_or(cx, *value, "this value");
                Mapped {
                    code: Some("E165"),
                    message: (format!("{v} is borrowed read-only, so it cannot be written to")).into(),
                    helps: vec![
                        "pass the parameter as `inout` if this function needs to mutate it"
                            .to_owned(),
                    ].into_iter().map(Into::into).collect(),
                    ..Mapped::default()
                }
            }
            Kind::AliasInCall { value, callee } => {
                let v = value_or(cx, *value, "this value");
                let call_part = match dark_symbol_name(cx, *callee) {
                    Some(f) => format!("to {f}"),
                    None => "to this call".to_owned(),
                };
                Mapped {
                    code: Some("E166"),
                    message: (format!(
                        "{v} is passed twice {call_part}, including as an exclusive (`inout`/`out`) argument"
                    )).into(),
                    helps: vec![
                        "an `inout` or `out` parameter requires exclusive access during the call\npass it once, or pass a copy as the other argument".to_owned(),
                    ].into_iter().map(Into::into).collect(),
                    ..Mapped::default()
                }
            }
            Kind::OutNotInitialized { value } => {
                let v = value_or(cx, *value, "this `out` parameter");
                Mapped {
                    code: Some("E167"),
                    message: (format!("{v} is an `out` parameter, but a path returns without initializing it")).into(),
                    helps: vec![
                        "assign a value to it on every path before returning".to_owned(),
                    ].into_iter().map(Into::into).collect(),
                    ..Mapped::default()
                }
            }
            Kind::ReadUninitialized { value } => {
                let v = value_or(cx, *value, "this `out` parameter");
                Mapped {
                    code: Some("E168"),
                    message: (format!("{v} is read before it is initialized")).into(),
                    helps: vec!["write to it before reading its value".to_owned()].into_iter().map(Into::into).collect(),
                    ..Mapped::default()
                }
            }
            Kind::OwnershipLeak { value } => {
                let v = value_or(cx, *value, "this value");
                Mapped {
                    code: Some("E169"),
                    message: (format!("{v} is owned, but a path ends without consuming or dropping it")).into(),
                    helps: vec![
                        "consume, return, or explicitly drop it on every path".to_owned(),
                    ].into_iter().map(Into::into).collect(),
                    ..Mapped::default()
                }
            }
            Kind::MixedOwnership { value, .. } => {
                let v = value_or(cx, *value, "this value");
                Mapped {
                    code: Some("E170"),
                    message: (format!(
                        "{v} receives an owned value from one branch and a borrowed value from another"
                    )).into(),
                    helps: vec![
                        "make all branches agree on whether the value is owned or borrowed"
                            .to_owned(),
                    ].into_iter().map(Into::into).collect(),
                    ..Mapped::default()
                }
            }
            Kind::FreeUnowned { value } => {
                let v = value_or(cx, *value, "this value");
                Mapped {
                    code: Some("E172"),
                    message: (format!("cannot free {v}, which is not owned")).into(),
                    helps: vec![
                        "only owned values can be freed; borrowed and stack values are managed by their owner".to_owned(),
                    ].into_iter().map(Into::into).collect(),
                    ..Mapped::default()
                }
            }
            Kind::StackEscapes { value, action } => {
                let v = value_or(cx, *value, "this local value");
                let act = dark_action_verb(cx, action);
                Mapped {
                    code: Some("E173"),
                    message: (format!("{v} lives on the stack and cannot {act}")).into(),
                    helps: vec![
                        "local stack values are freed when this function returns\nborrow it only within this call, or move/copy it to heap storage".to_owned(),
                    ].into_iter().map(Into::into).collect(),
                    ..Mapped::default()
                }
            }
            Kind::OverwriteOwned { value, field } => {
                let v = value_or(cx, *value, "this value");
                Mapped {
                    code: Some("E175"),
                    message: (format!("field `{field}` of {v} owns a value, and this overwrites it")).into(),
                    helps: vec![format!(
                        "move or drop field `{field}` first before replacing it"
                    )].into_iter().map(Into::into).collect(),
                    ..Mapped::default()
                }
            }
            Kind::ReturnsLocalView { value, root, why } => {
                let v = value_or(cx, *value, "this borrow");
                let r = value_or(cx, *root, "a local value");
                Mapped {
                    code: Some("E177"),
                    message: (format!("{v} borrows from {r} and cannot be returned: {why}")).into(),
                    helps: vec![format!(
                        "a returned borrow cannot outlive local storage\nreturn {r} by value, or copy the needed data"
                    )].into_iter().map(Into::into).collect(),
                    ..Mapped::default()
                }
            }
            Kind::ReturnsOtherView { value, root, from } => {
                let v = value_or(cx, *value, "this borrow");
                let r = value_or(cx, *root, "another parameter");
                Mapped {
                    code: Some("E178"),
                    message: (format!("{v} borrows from {r}, which is not listed in the return borrow set ({from})")).into(),
                    helps: vec![
                        "return a borrow of an allowed parameter, or return an owned copy"
                            .to_owned(),
                    ].into_iter().map(Into::into).collect(),
                    ..Mapped::default()
                }
            }
            Kind::EmptySlot {
                value,
                place,
                certain,
            } => {
                let v = value_or(cx, *value, "this value");
                let state = if *certain {
                    "is empty"
                } else {
                    "may be empty"
                };
                Mapped {
                    code: Some("E179"),
                    message: (format!("{v} {state} at {place}, so it cannot be read")).into(),
                    helps: vec![
                        "initialize it on every path before reading, or read it before moving it out".to_owned(),
                    ].into_iter().map(Into::into).collect(),
                    ..Mapped::default()
                }
            }
            Kind::SlotStillOwns { value, place, how } => {
                let v = value_or(cx, *value, "this value");
                Mapped {
                    code: Some("E180"),
                    message: (format!("{v} is {how} while {place} still owns a value")).into(),
                    helps: vec![
                        "move or drop the owned value stored there first".to_owned(),
                    ].into_iter().map(Into::into).collect(),
                    ..Mapped::default()
                }
            }
            Kind::ViewOutlives {
                value,
                root,
                container,
            } => {
                let v = value_or(cx, *value, "this borrow");
                let r = value_or(cx, *root, "a local value");
                let c = value_or(cx, *container, "this container");
                Mapped {
                    code: Some("E181"),
                    message: (format!("{v} borrows from {r}, which does not live long enough to be stored in {c}")).into(),
                    helps: vec![
                        "store a borrow of caller-owned data, or move an owned value into the container".to_owned(),
                    ].into_iter().map(Into::into).collect(),
                    ..Mapped::default()
                }
            }
            Kind::AliasInAggregate { value, .. } => {
                let v = value_or(cx, *value, "this value");
                Mapped {
                    code: Some("E182"),
                    message: (format!("{v} is placed into the same aggregate twice while one reference can mutate it")).into(),
                    helps: vec![
                        "place it only once, or borrow it read-only in both places".to_owned(),
                    ].into_iter().map(Into::into).collect(),
                    ..Mapped::default()
                }
            }
            Kind::RegionMismatch { value, regions } => {
                let v = value_or(cx, *value, "this value");
                Mapped {
                    code: Some("E183"),
                    message: (format!("{v} borrows from a different region than expected ({regions})")).into(),
                    helps: vec![
                        "pass a value whose borrow matches the expected region".to_owned(),
                    ].into_iter().map(Into::into).collect(),
                    ..Mapped::default()
                }
            }
            Kind::TaskInvalidates { why } => Mapped {
                code: Some("E369"),
                message: (format!("this resets or rewinds an allocator {why}")).into(),
                helps: vec![
                    "a task may only reset what it made; whoever shares an allocator with tasks resets it after `async.scope` returns".to_owned(),
                    "give the task an allocator of its own".to_owned(),
                ].into_iter().map(Into::into).collect(),
                ..Mapped::default()
            },
            Kind::RegionStillOpen => Mapped {
                code: Some("E371"),
                message: "this takes from or resets an allocator while a child region of it is open".to_owned().into(),
                helps: vec![
                    "the region's end rewinds the allocator, losing what was taken meanwhile".to_owned(),
                    "do it after the region's last use, make room before opening it, or give the region memory of its own with `Arena.new()`".to_owned(),
                ].into_iter().map(Into::into).collect(),
                ..Mapped::default()
            },
            Kind::ClosureEscapes { root } => {
                let name = value_or(cx, *root, "a local");
                Mapped {
                    code: Some("E372"),
                    message: diag_msg!("this closure borrows " code(name.as_str()) " and outlives it"),
                    primary_label: Some(diag_msg!("the closure leaves the function here")),
                    helps: vec![diag_msg!("write " code("move { .. }") " or " code("{ [move x] .. }") " so the closure takes what it uses")],
                    ..Mapped::default()
                }
            }
            Kind::KeptGlobally { root } => {
                let name = value_or(cx, *root, "a local");
                Mapped {
                    code: Some("E389"),
                    message: diag_msg!("what this borrows from " code(name.as_str()) " is kept in a global, which outlives it"),
                    primary_label: Some(diag_msg!("this is what is kept")),
                    helps: vec![diag_msg!("give it a value of its own: a " code("move { .. }") " closure, or a " code(".clone()"))],
                    ..Mapped::default()
                }
            }
            Kind::TaskResultInScratch => Mapped {
                code: Some("E370"),
                message: "what this task or thread returns may point into its scratch memory, which ends with it".to_owned().into(),
                helps: vec!["make the result with `context.allocator`, or keep the scratch work inside `tempScope`".to_owned()]
                    .into_iter()
                    .map(Into::into)
                    .collect(),
                ..Mapped::default()
            },
            Kind::UserDataMissing => Mapped {
                code: Some("E368"),
                message: "`context.user.require` asks for a value that not every path here has put in the chain".to_owned().into(),
                helps: vec![
                    "add it before this call: `context.user = prev.with(..)`".to_owned(),
                    "when it may be absent, ask with `find` and handle `.none`".to_owned(),
                ].into_iter().map(Into::into).collect(),
                ..Mapped::default()
            },
            Kind::ContextNotThreadSafe { field, why } => Mapped {
                code: Some("E366"),
                message: (format!("this call starts a thread or a task with a `context.{field}` that {why}")).into(),
                helps: vec![
                    if *field == "user" {
                        "give the thread a value of its own, or make the type `Send` and `Sync`".to_owned()
                    } else {
                        "give the thread a thread-safe allocator such as the heap, or assign the context back before the call".to_owned()
                    },
                    "when you know it is safe, say so: `unsafe { a.assumeShareable() }`".to_owned(),
                ].into_iter().map(Into::into).collect(),
                ..Mapped::default()
            },
            // Leave IR invariants (`BadMode`) and already-formatted catalog diagnostics (`Raw`) to default rendering.
            Kind::BadMode(_) | Kind::Raw(_) => return None,
        };

        for (role, loc) in &report.labels {
            let (tone, text) = match role {
                Role::Origin { value, origin } => match &report.kind {
                    Kind::LoanConflict { .. } => (Tone::Note, "borrow occurs here".to_owned()),
                    _ => (Tone::Note, dark_origin_text(cx, *value, origin)),
                },
                Role::Moved { value, action } => {
                    let v = value_or(cx, *value, "this value");
                    (Tone::Moved, format!("{v} moved here: {}", dark_action_how(cx, action).0))
                }
                Role::FirstUse { value } => {
                    let v = value_or(cx, *value, "this value");
                    (Tone::Note, format!("{v} is passed here first"))
                }
                Role::OtherUse { value } => {
                    let v = value_or(cx, *value, "this value");
                    (Tone::Note, format!("{v} is passed here as an exclusive argument"))
                }
                Role::StillUsed { value } => match report.kind {
                    Kind::LoanConflict { .. } => (Tone::Note, "borrow later used here".to_owned()),
                    _ => {
                        let v = value_or(cx, *value, "this borrow");
                        (Tone::Note, format!("{v} is used here, so the borrow is still active"))
                    }
                },
                Role::ContextSet => (Tone::Note, match report.kind {
                    Kind::TaskInvalidates { .. } => "it is reset here".to_owned(),
                    Kind::RegionStillOpen => "the region is opened here".to_owned(),
                    _ => "the context is given this allocator here".to_owned(),
                }),
                Role::Declared { value } => {
                    (Tone::Note, format!("{} lives only in this function", value_or(cx, *value, "this value")))
                }
                Role::Borrowed { value } => (Tone::Note, format!("the closure borrows {} here", value_or(cx, *value, "it"))),
                Role::Given { value } => {
                    let v = value_or(cx, *value, "this value");
                    let text = match report.kind {
                        Kind::FreeUnowned { .. } => {
                            format!("{v} is not owned by this function")
                        }
                        _ => format!("{v} is not owned"),
                    };
                    (Tone::Note, text)
                }
            };
            mapped.labels.push((tone, *loc, text.into()));
        }

        Some(mapped)
    }
}

/// Attempts to recover a clean, backtick-quoted Dark source name for IR value `v`, walking through
/// defining ops and transparent address/projection ops when needed. Never returns raw SSA names.
fn describe_value(cx: &MapCx<'_>, v: ValueId) -> Option<String> {
    describe_value_depth(cx, v, 0)
}

/// Strips an assignment RHS from a statement-level source snippet (e.g. `self.readyHead+=1usize`
/// or `t:=foo` → `self.readyHead` / `t`) while preserving comparisons (`==`, `!=`, `<=`, `>=`).
fn strip_assignment_rhs(s: &str) -> &str {
    let bytes = s.as_bytes();
    for i in 0..bytes.len() {
        if bytes[i] == b'=' {
            let prev = i.checked_sub(1).map(|j| bytes[j]);
            let next = bytes.get(i + 1).copied();
            if next == Some(b'=') || matches!(prev, Some(b'=' | b'!' | b'<' | b'>')) {
                continue;
            }
            let cut = match prev {
                Some(b'+' | b'-' | b'*' | b'/' | b'%' | b'&' | b'|' | b'^' | b':') => i - 1,
                _ => i,
            };
            let lhs = s[..cut].trim();
            if !lhs.is_empty() {
                return lhs;
            }
        }
    }
    s
}

fn describe_value_depth(cx: &MapCx<'_>, v: ValueId, depth: u8) -> Option<String> {
    if depth > 4 {
        return None;
    }
    let clean = |s: String| -> Option<String> {
        let trimmed = strip_assignment_rhs(s.trim());
        // a brace means the location is a whole body (`fn() -> i64 {`), not an expression that names the value
        if trimmed.is_empty() || trimmed.contains('\n') || trimmed.contains('{') || trimmed.len() > 48 {
            None
        } else {
            Some(format!("`{trimmed}`"))
        }
    };

    let val = cx.module.value(v);

    // 0. The address of a field (`arena.top`) is located wherever lowering last was (the value stored into it): name what it is the
    //    address of
    if let ValueDef::OpResult { op, .. } = val.def {
        let op_data = cx.module.op(op);
        if matches!(cx.module.get_string(op_data.name), "llvm.getelementptr" | "memref.field")
            && let Some(base) = op_data.operands.first()
            && let Some(name) = describe_value_depth(cx, base.value, depth + 1)
        {
            return Some(name);
        }
    }

    // 1. Direct source location attached to the value.
    if let Some(name) = cx.loc_text(val.loc).and_then(clean) {
        return Some(name);
    }

    // 2. Meaningful user identifier stored on the value (e.g., parameter/local name `self`, `x`).
    if val.name.is_valid() {
        let raw = cx.module.get_ident(val.name);
        if is_user_ident(raw) {
            return Some(format!("`{raw}`"));
        }
    }

    // 3. Defining op's source text, or walk through transparent address/projection ops.
    if let ValueDef::OpResult { op, .. } = val.def {
        let op_data = cx.module.op(op);
        if let Some(name) = cx.loc_text(op_data.loc).and_then(clean) {
            return Some(name);
        }
        let op_name = cx.module.get_string(op_data.name);
        if matches!(
            op_name,
            "llvm.getelementptr"
                | "memref.field"
                | "memref.cast"
                | "memref.subview"
                | "llvm.load"
                | "memref.load"
                | "struct.extract"
        ) {
            if let Some(base) = op_data.operands.first() {
                return describe_value_depth(cx, base.value, depth + 1);
            }
        }
    }

    None
}

fn value_or(cx: &MapCx<'_>, v: ValueId, fallback: &str) -> String {
    describe_value(cx, v).unwrap_or_else(|| fallback.to_owned())
}

/// Returns `true` when `raw` looks like a real Dark identifier rather than a compiler-generated
/// SSA temporary (`17`, `22`, `r2568`, `a4`, `__tmp`, `foo$12`).
fn is_user_ident(raw: &str) -> bool {
    if raw.is_empty() || raw.starts_with("__") || raw.contains('$') {
        return false;
    }
    if raw.bytes().all(|b| b.is_ascii_digit()) {
        return false;
    }
    if (raw.starts_with('r') || raw.starts_with('a') || raw.starts_with('t') || raw.starts_with('v'))
        && raw.len() > 1
        && raw.bytes().skip(1).all(|b| b.is_ascii_digit())
    {
        return false;
    }
    raw.bytes().next().is_some_and(|b| b.is_ascii_alphabetic() || b == b'_')
}

/// Recovers a clean Dark function name for `func`, or `None` for compiler-internal/operator helpers.
fn dark_symbol_name(cx: &MapCx<'_>, func: Option<dark_lang_dil::parser::ir::ids::OpId>) -> Option<String> {
    let f = func?;
    let op = cx.module.op(f);
    if op.loc.is_valid() {
        if let Loc::Name(name) = cx.module.location(op.loc) {
            let s = cx.module.get_string(*name);
            if !s.is_empty() && !s.starts_with("__") {
                return Some(format!("`{s}`"));
            }
        }
    }
    if op.sym_name.is_valid() {
        let raw = cx.module.get_ident(op.sym_name);
        let base = raw.split('$').next().unwrap_or(raw);
        if !base.is_empty() && !base.starts_with("__") {
            return Some(format!("`{base}`"));
        }
    }
    None
}

fn dark_mode_word(mode: &str) -> &str {
    match mode {
        "borrow" => "borrowed",
        "mut" => "mutably borrowed",
        "own" => "owned",
        "alias" => "shared",
        "out" => "uninitialized",
        _ => mode,
    }
}

fn dark_mode_noun(mode: &str) -> &str {
    match mode {
        "borrow" => "borrowed read-only",
        "mut" => "mutably borrowed (`inout`)",
        "alias" => "a shared reference",
        "stack" => "stack-allocated",
        "view" => "a borrowed view",
        "out" => "an `out` parameter",
        _ => mode,
    }
}

fn dark_action_how(cx: &MapCx<'_>, action: &Action) -> (String, String) {
    match action {
        Action::Free => (
            "it was freed".into(),
            "use it before it is freed".into(),
        ),
        Action::GiveToParam { callee, param, .. } => {
            let n = param + 1;
            match dark_symbol_name(cx, *callee) {
                Some(f) => (
                    format!("{f} took ownership of argument {n}"),
                    format!("use it before this call, or pass parameter {n} of {f} as `in` if it only reads"),
                ),
                None => (
                    format!("argument {n} took ownership"),
                    "use it before this call, or borrow it instead".into(),
                ),
            }
        }
        Action::Return => (
            "it was returned".into(),
            "use it before returning it".into(),
        ),
        Action::Store(_) => (
            "it was stored into memory".into(),
            "use it before storing it".into(),
        ),
        Action::PassOn { .. } => (
            "control flow moved it into another branch".into(),
            "use it before this branch".into(),
        ),
        Action::Cast => (
            "it was moved into a cast".into(),
            "use the result of the cast instead".into(),
        ),
        Action::Leak => (
            "its ownership was leaked".into(),
            "use it before leaking it".into(),
        ),
        Action::Pack(op) if op == "struct.unpack" => (
            "it was destructured into its fields".into(),
            "use the destructured fields instead".into(),
        ),
        Action::Pack(_) => (
            "it was moved into a struct or aggregate".into(),
            "use it before moving it in, or borrow it instead".into(),
        ),
        Action::Carry(_) => (
            "it was moved into a loop or block".into(),
            "use it before the loop or borrow it instead".into(),
        ),
        Action::Take { field } => (
            format!("field `{field}` was moved out of it"),
            format!("use field `{field}` before moving it out"),
        ),
    }
}

fn dark_action_verb(cx: &MapCx<'_>, action: &Action) -> String {
    match action {
        Action::Free => "be freed".into(),
        Action::GiveToParam { callee, param, .. } => match dark_symbol_name(cx, *callee) {
            Some(f) => format!("be moved into parameter {} of {f}", param + 1),
            None => format!("be moved into parameter {}", param + 1),
        },
        Action::Return => "be returned as an owned value".into(),
        Action::Store(_) => "be stored as an owned value".into(),
        Action::PassOn { .. } => "be moved across branches".into(),
        Action::Cast => "be moved by a cast".into(),
        Action::Leak => "be leaked".into(),
        Action::Pack(_) => "be moved into a struct or aggregate".into(),
        Action::Take { field } => {
            if field.starts_with("its ") {
                format!("be moved out of {field}")
            } else {
                format!("be moved out of field `{field}`")
            }
        }
        Action::Carry(_) => "be moved into a loop or block".into(),
    }
}

fn dark_origin_text(cx: &MapCx<'_>, value: ValueId, origin: &Origin) -> String {
    let n = value_or(cx, value, "this borrow");
    match origin {
        Origin::Param { mode, func } => {
            let fn_part = match dark_symbol_name(cx, Some(*func)) {
                Some(f) => format!(" of {f}"),
                None => String::new(),
            };
            match *mode {
                "own" => format!("{n} is owned from here: a `move` parameter{fn_part}"),
                "borrow" => format!("{n} is borrowed from here: an `in` parameter{fn_part}"),
                "mut" => format!("{n} is mutably borrowed from here: an `inout` parameter{fn_part}"),
                "alias" => format!("{n} is shared from here: a parameter{fn_part}"),
                _ => format!("{n} is uninitialized from here: an `out` parameter{fn_part}"),
            }
        }
        Origin::Alloc => format!("{n} is allocated here"),
        Origin::Alloca { func } => match dark_symbol_name(cx, Some(*func)) {
            Some(f) => format!("{n} is a local variable in {f}"),
            None => format!("{n} is a local variable in this function"),
        },
        Origin::CallResult { callee, mode } => {
            let how = dark_mode_word(mode);
            match dark_symbol_name(cx, *callee) {
                Some(f) => format!("{n} is {how} from here (returned by {f})"),
                None => format!("{n} is {how} from here"),
            }
        }
        Origin::Cast { from, .. } => format!(
            "{n} refers to the same value as {}",
            value_or(cx, *from, "this value")
        ),
        Origin::Leaked { from } => format!(
            "{n} is a leaked view of {}",
            value_or(cx, *from, "this value")
        ),
        Origin::Field { from, field, mode } => format!(
            "{n} is {} from here: field `{field}` of {}",
            dark_mode_word(mode),
            value_or(cx, *from, "this value")
        ),
        Origin::Aggregate { .. } => format!("{n} is owned from here"),
        Origin::Window { from, mode } => format!(
            "{n} is {} from here: a slice/view into {}",
            dark_mode_word(mode),
            value_or(cx, *from, "this value")
        ),
        Origin::Global => format!("{n} is a global value"),
        Origin::Slot { from, mode } => format!(
            "{n} is {} from here: loaded from {}",
            dark_mode_word(mode),
            value_or(cx, *from, "this value")
        ),
        Origin::Holds => {
            format!("{n} holds a borrow from here for as long as it is used")
        }
        Origin::Taken { from, field } => format!(
            "{n} is moved out of field `{field}` of {}",
            value_or(cx, *from, "this value")
        ),
        Origin::Extracted { from, field, mode } => format!(
            "{n} is {} from here: field `{field}` of {}",
            dark_mode_word(mode),
            value_or(cx, *from, "this value")
        ),
        Origin::BlockArg { from, mode } => format!(
            "{n} is {} from here (from {})",
            dark_mode_word(mode),
            value_or(cx, *from, "this value")
        ),
    }
}
