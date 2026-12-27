//! Reports: what the analyses of the IR found, as structure a front end can phrase.
//!
//! An analysis that finds something a user caused (a use after a move, a write through a borrow)
//! does not write the message. It makes a [`Report`]: what kind of thing it is, its arguments as
//! values (which value, which call moved it, which parameter) and the places that explain it, each
//! with the role it plays (where the value began, where it was moved). `PassDiagnostics::report`
//! then shows it:
//!
//! - a front end that installed a [`DiagnosticMapper`] (`set_mapper`) is asked first, and gives the
//!   message, labels and help in its own language, naming values as its source names them
//!   (`MapCx::value_name`) and pointing at its own source (the locations of the ops);
//! - otherwise [`render_default`] words it in the IR's terms.
//!
//! This is the arrangement of rustc: MIR carries the front end's spans and the names of variables
//! (`VarDebugInfo`), and the diagnostics are typed values that a template turns into text. Errors
//! of the IR itself (a broken invariant, `verify-structure`, `verify-types`, `E161`) are
//! [`DiagClass::Invariant`]: they are not about the user's program, they stay in IR terms with the
//! op shown as the IR, and a front end sees them as an internal compiler error.

use std::sync::{Arc, RwLock};

use dark_lang_diagnostics::annotated_string::AnnotatedString;

use dark_lang_diagnostics::errors::{
    Diag,
    diganostic_error::{
        AliasInAggregate, AliasInCall, BadOwnershipMode, ConsumeBorrowed, ContextNotThreadSafe, EmptySlot, FreeUnowned,
        LoanConflict, MixedOwnership, OutNotInitialized, OverwriteOwned, OwnershipLeak,
        ReadUninitialized, RegionMismatch, ReturnsLocalView, ReturnsOtherView, SlotStillOwns,
        StackEscapes, UseAfterMove, ViewOutlives, WriteThroughBorrow, UserDataMissing, TaskInvalidates, TaskResultInScratch, RegionStillOpen, ClosureEscapes, KeptGlobally,
    },
};

use crate::parser::{
    ir::{
        context::Context,
        ids::{OpId, ValueId},
        loc::{Loc, LocId},
        module::Module,
        source::SourceRegistry,
    },
    pass::PassLoc,
};
use dark_lang_common::index::Index;

pub use dark_lang_diagnostics::errors::DiagClass;

/// What takes a value away (or lets it leave): the move site of a message.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Action {
    /// `memref.dealloc`.
    Free,
    /// A call whose parameter `param` (from 0) is `{own}`.
    GiveToParam {
        callee: Option<OpId>,
        param: usize,
        /// The parameter does not say `{borrow}`, and what is given is the frame's (a closure): that is the fault, not an `{own}` parameter
        keeps: bool,
    },
    /// Returned as an `{own}` result (or returned at all).
    Return,
    /// Stored into memory by the op of that name.
    Store(String),
    /// Passed on by a branch to the block with that label.
    PassOn { target: Option<String> },
    /// `memref.cast`: the result is the same object.
    Cast,
    /// `memref.leak`: its lifetime was given up.
    Leak,
    /// `struct.make` or `struct.insert` (or `struct.unpack`, which splits it): the
    /// aggregate owns it now.
    Pack(String),
    /// `struct.extract {own}` moved the field out of its struct.
    Take { field: String },
    /// A structured op (`scf.for`, `scf.while`, `scf.yield`…) carried it into or out of a region: the
    /// value that takes its place owns it now.
    Carry(String),
}

/// Where a value began being what it is.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Origin {
    /// A parameter marked with a mode (`own`, `borrow`, `mut`, `out`) of the function.
    Param { mode: &'static str, func: OpId },
    /// `memref.alloc`.
    Alloc,
    /// `memref.alloca` in the function.
    Alloca { func: OpId },
    /// The result of a call whose result has a mode.
    CallResult {
        callee: Option<OpId>,
        mode: &'static str,
    },
    /// The result of a cast of another value.
    Cast { from: ValueId, mode: &'static str },
    /// A block argument given a value by every branch into the block.
    BlockArg { from: ValueId, mode: &'static str },
    /// The result of `memref.leak`: a view of a buffer that is never freed.
    Leaked { from: ValueId },
    /// `memref.field`: a view of one field of a struct held in memory.
    Field {
        from: ValueId,
        field: String,
        mode: &'static str,
    },
    /// A struct built from owned buffers: it owns them until they are moved out.
    Aggregate { op: String },
    /// A field moved out of a struct by `struct.extract {own}` or `struct.unpack`.
    Taken { from: ValueId, field: String },
    /// `memref.subview`: a window onto part of a buffer.
    Window { from: ValueId, mode: &'static str },
    /// `memref.get_global`: static memory, shared by everyone and never freed.
    Global,
    /// A load from a slot of memory that holds a buffer: a view of it, or the buffer itself moved out.
    Slot { from: ValueId, mode: &'static str },
    /// A value that holds a loan of memory it does not own, from the place it is made.
    Holds,
    /// A field read out of a struct by `struct.extract`: a view that lasts as long as the struct.
    Extracted {
        from: ValueId,
        field: String,
        mode: &'static str,
    },
}

/// A mode written wrongly.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum BadMode {
    Both(&'static str, &'static str),
    NotOwnable,
    /// A mode names a field that holds no buffer, or that the struct does not have.
    NoSuchField(String),
    /// Two parameters are the same region.
    DuplicateRegion(String),
    /// A parameter or result holds views of a region no parameter is.
    UnknownRegion(String),
}

/// What was found.
#[derive(Debug, Clone)]
pub enum Kind {
    UseAfterMove {
        value: ValueId,
        moved_by: Action,
    },
    ConsumeBorrowed {
        value: ValueId,
        mode: &'static str,
        action: Action,
    },
    WriteThroughBorrow {
        value: ValueId,
    },
    AliasInCall {
        value: ValueId,
        callee: Option<OpId>,
    },
    /// `value` holds views of memory other than what the call passes as the regions it names.
    RegionMismatch {
        value: ValueId,
        regions: String,
    },
    /// One buffer put into a struct twice, with a way to change it among them.
    AliasInAggregate {
        value: ValueId,
        op: String,
    },
    OutNotInitialized {
        value: ValueId,
    },
    ReadUninitialized {
        value: ValueId,
    },
    OwnershipLeak {
        value: ValueId,
    },
    MixedOwnership {
        value: ValueId,
        given: ValueId,
    },
    FreeUnowned {
        value: ValueId,
    },
    StackEscapes {
        value: ValueId,
        action: Action,
    },
    OverwriteOwned {
        value: ValueId,
        field: String,
    },
    /// `value` is used in a way that `holder`, which still lives, forbids: `holder` holds a loan
    /// (`exclusive` or read only) of the same memory.
    LoanConflict {
        value: ValueId,
        holder: ValueId,
        exclusive: bool,
        access: &'static str,
        /// The function called, when the access is a call to a known one: a front end can say what it is declared to do.
        via: Option<OpId>,
    },
    /// `value` is returned and is a view of `root`, which this function owns (`why` says how), so it
    /// would outlive what it views.
    ReturnsLocalView {
        value: ValueId,
        root: ValueId,
        why: &'static str,
    },
    /// A call that hands the context to another thread, where the allocator assigned to it is not `Send + Sync`.
    /// A chain of user data is asked for a value that not every path has put there.
    UserDataMissing,
    /// An allocator is reset or rewound while another task may hold memory of it.
    TaskInvalidates {
        why: &'static str,
    },
    /// A closure whose environment is on this function's stack leaves it, and `root`, which it borrows, goes with the frame.
    ClosureEscapes {
        root: ValueId,
    },
    /// What borrows `root`, a local, is handed to a parameter its callee keeps in a global.
    KeptGlobally {
        root: ValueId,
    },
    /// An allocator is grown, reset or given a second child while a region opened on it may still be used.
    RegionStillOpen,
    /// A task's or thread's result may point into scratch memory that ends with it.
    TaskResultInScratch,
    ContextNotThreadSafe {
        /// The context's field: `allocator` or `temp`.
        field: &'static str,
        /// What is wrong with what it holds.
        why: &'static str,
    },
    /// `value` is returned as a view of `root`, a parameter that the result's `from` does not name.
    ReturnsOtherView {
        value: ValueId,
        root: ValueId,
        from: String,
    },
    /// A load from a slot of `value` (`place` says which) that holds no buffer: nothing was stored, or
    /// it was moved out.
    EmptySlot {
        value: ValueId,
        place: String,
        certain: bool,
    },
    /// `value` goes away (`how`) while its slot `place` still owns a buffer.
    SlotStillOwns {
        value: ValueId,
        place: String,
        how: &'static str,
    },
    /// `value` is a view of `root`, which this function owns, and it is stored in `container`, which
    /// outlives the function.
    ViewOutlives {
        value: ValueId,
        root: ValueId,
        container: ValueId,
    },
    BadMode(BadMode),
    /// Any other diagnostic of the catalog, as it was made: a mapper sees its code and text and may
    /// word it again (a bound that does not hold, an instance that fails).
    Raw(Diag),
}

impl Kind {
    pub fn class(&self) -> DiagClass {
        match self {
            Kind::BadMode(_) => DiagClass::Invariant,
            Kind::Raw(diag) => diag.class,
            _ => DiagClass::User,
        }
    }

    /// The name of the kind, for a template.
    pub fn name(&self) -> &'static str {
        match self {
            Kind::UseAfterMove { .. } => "UseAfterMove",
            Kind::ConsumeBorrowed { .. } => "ConsumeBorrowed",
            Kind::WriteThroughBorrow { .. } => "WriteThroughBorrow",
            Kind::AliasInCall { .. } => "AliasInCall",
            Kind::AliasInAggregate { .. } => "AliasInAggregate",
            Kind::RegionMismatch { .. } => "RegionMismatch",
            Kind::OutNotInitialized { .. } => "OutNotInitialized",
            Kind::ReadUninitialized { .. } => "ReadUninitialized",
            Kind::OwnershipLeak { .. } => "OwnershipLeak",
            Kind::MixedOwnership { .. } => "MixedOwnership",
            Kind::FreeUnowned { .. } => "FreeUnowned",
            Kind::StackEscapes { .. } => "StackEscapes",
            Kind::OverwriteOwned { .. } => "OverwriteOwned",
            Kind::LoanConflict { .. } => "LoanConflict",
            Kind::ReturnsLocalView { .. } => "ReturnsLocalView",
            Kind::ReturnsOtherView { .. } => "ReturnsOtherView",
            Kind::ContextNotThreadSafe { .. } => "ContextNotThreadSafe",
            Kind::UserDataMissing => "UserDataMissing",
            Kind::TaskResultInScratch => "TaskResultInScratch",
            Kind::RegionStillOpen => "RegionStillOpen",
            Kind::ClosureEscapes { .. } => "ClosureEscapes",
            Kind::KeptGlobally { .. } => "KeptGlobally",
            Kind::TaskInvalidates { .. } => "TaskInvalidates",
            Kind::EmptySlot { .. } => "EmptySlot",
            Kind::SlotStillOwns { .. } => "SlotStillOwns",
            Kind::ViewOutlives { .. } => "ViewOutlives",
            Kind::BadMode(_) => "BadMode",
            Kind::Raw(_) => "Raw",
        }
    }
}

/// The part a place plays in a report.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Role {
    /// Where `value` began: a label such as "`x` is owned from here".
    Origin { value: ValueId, origin: Origin },
    /// Where it was moved.
    Moved { value: ValueId, action: Action },
    /// The first of two uses that cannot both be.
    FirstUse { value: ValueId },
    /// The other use.
    OtherUse { value: ValueId },
    /// A value that is not what the report wants.
    Given { value: ValueId },
    /// A later use of a value that keeps a loan alive.
    StillUsed { value: ValueId },
    /// Where the context was given what the report is about.
    ContextSet,
    /// Where `value`, which a closure borrows, was declared.
    Declared { value: ValueId },
    /// Where the closure was made.
    Borrowed { value: ValueId },
}

/// What was found, and where.
#[derive(Debug, Clone)]
pub struct Report {
    pub kind: Kind,
    pub primary: PassLoc,
    pub labels: Vec<(Role, PassLoc)>,
}

/// How a label shows: a note, or an error (where something was moved).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Tone {
    Note,
    Moved,
}

/// A message in a front end's words.
#[derive(Debug, Clone, Default)]
pub struct Mapped {
    /// The front end's own error code, if it has one (`E0382`).
    pub code: Option<&'static str>,
    /// Texts are [`AnnotatedString`]s, so a mapper can style names and code (`diag_msg!`); a `String` converts with `.into()`.
    pub message: AnnotatedString,
    /// The text of the label on the primary place.
    pub primary_label: Option<AnnotatedString>,
    pub labels: Vec<(Tone, PassLoc, AnnotatedString)>,
    pub notes: Vec<AnnotatedString>,
    pub helps: Vec<AnnotatedString>,
}

/// What a mapper may ask about the module.
pub struct MapCx<'a> {
    pub module: &'a Module,
    pub ctx: &'a Context,
}

impl MapCx<'_> {
    /// The text a location covers in the front end's source, or its name.
    pub fn loc_text(&self, id: LocId) -> Option<String> {
        if !id.is_valid() {
            return None;
        }
        match self.module.location(id) {
            Loc::Source {
                source,
                first,
                last,
            } => {
                let sources = self.ctx.extension::<SourceRegistry>();
                Some(sources.get(*source)?.text(*first, *last))
            }
            Loc::Name(name) => Some(self.module.get_string(*name).to_owned()),
            Loc::Callsite { callee, .. } => self.loc_text(*callee),
            Loc::Fused { locs, .. } => locs.iter().find_map(|l| self.loc_text(*l)),
            Loc::Tagged { base, .. } => self.loc_text(*base),
            Loc::FileRange {
                file,
                line,
                col,
                end_line,
                end_col,
            } => crate::parser::ir::source::file_text(
                self.module.get_string(*file),
                *line,
                *col,
                *end_line,
                *end_col,
            ),
            Loc::File { .. } | Loc::Unknown => None,
        }
    }

    /// What the source calls `v`: its name there if the front end said where it is written, else
    /// the IR's name (`%x`), else nothing (`None`).
    pub fn source_name(&self, v: ValueId) -> Option<String> {
        self.loc_text(self.module.value(v).loc)
    }

    /// `v` for a message: the front end's name, `%name`, or `this value`.
    pub fn value_name(&self, v: ValueId) -> String {
        if let Some(name) = self.source_name(v) {
            return name;
        }
        let value = self.module.value(v);
        if value.name.is_valid() {
            format!("%{}", self.module.get_ident(value.name))
        } else {
            "this value".to_owned()
        }
    }

    /// A function for a message: the name its location gives it (`Loc::Name`, which a front end
    /// sets to what its source calls it), else `@name`.
    pub fn symbol_name(&self, func: Option<OpId>) -> String {
        if let Some(f) = func {
            let at = self.module.op(f).loc;
            if at.is_valid() {
                if let Loc::Name(name) = self.module.location(at) {
                    return self.module.get_string(*name).to_owned();
                }
            }
        }
        match func {
            Some(f) if self.module.op(f).sym_name.is_valid() => {
                format!("@{}", self.module.get_ident(self.module.op(f).sym_name))
            }
            _ => "the callee".to_owned(),
        }
    }
}

/// A front end's way of saying reports.
pub trait DiagnosticMapper: Send + Sync {
    /// The message for `report`, or `None` to leave it to the IR's wording.
    fn map(&self, cx: &MapCx<'_>, report: &Report) -> Option<Mapped>;
}

/// A mapper made of text: the front end gives a [`Template`] for a kind of report (by
/// [`Kind::name`]) or, for a diagnostic of the catalog, by its code, and the placeholders are filled
/// from the report.
///
/// ```text
/// {value}    the name of the value, as the front end's source writes it
/// {callee}   the function a call names            {param}   the parameter, from 1
/// {action}   what takes the value: free, give, return, store, pass on, cast
/// {mode}     borrow, mut, out or stack            {given}   the other value of a mismatch
/// {text} {code}   the IR's own wording and code, for a Raw report
/// ```
///
/// The labels are named by role: `origin`, `moved`, `first_use`, `other_use`, `given`.
#[derive(Default, Debug)]
pub struct TemplateMapper {
    templates: std::collections::HashMap<String, Template>,
}

/// The words for one kind of report.
#[derive(Debug, Clone, Default)]
pub struct Template {
    pub code: Option<&'static str>,
    pub message: String,
    pub primary_label: Option<String>,
    pub labels: Vec<(&'static str, String)>,
    pub notes: Vec<String>,
    pub helps: Vec<String>,
}

impl TemplateMapper {
    pub fn new() -> Self {
        Self::default()
    }

    /// A table of templates from text, so a front end keeps its messages in a file:
    ///
    /// ```text
    /// # a comment
    /// [UseAfterMove]                     a kind name, or a catalog code such as [E244]
    /// code = E0382
    /// message = use of moved value: `{value}`
    /// primary = value used here after move
    /// label.moved = value moved here, into {callee}
    /// label.origin = move occurs because `{value}` is an owned buffer
    /// note = a note
    /// help = consider borrowing `{value}` instead
    /// ```
    ///
    /// `label.<role>` is one of `origin`, `moved`, `first_use`, `other_use`, `given`; `note` and
    /// `help` may be given more than once. Anything else is an error that names its line.
    pub fn parse(text: &str) -> Result<Self, String> {
        let mut mapper = TemplateMapper::new();
        let mut current: Option<(String, Template)> = None;
        let finish = |mapper: &mut TemplateMapper,
                      current: &mut Option<(String, Template)>|
         -> Result<(), String> {
            if let Some((key, template)) = current.take() {
                if template.message.is_empty() {
                    return Err(format!("[{key}] has no message"));
                }
                mapper.templates.insert(key, template);
            }
            Ok(())
        };
        for (n, line) in text.lines().enumerate() {
            let line = line.trim();
            if line.is_empty() || line.starts_with('#') {
                continue;
            }
            if let Some(key) = line.strip_prefix('[').and_then(|l| l.strip_suffix(']')) {
                finish(&mut mapper, &mut current)?;
                current = Some((key.trim().to_owned(), Template::default()));
                continue;
            }
            let at = |why: &str| format!("line {}: {why}", n + 1);
            let Some((name, value)) = line.split_once('=') else {
                return Err(at("expected `name = value` or `[kind]`"));
            };
            let (name, value) = (name.trim(), value.trim().to_owned());
            let Some((_, template)) = current.as_mut() else {
                return Err(at("a setting before any `[kind]`"));
            };
            match name {
                "code" => template.code = Some(Box::leak(value.into_boxed_str())),
                "message" => template.message = value,
                "primary" => template.primary_label = Some(value),
                "note" => template.notes.push(value),
                "help" => template.helps.push(value),
                label if label.starts_with("label.") => {
                    let role = match &label["label.".len()..] {
                        "origin" => "origin",
                        "moved" => "moved",
                        "first_use" => "first_use",
                        "other_use" => "other_use",
                        "given" => "given",
                        other => return Err(at(&format!("`{other}` is not a label role"))),
                    };
                    template.labels.push((role, value));
                }
                other => return Err(at(&format!("unknown setting `{other}`"))),
            }
        }
        finish(&mut mapper, &mut current)?;
        Ok(mapper)
    }

    /// The words for reports of `key`: a kind name (`UseAfterMove`) or a catalog code (`E244`).
    pub fn on(mut self, key: &str, template: Template) -> Self {
        self.templates.insert(key.to_owned(), template);
        self
    }
}

fn action_args(cx: &MapCx<'_>, action: &Action, args: &mut Vec<(&'static str, String)>) {
    let (name, callee, param) = match action {
        Action::Free => ("free", None, None),
        Action::GiveToParam { callee, param, .. } => {
            ("give", Some(cx.symbol_name(*callee)), Some(param + 1))
        }
        Action::Return => ("return", None, None),
        Action::Store(_) => ("store", None, None),
        Action::PassOn { .. } => ("pass on", None, None),
        Action::Cast => ("cast", None, None),
        Action::Leak => ("leak", None, None),
        Action::Pack(_) => ("pack", None, None),
        Action::Take { .. } => ("take", None, None),
        Action::Carry(_) => ("carry", None, None),
    };
    args.push(("action", name.to_owned()));
    if let Some(callee) = callee {
        args.push(("callee", callee));
    }
    if let Some(param) = param {
        args.push(("param", param.to_string()));
    }
}

fn kind_args(cx: &MapCx<'_>, kind: &Kind) -> Vec<(&'static str, String)> {
    let mut args = Vec::new();
    match kind {
        Kind::UseAfterMove { value, moved_by } => {
            args.push(("value", cx.value_name(*value)));
            action_args(cx, moved_by, &mut args);
        }
        Kind::ConsumeBorrowed {
            value,
            mode,
            action,
        } => {
            args.push(("value", cx.value_name(*value)));
            args.push(("mode", (*mode).to_owned()));
            action_args(cx, action, &mut args);
        }
        Kind::StackEscapes { value, action } => {
            args.push(("value", cx.value_name(*value)));
            action_args(cx, action, &mut args);
        }
        Kind::AliasInCall { value, callee } => {
            args.push(("value", cx.value_name(*value)));
            args.push(("callee", cx.symbol_name(*callee)));
        }
        Kind::AliasInAggregate { value, op } => {
            args.push(("value", cx.value_name(*value)));
            args.push(("op", op.clone()));
        }
        Kind::RegionMismatch { value, regions } => {
            args.push(("value", cx.value_name(*value)));
            args.push(("regions", regions.clone()));
        }
        Kind::OverwriteOwned { value, field } => {
            args.push(("value", cx.value_name(*value)));
            args.push(("field", field.clone()));
        }
        Kind::EmptySlot {
            value,
            place,
            certain,
        } => {
            args.push(("value", cx.value_name(*value)));
            args.push(("place", place.clone()));
            args.push((
                "state",
                if *certain {
                    "holds no buffer"
                } else {
                    "may hold no buffer"
                }
                .to_owned(),
            ));
        }
        Kind::ViewOutlives {
            value,
            root,
            container,
        } => {
            args.push(("value", cx.value_name(*value)));
            args.push(("root", cx.value_name(*root)));
            args.push(("container", cx.value_name(*container)));
        }
        Kind::SlotStillOwns { value, place, how } => {
            args.push(("value", cx.value_name(*value)));
            args.push(("place", place.clone()));
            args.push(("how", (*how).to_owned()));
        }
        Kind::ReturnsOtherView { value, root, from } => {
            args.push(("value", cx.value_name(*value)));
            args.push(("root", cx.value_name(*root)));
            args.push(("from", from.clone()));
        }
        Kind::ReturnsLocalView { value, root, why } => {
            args.push(("value", cx.value_name(*value)));
            args.push(("root", cx.value_name(*root)));
            args.push(("why", (*why).to_owned()));
        }
        Kind::LoanConflict {
            value,
            holder,
            exclusive,
            access,
            ..
        } => {
            args.push(("value", cx.value_name(*value)));
            args.push(("holder", cx.value_name(*holder)));
            args.push((
                "loan",
                if *exclusive { "exclusive" } else { "read only" }.to_owned(),
            ));
            args.push(("access", (*access).to_owned()));
        }
        Kind::MixedOwnership { value, given } => {
            args.push(("value", cx.value_name(*value)));
            args.push(("given", cx.value_name(*given)));
        }
        Kind::WriteThroughBorrow { value }
        | Kind::OutNotInitialized { value }
        | Kind::ReadUninitialized { value }
        | Kind::OwnershipLeak { value }
        | Kind::FreeUnowned { value } => args.push(("value", cx.value_name(*value))),
        Kind::Raw(diag) => {
            args.push(("text", diag.message.to_string()));
            args.push(("code", diag.code.to_owned()));
            // the arguments the catalog entry was made with: `{callee}`, `{binding}`, `{param}`...
            args.extend(diag.args.iter().cloned());
        }
        Kind::UserDataMissing => {}
        Kind::TaskResultInScratch => {}
        Kind::RegionStillOpen => {}
        Kind::ClosureEscapes { root } | Kind::KeptGlobally { root } => args.push(("root", cx.value_name(*root))),
        Kind::TaskInvalidates { why } => args.push(("why", (*why).to_owned())),
        Kind::ContextNotThreadSafe { field, why } => {
            args.push(("field", (*field).to_owned()));
            args.push(("why", (*why).to_owned()));
        }
        Kind::BadMode(_) => {}
    }
    args
}

fn fill(text: &str, args: &[(&'static str, String)]) -> String {
    let mut out = text.to_owned();
    for (name, value) in args {
        out = out.replace(&format!("{{{name}}}"), value);
    }
    out
}

impl DiagnosticMapper for TemplateMapper {
    fn map(&self, cx: &MapCx<'_>, report: &Report) -> Option<Mapped> {
        let template = match &report.kind {
            Kind::Raw(diag) => self.templates.get(diag.code),
            kind => self.templates.get(kind.name()),
        }?;
        let args = kind_args(cx, &report.kind);
        let mut mapped = Mapped {
            code: template.code,
            message: fill(&template.message, &args).into(),
            primary_label: template.primary_label.as_ref().map(|t| fill(t, &args).into()),
            notes: template.notes.iter().map(|t| fill(t, &args).into()).collect(),
            helps: template.helps.iter().map(|t| fill(t, &args).into()).collect(),
            ..Mapped::default()
        };
        for (role, loc) in &report.labels {
            let (name, value, tone) = match role {
                Role::Origin { value, .. } => ("origin", *value, Tone::Note),
                Role::Moved { value, .. } => ("moved", *value, Tone::Moved),
                Role::FirstUse { value } => ("first_use", *value, Tone::Note),
                Role::OtherUse { value } => ("other_use", *value, Tone::Note),
                Role::Given { value } => ("given", *value, Tone::Note),
                Role::StillUsed { value } => ("still_used", *value, Tone::Note),
                Role::ContextSet => ("context_set", ValueId::INVALID, Tone::Note),
                Role::Declared { value } => ("declared", *value, Tone::Note),
                Role::Borrowed { value } => ("borrowed", *value, Tone::Note),
            };
            if let Some((_, text)) = template.labels.iter().find(|(n, _)| *n == name) {
                // `{value}` in a label is the value the label is about
                let mut own = args.clone();
                own.retain(|(k, _)| *k != "value");
                if value.is_valid() {
                    own.push(("value", cx.value_name(value)));
                }
                mapped.labels.push((tone, *loc, fill(text, &own).into()));
            }
        }
        Some(mapped)
    }
}

/// The mapper a new context starts with (see [`MapperSlot::hand_down`]).
static HANDED_DOWN_MAPPER: std::sync::OnceLock<Option<Arc<dyn DiagnosticMapper>>> =
    std::sync::OnceLock::new();

/// The mapper of a context, if a front end set one.
pub struct MapperSlot {
    mapper: RwLock<Option<Arc<dyn DiagnosticMapper>>>,
}

impl Default for MapperSlot {
    fn default() -> Self {
        let initial = HANDED_DOWN_MAPPER.get().cloned().flatten();
        Self {
            mapper: RwLock::new(initial),
        }
    }
}

impl MapperSlot {
    /// Every context made from now on starts with this mapper, matching [`SourceRegistry::hand_down`].
    pub fn hand_down(&self) {
        let current = self.get();
        let _ = HANDED_DOWN_MAPPER.set(current);
    }

    pub fn set(&self, mapper: Option<Arc<dyn DiagnosticMapper>>) {
        *self.mapper.write().expect("the mapper is not poisoned") = mapper;
    }

    pub fn get(&self) -> Option<Arc<dyn DiagnosticMapper>> {
        self.mapper
            .read()
            .expect("the mapper is not poisoned")
            .clone()
    }
}

/// A report worded in the IR's terms.
pub struct Rendered {
    pub diag: Diag,
    pub labels: Vec<(Tone, PassLoc, String)>,
}

fn action_how(cx: &MapCx<'_>, action: &Action) -> (String, String) {
    match action {
        Action::Free => ("memref.dealloc freed it".into(), "use it before the memref.dealloc".into()),
        Action::GiveToParam { callee, param, .. } => {
            let f = cx.symbol_name(*callee);
            let n = param + 1;
            (
                format!("{f} took ownership: its parameter {n} is {{own}}"),
                format!("use it before this call, or make parameter {n} of {f} {{borrow}} if it only reads"),
            )
        }
        Action::Return => (
            "it was returned as an {own} result".into(),
            "a returned value belongs to the caller: use it before the return".into(),
        ),
        Action::Store(op) => (format!("{op} stored it: the memory owns it now"), "use it before it is stored".into()),
        Action::PassOn { target } => {
            let t = target.clone().unwrap_or_else(|| "the next block".into());
            (format!("the branch to {t} passed it on"), "use the block argument of that block instead".into())
        }
        Action::Cast => (
            "memref.cast gave its ownership to the cast's result".into(),
            "use the result of the cast instead".into(),
        ),
        Action::Leak => (
            "memref.leak gave up its lifetime".into(),
            "use the view memref.leak returned, or use it before the leak".into(),
        ),
        Action::Pack(op) if op == "struct.unpack" => (
            "struct.unpack split its struct: every field is a value of its own now".into(),
            "use the fields struct.unpack returned".into(),
        ),
        Action::Pack(op) => (
            format!("{op} moved it into the aggregate: the aggregate owns it now"),
            "use it before it is put in, or take it back out of the aggregate with struct.extract {own}".into(),
        ),
        Action::Carry(op) if op.ends_with("yield") || op == "scf.condition" || op == "scf.reduce" => (
            format!("{op} passed it out of its region: the value that receives it owns it now"),
            "use it before it is yielded, or use the value it became".into(),
        ),
        Action::Carry(op) => (
            format!("{op} carried it into its region: the loop's own value owns it now"),
            "use the loop's value instead, or use it before the loop".into(),
        ),
        Action::Take { field } => (
            format!("struct.extract {{own}} moved the field {field} out of it"),
            format!("use the value that was taken out, or use the field {field} before it is taken"),
        ),
    }
}

/// "be freed by memref.dealloc": what the action does, for "cannot ...".
fn action_verb(cx: &MapCx<'_>, action: &Action) -> String {
    match action {
        Action::Free => "be freed by memref.dealloc".into(),
        Action::GiveToParam {
            callee,
            param,
            keeps: true,
        } => format!(
            "be given to parameter {} of {}, which does not say {{borrow}}",
            param + 1,
            cx.symbol_name(*callee)
        ),
        Action::GiveToParam { callee, param, .. } => {
            format!(
                "be given to parameter {} of {}, which is {{own}}",
                param + 1,
                cx.symbol_name(*callee)
            )
        }
        Action::Return => "be returned as an {own} result".into(),
        Action::Store(op) => format!("be stored by {op}"),
        Action::PassOn { target } => format!(
            "be passed on to {}",
            target.clone().unwrap_or_else(|| "the next block".into())
        ),
        Action::Cast => "be moved by memref.cast".into(),
        Action::Leak => "be leaked by memref.leak".into(),
        Action::Pack(op) => format!("be put in an aggregate by {op}"),
        Action::Take { field } => {
            if field.starts_with("its ") {
                format!("be taken out of {field}")
            } else {
                format!("be taken out of the field {field}")
            }
        }
        Action::Carry(op) => format!("be carried by {op}"),
    }
}

pub(crate) fn origin_text(cx: &MapCx<'_>, value: ValueId, origin: &Origin) -> String {
    let n = cx.value_name(value);
    match origin {
        Origin::Param { mode, func } => {
            let f = cx.symbol_name(Some(*func));
            match *mode {
                "own" => format!(
                    "{n} is owned from here: a parameter marked {{own}} of {f}, so this function must free it, pass it on or return it"
                ),
                "borrow" => format!(
                    "{n} is borrowed from here: a {{borrow}} parameter of {f}, lent read only for the call"
                ),
                "mut" => format!(
                    "{n} is borrowed from here: a {{mut}} parameter of {f}, lent exclusively for the call"
                ),
                "alias" => format!(
                    "{n} is shared from here: an {{alias}} parameter of {f}, which may be the same memory as another argument"
                ),
                _ => format!("{n} is uninitialized from here: an {{out}} parameter of {f}"),
            }
        }
        Origin::Alloc => {
            format!("{n} is owned from here: memref.alloc gives its caller the buffer")
        }
        Origin::Alloca { func } => format!(
            "{n} lives in this frame from here: memref.alloca, freed when {} returns",
            cx.symbol_name(Some(*func))
        ),
        Origin::CallResult { callee, mode } => format!(
            "{n} is {{{mode}}} from here: the result of a call to {}",
            cx.symbol_name(*callee)
        ),
        Origin::Cast { from, mode } => format!(
            "{n} is the same object as {}: memref.cast passes {mode} on",
            cx.value_name(*from)
        ),
        Origin::Leaked { from } => format!(
            "{n} is a view of {} that is never freed: the result of memref.leak",
            cx.value_name(*from)
        ),
        Origin::Field { from, field, mode } => {
            format!(
                "{n} is {{{mode}}} from here: a view of the field {field} of {}",
                cx.value_name(*from)
            )
        }
        Origin::Aggregate { op } => format!(
            "{n} is owned from here: {op} moved owned buffers into it, so it must be taken apart, passed on or returned"
        ),
        Origin::Window { from, mode } => format!(
            "{n} is {{{mode}}} from here: a window onto {}",
            cx.value_name(*from)
        ),
        Origin::Global => format!(
            "{n} is shared from here: the memory of a global, which may be reached by anyone and is never freed"
        ),
        Origin::Slot { from, mode } => format!(
            "{n} is {{{mode}}} from here: the buffer held in {}",
            cx.value_name(*from)
        ),
        Origin::Holds => format!(
            "{n} holds a loan from here: it keeps the memory it was made from lent for as long as it is used"
        ),
        Origin::Taken { from, field } => format!(
            "{n} is owned from here: moved out of the field {field} of {}",
            cx.value_name(*from)
        ),
        Origin::Extracted { from, field, mode } => {
            format!(
                "{n} is {{{mode}}} from here: the field {field} of {}, lent for as long as that struct lives",
                cx.value_name(*from)
            )
        }
        Origin::BlockArg { from, mode } => {
            format!(
                "{n} is {mode} from here: a block argument that every branch into this block gives {}",
                cx.value_name(*from)
            )
        }
    }
}

/// `report` in the IR's words: the same messages the analyses used to write themselves.
pub fn render_default(cx: &MapCx<'_>, report: &Report) -> Rendered {
    let diag = match &report.kind {
        Kind::UseAfterMove { value, moved_by } => {
            let (how, fix) = action_how(cx, moved_by);
            UseAfterMove::diag(&cx.value_name(*value), &how, &fix)
        }
        Kind::ConsumeBorrowed {
            value,
            mode,
            action,
        } => {
            let lent = match *mode {
                "stack" => {
                    "a stack slot lives and dies with its frame: it is freed when the function returns"
                }
                "borrow" => {
                    "a {borrow} is lent for the call: the caller keeps ownership and decides when its lifetime ends"
                }
                "mut" => {
                    "a {mut} is lent exclusively for the call: the caller keeps ownership and decides when its lifetime ends"
                }
                "alias" => {
                    "an {alias} may be shared with others: the caller keeps ownership and decides when its lifetime ends"
                }
                "view" => {
                    "memory that was given a view holds a view, not a buffer it owns, and cannot give it away as one"
                }
                _ => "an {out} slot belongs to the caller, who decides when its lifetime ends",
            };
            let fix = if *mode == "view" {
                "store the buffer itself, not a view of it, if it is to be taken out as an owner"
            } else if *mode == "stack" {
                "use memref.alloc for a buffer that must be freed explicitly"
            } else {
                "make the parameter {own} if this function should take it, or copy it first"
            };
            ConsumeBorrowed::diag(
                &cx.value_name(*value),
                &format!("{{{mode}}}"),
                &action_verb(cx, action),
                lent,
                fix,
            )
        }
        Kind::WriteThroughBorrow { value } => WriteThroughBorrow::diag(&cx.value_name(*value)),
        Kind::AliasInCall { value, callee } => {
            AliasInCall::diag(&cx.value_name(*value), &cx.symbol_name(*callee))
        }
        Kind::AliasInAggregate { value, op } => AliasInAggregate::diag(&cx.value_name(*value), op),
        Kind::RegionMismatch { value, regions } => {
            RegionMismatch::diag(&cx.value_name(*value), regions)
        }
        Kind::OutNotInitialized { value } => OutNotInitialized::diag(&cx.value_name(*value)),
        Kind::ReadUninitialized { value } => ReadUninitialized::diag(&cx.value_name(*value)),
        Kind::OwnershipLeak { value } => OwnershipLeak::diag(&cx.value_name(*value)),
        Kind::MixedOwnership { value, .. } => MixedOwnership::diag(&cx.value_name(*value)),
        Kind::FreeUnowned { value } => FreeUnowned::diag(&cx.value_name(*value)),
        Kind::StackEscapes { value, action } => {
            StackEscapes::diag(&cx.value_name(*value), &action_verb(cx, action))
        }
        Kind::OverwriteOwned { value, field } => {
            OverwriteOwned::diag(&cx.value_name(*value), field)
        }
        Kind::EmptySlot {
            value,
            place,
            certain,
        } => EmptySlot::diag(
            &cx.value_name(*value),
            place,
            if *certain {
                "holds no buffer"
            } else {
                "may hold no buffer"
            },
        ),
        Kind::ViewOutlives {
            value,
            root,
            container,
        } => ViewOutlives::diag(
            &cx.value_name(*value),
            &cx.value_name(*root),
            &cx.value_name(*container),
        ),
        Kind::SlotStillOwns { value, place, how } => {
            SlotStillOwns::diag(&cx.value_name(*value), place, how)
        }
        Kind::ContextNotThreadSafe { field, why } => ContextNotThreadSafe::diag(field, why),
        Kind::UserDataMissing => UserDataMissing::diag(),
        Kind::TaskResultInScratch => TaskResultInScratch::diag(),
        Kind::RegionStillOpen => RegionStillOpen::diag(),
        Kind::ClosureEscapes { root } => ClosureEscapes::diag(&cx.value_name(*root)),
        Kind::KeptGlobally { root } => KeptGlobally::diag(&cx.value_name(*root)),
        Kind::TaskInvalidates { why } => TaskInvalidates::diag(why),
        Kind::ReturnsOtherView { value, root, from } => {
            ReturnsOtherView::diag(&cx.value_name(*value), &cx.value_name(*root), from)
        }
        Kind::ReturnsLocalView { value, root, why } => {
            ReturnsLocalView::diag(&cx.value_name(*value), &cx.value_name(*root), why)
        }
        Kind::LoanConflict {
            value,
            holder,
            exclusive,
            access,
            ..
        } => LoanConflict::diag(
            &cx.value_name(*value),
            &cx.value_name(*holder),
            if *exclusive {
                "an exclusive"
            } else {
                "a read-only"
            },
            access,
        ),
        Kind::Raw(diag) => diag.clone(),
        Kind::BadMode(bad) => BadOwnershipMode::diag(&match bad {
            BadMode::Both(a, b) => format!("both {{{a}}} and {{{b}}}"),
            BadMode::NotOwnable => {
                "a mode on a type that is not a memref, a ptr or a resource (!res.name)".to_owned()
            }
            BadMode::NoSuchField(f) => format!("the field {f} is not one that holds a buffer"),
            BadMode::DuplicateRegion(n) => format!("two parameters are the region {n}"),
            BadMode::UnknownRegion(n) => format!("no parameter is the region {n}"),
        }),
    };
    let labels = report
        .labels
        .iter()
        .map(|(role, loc)| match role {
            Role::Origin { value, origin } => (Tone::Note, *loc, origin_text(cx, *value, origin)),
            Role::Moved { value, action } => (
                Tone::Moved,
                *loc,
                format!(
                    "{} moved here: {}",
                    cx.value_name(*value),
                    action_how(cx, action).0
                ),
            ),
            Role::FirstUse { value } => (
                Tone::Note,
                *loc,
                format!("{} is passed here first", cx.value_name(*value)),
            ),
            Role::OtherUse { value } => (
                Tone::Note,
                *loc,
                format!(
                    "{} is passed here as an exclusive argument",
                    cx.value_name(*value)
                ),
            ),
            Role::StillUsed { value } => (
                Tone::Note,
                *loc,
                format!(
                    "{} is used here, so its loan is still held",
                    cx.value_name(*value)
                ),
            ),
            Role::ContextSet => (Tone::Note, *loc, match report.kind {
                Kind::TaskInvalidates { .. } => "it is reset here".to_owned(),
                Kind::RegionStillOpen => "the region is opened here".to_owned(),
                _ => "the context is given this allocator here".to_owned(),
            }),
            Role::Declared { value } => (Tone::Note, *loc, format!("{} lives only in this function", cx.value_name(*value))),
            Role::Borrowed { value } => (Tone::Note, *loc, format!("the closure borrows {} here", cx.value_name(*value))),
            Role::Given { value } => {
                let n = cx.value_name(*value);
                let text = match report.kind {
                    Kind::FreeUnowned { .. } => {
                        format!("{n} has no ownership mode here, so this function does not own it")
                    }
                    _ => format!("{n} is not owned"),
                };
                (Tone::Note, *loc, text)
            }
        })
        .collect();
    Rendered { diag, labels }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use dark_lang_common::{
        lexer::source_manager::SourceManager, lexer::token_buffer::TokenIndex,
        value_store::SharedValueStores,
    };
    use dark_lang_diagnostics::consumer::{Consumer, StringConsumer};

    use super::*;
    use crate::{
        lexer::lex::lex,
        parser::{
            pass::{PassManager, PassRegistry, Pipeline},
            passes::register_standard,
        },
        testing::convert::run,
    };

    /// The IR a front end made from `fn f(b) { drop(b); show(b); }`.
    const IR: &str = "func.func private @drop(memref<?xi32> {own})\nfunc.func private @show(memref<?xi32> {borrow})\n\
        func.func @f(%b: memref<?xi32> {own}) {\n func.call @drop(%b) : (memref<?xi32>) -> ()\n func.call @show(%b) : (memref<?xi32>) -> ()\n func.return\n}";
    const SOURCE: &str = "fn f(b) { drop(b); show(b); }";

    /// A front end that says `use of moved value` the way rustc does.
    struct Rustish;

    impl DiagnosticMapper for Rustish {
        fn map(&self, cx: &MapCx<'_>, report: &Report) -> Option<Mapped> {
            let Kind::UseAfterMove { value, .. } = &report.kind else {
                return None;
            };
            let name = cx.value_name(*value);
            let mut mapped = Mapped {
                code: Some("E0382"),
                message: format!("use of moved value: `{name}`").into(),
                primary_label: Some("value used here after move".into()),
                ..Mapped::default()
            };
            for (role, loc) in &report.labels {
                match role {
                    Role::Moved { .. } => mapped.labels.push((Tone::Moved, *loc, "value moved here".into())),
                    Role::Origin { .. } => mapped.labels.push((
                        Tone::Note,
                        *loc,
                        format!("move occurs because `{name}` is an owned buffer, which cannot be copied").into(),
                    )),
                    _ => {}
                }
            }
            mapped
                .helps
                .push("consider borrowing it instead".into());
            Some(mapped)
        }
    }

    /// The module of `IR` with the front end's tokens as the locations of its parameter and calls.
    fn with_source() -> (
        crate::testing::convert::Converted,
        Arc<dyn Consumer>,
        Arc<StringConsumer>,
    ) {
        let mut c = run(IR);
        assert!(!c.has_error, "{}", c.diagnostics);
        let capture = StringConsumer::new();
        let consumer: Arc<dyn Consumer> = capture.clone();
        let codes = dark_lang_diagnostics::code_registry();
        let buf = lex(
            Arc::new(SharedValueStores::new()),
            Arc::new(SourceManager::from_string("main.fe", SOURCE.to_owned())),
            consumer.clone(),
            codes,
        );
        // the tokens of `b`, `drop(b)` and `show(b)`
        let text = |i: usize| buf.get_token_text(TokenIndex::new(i as i32)).into_owned();
        let at = |what: &str, nth: usize| {
            (0..buf.size())
                .filter(|&i| text(i) == what)
                .nth(nth)
                .expect("a token")
        };
        let (param, drop, show) = (at("b", 0), at("drop", 0), at("show", 0));
        let use_in_show = at("b", 2);
        let source = c.ctx.extension::<SourceRegistry>().add(Arc::new(buf));
        let m = &mut c.module;
        let param_loc = m.add_location(Loc::Source {
            source,
            first: param as u32,
            last: param as u32,
        });
        let drop_loc = m.add_location(Loc::Source {
            source,
            first: drop as u32,
            last: drop as u32 + 3,
        });
        let show_loc = m.add_location(Loc::Source {
            source,
            first: show as u32,
            last: show as u32 + 3,
        });
        let use_loc = m.add_location(Loc::Source {
            source,
            first: use_in_show as u32,
            last: use_in_show as u32,
        });
        let ops: Vec<OpId> = m.ops.iter().map(|(id, _)| id).collect();
        for op in ops {
            match m.get_string(m.op(op).name) {
                "func.call" => {
                    let callee = match c.ctx.get_attr(m.op(op).attrs) {
                        Some(crate::parser::ir::attr::AttrValue::Dict(items, _)) => items
                            .iter()
                            .find(|(k, _)| m.get_string(*k) == "callee")
                            .and_then(|(_, v)| c.ctx.get_attr(*v)),
                        _ => None,
                    };
                    let name = match callee {
                        Some(crate::parser::ir::attr::AttrValue::SymbolRef(p, _)) => {
                            m.get_ident(p[0]).to_owned()
                        }
                        _ => String::new(),
                    };
                    m.op_mut(op).loc = if name == "drop" { drop_loc } else { show_loc };
                    if name == "show" {
                        // the variable as written in `show(b)`
                        m.op_mut(op).operand_locs.push(use_loc);
                    }
                }
                "func.func"
                    if m.get_string(m.op(op).name) == "func.func"
                        && !m.op(op).regions.is_empty() =>
                {
                    let entry = m.region(m.op(op).regions[0]).blocks[0];
                    let arg = m.block(entry).args[0];
                    m.value_mut(arg).loc = param_loc;
                }
                _ => {}
            }
        }
        (c, consumer, capture)
    }

    fn check(
        c: &mut crate::testing::convert::Converted,
        consumer: &Arc<dyn Consumer>,
        passes: &str,
    ) {
        let codes = dark_lang_diagnostics::code_registry();
        let mut registry = PassRegistry::new();
        register_standard(&mut registry);
        let mut manager = PassManager::new();
        manager
            .set_pipeline(Pipeline::parse(passes, &registry).expect("a known pipeline"))
            .keep_going(true);
        let _ = manager.run(&c.ctx, &mut c.module, consumer, &codes);
    }

    #[test]
    fn a_front_end_with_a_mapper_gets_its_words_and_its_source() {
        let (mut c, consumer, capture) = with_source();
        c.ctx.extension::<MapperSlot>().set(Some(Arc::new(Rustish)));
        check(&mut c, &consumer, "verify-ownership");
        let out = capture.take();
        // its message and code, its labels, its file
        assert!(
            out.contains("use of moved value: `b`") && out.contains("E0382"),
            "{out}"
        );
        assert!(
            out.contains("value used here after move") && out.contains("value moved here"),
            "{out}"
        );
        assert!(
            out.contains("move occurs because `b` is an owned buffer"),
            "{out}"
        );
        assert!(out.contains("consider borrowing it instead"), "{out}");
        assert!(out.contains("main.fe") || out.contains("drop(b)"), "{out}");
        // none of the IR's words
        assert!(
            !out.contains("memref") && !out.contains("%b") && !out.contains("{own}"),
            "{out}"
        );
    }

    #[test]
    fn a_use_is_shown_at_the_variable_not_at_the_call() {
        let (mut c, consumer, capture) = with_source();
        check(&mut c, &consumer, "verify-ownership");
        let out = capture.take();
        // `fn f(b) { drop(b); show(b); }`: `show` starts at column 20, the `b` in it at 25
        assert!(out.contains("main.fe:1:25"), "{out}");
    }

    #[test]
    fn a_catalog_diagnostic_a_user_can_cause_goes_to_the_mapper_too() {
        use crate::parser::pass::{DiagCounts, PassDiagnostics};
        use dark_lang_diagnostics::errors::diganostic_error::{
            ConcreteOpOnParam, UnresolvedSymbol,
        };
        let c = run(IR);
        let capture = StringConsumer::new();
        let consumer: Arc<dyn Consumer> = capture.clone();
        let codes = dark_lang_diagnostics::code_registry();
        // the arguments the catalog entry was made with are the placeholders: `ConcreteOpOnParam(op, param, instead)`
        c.ctx.extension::<MapperSlot>().set(Some(Arc::new(
            TemplateMapper::parse(
                "[E244]\nmessage = `{param}` is generic here, so write `{instead}` for `{op}`\n",
            )
            .unwrap(),
        )));
        let counts = DiagCounts::default();
        let diagnostics = PassDiagnostics::new(&c.module, &c.ctx, &consumer, &codes, &counts);
        let op = c.module.ops.iter().next().map(|(id, _)| id).unwrap();
        diagnostics.error_at(op, ConcreteOpOnParam::diag("arith.addi", "T", "gen.add"));
        // an invariant is not offered to the mapper, whatever it maps
        diagnostics.error_at(op, UnresolvedSymbol::diag("g"));
        let out = capture.take();
        assert!(
            out.contains("`T` is generic here, so write `gen.add` for `arith.addi`"),
            "{out}"
        );
        assert!(
            out.contains("g") && out.matches("is generic here").count() == 1,
            "{out}"
        );
    }

    #[test]
    fn a_function_is_named_as_the_source_names_it() {
        let (mut c, consumer, capture) = with_source();
        let drop = c
            .module
            .ops
            .iter()
            .find(|(id, op)| {
                op.sym_name.is_valid()
                    && c.module.get_ident(op.sym_name) == "drop"
                    && c.module.op(*id).regions.is_empty()
            })
            .map(|(id, _)| id)
            .unwrap();
        let name = c.module.intern_string("destroy");
        let at = c.module.add_location(Loc::Name(name));
        c.module.op_mut(drop).loc = at;
        c.ctx
            .extension::<MapperSlot>()
            .set(Some(Arc::new(TemplateMapper::new().on(
                "UseAfterMove",
                Template {
                    message: "`{value}` was given to {callee}".into(),
                    ..Template::default()
                },
            ))));
        check(&mut c, &consumer, "verify-ownership");
        let out = capture.take();
        assert!(out.contains("`b` was given to destroy"), "{out}");
    }

    #[test]
    fn templates_can_be_read_from_text_and_a_mistake_names_its_line() {
        let text = "# messages\n[UseAfterMove]\ncode = E0382\nmessage = use of moved value: `{value}`\nprimary = value used here after move\n\
            label.moved = value moved here, into {callee}\nhelp = consider borrowing `{value}`\nhelp = or clone it\n";
        let (mut c, consumer, capture) = with_source();
        c.ctx
            .extension::<MapperSlot>()
            .set(Some(Arc::new(TemplateMapper::parse(text).unwrap())));
        check(&mut c, &consumer, "verify-ownership");
        let out = capture.take();
        assert!(
            out.contains("use of moved value: `b`") && out.contains("or clone it"),
            "{out}"
        );
        assert!(
            TemplateMapper::parse("[X]\nmessage = m\nlabel.nowhere = x\n")
                .unwrap_err()
                .contains("line 3")
        );
        assert!(
            TemplateMapper::parse("[X]\nlabel.moved = x\n")
                .unwrap_err()
                .contains("no message")
        );
        assert!(
            TemplateMapper::parse("message = m\n")
                .unwrap_err()
                .contains("before any")
        );
    }

    #[test]
    fn a_front_end_location_prints_and_reads_back() {
        let text = crate::testing::convert::round_trip(
            "func.func @f() {\n func.return loc(source(0, 3, 5))\n}",
        );
        assert!(text.contains("source(0, 3, 5)"), "{text}");
    }

    #[test]
    fn a_table_of_templates_does_the_same_without_any_rust() {
        let (mut c, consumer, capture) = with_source();
        let mapper = TemplateMapper::new().on(
            "UseAfterMove",
            Template {
                code: Some("E0382"),
                message: "use of moved value: `{value}`".into(),
                primary_label: Some("value used here after move".into()),
                labels: vec![
                    ("moved", "value moved here, into {callee}".into()),
                    (
                        "origin",
                        "move occurs because `{value}` is an owned buffer".into(),
                    ),
                ],
                helps: vec!["consider borrowing `{value}` instead".into()],
                ..Template::default()
            },
        );
        c.ctx.extension::<MapperSlot>().set(Some(Arc::new(mapper)));
        check(&mut c, &consumer, "verify-ownership");
        let out = capture.take();
        assert!(
            out.contains("use of moved value: `b`") && out.contains("E0382"),
            "{out}"
        );
        assert!(out.contains("value moved here, into @drop"), "{out}");
        assert!(out.contains("consider borrowing `b` instead"), "{out}");
        assert!(!out.contains("%b") && !out.contains("{own}"), "{out}");
    }

    #[test]
    fn without_a_mapper_the_report_is_worded_in_ir_terms_at_the_front_ends_source() {
        let (mut c, consumer, capture) = with_source();
        check(&mut c, &consumer, "verify-ownership");
        let out = capture.take();
        assert!(
            out.contains("E163") && out.contains("is used after it was moved"),
            "{out}"
        );
        // the source shown is the front end's, not the IR text
        assert!(
            out.contains("drop(b)") && !out.contains("func.call @drop"),
            "{out}"
        );
        // the name is the front end's `b`
        assert!(
            out.contains("b is used after it was moved")
                || out.contains("`b`")
                || out.contains(" b "),
            "{out}"
        );
    }

    #[test]
    fn an_inlined_op_is_located_at_the_call_it_was_inlined_into() {
        let (mut c, consumer, _) = with_source();
        // a function with a body, called from `f`
        let src = "func.func @leaf(%x: i32) -> i32 attributes {inline} {\n %y = arith.addi %x, %x : i32\n func.return %y : i32\n}\n\
            func.func @main(%a: i32) -> i32 {\n %b = func.call @leaf(%a) : (i32) -> i32\n func.return %b : i32\n}";
        let mut d = run(src);
        let call = d
            .module
            .ops
            .iter()
            .find(|(id, _)| d.module.get_string(d.module.op(*id).name) == "func.call")
            .map(|(id, _)| id)
            .unwrap();
        let at = d
            .module
            .add_location(Loc::Name(d.module.intern_string("the call")));
        d.module.op_mut(call).loc = at;
        let own = d
            .module
            .add_location(Loc::Name(d.module.intern_string("the body")));
        let add = d
            .module
            .ops
            .iter()
            .find(|(id, _)| d.module.get_string(d.module.op(*id).name) == "arith.addi")
            .map(|(id, _)| id)
            .unwrap();
        d.module.op_mut(add).loc = own;
        check(&mut d, &consumer, "inline");
        // the copy of the add in `main` says where it came from and where it was inlined
        let copies: Vec<OpId> = d
            .module
            .ops
            .iter()
            .filter(|(id, op)| {
                d.module.get_string(op.name) == "arith.addi" && d.module.op(*id).parent.is_valid()
            })
            .map(|(id, _)| id)
            .collect();
        assert!(
            copies
                .iter()
                .any(|&o| matches!(d.module.location(d.module.op(o).loc), Loc::Callsite { .. })),
            "{copies:?}"
        );
        let _ = &mut c;
    }
}
