//! Dialect verification: every dialect checks its own ops.

use rayon::prelude::*;

use crate::parser::{
    convert::dialect::CheckCx,
    ir::{context::Context, dialect::reg::DialectId, ids::OpId, module::Module},
    pass::{Effect, Pass, PassCx, PassDiagnostics, PassFailure, PassLoc, PassResult},
};

/// How bad a finding is.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Severity {
    Error,
    Warning,
}

/// What a run of the dialect verifier is asked to do.
#[derive(Clone, Copy, Debug)]
pub struct VerifyOptions {
    /// Report a target-specific op whose target is not the module's (assembly for another
    /// architecture). Off for tools that check ops of every target in one module.
    pub check_target: bool,
    /// Report what only a dialect's tables say (an instruction the table lacks, an operand count)
    /// as errors. By default they are warnings, because tables list encodings and not the
    /// aliases an assembler also takes.
    pub strict_table: bool,
}

impl Default for VerifyOptions {
    fn default() -> Self {
        VerifyOptions {
            check_target: true,
            strict_table: false,
        }
    }
}

/// What a dialect gets to verify its ops with: the module to read, a way to report, the options.
pub struct VerifyCx<'a> {
    module: &'a Module,
    ctx: &'a Context,
    diagnostics: PassDiagnostics<'a>,
    options: VerifyOptions,
}

impl<'a> VerifyCx<'a> {
    pub fn new(
        module: &'a Module,
        ctx: &'a Context,
        diagnostics: PassDiagnostics<'a>,
        options: VerifyOptions,
    ) -> Self {
        VerifyCx {
            module,
            ctx,
            diagnostics,
            options,
        }
    }

    pub fn module(&self) -> &'a Module {
        self.module
    }

    pub fn ctx(&self) -> &'a Context {
        self.ctx
    }

    pub fn diagnostics(&self) -> &PassDiagnostics<'a> {
        &self.diagnostics
    }

    pub fn options(&self) -> VerifyOptions {
        self.options
    }

    /// Reports `message` at `loc` (an op, a block, a region), with `help` (how to write it) when
    /// there is some.
    pub fn report(
        &self,
        loc: impl Into<PassLoc>,
        severity: Severity,
        message: impl Into<String>,
        help: Option<String>,
    ) {
        report(self, loc, severity, message, help);
    }

    /// An error at `op`.
    pub fn error(&self, op: OpId, message: impl Into<String>) {
        report(self, op, Severity::Error, message, None);
    }

    /// An error at `op` that says how to write it right.
    pub fn error_with_help(&self, op: OpId, message: impl Into<String>, help: impl Into<String>) {
        report(self, op, Severity::Error, message, Some(help.into()));
    }
}

/// Reports `message` at `op` through the context's diagnostics, with `help` when there is some.
pub fn report(
    cx: &VerifyCx<'_>,
    loc: impl Into<PassLoc>,
    severity: Severity,
    message: impl Into<String>,
    help: Option<String>,
) {
    let (loc, message) = (loc.into(), message.into());
    match severity {
        Severity::Error => cx
            .diagnostics
            .error_with(loc, message, |b| with_help(b, help.as_deref())),
        Severity::Warning => cx
            .diagnostics
            .warning_with(loc, message, |b| with_help(b, help.as_deref())),
    }
}

/// Reports a catalogued diagnostic (`SpirvUndefinedId::diag(..)`): its code, its styled message and
/// the help and notes it carries, at `loc`.
pub fn report_diag(
    cx: &VerifyCx<'_>,
    loc: impl Into<PassLoc>,
    severity: Severity,
    diag: dark_lang_diagnostics::errors::Diag,
) {
    match severity {
        Severity::Error => cx.diagnostics.error_at(loc, diag),
        Severity::Warning => cx.diagnostics.warning_at(loc, diag),
    }
}

/// `diag` with one more line of help: the specifics (the registers there are, the forms of an
/// instruction) after the general idea its entry teaches.
pub fn with_detail(
    mut diag: dark_lang_diagnostics::errors::Diag,
    detail: impl Into<String>,
) -> dark_lang_diagnostics::errors::Diag {
    let more = detail.into();
    diag.help = Some(match diag.help.take() {
        Some(help) => dark_lang_diagnostics::annotated_string::AnnotatedString::builder()
            .extend(help)
            .plain("\n")
            .plain(more)
            .build(),
        None => dark_lang_diagnostics::annotated_string::AnnotatedString::builder()
            .plain(more)
            .build(),
    });
    diag
}

/// [`report`] with help that is styled: built with `AnnotatedString::builder()` (headings in
/// `strong`, commands in `code`, names in `identifier`, the why in `emphasis`, asides `dimmed`).
pub fn report_rich(
    cx: &VerifyCx<'_>,
    loc: impl Into<PassLoc>,
    severity: Severity,
    message: impl Into<String>,
    help: dark_lang_diagnostics::annotated_string::AnnotatedString,
) {
    let (loc, message) = (loc.into(), message.into());
    match severity {
        Severity::Error => cx.diagnostics.error_with(loc, message, |b| b.help(help)),
        Severity::Warning => cx.diagnostics.warning_with(loc, message, |b| b.help(help)),
    }
}

fn with_help<'d>(
    builder: dark_lang_diagnostics::basic::DiagnosticBuilder<'d, crate::parser::pass::PassLoc>,
    help: Option<&str>,
) -> dark_lang_diagnostics::basic::DiagnosticBuilder<'d, crate::parser::pass::PassLoc> {
    match help {
        Some(text) => builder.help(text.to_owned()),
        None => builder,
    }
}

/// Implemented by a dialect that checks its ops, and returned by `IrDialect::as_verifier`.
pub trait DialectVerify: Send + Sync {
    /// Checks `ops`, all of them ops of this dialect. Called once per run with every op of the
    /// dialect under the target, so a check that needs to see them together can.
    fn verify(&self, cx: &VerifyCx<'_>, ops: &[OpId]);
}

/// Asks every dialect to check its ops. Runs last in the standard pipeline.
///
/// It reads only, so it is a read-only pass; the dialects are checked on several threads when the
/// module is big enough to pay for it.
#[derive(Clone, Copy, Default)]
pub struct DialectVerifyPass {
    options: VerifyOptions,
}

impl DialectVerifyPass {
    pub fn new() -> Self {
        Self::default()
    }

    /// See [`VerifyOptions::strict_table`].
    pub fn strict(mut self) -> Self {
        self.options.strict_table = true;
        self
    }

    /// Checks every op against its own target, whatever the module's target is.
    pub fn any_target(mut self) -> Self {
        self.options.check_target = false;
        self
    }
}

/// Dialects are checked on several threads from this many ops.
const PAR_MIN: usize = 16 * 1024;

impl Pass for DialectVerifyPass {
    fn name(&self) -> &'static str {
        "verify-dialects"
    }

    fn effect(&self) -> Effect {
        Effect::ReadOnly
    }

    fn fork(&self) -> Option<Box<dyn Pass>> {
        Some(Box::new(*self))
    }

    fn run(&mut self, cx: &mut PassCx<'_>, target: OpId) -> PassResult {
        let (module, ctx) = (cx.module(), cx.ctx());
        let vcx = VerifyCx::new(module, ctx, cx.diagnostics(), self.options);
        let before = vcx.diagnostics().error_count();

        let (groups, total) = group_by_dialect(module, target);
        let check = |(id, ops): &(DialectId, Vec<OpId>)| {
            let Some(dialect) = module.resolve_dialect(ctx, *id) else {
                return;
            };
            // what the converter checks when it converts a file (a call against its callee, a
            // yield against its op), now also for IR that was built some other way
            if let Some(converter) = dialect.as_converter() {
                let mut check = CheckCx::new(module, ctx);
                converter.check(&mut check, ops);
                for (op, diag) in check.into_findings() {
                    vcx.diagnostics().error_at(op.unwrap_or(target), diag);
                }
            }
            if let Some(verifier) = dialect.as_verifier() {
                verifier.verify(&vcx, ops);
            }
        };
        if total >= PAR_MIN {
            groups.par_iter().for_each(check);
        } else {
            groups.iter().for_each(check);
        }

        if vcx.diagnostics().error_count() > before {
            Err(PassFailure)
        } else {
            Ok(())
        }
    }
}

/// The ops under `root` by dialect, dialects in order of first appearance and ops in program
/// order; and how many ops that is.
///
/// The walk is cut into runs on several threads, each grouping its own ops; the runs are joined in
/// order, which keeps both orders.
pub(super) fn group_by_dialect(
    module: &Module,
    root: OpId,
) -> (Vec<(DialectId, Vec<OpId>)>, usize) {
    // the whole of a big module: its ops are the arena, and a thread takes a segment at a time,
    // with no walk of the tree to cut it up
    let runs = if root == module.root && module.ops.len() >= WHOLE_ARENA_MIN {
        use rayon::prelude::*;
        module
            .ops
            .par_iter()
            .fold(GroupRun::default, |mut run, (op, data)| {
                run.total += 1;
                if op != root && data.dialect.is_valid() {
                    match run.groups.iter_mut().find(|(id, _)| *id == data.dialect) {
                        Some((_, ops)) => ops.push(op),
                        None => run.groups.push((data.dialect, vec![op])),
                    }
                }
                run
            })
            .collect::<Vec<GroupRun>>()
    } else {
        group_runs_by_walk(module, root)
    };
    merge_groups(runs.into_iter().map(|r| (r.groups, r.total)))
}

/// A module this big is grouped from its arena instead of by walking the tree.
const WHOLE_ARENA_MIN: usize = 16 * 1024;

fn merge_groups(
    runs: impl Iterator<Item = (Vec<(DialectId, Vec<OpId>)>, usize)>,
) -> (Vec<(DialectId, Vec<OpId>)>, usize) {
    let mut groups: Vec<(DialectId, Vec<OpId>)> = Vec::new();
    let mut total = 0;
    for (found, count) in runs {
        total += count;
        for (id, ops) in found {
            match groups.iter_mut().find(|(known, _)| *known == id) {
                Some((_, all)) => all.extend(ops),
                None => groups.push((id, ops)),
            }
        }
    }
    (groups, total)
}

fn group_runs_by_walk(module: &Module, root: OpId) -> Vec<GroupRun> {
    crate::parser::ir::walk::fold(module, root, true, GroupRun::default, |run, op| {
        run.total += 1;
        let dialect = module.op(op).dialect;
        if op != root && dialect.is_valid() {
            // a handful of dialects: a linear search beats hashing
            match run.groups.iter_mut().find(|(id, _)| *id == dialect) {
                Some((_, ops)) => ops.push(op),
                None => run.groups.push((dialect, vec![op])),
            }
        }
    })
}

#[derive(Default)]
struct GroupRun {
    groups: Vec<(DialectId, Vec<OpId>)>,
    total: usize,
}
