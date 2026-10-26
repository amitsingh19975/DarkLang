//! Dialect verification: every dialect checks its own ops.

use ahash::AHashMap;
use rayon::prelude::*;

use crate::parser::{
    convert::dialect::CheckCx,
    ir::{
        context::Context,
        dialect::reg::DialectId,
        ids::OpId,
        module::Module,
    },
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
        VerifyOptions { check_target: true, strict_table: false }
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
    pub fn new(module: &'a Module, ctx: &'a Context, diagnostics: PassDiagnostics<'a>, options: VerifyOptions) -> Self {
        VerifyCx { module, ctx, diagnostics, options }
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
    pub fn report(&self, loc: impl Into<PassLoc>, severity: Severity, message: impl Into<String>, help: Option<String>) {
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
pub fn report(cx: &VerifyCx<'_>, loc: impl Into<PassLoc>, severity: Severity, message: impl Into<String>, help: Option<String>) {
    let (loc, message) = (loc.into(), message.into());
    match severity {
        Severity::Error => cx.diagnostics.error_with(loc, message, |b| with_help(b, help.as_deref())),
        Severity::Warning => cx.diagnostics.warning_with(loc, message, |b| with_help(b, help.as_deref())),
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
            let Some(dialect) = module.resolve_dialect(ctx, *id) else { return };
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

        if vcx.diagnostics().error_count() > before { Err(PassFailure) } else { Ok(()) }
    }
}

/// The ops under `root` by dialect, dialects in order of first appearance and ops in program
/// order; and how many ops that is.
fn group_by_dialect(module: &Module, root: OpId) -> (Vec<(DialectId, Vec<OpId>)>, usize) {
    let mut groups: Vec<(DialectId, Vec<OpId>)> = Vec::new();
    let mut slot: AHashMap<DialectId, usize> = AHashMap::new();
    let mut total = 0;
    let mut pending: Vec<OpId> = vec![root];
    while let Some(op) = pending.pop() {
        total += 1;
        let o = module.op(op);
        if op != root && o.dialect.is_valid() {
            let at = *slot.entry(o.dialect).or_insert_with(|| {
                groups.push((o.dialect, Vec::new()));
                groups.len() - 1
            });
            groups[at].1.push(op);
        }
        let start = pending.len();
        for &region in &o.regions {
            for &block in &module.region(region).blocks {
                pending.extend(module.block_ops(block));
            }
        }
        pending[start..].reverse();
    }
    (groups, total)
}

#[allow(dead_code)]
fn _unused(_: &VerifyCx<'_>) {}
