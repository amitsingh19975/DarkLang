//! Doctest extraction, harness synthesis, `// => expected` assertion rewriting, and isolated
//! execution via Dark's incremental frontend + 3-layer VM isolation (`Vm::call_isolated` fast path,
//! automatic Layer 3 `--internal-vm-worker` escalation via `isolate::needs_subprocess_module`).

use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

use dark_lang_common::index::Index;
use dark_lang_diagnostics::consumer::{Consumer, StringConsumer};
use dark_lang_diagnostics::span::Span;
use dark_lang_dil::vm::isolate::{self, IsolatedOutcome};
use dark_lang_dil::vm::{CallOutcome, Vm};

use crate::ids::{EntityId, FileId};
use crate::lower::lower;
use crate::sched::Outcome;
use crate::session::{Frontend, Session};
use crate::syntax::{NodeId, NodeKind as K};
use crate::units::entity::EntityKind;
use crate::units::{EntityStage, FileStage, UnitId};
use crate::workspace::Workspace;

use super::model::{DocBlock, FenceModifier};

/// A single extracted doctest ready to compile and (optionally) execute.
#[derive(Clone, Debug)]
pub struct Doctest {
    pub name: String,
    pub file: FileId,
    /// `<package>.<module>` of the file containing this doctest.
    pub module_path: String,
    pub code: String,
    pub modifiers: Vec<FenceModifier>,
    pub span: Span,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum DoctestStatus {
    Passed,
    Ignored,
    Failed(String),
}

#[derive(Clone, Debug)]
pub struct DoctestResult {
    pub name: String,
    pub status: DoctestStatus,
    /// True when Layer 3 subprocess isolation was used instead of in-process VM execution.
    pub isolated_subprocess: bool,
}

#[derive(Clone, Debug, Default)]
pub struct DoctestSummary {
    pub passed: usize,
    pub failed: usize,
    pub ignored: usize,
    pub results: Vec<DoctestResult>,
}

impl DoctestSummary {
    pub fn all_passed(&self) -> bool {
        self.failed == 0
    }
}

/// Configuration for running doctests.
#[derive(Clone, Debug)]
pub struct DoctestOptions {
    /// Path to the CLI binary supporting `--internal-vm-worker` for Layer 3 subprocess escalation.
    pub worker_exe: Option<PathBuf>,
    /// Timeout for Layer 3 subprocess doctests.
    pub timeout: Duration,
    /// Optional substring filter on doctest names.
    pub filter: Option<String>,
}

impl Default for DoctestOptions {
    fn default() -> Self {
        Self {
            worker_exe: None,
            timeout: Duration::from_secs(10),
            filter: None,
        }
    }
}

/// Collects all Dark doctests (`lang == "dark"` or empty lang) from `file`.
pub fn collect_file_doctests(session: &Session, file: FileId) -> Vec<Doctest> {
    let sf = session.sources.get(file);
    let pkg_names = session.sources.package_names();
    let pkg_name = pkg_names
        .get(sf.package.index())
        .cloned()
        .unwrap_or_else(|| "app".to_owned());
    let module_path = format!("{pkg_name}.{}", sf.module);
    let file_label = sf.text.id().to_owned();
    let source = sf.text.as_str();

    let mut out = Vec::new();
    let mut collect_block = |block: &DocBlock, owner_label: &str| {
        let mut setup_chunks: Vec<String> = Vec::new();
        let mut idx = 0usize;
        for cb in &block.code_blocks {
            if !cb.lang.is_empty() && cb.lang != "dark" {
                continue;
            }
            if cb.modifiers.contains(&FenceModifier::Setup) {
                setup_chunks.push(cb.code.clone());
                continue;
            }
            idx += 1;
            let line = 1 + source
                .get(..cb.span.start().min(source.len()))
                .map_or(0, |s| s.bytes().filter(|&b| b == b'\n').count());
            let name = format!("{file_label}:{line} ({owner_label} #{idx})");
            let code = if setup_chunks.is_empty() {
                cb.code.clone()
            } else {
                let mut combined = setup_chunks.join("\n");
                combined.push('\n');
                combined.push_str(&cb.code);
                combined
            };
            out.push(Doctest {
                name,
                file,
                module_path: module_path.clone(),
                code,
                modifiers: cb.modifiers.clone(),
                span: cb.span,
            });
        }
    };

    if let Some(fdoc) = session.file_doc(file) {
        collect_block(&fdoc, "module");
    }

    for raw in 0..session.entities.len() {
        let eid = EntityId::new(raw as i32);
        let e = *session.entities.get(eid);
        if e.file != file
            || matches!(
                e.kind,
                EntityKind::Import(_) | EntityKind::Comptime | EntityKind::Instance
            )
        {
            continue;
        }
        let label = e
            .name
            .map(|id| session.stores.identifiers().get(id).to_owned())
            .unwrap_or_else(|| "item".to_owned());
        if matches!(e.kind, EntityKind::Function(_)) {
            if let Some(fdoc) = session.fn_doc(eid) {
                if let Some(item) = &fdoc.item {
                    collect_block(item, &label);
                }
                for (pi, p) in fdoc.params.iter().enumerate() {
                    if let Some(pdoc) = p {
                        collect_block(pdoc, &format!("{label}.param{pi}"));
                    }
                }
                if let Some(ret) = &fdoc.return_doc {
                    collect_block(ret, &format!("{label}.return"));
                }
                for (ri, rf) in fdoc.return_field_docs.iter().enumerate() {
                    if let Some(rdoc) = rf {
                        collect_block(rdoc, &format!("{label}.return{ri}"));
                    }
                }
            }
        } else if let Some(doc) = session.entity_doc(eid) {
            collect_block(&doc, &label);
        }
    }

    let tree = session.sources.tree(file);
    for raw_id in 0..tree.len() {
        let node = NodeId::new(raw_id as i32);
        if matches!(
            tree.kind(node),
            K::Field | K::CtField | K::UsingField | K::Variant
        ) && let Some(doc) = session.member_doc(file, node)
        {
            collect_block(&doc, "member");
        }
    }

    out
}

/// Rewrites `expr // => expected` lines (outside string literals) into
/// `__doctest_assert((expr) == (expected))`.
pub fn rewrite_inline_assertions(code: &str) -> String {
    let mut out = String::with_capacity(code.len() + 64);
    for (i, line) in code.lines().enumerate() {
        if i > 0 {
            out.push('\n');
        }
        if let Some((lhs, rhs)) = split_inline_assertion(line) {
            let indent_len = line.bytes().take_while(|&b| matches!(b, b' ' | b'\t')).count();
            let indent = &line[..indent_len];
            out.push_str(indent);
            out.push_str("__doctest_assert(");
            out.push_str(lhs.trim());
            out.push_str(" == ");
            out.push_str(rhs.trim());
            out.push(')');
        } else {
            out.push_str(line);
        }
    }
    out
}

/// Splits `lhs // => rhs` when `// =>` occurs outside string literals and both sides are non-empty.
fn split_inline_assertion(line: &str) -> Option<(&str, &str)> {
    let bytes = line.as_bytes();
    let mut i = 0usize;
    let mut in_str = false;
    while i + 1 < bytes.len() {
        if in_str {
            if bytes[i] == b'\\' {
                i += 2;
                continue;
            }
            if bytes[i] == b'"' {
                in_str = false;
            }
            i += 1;
            continue;
        }
        match bytes[i] {
            b'"' => {
                in_str = true;
                i += 1;
            }
            b'/' if bytes[i + 1] == b'/' => {
                let comment = line[i + 2..].trim_start();
                if let Some(expected) = comment.strip_prefix("=>") {
                    let lhs = line[..i].trim();
                    let rhs = expected.trim();
                    if !lhs.is_empty() && !rhs.is_empty() {
                        return Some((lhs, rhs));
                    }
                }
                return None;
            }
            _ => i += 1,
        }
    }
    None
}

/// Synthesizes a standalone Dark source module for a doctest:
/// - auto-imports `std.core.base` and the documented module;
/// - provides `__doctest_assert` (and a fallback `assert` if not defined);
/// - hoists top-level declarations (`use`, `::`, `extend`, `@attr`) and wraps bare statements in
///   `main :: fn() { ... }` unless the snippet already defines `main`.
pub fn synthesize_doctest_source(doctest: &Doctest, module_defines_assert: bool) -> String {
    let transformed = rewrite_inline_assertions(&doctest.code);
    let defines_main = transformed.lines().any(|l| {
        let t = l.trim_start();
        t.starts_with("main ::") || t.starts_with("main::")
    });
    let snippet_defines_assert = transformed.lines().any(|l| {
        let t = l.trim_start();
        // or imports the library's own, which takes a message
        t.starts_with("assert ::") || t.starts_with("assert::") || t.starts_with("use std.core.assert")
    });

    let mut out = String::new();
    out.push_str("use std.core.base\n");
    if doctest.module_path != "std.core.base" && !doctest.module_path.is_empty() {
        out.push_str("use ");
        out.push_str(&doctest.module_path);
        out.push('\n');
    }
    out.push_str("__doctest_assert :: fn(cond: bool) = #ir(%c = cond) { cf.assert %c, \"doctest assertion failed\" }\n");
    if !module_defines_assert && !snippet_defines_assert {
        out.push_str("assert :: fn(cond: bool) { __doctest_assert(cond) }\n");
    }

    if defines_main {
        out.push_str(&transformed);
        out.push('\n');
        return out;
    }

    // Partition top-level declarations (`use`, `extend`, `::`, stacked `@attr`) from body statements,
    // keeping multi-line brace-delimited declarations together.
    let mut top_level = Vec::new();
    let mut body = Vec::new();
    let mut pending_attrs: Vec<&str> = Vec::new();
    let mut brace_depth = 0i32;
    let mut in_top_decl = false;
    // after a top-level declaration's line: its `where`, clauses or body may be on the next ones
    let mut after_decl = false;

    for line in transformed.lines() {
        let trimmed = line.trim();
        if in_top_decl {
            top_level.push(line);
            brace_depth += brace_delta(line);
            if brace_depth <= 0 {
                in_top_decl = false;
                brace_depth = 0;
            }
            continue;
        }
        if after_decl && ["where ", "pre ", "post ", "{", "= "].iter().any(|w| trimmed.starts_with(w)) {
            top_level.push(line);
            let delta = brace_delta(line);
            if delta > 0 {
                in_top_decl = true;
                brace_depth = delta;
                after_decl = false;
            }
            continue;
        }
        after_decl = false;
        if brace_depth == 0 && (trimmed.starts_with('@') || trimmed.starts_with("#[")) {
            pending_attrs.push(line);
            continue;
        }
        let is_decl = brace_depth == 0 && is_top_level_decl_line(trimmed);
        if is_decl {
            top_level.append(&mut pending_attrs);
            top_level.push(line);
            let delta = brace_delta(line);
            if delta > 0 {
                in_top_decl = true;
                brace_depth = delta;
            } else {
                after_decl = true;
            }
        } else {
            if !pending_attrs.is_empty() {
                body.append(&mut pending_attrs);
            }
            body.push(line);
            brace_depth = (brace_depth + brace_delta(line)).max(0);
        }
    }
    if !pending_attrs.is_empty() {
        body.append(&mut pending_attrs);
    }

    for line in top_level {
        out.push_str(line);
        out.push('\n');
    }
    out.push_str("main :: fn() {\n");
    for line in body {
        out.push_str("    ");
        out.push_str(line);
        out.push('\n');
    }
    out.push_str("}\n");
    out
}

fn is_top_level_decl_line(trimmed: &str) -> bool {
    if trimmed.starts_with("use ")
        || trimmed.starts_with("use.syntax ")
        || trimmed.starts_with("extend ")
    {
        return true;
    }
    // Check for `name :: ...` before any `{`, `(`, `=`, or `//`.
    let bytes = trimmed.as_bytes();
    let mut i = 0usize;
    while i + 1 < bytes.len() {
        match bytes[i] {
            b':' if bytes[i + 1] == b':' => return i > 0,
            b'{' | b'(' | b'=' | b'"' => return false,
            b'/' if bytes[i + 1] == b'/' => return false,
            _ => i += 1,
        }
    }
    false
}

fn brace_delta(line: &str) -> i32 {
    let mut delta = 0i32;
    let bytes = line.as_bytes();
    let mut i = 0usize;
    let mut in_str = false;
    while i < bytes.len() {
        if in_str {
            if bytes[i] == b'\\' {
                i += 2;
                continue;
            }
            if bytes[i] == b'"' {
                in_str = false;
            }
            i += 1;
            continue;
        }
        match bytes[i] {
            b'"' => in_str = true,
            b'/' if bytes.get(i + 1) == Some(&b'/') => break,
            b'{' => delta += 1,
            b'}' => delta -= 1,
            _ => {}
        }
        i += 1;
    }
    delta
}

/// Runs all doctests collected from the given package source files `(package_name, [(file_name, source)])`
/// against the bundled `core` library.
pub fn run_doctests(
    packages: &[(&str, &[(&str, &str)])],
    options: &DoctestOptions,
) -> DoctestSummary {
    // 1. Parse and declare the workspace once to collect every doctest.
    let capture = StringConsumer::new();
    let mut scan_fe = build_frontend_with_core(capture.clone(), packages);
    let mut target_files = Vec::new();
    for (pkg_name, files) in packages {
        if let Some(pid) = scan_fe.session.sources.package_named(pkg_name) {
            for (fname, _) in *files {
                let mod_name = fname
                    .strip_suffix(".dk")
                    .unwrap_or(fname)
                    .replace(['/', '\\'], ".");
                if let Some(fid) = scan_fe.session.sources.module(pid, &mod_name) {
                    target_files.push(fid);
                }
            }
        }
    }
    let keys: Vec<_> = target_files
        .iter()
        .map(|&f| scan_fe.key(UnitId::File(f), FileStage::Imported))
        .collect();
    let _ = scan_fe.run(&keys);

    let mut all_tests = Vec::new();
    for &fid in &target_files {
        all_tests.extend(collect_file_doctests(&scan_fe.session, fid));
    }
    let assert_id = scan_fe.session.stores.identifiers().intern("assert");

    let mut summary = DoctestSummary::default();
    for dt in all_tests {
        if let Some(ref flt) = options.filter
            && !dt.name.contains(flt.as_str())
        {
            continue;
        }
        if dt.modifiers.contains(&FenceModifier::Ignore) {
            summary.ignored += 1;
            summary.results.push(DoctestResult {
                name: dt.name,
                status: DoctestStatus::Ignored,
                isolated_subprocess: false,
            });
            continue;
        }

        let module_defines_assert = scan_fe
            .session
            .sources
            .get(dt.file)
            .scope
            .get()
            .is_some_and(|sc| !sc.get(assert_id).is_empty());

        let result = execute_single_doctest(packages, &dt, module_defines_assert, options);
        match result.status {
            DoctestStatus::Passed => summary.passed += 1,
            DoctestStatus::Ignored => summary.ignored += 1,
            DoctestStatus::Failed(_) => summary.failed += 1,
        }
        summary.results.push(result);
    }
    summary
}

fn build_frontend_with_core(
    consumer: Arc<StringConsumer>,
    packages: &[(&str, &[(&str, &str)])],
) -> Frontend {
    let consumer_dyn: Arc<dyn Consumer> = consumer;
    let mut fe = Frontend::new(consumer_dyn);
    // a doctest is run, so what it compiles may call C
    fe.allow_project_code();
    let std_pkg = fe.add_package("std");
    fe.set_workspace(Workspace::core(std_pkg));
    let core_dir = std::path::Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/src/stdlib/std/core"));
    let _ = fe.add_dir_under(std_pkg, "core", core_dir);

    for (pkg_name, files) in packages {
        let pid = fe
            .session
            .sources
            .package_named(pkg_name)
            .unwrap_or_else(|| fe.add_package(pkg_name));
        for (fname, src) in *files {
            let mod_name = fname
                .strip_suffix(".dk")
                .unwrap_or(fname)
                .replace(['/', '\\'], ".");
            if *pkg_name == "std" && fe.session.sources.module(pid, &mod_name).is_some() {
                continue;
            }
            fe.add_file(pid, fname, *src);
        }
    }
    fe
}

fn execute_single_doctest(
    packages: &[(&str, &[(&str, &str)])],
    dt: &Doctest,
    module_defines_assert: bool,
    options: &DoctestOptions,
) -> DoctestResult {
    let synthesized = synthesize_doctest_source(dt, module_defines_assert);
    let capture = StringConsumer::new();
    let mut fe = build_frontend_with_core(capture.clone(), packages);
    let dt_pkg = fe.add_package("__doctest");
    let dt_file = fe.add_file(dt_pkg, "doctest.dk", synthesized.clone());

    let import_key = fe.key(UnitId::File(dt_file), FileStage::Imported);
    let outcome = fe.run(&[import_key]);

    let expect_error = dt.modifiers.iter().find_map(|m| match m {
        FenceModifier::Error(code) => Some(code.clone()),
        _ => None,
    });
    let check_only = dt.modifiers.contains(&FenceModifier::Check);

    // Find `main` in the doctest file and typecheck its body.
    let main_entity = (0..fe.session.entities.len())
        .map(|i| EntityId::new(i as i32))
        .find(|&e| {
            let entity = fe.session.entities.get(e);
            entity.file == dt_file
                && matches!(entity.kind, EntityKind::Function(_))
                && entity
                    .name
                    .is_some_and(|n| fe.session.stores.identifiers().get(n) == "main")
        });

    if let Some(main) = main_entity {
        let body_key = fe.key(UnitId::Entity(main), EntityStage::Body);
        let _ = fe.run(&[body_key]);
    }
    let check_report = capture.take();
    let compile_failed = !matches!(outcome, Outcome::Done)
        || !check_report.is_empty()
        || main_entity.is_none();

    if let Some(expected_code) = expect_error {
        if !compile_failed {
            return DoctestResult {
                name: dt.name.clone(),
                status: DoctestStatus::Failed(
                    "expected compilation error, but doctest compiled cleanly".to_owned(),
                ),
                isolated_subprocess: false,
            };
        }
        if let Some(code) = expected_code
            && !check_report.contains(&code)
        {
            return DoctestResult {
                name: dt.name.clone(),
                status: DoctestStatus::Failed(format!(
                    "expected error code `{code}`, got:\n{check_report}"
                )),
                isolated_subprocess: false,
            };
        }
        return DoctestResult {
            name: dt.name.clone(),
            status: DoctestStatus::Passed,
            isolated_subprocess: false,
        };
    }

    if compile_failed {
        return DoctestResult {
            name: dt.name.clone(),
            status: DoctestStatus::Failed(format!(
                "doctest failed to compile:\n{check_report}\n--- synthesized ---\n{synthesized}"
            )),
            isolated_subprocess: false,
        };
    }

    if check_only {
        return DoctestResult {
            name: dt.name.clone(),
            status: DoctestStatus::Passed,
            isolated_subprocess: false,
        };
    }

    let main = main_entity.expect("checked above");
    let lowered = match lower(&mut fe, &[main]) {
        Ok(p) => p,
        Err(e) => {
            let rep = capture.take();
            return DoctestResult {
                name: dt.name.clone(),
                status: DoctestStatus::Failed(format!("lowering failed: {e}\n{rep}")),
                isolated_subprocess: false,
            };
        }
    };
    let lower_rep = capture.take();
    if !lower_rep.is_empty() {
        return DoctestResult {
            name: dt.name.clone(),
            status: DoctestStatus::Failed(format!("lowering reported errors:\n{lower_rep}")),
            isolated_subprocess: false,
        };
    }

    let main_sym = lowered.roots[0].1.clone();
    let built = lowered.built;
    let use_subprocess = isolate::needs_subprocess_module(&built.ctx, &built.module);

    let (outcome_kind, ran_subprocess) = if use_subprocess
        && let Some(exe) = options.worker_exe.as_deref()
    {
        match isolate::run_isolated(exe, &built.text(), &main_sym, &[], Some(options.timeout)) {
            Ok(run) => (run.outcome, true),
            Err(e) => (IsolatedOutcome::Error(e), true),
        }
    } else {
        let vm = Vm::new();
        vm.set_leak_report(false);
        if let Err(e) = vm.add_built(&built) {
            return DoctestResult {
                name: dt.name.clone(),
                status: DoctestStatus::Failed(format!("VM load failed: {e}")),
                isolated_subprocess: false,
            };
        }
        let iso = match vm.call_isolated(&main_sym, &[]) {
            CallOutcome::Return(v) => IsolatedOutcome::Return(v),
            CallOutcome::Exit(code) => IsolatedOutcome::Exit(code),
            CallOutcome::Abort => IsolatedOutcome::Abort,
            CallOutcome::Error(msg) => IsolatedOutcome::Error(msg),
        };
        vm.reclaim(dark_lang_dil::vm::VmCheckpoint::default());
        (iso, false)
    };

    let status = evaluate_runtime_outcome(&dt.modifiers, outcome_kind);
    DoctestResult {
        name: dt.name.clone(),
        status,
        isolated_subprocess: ran_subprocess,
    }
}

fn evaluate_runtime_outcome(
    modifiers: &[FenceModifier],
    outcome: IsolatedOutcome,
) -> DoctestStatus {
    if let Some(expected_msg) = modifiers.iter().find_map(|m| match m {
        FenceModifier::Panic(msg) => Some(msg.as_deref()),
        _ => None,
    }) {
        return match outcome {
            IsolatedOutcome::Error(err) => {
                if let Some(sub) = expected_msg
                    && !err.contains(sub)
                {
                    DoctestStatus::Failed(format!(
                        "expected panic containing `{sub}`, got:\n{err}"
                    ))
                } else {
                    DoctestStatus::Passed
                }
            }
            other => DoctestStatus::Failed(format!("expected panic, got {other:?}")),
        };
    }

    if let Some(expected_code) = modifiers.iter().find_map(|m| match m {
        FenceModifier::Exit(code) => Some(*code),
        _ => None,
    }) {
        return match outcome {
            IsolatedOutcome::Exit(code) if code == expected_code => DoctestStatus::Passed,
            other => DoctestStatus::Failed(format!(
                "expected exit({expected_code}), got {other:?}"
            )),
        };
    }

    if modifiers.contains(&FenceModifier::Abort) {
        return match outcome {
            IsolatedOutcome::Abort => DoctestStatus::Passed,
            other => DoctestStatus::Failed(format!("expected abort, got {other:?}")),
        };
    }

    match outcome {
        IsolatedOutcome::Return(_) => DoctestStatus::Passed,
        IsolatedOutcome::Exit(code) => {
            DoctestStatus::Failed(format!("doctest exited unexpectedly with code {code}"))
        }
        IsolatedOutcome::Abort => {
            DoctestStatus::Failed("doctest aborted unexpectedly".to_owned())
        }
        IsolatedOutcome::Signal(sig) => {
            DoctestStatus::Failed(format!("doctest terminated by signal {sig}"))
        }
        IsolatedOutcome::Timeout => DoctestStatus::Failed("doctest timed out".to_owned()),
        IsolatedOutcome::Error(err) => DoctestStatus::Failed(format!("doctest failed:\n{err}")),
    }
}
