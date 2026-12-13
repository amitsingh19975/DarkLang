//! `dark build` and `dark run`: what `build.dk` asks for is built, and without one the folder's `main.dk`.

use std::path::{Path, PathBuf};
use std::process::Command;

fn project(name: &str, files: &[(&str, &str)]) -> PathBuf {
    let root = std::env::temp_dir().join(format!("dark-build-{name}-{}", std::process::id()));
    std::fs::remove_dir_all(&root).ok();
    for (path, text) in files {
        let path = root.join(path);
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(path, text).unwrap();
    }
    root
}

fn dark(root: &Path, args: &[&str]) -> String {
    let out = Command::new(env!("CARGO_BIN_EXE_dark")).args(args).current_dir(root).output().unwrap();
    String::from_utf8_lossy(&out.stdout).into_owned() + &String::from_utf8_lossy(&out.stderr)
}

const BUILD: &str = r#"
use std.build.{ Workspace }

build :: fn(w: inout Workspace) {
    w.package("app", path = "src")
    w.executable("server", entry = "server.dk")
    w.executable("migrate", entry = "migrate.dk")
    w.define("VERSION", "1.0")
    w.defaultRun("server")
}
"#;

const SERVER: &str = r#"
use std.io.{ println }
use std.core.compiler.{ define }
use .util.greet.{ hello }

main :: fn(args: []str) {
    println(f"{hello()} {define(str, "VERSION").unwrapOr("?")} with {args.len()} args")
}
"#;

#[test]
fn a_build_file_names_the_executables_and_what_they_are_given() {
    let root = project(
        "named",
        &[
            ("build.dk", BUILD),
            ("src/server.dk", SERVER),
            ("src/util/greet.dk", "hello :: fn() -> str = \"hello\"\n"),
            ("src/migrate.dk", "use std.io.{ println }\nmain :: fn() { println(\"migrating\") }\n"),
        ],
    );
    let said = dark(&root, &["run", "--", "--port", "80"]);
    assert!(said.contains("hello 1.0 with 3 args"), "{said}");
    assert!(dark(&root, &["run", "migrate"]).contains("migrating"));
    let said = dark(&root, &["run", "nope"]);
    assert!(said.contains("there is no executable `nope`: server, migrate"), "{said}");
    let said = dark(&root, &["build"]);
    assert!(!said.contains("error"), "{said}");
    let folder = std::fs::read_dir(root.join("build")).unwrap().filter_map(Result::ok).find(|e| e.file_name() != ".runner");
    let folder = folder.expect("a folder for the target").path().join("debug");
    assert!(folder.join("server").is_file() && folder.join("migrate").is_file());
    std::fs::remove_dir_all(&root).ok();
}

#[test]
fn a_folder_with_main_needs_no_build_file_and_a_file_needs_no_folder() {
    let root = project("plain", &[("main.dk", "use std.io.{ println }\nmain :: fn() { println(\"plain project\") }\n")]);
    assert!(dark(&root, &["run"]).contains("plain project"));
    assert!(dark(&root, &["run", "main.dk"]).contains("plain project"));
    std::fs::remove_file(root.join("main.dk")).unwrap();
    let said = dark(&root, &["run"]);
    assert!(said.contains("there is no `main.dk`"), "{said}");
    std::fs::remove_dir_all(&root).ok();
}

/// A `build.dk` with its own `main` is the whole build program: the toolchain's is not run, and it calls `dark` itself.
#[test]
fn a_build_file_with_main_is_the_whole_build() {
    let own = r#"
use std.build.{ Artifact, compileArtifact, runBinary }
use std.io.{ println }

main :: fn(args: []str) {
    println(f"my build: {args[1]}")
    art := Artifact.executable("hi", entry = "hi.dk")
    if compileArtifact(art, "build/hi") {
        println("built")
        _ = runBinary("build/hi")
    }
}
"#;
    let root = project("own", &[("build.dk", own), ("hi.dk", "use std.io.{ println }\nmain :: fn() { println(\"hi\") }\n")]);
    let said = dark(&root, &["run"]);
    assert!(said.contains("my build: run\nbuilt\nhi\n"), "{said}");
    std::fs::remove_dir_all(&root).ok();
}

/// Typed `CompileOptions`, `LlvmConfig`, `FastMathSpec`, and `LinkOptions` work end-to-end in `build.dk`.
#[test]
fn typed_llvm_and_linker_options_in_build_dk() {
    let build = r#"
use std.build.{ Workspace, FastMathSpec, LlvmConfig, LinkOptions }

build :: fn(w: inout Workspace) {
    w.package("typed", path = "src")
    w.setOptions(.{
        mode = .release,
        fastMath = FastMathSpec.fast(),
        backend = .llvm(.{
            lto = .thin,
            framePointer = .nonLeaf,
            inlineThreshold = .some(300),
            functionSections = true,
        }),
        link = .{
            linker = .system,
            gcSections = true,
        },
    })
    _ = w.addExecutable(.{ name = "app", entry = "main.dk" })
    w.defineInt("ANSWER", 42)
}
"#;
    let main = r#"
use std.io.{ println }
use std.build.{ define, info }

main :: fn() {
    ans := define(str, "ANSWER").unwrapOr("?")
    println(f"answer={ans} release={info().isRelease()} nnan={info().fastMath.noNans}")
}
"#;
    let root = project("typed_opts", &[("build.dk", build), ("src/main.dk", main)]);
    let said = dark(&root, &["run"]);
    assert!(said.contains("answer=42 release=true nnan=true"), "{said}");
    std::fs::remove_dir_all(&root).ok();
}

/// Positional `.dk` entry files (including nested paths) and `-o`/`--output` select the entry and output binary path.
#[test]
fn input_and_output_file_options_work_in_build_and_run() {
    let root = project(
        "io_opts",
        &[
            ("custom.dk", "use std.io.{ println }\nmain :: fn() { println(\"custom io ok\") }\n"),
            ("src/sub.dk", "use std.io.{ println }\nmain :: fn() { println(\"nested entry ok\") }\n"),
        ],
    );
    let built = dark(&root, &["build", "custom.dk", "-o", "dist/my_bin"]);
    assert!(!built.contains("error"), "{built}");
    assert!(root.join("dist/my_bin").is_file(), "expected output binary at dist/my_bin");
    let ran = dark(&root, &["run", "custom.dk", "--output", "dist/my_run_bin"]);
    assert!(ran.contains("custom io ok"), "{ran}");
    assert!(root.join("dist/my_run_bin").is_file(), "expected output binary at dist/my_run_bin");
    let nested = dark(&root, &["run", "src/sub.dk"]);
    assert!(nested.contains("nested entry ok"), "{nested}");
    std::fs::remove_dir_all(&root).ok();
}

/// A project's `build.dk` can compose `std.build.default(&w)` and add its own overrides without repeating package setup.
#[test]
fn build_dk_composes_std_build_default() {
    let build = r#"
b :: use std.build

build :: fn(w: inout b.Workspace) {
    b.default(&w)
    w.define("TAG", "composed")
}
"#;
    let main = r#"
use std.io.{ println }
use std.build.{ define }

main :: fn() {
    println(f"tag={define(str, "TAG").unwrapOr("?")}")
}
"#;
    let root = project("compose_default", &[("build.dk", build), ("src/main.dk", main)]);
    let said = dark(&root, &["run"]);
    assert!(said.contains("tag=composed"), "{said}");
    std::fs::remove_dir_all(&root).ok();
}

/// `dark check`, `dark doc`, `dark --help`, and `dark dil --help` route cleanly through the thin CLI.
#[test]
fn dark_check_doc_help_and_dil_routing() {
    let root = project(
        "check_doc",
        &[(
            "main.dk",
            "/// Adds one to `x`.\naddOne :: fn(x: i64) -> i64 = x + 1\nmain :: fn() -> i64 = addOne(41)\n",
        )],
    );
    let help = dark(&root, &["--help"]);
    assert!(help.contains("build [TARGET]") && help.contains("dil <file.dil>"), "{help}");

    let dil_help = dark(&root, &["dil", "--help"]);
    assert!(dil_help.contains("--pipeline"), "{dil_help}");

    let checked = dark(&root, &["check"]);
    assert!(!checked.contains("error"), "{checked}");

    let doc_checked = dark(&root, &["doc", "--check-docs"]);
    assert!(!doc_checked.contains("error"), "{doc_checked}");

    let doc_out = dark(&root, &["doc", "--doc-out", "docs_out", "--doc-format", "markdown"]);
    assert!(!doc_out.contains("error"), "{doc_out}");
    assert!(root.join("docs_out").is_dir(), "expected generated docs in docs_out");

    std::fs::remove_dir_all(&root).ok();
}

/// `dark test`: `#[test]`, `#[test(slow = true)]`, `#[test(ignore = "...")]`, `#[test(panics = "...")]`,
/// Result-returning tests, `--skip-slow`, filter, and per-test process isolation.
#[test]
fn dark_test_stage1_end_to_end() {
    let main = r#"
use std.testing.{ test, assert, panic }

add :: fn(a: i64, b: i64) -> i64 = a + b

#[test]
addsTwo :: fn() {
    assert(add(1, 1) == 2)
    assert(add(1, 1) != 3)
}

#[test]
resultOk :: fn() -> () ! i32 {
    return .ok(())
}

#[test(slow = true)]
slowCheck :: fn() {
    assert(add(20, 22) == 42)
}

#[test(ignore = "wip")]
skippedOne :: fn() {
    panic("should not run")
}

#[test(panics = "assertion failed")]
expectedPanic :: fn() {
    assert(1 == 2)
}

main :: fn() {}
"#;
    let root = project("test_stage1", &[("main.dk", main)]);

    // Full run: 4 pass, 0 fail, 1 skipped
    let all = dark(&root, &["test"]);
    assert!(all.contains("✓ addsTwo"), "{all}");
    assert!(all.contains("resultOk") && all.contains("slowCheck") && all.contains("expectedPanic"), "{all}");
    assert!(all.contains("○ skippedOne"), "{all}");
    assert!(all.contains("4 passed") && all.contains("1 skipped"), "{all}");

    // `--skip-slow`: skips `slowCheck` too -> 3 passed, 2 skipped
    let fast = dark(&root, &["test", "--skip-slow"]);
    assert!(fast.contains("3 passed") && fast.contains("2 skipped"), "{fast}");

    // Substring filter: `dark test adds` runs only `addsTwo`
    let filtered = dark(&root, &["test", "adds"]);
    assert!(filtered.contains("1 passed") && filtered.contains("(1 total)"), "{filtered}");

    std::fs::remove_dir_all(&root).ok();
}

/// `@extern` with no library names a symbol whatever links or hosts the program provides, here the C library's.
#[test]
fn an_external_function_needs_no_library_named() {
    let main = "use std.io.{ println }\n@extern(name = \"abs\", cc = .c)\nmagnitude :: fn(x: i32) -> i32\nmain :: fn() { println(f\"{unsafe { magnitude(-7) }}\") }\n";
    let root = project("extern", &[("main.dk", main)]);
    let lib = concat!(env!("CARGO_MANIFEST_DIR"), "/../frontend/src/stdlib");
    for mode in ["--no-jit", "--jit-eager"] {
        let said = dark(&root, &["main.dk", "--lib-dir", lib, "--run", "main", mode]);
        assert!(said.starts_with("7\n"), "{mode}: {said}");
    }
    assert!(dark(&root, &["run"]).contains("7\n"), "the native executable");
    std::fs::remove_dir_all(&root).ok();
}

/// Bidirectional in-process intercept: `build.dk` uses the public `std.core.compiler.Job` API
/// directly to subscribe to `.declared`, receive the held declaration over `job.nextEvent`,
/// inject a missing function via `job.reply(.add(...))`, and run the resulting binary.
#[test]
fn bidirectional_declared_intercept_injects_code() {
    let build_dk = r#"
use std.build.{ Artifact, startCompile, runBinary, fail }

main :: fn(args: []str) -> i32 {
    app := Artifact.executable("intercepted", "main.dk")
    job := startCompile(app, "build/intercepted", subscribe = [.declared])
    injected := false
    while true {
        match job.nextEvent(200) {
            .declared((_, name)) => {
                if name == "main" && !injected {
                    injected = true
                    job.reply(.add("generatedAnswer :: fn() -> i64 = 42"))
                } else {
                    job.reply(.keep)
                }
            },
            .done(rc) => {
                if rc != 0 {
                    fail("intercepted compile failed")
                    return rc
                }
                break
            },
            _ => {},
        }
    }
    return runBinary("build/intercepted")
}
"#;
    let main_dk = r#"
use std.io.{ println }

main :: fn() {
    println(f"answer={generatedAnswer()}")
}
"#;
    let root = project("intercept", &[("build.dk", build_dk), ("main.dk", main_dk)]);
    let said = dark(&root, &["build"]);
    assert!(said.contains("answer=42"), "expected injected function output, got:\n{said}");
    std::fs::remove_dir_all(&root).ok();
}

/// Composable stateful `Dyn(Plugin)` plugins: selective built-in plugins (`b.plugin.build`, `b.plugin.run`),
/// a stateful structural custom command plugin (`GreetPlugin.{ prefix = "..." }`), and a stateful
/// mutating AST event-hook plugin (`CodegenPlugin.{ targetFn = "main" }`) stored as `Dyn(Plugin)`.
#[test]
fn plugins_compose_commands_and_event_hooks() {
    let build_dk = r#"
b :: use std.build
cli :: use std.cli
use std.io.{ println }

GreetFlags :: struct {
    who: str = "world",
}

// Stateful structural plugin (no `: b.Plugin` required; defaults to `mutatesAst = false`).
GreetPlugin :: struct {
    prefix: str = "hello from plugin",
}
extend GreetPlugin {
    command :: fn(in self) -> ?str = .some("greet")
    about   :: fn(in self) -> str = "Custom plugin greeting"
    run     :: fn(in self, w: inout b.Workspace, ctx: b.CommandContext) -> i32 {
        flags := cli.parse(GreetFlags, ctx.args, .{ name = "dark greet" }) ?? { |e| return cli.report(e) }
        println(f"{self.prefix}, {flags.who}! mutating={w.hasMutatingPlugin}")
        return 0
    }
}

// Stateful mutating AST plugin stored in `w.plugins: Vec(Dyn(Plugin))`.
CodegenPlugin :: struct {
    targetFn: str,
}
extend CodegenPlugin: b.Plugin {
    mutatesAst :: fn(in self) -> bool = true
    events     :: fn(in self) -> []b.EventKind = [.declared]
    onEvent    :: fn(in self, job: b.Job, ev: b.Event) -> b.Change {
        match ev {
            .declared((_, name)) if name == self.targetFn => return .add("pluginMagic :: fn() -> i64 = 777"),
            _ => return .keep,
        }
    }
}

build :: fn(w: inout b.Workspace) {
    b.defaultPackages(&w)
    w.plugin(b.plugin.build)
    w.plugin(b.plugin.run)
    w.plugin(GreetPlugin.{ prefix = "hi from dyn plugin" })
    w.plugin(CodegenPlugin.{ targetFn = "main" })
}
"#;
    let main_dk = r#"
use std.io.{ println }

main :: fn() {
    println(f"magic={pluginMagic()}")
}
"#;
    let root = project("plugins", &[("build.dk", build_dk), ("main.dk", main_dk)]);

    // 1. Stateful custom structural command plugin with its own std.cli flags.
    let greeted = dark(&root, &["greet", "--who", "Dark"]);
    assert!(
        greeted.contains("hi from dyn plugin, Dark! mutating=true"),
        "expected custom greet plugin output, got:\n{greeted}"
    );

    // 1b. `dark --help` inside a project with `build.dk` lists registered plugins (including `greet`) and omits unregistered ones (`doc`).
    let help = dark(&root, &["--help"]);
    assert!(
        help.contains("greet") && help.contains("Custom plugin greeting") && !help.contains("  doc "),
        "expected dynamic workspace help listing `greet` without `doc`, got:\n{help}"
    );

    // 2. Unregistered built-in plugin (`doc`) is rejected cleanly.
    let no_doc = dark(&root, &["doc"]);
    assert!(
        no_doc.contains("unknown command `doc`"),
        "expected unknown command for disabled doc plugin, got:\n{no_doc}"
    );

    // 3. Mutating AST event hook plugin injects `pluginMagic()` during `dark run`.
    let ran = dark(&root, &["run"]);
    assert!(
        ran.contains("magic=777"),
        "expected plugin-injected function output during `dark run`, got:\n{ran}"
    );

    std::fs::remove_dir_all(&root).ok();
}

/// `w.addPrelude`, `w.removePrelude`, `w.addModule`, and `w.addFile` configure preludes and manual sources.
#[test]
fn workspace_preludes_add_file_and_add_module() {
    let build_dk = r#"
b :: use std.build

build :: fn(w: inout b.Workspace) {
    w.package(path = ".", entry = "main.dk")
    w.addModule("shared")
    w.addFile("extra/util.dk", module = "util")
    w.addPrelude("shared.prelude")
    w.plugin(b.plugin.build)
    w.plugin(b.plugin.run)
    w.plugin(b.plugin.check)
}
"#;
    let shared_prelude = r#"
MAGIC_PRELUDE :: 42
"#;
    let shared_math = r#"
triple :: fn(x: i64) -> i64 = x * 3
"#;
    let extra_util = r#"
bump :: fn(x: i64) -> i64 = x + 1
"#;
    let main_dk = r#"
use std.io.{ println }
use .shared.math.{ triple }
use .util.{ bump }

main :: fn() {
    println(f"res={bump(triple(MAGIC_PRELUDE))}")
}
"#;
    let root = project(
        "preludes_and_sources",
        &[
            ("build.dk", build_dk),
            ("shared/prelude.dk", shared_prelude),
            ("shared/math.dk", shared_math),
            ("extra/util.dk", extra_util),
            ("main.dk", main_dk),
        ],
    );
    let ran = dark(&root, &["run"]);
    assert!(ran.contains("res=127"), "expected custom prelude + addModule + addFile output, got:\n{ran}");

    // Removing `std.prelude` makes `Vec` unavailable without an explicit `use`.
    let no_std_prelude_build = r#"
b :: use std.build

build :: fn(w: inout b.Workspace) {
    w.package(path = ".", entry = "main.dk")
    w.removePrelude("std.prelude")
    w.plugin(b.plugin.check)
}
"#;
    let uses_vec = r#"
main :: fn() {
    v := Vec(i64).new()
    _ = v
}
"#;
    let root2 = project(
        "remove_std_prelude",
        &[("build.dk", no_std_prelude_build), ("main.dk", uses_vec)],
    );
    let checked = dark(&root2, &["check"]);
    assert!(
        checked.contains("no Vec here") || checked.contains("Vec is not declared"),
        "expected Vec to be unavailable after removePrelude(\"std.prelude\"), got:\n{checked}"
    );

    // Removing the auto-added `std` library makes `std.io` unavailable while `std.core` stays available.
    let no_std_build = r#"
b :: use std.build

build :: fn(w: inout b.Workspace) {
    w.package(path = ".", entry = "main.dk")
    w.removeStd()
    w.plugin(b.plugin.check)
}
"#;
    let uses_std_io = r#"
use std.io.{ println }
main :: fn() { println("nope") }
"#;
    let root3 = project(
        "remove_std_lib",
        &[("build.dk", no_std_build), ("main.dk", uses_std_io)],
    );
    let checked_no_std = dark(&root3, &["check"]);
    assert!(
        checked_no_std.contains("error") && (checked_no_std.contains("io") || checked_no_std.contains("println")),
        "expected std.io to be unavailable after w.removeStd(), got:\n{checked_no_std}"
    );

    // `w.removeLibc()` sets `compiler.info().linkLibc == false`.
    let no_libc_build = r#"
b :: use std.build

build :: fn(w: inout b.Workspace) {
    w.package(path = ".", entry = "main.dk")
    w.removeLibc()
    w.plugin(b.plugin.check)
}
"#;
    let checks_libc = r#"
compiler :: use std.core.compiler
#if compiler.info().linkLibc {
    BAD :: unknown_ident_when_libc_on
}
main :: fn() {}
"#;
    let root4 = project(
        "remove_libc",
        &[("build.dk", no_libc_build), ("main.dk", checks_libc)],
    );
    let checked_no_libc = dark(&root4, &["check"]);
    assert!(
        !checked_no_libc.contains("error"),
        "expected compiler.info().linkLibc == false after w.removeLibc(), got:\n{checked_no_libc}"
    );

    std::fs::remove_dir_all(&root).ok();
    std::fs::remove_dir_all(&root2).ok();
    std::fs::remove_dir_all(&root3).ok();
    std::fs::remove_dir_all(&root4).ok();
}
