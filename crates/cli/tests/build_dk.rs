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
    // each project has its own global cache directory: a test is cold whatever earlier runs on the machine cached
    let out = Command::new(env!("CARGO_BIN_EXE_dark"))
        .args(args)
        .current_dir(root)
        .env("DARK_CACHE_DIR", root.join(".dark-cache"))
        .output()
        .unwrap();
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
    assert!(all.contains("✓ PASS   addsTwo"), "{all}");
    assert!(all.contains("resultOk") && all.contains("slowCheck") && all.contains("expectedPanic"), "{all}");
    assert!(all.contains("○ SKIP   skippedOne"), "{all}");
    assert!(all.contains("4 passed") && all.contains("1 skipped"), "{all}");

    // `--skip-slow`: skips `slowCheck` too -> 3 passed, 2 skipped
    let fast = dark(&root, &["test", "--skip-slow"]);
    assert!(fast.contains("3 passed") && fast.contains("2 skipped"), "{fast}");

    // Substring filter: `dark test adds` runs only `addsTwo`
    let filtered = dark(&root, &["test", "adds"]);
    assert!(filtered.contains("1 passed") && filtered.contains("  1 total"), "{filtered}");

    std::fs::remove_dir_all(&root).ok();
}

/// `@import` with no library names a symbol whatever links or hosts the program provides, here the C library's.
#[test]
fn an_external_function_needs_no_library_named() {
    let main = "use std.io.{ println }\n@import(name = \"abs\", cc = .c)\nmagnitude :: fn(x: i32) -> i32\nmain :: fn() { println(f\"{unsafe { magnitude(-7) }}\") }\n";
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

    // Removing the auto-added `std` package makes `std.io` unavailable (bare build).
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

/// Stage 1: `w.dependency(name, .path(dir))` loads external local-path packages for `run`, `check`, and `test`,
/// with root overrides replacing earlier declarations of the same package name.
#[test]
fn local_path_dependencies_compile_run_and_test() {
    let base = std::env::temp_dir().join(format!("dark-deps-stage1-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&base);
    let lib_v1 = base.join("mathlib_v1");
    let lib_v2 = base.join("mathlib_v2");
    let app = base.join("app");
    std::fs::create_dir_all(lib_v1.join("src")).unwrap();
    std::fs::create_dir_all(lib_v2.join("src")).unwrap();
    std::fs::create_dir_all(&app).unwrap();

    std::fs::write(
        lib_v1.join("src/lib.dk"),
        "double :: fn(x: i64) -> i64 = x * 2\n",
    )
    .unwrap();
    std::fs::write(
        lib_v1.join("src/vec2.dk"),
        "Vec2 :: struct { x: i64, y: i64 }\nextend Vec2 { sum :: fn(self) -> i64 = self.x + self.y }\n",
    )
    .unwrap();
    // v2 overrides double to add 100 so we can verify root override takes effect.
    std::fs::write(
        lib_v2.join("src/lib.dk"),
        "double :: fn(x: i64) -> i64 = x * 2 + 100\n",
    )
    .unwrap();
    std::fs::write(
        lib_v2.join("src/vec2.dk"),
        "Vec2 :: struct { x: i64, y: i64 }\nextend Vec2 { sum :: fn(self) -> i64 = self.x + self.y }\n",
    )
    .unwrap();

    let build_dk = r#"
b :: use std.build

build :: fn(w: inout b.Workspace) {
    w.package(path = ".", entry = "main.dk")
    _ = w.dependency("mathlib", .path("../mathlib_v1"))
    // Root override replaces v1 with v2:
    _ = w.dependency("mathlib", .path("../mathlib_v2"))
    w.plugin(b.plugin.build)
    w.plugin(b.plugin.run)
    w.plugin(b.plugin.check)
    w.plugin(b.plugin.test)
}
"#;
    let main_dk = r#"
use std.io.{ println }
use std.testing.{ test, assert }
use mathlib.{ double }
use mathlib.vec2.{ Vec2 }

main :: fn() {
    v := Vec2.{ x = 3, y = 4 }
    println(f"dep={double(v.sum())}")
}

#[test]
depWorksInTest :: fn() {
    v := Vec2.{ x = 1, y = 2 }
    assert(double(v.sum()) == 106)
}
"#;
    std::fs::write(app.join("build.dk"), build_dk).unwrap();
    std::fs::write(app.join("main.dk"), main_dk).unwrap();

    let ran = dark(&app, &["run"]);
    assert!(ran.contains("dep=114"), "expected overridden mathlib_v2 output, got:\n{ran}");

    let checked = dark(&app, &["check"]);
    assert!(!checked.contains("error"), "expected clean check with path dep, got:\n{checked}");

    let tested = dark(&app, &["test"]);
    assert!(
        tested.contains("1 passed") && tested.contains("depWorksInTest"),
        "expected test using path dep to pass, got:\n{tested}"
    );

    let _ = std::fs::remove_dir_all(&base);
}

/// Stage 2: `pkg.dk` static `dependencies` (transitive), `setup(p: inout Package)` (`addDir`, `addSource`, `define`),
/// and dependency cycle detection.
#[test]
fn pkg_dk_setup_transitive_deps_and_cycle_detection() {
    let base = std::env::temp_dir().join(format!("dark-pkg-stage2-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&base);
    let core_math = base.join("core_math");
    let geom = base.join("geom");
    let app = base.join("app");
    std::fs::create_dir_all(core_math.join("src")).unwrap();
    std::fs::create_dir_all(geom.join("custom")).unwrap();
    std::fs::create_dir_all(&app).unwrap();

    // Transitive leaf package `core_math` (no pkg.dk)
    std::fs::write(core_math.join("src/lib.dk"), "mul :: fn(a: i64, b: i64) -> i64 = a * b\n").unwrap();

    // Middle package `geom` with `pkg.dk` exporting a prelude (`p.addPrelude("gen")`),
    // querying `b.info().permissions.native`, and declaring a transitive dep.
    let geom_pkg_dk = r#"
b :: use std.build

setup :: fn(p: inout b.Package) {
    p.dependency("core_math", .path("../core_math"))
    p.addDir("custom")
    p.addSource("gen", "GEN_BONUS :: 7\n")
    p.addPrelude("gen")
    if b.info().permissions.native {
        p.define("GEOM_READY", "native")
    } else {
        p.define("GEOM_READY", "pure")
    }
}
"#;
    std::fs::write(geom.join("pkg.dk"), geom_pkg_dk).unwrap();
    std::fs::write(
        geom.join("custom/lib.dk"),
        "use core_math.{ mul }\narea :: fn(w: i64, h: i64) -> i64 = mul(w, h)\n",
    )
    .unwrap();

    // Root `app` depends on `geom` and explicitly grants `.native`
    let app_build_dk = r#"
b :: use std.build

build :: fn(w: inout b.Workspace) {
    w.package(path = ".", entry = "main.dk")
    _ = w.dependency("geom", .path("../geom"), permissions = [.native])
    w.plugin(b.plugin.build)
    w.plugin(b.plugin.run)
    w.plugin(b.plugin.check)
}
"#;
    // Notice `GEN_BONUS` is available automatically via `geom`'s `p.addPrelude("gen")` with no `use geom.gen`!
    let app_main_dk = r#"
use std.io.{ println }
compiler :: use std.core.compiler
use geom.{ area }

main :: fn() {
    ready := compiler.define(str, "GEOM_READY") ?? "no"
    println(f"area={area(6, 7) + GEN_BONUS} ready={ready}")
}
"#;
    std::fs::write(app.join("build.dk"), app_build_dk).unwrap();
    std::fs::write(app.join("main.dk"), app_main_dk).unwrap();

    let ran = dark(&app, &["run"]);
    assert!(
        ran.contains("area=49 ready=native"),
        "expected pkg.dk setup + granted permission output, got:\n{ran}"
    );

    // Calling `p.link(...)` without `.native` granted by root `build.dk` is refused.
    let unauth_lib = base.join("unauth_lib");
    let unauth_app = base.join("unauth_app");
    std::fs::create_dir_all(&unauth_lib).unwrap();
    std::fs::create_dir_all(&unauth_app).unwrap();
    std::fs::write(
        unauth_lib.join("pkg.dk"),
        "b :: use std.build\nsetup :: fn(p: inout b.Package) { p.link(\"z\") }\n",
    )
    .unwrap();
    std::fs::write(unauth_lib.join("lib.dk"), "x :: 1\n").unwrap();
    std::fs::write(
        unauth_app.join("build.dk"),
        "b :: use std.build\nbuild :: fn(w: inout b.Workspace) {\n    w.package(path = \".\", entry = \"main.dk\")\n    _ = w.dependency(\"unauth_lib\", .path(\"../unauth_lib\"), permissions = [])\n    w.plugin(b.plugin.check)\n}\n",
    )
    .unwrap();
    std::fs::write(unauth_app.join("main.dk"), "main :: fn() {}\n").unwrap();

    let denied = dark(&unauth_app, &["check"]);
    assert!(
        denied.contains("without `.native` permission"),
        "expected missing .native permission rejection, got:\n{denied}"
    );

    // Cycle detection: cyc_a -> cyc_b -> cyc_a
    let cyc_a = base.join("cyc_a");
    let cyc_b = base.join("cyc_b");
    let cyc_app = base.join("cyc_app");
    std::fs::create_dir_all(&cyc_a).unwrap();
    std::fs::create_dir_all(&cyc_b).unwrap();
    std::fs::create_dir_all(&cyc_app).unwrap();
    std::fs::write(
        cyc_a.join("pkg.dk"),
        "b :: use std.build\nsetup :: fn(p: inout b.Package) { p.dependency(\"cyc_b\", .path(\"../cyc_b\")) }\n",
    )
    .unwrap();
    std::fs::write(
        cyc_b.join("pkg.dk"),
        "b :: use std.build\nsetup :: fn(p: inout b.Package) { p.dependency(\"cyc_a\", .path(\"../cyc_a\")) }\n",
    )
    .unwrap();
    std::fs::write(
        cyc_app.join("build.dk"),
        "b :: use std.build\nbuild :: fn(w: inout b.Workspace) {\n    w.package(path = \".\", entry = \"main.dk\")\n    _ = w.dependency(\"cyc_a\", .path(\"../cyc_a\"))\n    w.plugin(b.plugin.check)\n}\n",
    )
    .unwrap();
    std::fs::write(cyc_app.join("main.dk"), "main :: fn() {}\n").unwrap();

    let cyc_out = dark(&cyc_app, &["check"]);
    assert!(
        cyc_out.contains("dependency cycle: cyc_a -> cyc_b -> cyc_a"),
        "expected dependency cycle diagnostic, got:\n{cyc_out}"
    );

    let _ = std::fs::remove_dir_all(&base);
}

/// Stage 3: git dependency fetching into cache, `dark.lock` pinning (ignores moved branch until `dark update`),
/// and `dark update` refreshing the lockfile.
#[test]
fn git_dependency_fetch_lock_pin_and_update() {
    let base = std::env::temp_dir().join(format!("dark-git-stage3-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&base);
    let repo = base.join("greeter_repo");
    let cache = base.join("cache");
    let app = base.join("app");
    std::fs::create_dir_all(repo.join("src")).unwrap();
    std::fs::create_dir_all(&cache).unwrap();
    std::fs::create_dir_all(&app).unwrap();

    let git = |args: &[&str]| {
        let out = Command::new("git")
            .args(args)
            .current_dir(&repo)
            .env("GIT_AUTHOR_NAME", "Dark Test")
            .env("GIT_AUTHOR_EMAIL", "test@dark.local")
            .env("GIT_COMMITTER_NAME", "Dark Test")
            .env("GIT_COMMITTER_EMAIL", "test@dark.local")
            .output()
            .expect("git command");
        assert!(
            out.status.success(),
            "git {:?} failed: {}",
            args,
            String::from_utf8_lossy(&out.stderr)
        );
    };

    git(&["init", "-b", "main"]);
    std::fs::write(repo.join("src/lib.dk"), "GREET :: \"v1\"\n").unwrap();
    git(&["add", "."]);
    git(&["commit", "-m", "v1"]);

    let repo_url = repo.to_string_lossy().replace('\\', "/");
    let build_dk = format!(
        r#"
b :: use std.build

build :: fn(w: inout b.Workspace) {{
    w.package(path = ".", entry = "main.dk")
    _ = w.dependency("greeter", .git(.{{ url = "{repo_url}", branch = .some("main") }}))
    w.plugin(b.plugin.build)
    w.plugin(b.plugin.run)
}}
"#
    );
    let main_dk = r#"
use std.io.{ println }
use greeter.{ GREET }

main :: fn() {
    println(f"GREET={GREET}")
}
"#;
    std::fs::write(app.join("build.dk"), build_dk).unwrap();
    std::fs::write(app.join("main.dk"), main_dk).unwrap();

    let dark_cached = |args: &[&str]| -> String {
        let out = Command::new(env!("CARGO_BIN_EXE_dark"))
            .args(args)
            .current_dir(&app)
            .env("DARK_CACHE_DIR", &cache)
            .output()
            .unwrap();
        format!(
            "{}{}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        )
    };

    // 1. First run fetches v1 and creates `dark.lock`.
    let r1 = dark_cached(&["run"]);
    assert!(r1.contains("GREET=v1"), "expected v1 output, got:\n{r1}");
    let lock1 = std::fs::read_to_string(app.join("dark.lock")).expect("dark.lock created");
    assert!(lock1.contains("name = \"greeter\"") && lock1.contains("ref = \"branch:main\""), "{lock1}");

    // 2. Push v2 to the repo — next `dark run` MUST stay pinned to v1!
    std::fs::write(repo.join("src/lib.dk"), "GREET :: \"v2\"\n").unwrap();
    git(&["add", "."]);
    git(&["commit", "-m", "v2"]);

    let r2 = dark_cached(&["run"]);
    assert!(r2.contains("GREET=v1"), "expected lockfile to keep pinning v1, got:\n{r2}");

    // 3. `dark update` refreshes `dark.lock` to v2, and next `dark run` prints v2.
    let upd = dark_cached(&["update"]);
    assert!(!upd.contains("error"), "expected clean `dark update`, got:\n{upd}");
    let lock2 = std::fs::read_to_string(app.join("dark.lock")).expect("dark.lock updated");
    assert_ne!(lock1, lock2, "expected dark.lock commit/hash to change after `dark update`");

    let r3 = dark_cached(&["run"]);
    assert!(r3.contains("GREET=v2"), "expected v2 output after `dark update`, got:\n{r3}");

    let _ = std::fs::remove_dir_all(&base);
}

#[test]
fn c_library_builds_archives_wires_use_c_and_enforces_permissions() {
    let base = std::env::temp_dir().join(format!("dark_clib_test_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&base);
    let cvec = base.join("cvec");
    let app = base.join("app");
    std::fs::create_dir_all(cvec.join("vendor")).unwrap();
    std::fs::create_dir_all(cvec.join("src")).unwrap();
    std::fs::create_dir_all(&app).unwrap();

    // C library header + source using a macro define passed via CLibConfig.defines.
    std::fs::write(
        cvec.join("vendor/cvec.h"),
        "int cvec_dot(int ax, int ay, int bx, int by);\n",
    )
    .unwrap();
    std::fs::write(
        cvec.join("vendor/cvec.c"),
        r#"
#include "cvec.h"
#ifndef CVEC_SCALE
#define CVEC_SCALE 1
#endif
int cvec_dot(int ax, int ay, int bx, int by) {
    return (ax * bx + ay * by) * CVEC_SCALE;
}
"#,
    )
    .unwrap();

    // Library pkg.dk compiles vendor/*.c with -DCVEC_SCALE=10 and registers vendor/ as include dir.
    std::fs::write(
        cvec.join("pkg.dk"),
        r#"
b :: use std.build

setup :: fn(p: inout b.Package) {
    p.cLibrary(.{
        name = "cvec",
        sources = ["vendor/*.c"],
        include = ["vendor"],
        defines = ["CVEC_SCALE=10"],
    })
}
"#,
    )
    .unwrap();

    // Library Dark code imports cvec.h by bare header name via `use @c("cvec.h")` (no path needed!).
    std::fs::write(
        cvec.join("src/lib.dk"),
        r#"
c :: use @c("cvec.h")

scaledDot :: fn(ax: i32, ay: i32, bx: i32, by: i32) -> i32 {
    return unsafe { c.cvec_dot(ax, ay, bx, by) }
}
"#,
    )
    .unwrap();

    // App main.dk + test calling cvec.scaledDot.
    std::fs::write(
        app.join("main.dk"),
        r#"
use std.io.{ println }
use std.testing.{ test, assert }
use cvec.{ scaledDot }

main :: fn() {
    println(f"DOT={scaledDot(2i32, 3i32, 4i32, 5i32)}")
}

#[test]
cvecDotWorks :: fn() {
    assert(scaledDot(2i32, 3i32, 4i32, 5i32) == 230i32)
}
"#,
    )
    .unwrap();

    // 1. Omitting `permissions` enables all capabilities by default -> `dark run` and `dark test` succeed.
    std::fs::write(
        app.join("build.dk"),
        r#"
b :: use std.build

build :: fn(w: inout b.Workspace) {
    w.package(path = ".", entry = "main.dk")
    _ = w.dependency("cvec", .path("../cvec"))
    w.plugin(b.plugin.build)
    w.plugin(b.plugin.run)
    w.plugin(b.plugin.test)
}
"#,
    )
    .unwrap();

    let run_out = dark(&app, &["run"]);
    assert!(
        run_out.contains("DOT=230"),
        "expected `DOT=230` from compiled C library, got:\n{run_out}"
    );
    assert!(
        app.join("build/c/libcvec.a").is_file(),
        "expected static archive `build/c/libcvec.a` to be created"
    );

    let test_out = dark(&app, &["test"]);
    assert!(
        test_out.contains("1 passed") && test_out.contains("0 failed"),
        "expected `dark test` to pass with C library, got:\n{test_out}"
    );

    // 2. Passing `permissions = []` denies all permissions -> `p.cLibrary(...)` must be rejected.
    std::fs::write(
        app.join("build.dk"),
        r#"
b :: use std.build

build :: fn(w: inout b.Workspace) {
    w.package(path = ".", entry = "main.dk")
    _ = w.dependency("cvec", .path("../cvec"), permissions = [])
    w.plugin(b.plugin.build)
    w.plugin(b.plugin.run)
}
"#,
    )
    .unwrap();
    let denied_native = dark(&app, &["build"]);
    assert!(
        denied_native.contains("without `.native` permission"),
        "expected `.native` permission denial, got:\n{denied_native}"
    );

    // 3. Passing raw `flags` with only `.native` (no `.rawFlags`) must be rejected.
    std::fs::write(
        cvec.join("pkg.dk"),
        r#"
b :: use std.build

setup :: fn(p: inout b.Package) {
    p.cLibrary(.{
        name = "cvec",
        sources = ["vendor/*.c"],
        include = ["vendor"],
        defines = ["CVEC_SCALE=10"],
        flags = ["-Wall"],
    })
}
"#,
    )
    .unwrap();
    std::fs::write(
        app.join("build.dk"),
        r#"
b :: use std.build

build :: fn(w: inout b.Workspace) {
    w.package(path = ".", entry = "main.dk")
    _ = w.dependency("cvec", .path("../cvec"), permissions = [.native])
    w.plugin(b.plugin.build)
}
"#,
    )
    .unwrap();
    let denied_raw = dark(&app, &["build"]);
    assert!(
        denied_raw.contains("without `.rawFlags` permission"),
        "expected `.rawFlags` permission denial, got:\n{denied_raw}"
    );

    let _ = std::fs::remove_dir_all(&base);
}

#[test]
fn build_cache_reuses_unchanged_artifacts_and_invalidates_on_edit() {
    let dir = std::env::temp_dir().join(format!("dark_cache_test_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();

    std::fs::write(
        dir.join("main.dk"),
        r#"
use std.io.{ println }
use std.testing.{ test, assert }

main :: fn() {
    println("CACHE=v1")
}

#[test]
cacheSmoke :: fn() {
    assert(1 + 1 == 2)
}
"#,
    )
    .unwrap();

    // 1. Cold `dark run` populates Level 2 (`build/.runner/build.dilb`, the binary DIL; `build.dil` text only when it cannot be encoded) and Level 1 (`build/.cache/*.hash`).
    let r1 = dark(&dir, &["run"]);
    assert!(r1.contains("CACHE=v1"), "expected v1 output, got:\n{r1}");
    assert!(
        dir.join("build/.runner/build.dilb").is_file() || dir.join("build/.runner/build.dil").is_file(),
        "expected Level 2 runner DIL cache to be written"
    );
    let bin_name = dir.file_name().unwrap().to_str().unwrap().to_owned();
    let find_file = |root: &std::path::Path, target_name: &str| -> std::path::PathBuf {
        let mut stack = vec![root.to_path_buf()];
        while let Some(cur) = stack.pop() {
            if let Ok(rd) = std::fs::read_dir(&cur) {
                for ent in rd.flatten() {
                    let p = ent.path();
                    if p.is_dir() {
                        stack.push(p);
                    } else if p.file_name().and_then(|n| n.to_str()) == Some(target_name) {
                        return p;
                    }
                }
            }
        }
        panic!("could not find `{target_name}` under {}", root.display());
    };
    let bin_path = find_file(&dir.join("build"), &bin_name);
    let mt1 = std::fs::metadata(&bin_path).unwrap().modified().unwrap();

    // 2. Warm `dark run` hits both caches: binary mtime MUST stay identical.
    std::thread::sleep(std::time::Duration::from_millis(50));
    let r2 = dark(&dir, &["run"]);
    assert!(r2.contains("CACHE=v1"), "expected cached v1 output, got:\n{r2}");
    let mt2 = std::fs::metadata(&bin_path).unwrap().modified().unwrap();
    assert_eq!(mt1, mt2, "expected warm `dark run` to reuse cached binary without relinking");

    // 3. `--no-cache` bypasses cache and rebuilds the binary.
    std::thread::sleep(std::time::Duration::from_millis(50));
    let r3 = dark(&dir, &["run", "--no-cache"]);
    assert!(r3.contains("CACHE=v1"), "expected --no-cache v1 output, got:\n{r3}");
    let mt3 = std::fs::metadata(&bin_path).unwrap().modified().unwrap();
    assert_ne!(mt2, mt3, "expected `--no-cache` to force a rebuild");

    // 4. Editing `main.dk` invalidates the Level 1 artifact cache and produces v2.
    std::fs::write(
        dir.join("main.dk"),
        r#"
use std.io.{ println }
use std.testing.{ test, assert }

main :: fn() {
    println("CACHE=v2")
}

#[test]
cacheSmoke :: fn() {
    assert(1 + 1 == 2)
}
"#,
    )
    .unwrap();
    let r4 = dark(&dir, &["run"]);
    assert!(r4.contains("CACHE=v2"), "expected rebuilt v2 output after edit, got:\n{r4}");

    // 5. `dark test` caches test binary + metadata and reuses it on repeat run.
    let t1 = dark(&dir, &["test"]);
    assert!(t1.contains("1 passed"), "expected first `dark test` to pass, got:\n{t1}");
    let test_bin = find_file(&dir.join("build"), &format!("{bin_name}_tests"));
    let tmt1 = std::fs::metadata(&test_bin).unwrap().modified().unwrap();
    std::thread::sleep(std::time::Duration::from_millis(50));
    let t2 = dark(&dir, &["test"]);
    assert!(t2.contains("1 passed"), "expected cached `dark test` to pass, got:\n{t2}");
    let tmt2 = std::fs::metadata(&test_bin).unwrap().modified().unwrap();
    assert_eq!(tmt1, tmt2, "expected warm `dark test` to reuse cached test binary");

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn cross_compile_c_library_namespaces_archives_per_target() {
    let dir = std::env::temp_dir().join(format!("dark_cross_clib_test_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(dir.join("native")).unwrap();

    std::fs::write(dir.join("native/add.h"), "int c_add(int a, int b);\n").unwrap();
    std::fs::write(
        dir.join("native/add.c"),
        "#include \"add.h\"\nint c_add(int a, int b) { return a + b; }\n",
    )
    .unwrap();
    std::fs::write(
        dir.join("main.dk"),
        r#"
use std.io.{ println }
c :: use @c("add.h")

main :: fn() {
    println(f"SUM={unsafe { c.c_add(20i32, 22i32) }}")
}
"#,
    )
    .unwrap();
    std::fs::write(
        dir.join("build.dk"),
        r#"
b :: use std.build

build :: fn(w: inout b.Workspace) {
    w.package(path = ".", entry = "main.dk")
    w.cLibrary(.{
        name = "add",
        sources = ["native/*.c"],
        include = ["native"],
    })
    w.plugin(b.plugin.build)
    w.plugin(b.plugin.run)
}
"#,
    )
    .unwrap();

    // 1. Host build puts archive in `build/c/libadd.a`.
    let host_run = dark(&dir, &["run"]);
    assert!(host_run.contains("SUM=42"), "expected host run SUM=42, got:\n{host_run}");
    assert!(dir.join("build/c/libadd.a").is_file(), "expected host archive build/c/libadd.a");

    // 2. Cross-arch build on macOS puts archive in `build/c/<triple>/libadd.a` and links cleanly.
    if cfg!(target_os = "macos") {
        let cross_triple = if cfg!(target_arch = "aarch64") {
            "x86_64-apple-darwin"
        } else {
            "aarch64-apple-darwin"
        };
        let cross_build = dark(&dir, &["build", "--target", cross_triple]);
        assert!(
            !cross_build.contains("error:"),
            "expected cross build for `{cross_triple}` to succeed, got:\n{cross_build}"
        );
        let cross_archive = dir.join("build/c").join(cross_triple).join("libadd.a");
        assert!(
            cross_archive.is_file(),
            "expected target-namespaced archive {}",
            cross_archive.display()
        );
    }

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn cpp_std_and_swift_library_build_and_link() {
    let dir = std::env::temp_dir().join(format!("dark_cpp_swift_test_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(dir.join("cpp")).unwrap();
    std::fs::create_dir_all(dir.join("swift")).unwrap();

    std::fs::write(
        dir.join("cpp/cppmath.h"),
        "#ifdef __cplusplus\nextern \"C\" {\n#endif\nint cpp_mul(int a, int b);\n#ifdef __cplusplus\n}\n#endif\n",
    )
    .unwrap();
    std::fs::write(
        dir.join("cpp/cppmath.cpp"),
        r#"
#include "cppmath.h"
consteval int base_bias() { return 2; }
extern "C" int cpp_mul(int a, int b) { return a * b + base_bias(); }
"#,
    )
    .unwrap();

    if cfg!(target_os = "macos") {
        std::fs::write(
            dir.join("swift/SwiftAdd.swift"),
            r#"
@_cdecl("swift_triple")
public func swiftTriple(_ x: Int32) -> Int32 {
    return x * 3
}
"#,
        )
        .unwrap();
        std::fs::write(
            dir.join("main.dk"),
            r#"
use std.io.{ println }
cppm :: use @c("cppmath.h")

@import(name = "swift_triple", cc = .c)
swiftTriple :: fn(x: i32) -> i32

main :: fn() {
    a := unsafe { cppm.cpp_mul(6i32, 7i32) }
    b := unsafe { swiftTriple(10i32) }
    println(f"CPP={a} SWIFT={b}")
}
"#,
        )
        .unwrap();
        std::fs::write(
            dir.join("build.dk"),
            r#"
b :: use std.build

build :: fn(w: inout b.Workspace) {
    w.package(path = ".", entry = "main.dk")
    w.cLibrary(.{
        name = "cppmath",
        sources = ["cpp/*.cpp"],
        include = ["cpp"],
        cpp = true,
        std = .some("c++20"),
    })
    w.swiftLibrary(.{
        name = "SwiftAdd",
        sources = ["swift/*.swift"],
    })
    w.plugin(b.plugin.build)
    w.plugin(b.plugin.run)
}
"#,
        )
        .unwrap();
    } else {
        std::fs::write(
            dir.join("main.dk"),
            r#"
use std.io.{ println }
cppm :: use @c("cppmath.h")

main :: fn() {
    a := unsafe { cppm.cpp_mul(6i32, 7i32) }
    println(f"CPP={a}")
}
"#,
        )
        .unwrap();
        std::fs::write(
            dir.join("build.dk"),
            r#"
b :: use std.build

build :: fn(w: inout b.Workspace) {
    w.package(path = ".", entry = "main.dk")
    w.cLibrary(.{
        name = "cppmath",
        sources = ["cpp/*.cpp"],
        include = ["cpp"],
        cpp = true,
        std = .some("c++20"),
    })
    w.plugin(b.plugin.build)
    w.plugin(b.plugin.run)
}
"#,
        )
        .unwrap();
    }

    let out = dark(&dir, &["run"]);
    if cfg!(target_os = "macos") {
        assert!(out.contains("CPP=44 SWIFT=30"), "expected CPP=44 SWIFT=30, got:\n{out}");
        assert!(dir.join("build/swift/SwiftAdd/libSwiftAdd.a").is_file());
        assert!(dir.join("build/swift/SwiftAdd/SwiftAdd-Swift.h").is_file());
    } else {
        assert!(out.contains("CPP=44"), "expected CPP=44, got:\n{out}");
    }

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn registry_semver_diamond_resolution_lock_and_update() {
    let base = std::env::temp_dir().join(format!("dark_reg_test_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&base);
    let reg = base.join("registry");
    let app = base.join("app");
    let pkg_a = base.join("pkg_a");
    let pkg_b = base.join("pkg_b");
    std::fs::create_dir_all(reg.join("index")).unwrap();
    std::fs::create_dir_all(reg.join("pkgs/core-1.0.0")).unwrap();
    std::fs::create_dir_all(reg.join("pkgs/core-1.2.0")).unwrap();
    std::fs::create_dir_all(reg.join("pkgs/core-1.4.0")).unwrap();
    std::fs::create_dir_all(reg.join("pkgs/core-1.5.0")).unwrap();
    std::fs::create_dir_all(reg.join("pkgs/core-2.0.0")).unwrap();
    std::fs::create_dir_all(&app).unwrap();
    std::fs::create_dir_all(&pkg_a).unwrap();
    std::fs::create_dir_all(&pkg_b).unwrap();

    for ver in ["1.0.0", "1.2.0", "1.4.0", "1.5.0", "2.0.0"] {
        std::fs::write(
            reg.join(format!("pkgs/core-{ver}/lib.dk")),
            format!("CORE_VER :: \"{ver}\"\n"),
        )
        .unwrap();
    }

    // Initially publish 1.0.0, 1.2.0, 1.5.0, 2.0.0 (NOT 1.4.0 yet).
    std::fs::write(
        reg.join("index/core.index"),
        "1.0.0 path pkgs/core-1.0.0\n\
         1.2.0 path pkgs/core-1.2.0\n\
         1.5.0 path pkgs/core-1.5.0\n\
         2.0.0 path pkgs/core-2.0.0\n",
    )
    .unwrap();

    // Diamond: pkg_a wants `^1.2`, pkg_b wants `>=1.0, <1.5` -> highest compatible is `1.2.0`!
    std::fs::write(
        pkg_a.join("pkg.dk"),
        "b :: use std.build\nsetup :: fn(p: inout b.Package) { p.dependency(\"core\", .version(\"^1.2\")) }\n",
    )
    .unwrap();
    std::fs::write(pkg_a.join("lib.dk"), "use core.{ CORE_VER }\nA_VER :: CORE_VER\n").unwrap();

    std::fs::write(
        pkg_b.join("pkg.dk"),
        "b :: use std.build\nsetup :: fn(p: inout b.Package) { p.dependency(\"core\", .version(\">=1.0, <1.5\")) }\n",
    )
    .unwrap();
    std::fs::write(pkg_b.join("lib.dk"), "use core.{ CORE_VER }\nB_VER :: CORE_VER\n").unwrap();

    let reg_str = reg.to_string_lossy().replace('\\', "/");
    std::fs::write(
        app.join("build.dk"),
        format!(
            r#"
b :: use std.build

build :: fn(w: inout b.Workspace) {{
    w.package(path = ".", entry = "main.dk")
    w.setRegistry("{reg_str}")
    _ = w.dependency("pkg_a", .path("../pkg_a"))
    _ = w.dependency("pkg_b", .path("../pkg_b"))
    w.plugin(b.plugin.build)
    w.plugin(b.plugin.run)
}}
"#
        ),
    )
    .unwrap();
    std::fs::write(
        app.join("main.dk"),
        r#"
use std.io.{ println }
use std.semver.{ Version, VersionReq }
use pkg_a.{ A_VER }
use pkg_b.{ B_VER }

@borrows(x)
optCheck :: fn(x: str) -> Option(str) {
    res: Option(str) = if !x.isEmpty() {
        if x == "bad" {
            return .none
        }
        .some(x)
    } else {
        .none
    }
    return res
}

main :: fn() {
    ok := if Version.parse(A_VER) is .ok(v) && VersionReq.parse("^1.2") is .ok(req) {
        req.matches(v) && optCheck(A_VER).isSome() && Option.some(A_VER).isSome()
    } else {
        false
    }
    println(f"A={A_VER} B={B_VER} MATCH={ok}")
}
"#,
    )
    .unwrap();

    // 1. First run resolves diamond to 1.2.0 and writes `dark.lock`.
    let r1 = dark(&app, &["run"]);
    assert!(
        r1.contains("A=1.2.0 B=1.2.0 MATCH=true"),
        "expected diamond resolution to 1.2.0 + std.semver check, got:\n{r1}"
    );
    let lock1 = std::fs::read_to_string(app.join("dark.lock")).expect("dark.lock created");
    assert!(lock1.contains("ref = \"version:1.2.0\""), "expected 1.2.0 pinned in dark.lock:\n{lock1}");

    // 2. Publish 1.4.0 -> next `dark run` stays pinned at 1.2.0!
    std::fs::write(
        reg.join("index/core.index"),
        "1.0.0 path pkgs/core-1.0.0\n\
         1.2.0 path pkgs/core-1.2.0\n\
         1.4.0 path pkgs/core-1.4.0\n\
         1.5.0 path pkgs/core-1.5.0\n\
         2.0.0 path pkgs/core-2.0.0\n",
    )
    .unwrap();
    let r2 = dark(&app, &["run"]);
    assert!(
        r2.contains("A=1.2.0 B=1.2.0 MATCH=true"),
        "expected lockfile to keep pinning 1.2.0, got:\n{r2}"
    );

    // 3. `dark update` refreshes `dark.lock` to 1.4.0, and next `dark run` prints 1.4.0.
    let upd = dark(&app, &["update"]);
    assert!(!upd.contains("error"), "expected clean `dark update`, got:\n{upd}");
    let lock2 = std::fs::read_to_string(app.join("dark.lock")).expect("dark.lock updated");
    assert!(lock2.contains("ref = \"version:1.4.0\""), "expected 1.4.0 in dark.lock:\n{lock2}");
    let r3 = dark(&app, &["run"]);
    assert!(
        r3.contains("A=1.4.0 B=1.4.0 MATCH=true"),
        "expected upgraded 1.4.0 output after `dark update`, got:\n{r3}"
    );

    // 4. Incompatible diamond (`^1.2` vs `^2.0`) fails cleanly.
    std::fs::write(
        pkg_b.join("pkg.dk"),
        "b :: use std.build\nsetup :: fn(p: inout b.Package) { p.dependency(\"core\", .version(\"^2.0\")) }\n",
    )
    .unwrap();
    let conflict = dark(&app, &["build"]);
    assert!(
        conflict.contains("satisfies all constraints"),
        "expected semver incompatibility diagnostic, got:\n{conflict}"
    );

    let _ = std::fs::remove_dir_all(&base);
}

#[test]
fn package_add_syntax_parses_first_and_blocks_before_dependents() {
    let base = std::env::temp_dir().join(format!("dark_add_syntax_test_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&base);
    let dsl = base.join("dsl");
    let app = base.join("app");
    std::fs::create_dir_all(&dsl).unwrap();
    std::fs::create_dir_all(&app).unwrap();

    // Package `dsl` registers `syntax.dk` via `p.addSyntax("syntax.dk")` so it parses FIRST and blocking.
    std::fs::write(
        dsl.join("pkg.dk"),
        r#"
b :: use std.build

setup :: fn(p: inout b.Package) {
    p.addSyntax("syntax.dk", prelude = true)
    p.addDir(".")
}
"#,
    )
    .unwrap();
    std::fs::write(
        dsl.join("syntax.dk"),
        r#"
builtin :: use @compiler(builtin)
when :: fn.syntax(when, c: .expr, then: .block) -> stmt {
    builtin.node.if(c, then)
}
unless :: fn.syntax(unless, c: .expr, body: .block) -> stmt {
    return #code {
        if !(#insert(c)) {
            #insert(body)
        }
    }
}
"#,
    )
    .unwrap();
    // Both `dsl/lib.dk` and `app/main.dk` use `when` and `unless` WITHOUT any manual `use.syntax`!
    std::fs::write(
        dsl.join("lib.dk"),
        r#"
choose :: fn(active: bool) -> i64 {
    res: i64 = 10
    when active {
        res = 42
    }
    unless active {
        res = 99
    }
    return res
}
"#,
    )
    .unwrap();
    std::fs::write(
        app.join("build.dk"),
        r#"
b :: use std.build

build :: fn(w: inout b.Workspace) {
    w.package(path = ".", entry = "main.dk")
    _ = w.dependency("dsl", .path("../dsl"))
    w.plugin(b.plugin.build)
    w.plugin(b.plugin.run)
}
"#,
    )
    .unwrap();
    std::fs::write(
        app.join("main.dk"),
        r#"
use std.io.{ println }
use dsl.{ choose }

main :: fn() {
    x := choose(true)
    y := choose(false)
    unless x != 42 {
        println(f"WHEN={x} UNLESS={y}")
    }
}
"#,
    )
    .unwrap();

    let out = dark(&app, &["run"]);
    assert!(
        out.contains("WHEN=42 UNLESS=99"),
        "expected `WHEN=42 UNLESS=99` using syntax forms from p.addSyntax(prelude = true), got:\n{out}"
    );

    let _ = std::fs::remove_dir_all(&base);
}

#[test]
fn package_options_typed_struct_and_validation() {
    let base = std::env::temp_dir().join(format!("dark_pkg_opts_test_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&base);
    let cfglib = base.join("cfglib");
    let app = base.join("app");
    std::fs::create_dir_all(&cfglib).unwrap();
    std::fs::create_dir_all(&app).unwrap();

    // Library declares a typed `Options` struct with defaults and conditionally mounts
    // different modules / defines based on options passed from `build.dk`.
    std::fs::write(
        cfglib.join("pkg.dk"),
        r#"
b :: use std.build

Options :: struct {
    core:  bool = false,
    tag:   str  = "default",
    level: i64  = 1,
}

setup :: fn(p: inout b.Package, opts: Options) {
    p.define("CFGLIB_TAG", opts.tag)
    if opts.core {
        p.define("CFGLIB_MODE", "core")
    } else {
        p.define("CFGLIB_MODE", "full")
    }
    if opts.level == 7 {
        p.define("CFGLIB_LEVEL", "seven")
    } else {
        p.define("CFGLIB_LEVEL", "other")
    }
    p.addDir(".")
}
"#,
    )
    .unwrap();
    std::fs::write(
        cfglib.join("lib.dk"),
        r#"
use std.core.compiler.{ define }

summary :: fn() -> str {
    return define(str, "CFGLIB_TAG").unwrapOr("?")
}
mode :: fn() -> str {
    return define(str, "CFGLIB_MODE").unwrapOr("?")
}
level :: fn() -> str {
    return define(str, "CFGLIB_LEVEL").unwrapOr("?")
}
"#,
    )
    .unwrap();

    // 1. Valid options via `options = [b.opt(...), ...]`
    std::fs::write(
        app.join("build.dk"),
        r#"
b :: use std.build

build :: fn(w: inout b.Workspace) {
    w.package(path = ".", entry = "main.dk")
    _ = w.dependency("cfglib", .path("../cfglib"), options = [
        b.opt("core", true),
        b.opt("tag", "test"),
        b.opt("level", 7),
    ])
    w.plugin(b.plugin.build)
    w.plugin(b.plugin.run)
    w.plugin(b.plugin.check)
}
"#,
    )
    .unwrap();
    std::fs::write(
        app.join("main.dk"),
        r#"
use std.io.{ println }
use cfglib.{ summary, mode, level }

main :: fn() {
    println(f"TAG={summary()} MODE={mode()} LEVEL={level()}")
}
"#,
    )
    .unwrap();

    let out = dark(&app, &["run"]);
    assert!(
        out.contains("TAG=test MODE=core LEVEL=seven"),
        "expected typed pkg.dk Options to configure cfglib, got:\n{out}"
    );

    // 2. Concrete struct via `w.dependencyWith(...)` + omitted fields falling back to defaults
    std::fs::write(
        app.join("build.dk"),
        r#"
b :: use std.build

CfgOpts :: struct {
    tag: str,
}

build :: fn(w: inout b.Workspace) {
    w.package(path = ".", entry = "main.dk")
    _ = w.dependencyWith("cfglib", .path("../cfglib"), CfgOpts, .{ tag = "struct-val" })
    w.plugin(b.plugin.build)
    w.plugin(b.plugin.run)
}
"#,
    )
    .unwrap();
    let out2 = dark(&app, &["run"]);
    assert!(
        out2.contains("TAG=struct-val MODE=full LEVEL=other"),
        "expected dependencyWith struct + defaults to work, got:\n{out2}"
    );

    // 3. Unknown option name is rejected with a clear error listing valid options
    std::fs::write(
        app.join("build.dk"),
        r#"
b :: use std.build

build :: fn(w: inout b.Workspace) {
    w.package(path = ".", entry = "main.dk")
    _ = w.dependency("cfglib", .path("../cfglib"), options = [b.opt("bogus", true)])
    w.plugin(b.plugin.check)
}
"#,
    )
    .unwrap();
    let bad_name = dark(&app, &["check"]);
    assert!(
        bad_name.contains("unknown package option `bogus`") && bad_name.contains("core, tag, level"),
        "expected unknown option error listing valid options, got:\n{bad_name}"
    );

    // 4. Wrong option type is rejected with a clear type mismatch error
    std::fs::write(
        app.join("build.dk"),
        r#"
b :: use std.build

build :: fn(w: inout b.Workspace) {
    w.package(path = ".", entry = "main.dk")
    _ = w.dependency("cfglib", .path("../cfglib"), options = [b.opt("core", "nope")])
    w.plugin(b.plugin.check)
}
"#,
    )
    .unwrap();
    let bad_type = dark(&app, &["check"]);
    assert!(
        bad_type.contains("expects `bool`, got `str`"),
        "expected option type mismatch error, got:\n{bad_type}"
    );

    // 5. `std/pkg.dk` itself accepts `w.configureStd([b.opt("core", true)])`
    std::fs::write(
        app.join("build.dk"),
        r#"
b :: use std.build

build :: fn(w: inout b.Workspace) {
    w.package(path = ".", entry = "main.dk")
    w.configureStd([b.opt("core", true)])
    w.plugin(b.plugin.check)
}
"#,
    )
    .unwrap();
    std::fs::write(
        app.join("main.dk"),
        r#"
use std.io.{ println }
main :: fn() { println("nope") }
"#,
    )
    .unwrap();
    let std_core_only = dark(&app, &["check"]);
    assert!(
        std_core_only.contains("no module std.io"),
        "expected std.io to be excluded when std/pkg.dk receives core = true, got:\n{std_core_only}"
    );

    let _ = std::fs::remove_dir_all(&base);
}

#[test]
fn package_plugin_and_trusted_gating() {
    let base = std::env::temp_dir().join(format!("dark_pkg_plugin_test_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&base);
    let toolpkg = base.join("toolpkg");
    let app = base.join("app");
    std::fs::create_dir_all(&toolpkg).unwrap();
    std::fs::create_dir_all(&app).unwrap();

    std::fs::write(
        toolpkg.join("pkg.dk"),
        r#"
b :: use std.build

setup :: fn(p: inout b.Package) {
    p.addSyntax("syntax.dk", prelude = true)
    p.addPlugin("plugin.dk")
    p.addFile("lib.dk")
}
"#,
    )
    .unwrap();
    std::fs::write(
        toolpkg.join("syntax.dk"),
        r#"
unless :: fn.syntax(unless, c: .expr, body: .block) -> stmt {
    return #code {
        if !(#insert(c)) {
            #insert(body)
        }
    }
}
"#,
    )
    .unwrap();
    std::fs::write(
        toolpkg.join("lib.dk"),
        r#"
answer :: fn() -> i64 = 42
"#,
    )
    .unwrap();
    std::fs::write(
        toolpkg.join("plugin.dk"),
        r#"
b :: use std.build
use std.io.{ println }
use std.core.option.{ Option }

GreetPlugin :: struct {}

extend GreetPlugin: b.Plugin {
    command :: fn(in self) -> Option(str) = .some("greet")
    about   :: fn(in self) -> str = "Greet from toolpkg plugin"
    run     :: fn(in self, w: inout b.Workspace, ctx: b.CommandContext) -> i32 {
        _ = w
        if ctx.args.len() > 0 {
            println(f"HELLO_FROM_PKG_PLUGIN:{ctx.args[0]}")
        } else {
            println("HELLO_FROM_PKG_PLUGIN")
        }
        return 0
    }
}

plugin :: GreetPlugin.{}
"#,
    )
    .unwrap();

    // 1. Default (`trusted = true`): plugin command appears in `--help`, runs via `dark greet`,
    //    and `syntax.dk` prelude is active globally.
    std::fs::write(
        app.join("build.dk"),
        r#"
b :: use std.build

build :: fn(w: inout b.Workspace) {
    w.package(path = ".", entry = "main.dk")
    _ = w.dependency("toolpkg", .path("../toolpkg"))
    w.plugin(b.plugin.build)
    w.plugin(b.plugin.run)
    w.plugin(b.plugin.check)
}
"#,
    )
    .unwrap();
    std::fs::write(
        app.join("main.dk"),
        r#"
use std.io.{ println }
use toolpkg.lib.{ answer }

main :: fn() {
    unless answer() != 42 {
        println("SYNTAX_PRELUDE_ACTIVE")
    }
}
"#,
    )
    .unwrap();

    let help_trusted = dark(&app, &["--help"]);
    assert!(
        help_trusted.contains("greet") && help_trusted.contains("Greet from toolpkg plugin"),
        "expected trusted package plugin command in --help, got:\n{help_trusted}"
    );

    let greet_out = dark(&app, &["greet", "world"]);
    assert!(
        greet_out.contains("HELLO_FROM_PKG_PLUGIN:world"),
        "expected trusted package plugin command to run, got:\n{greet_out}"
    );

    let run_trusted = dark(&app, &["run"]);
    assert!(
        run_trusted.contains("SYNTAX_PRELUDE_ACTIVE"),
        "expected trusted package syntax prelude to be active globally, got:\n{run_trusted}"
    );

    // 2. Untrusted (`trusted = false`): plugin is disabled (not in --help and not runnable),
    //    and syntax prelude is downgraded to explicit `use.syntax` only.
    std::fs::write(
        app.join("build.dk"),
        r#"
b :: use std.build

build :: fn(w: inout b.Workspace) {
    w.package(path = ".", entry = "main.dk")
    _ = w.dependency("toolpkg", .path("../toolpkg"), trusted = false)
    w.plugin(b.plugin.build)
    w.plugin(b.plugin.run)
    w.plugin(b.plugin.check)
}
"#,
    )
    .unwrap();

    let help_untrusted = dark(&app, &["--help"]);
    assert!(
        !help_untrusted.contains("Greet from toolpkg plugin"),
        "expected untrusted package plugin to be excluded from --help, got:\n{help_untrusted}"
    );

    let greet_untrusted = dark(&app, &["greet"]);
    assert!(
        !greet_untrusted.contains("HELLO_FROM_PKG_PLUGIN") && greet_untrusted.contains("unknown command"),
        "expected untrusted package plugin command to be disabled, got:\n{greet_untrusted}"
    );

    let check_untrusted_global = dark(&app, &["check"]);
    assert!(
        check_untrusted_global.contains("error"),
        "expected untrusted syntax prelude to be disabled globally, got:\n{check_untrusted_global}"
    );

    // Explicit `use.syntax toolpkg.syntax` still works when `trusted = false`!
    std::fs::write(
        app.join("main.dk"),
        r#"
use.syntax toolpkg.syntax
use std.io.{ println }
use toolpkg.lib.{ answer }

main :: fn() {
    unless answer() != 42 {
        println("EXPLICIT_SYNTAX_WORKS")
    }
}
"#,
    )
    .unwrap();
    let run_explicit = dark(&app, &["run"]);
    assert!(
        run_explicit.contains("EXPLICIT_SYNTAX_WORKS"),
        "expected explicit `use.syntax toolpkg.syntax` to still work when trusted = false, got:\n{run_explicit}"
    );

    let _ = std::fs::remove_dir_all(&base);
}

#[test]
fn level3_pkg_setup_plugin_and_aot_object_caches() {
    let base = std::env::temp_dir().join(format!("dark_l3_cache_test_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&base);
    let dep = base.join("dep");
    let app = base.join("app");
    std::fs::create_dir_all(&dep).unwrap();
    std::fs::create_dir_all(&app).unwrap();

    std::fs::write(
        dep.join("pkg.dk"),
        r#"
b :: use std.build
setup :: fn(p: inout b.Package) {
    p.define("DEP_VER", "1")
    p.addDir(".")
}
"#,
    )
    .unwrap();
    std::fs::write(
        dep.join("lib.dk"),
        r#"
val :: fn() -> i64 = 123
"#,
    )
    .unwrap();
    std::fs::write(
        app.join("build.dk"),
        r#"
b :: use std.build
build :: fn(w: inout b.Workspace) {
    w.package(path = ".", entry = "main.dk")
    _ = w.dependency("dep", .path("../dep"))
    w.plugin(b.plugin.build)
    w.plugin(b.plugin.run)
}
"#,
    )
    .unwrap();
    std::fs::write(
        app.join("main.dk"),
        r#"
use std.io.{ println }
use dep.{ val }
main :: fn() {
    println(f"OBJ_CACHE={val()}")
}
"#,
    )
    .unwrap();

    let out1 = dark(&app, &["run"]);
    assert!(out1.contains("OBJ_CACHE=123"), "unexpected first run output:\n{out1}");

    // A debug build caches the objects of its units in `build/.cache/cgu`, each named by what is in it
    let obj_dir = app.join("build").join(".cache").join("cgu");
    let objects = || {
        let mut found: Vec<_> = std::fs::read_dir(&obj_dir)
            .expect("expected build/.cache/cgu dir")
            .flatten()
            .map(|e| e.path())
            .filter(|p| p.extension().and_then(|e| e.to_str()) == Some("o"))
            .map(|p| {
                let written = std::fs::metadata(&p).unwrap().modified().unwrap();
                (p, written)
            })
            .collect();
        found.sort();
        found
    };
    let first = objects();
    assert!(!first.is_empty(), "expected cached .o files");

    // Comment-only edit invalidates Level 1 source hash, but lowered DIL is identical ->
    // the object cache reuses the exact same `.o` files without compiling them again
    std::thread::sleep(std::time::Duration::from_millis(20));
    std::fs::write(
        app.join("main.dk"),
        r#"
// comment-only change should hit Level 3 AOT object cache
use std.io.{ println }
use dep.{ val }
main :: fn() {
    println(f"OBJ_CACHE={val()}")
}
"#,
    )
    .unwrap();

    let out2 = dark(&app, &["run"]);
    assert!(out2.contains("OBJ_CACHE=123"), "unexpected second run output:\n{out2}");

    assert_eq!(first, objects(), "expected every cached object to be reused, none rewritten, on identical DIL");

    let _ = std::fs::remove_dir_all(&base);
}

#[test]
fn scaffold_new_init_add_and_publish() {
    let base = std::env::temp_dir().join(format!("dark_scaffold_test_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&base);
    let registry = base.join("registry");
    std::fs::create_dir_all(&base).unwrap();

    // 1. `dark new mylib --lib`
    let new_lib = dark(&base, &["new", "mylib", "--lib"]);
    assert!(new_lib.contains("Created library package `mylib`"), "unexpected output:\n{new_lib}");
    let mylib = base.join("mylib");
    assert!(mylib.join("pkg.dk").is_file());
    assert!(mylib.join("src/lib.dk").is_file());

    // 2. `dark publish --registry <reg> --version 1.0.0`
    let pub_out = dark(
        &mylib,
        &["publish", "--registry", registry.to_str().unwrap(), "--version", "1.0.0"],
    );
    assert!(pub_out.contains("Published `mylib` 1.0.0"), "unexpected publish output:\n{pub_out}");
    assert!(registry.join("index/mylib.index").is_file());
    assert!(registry.join("pkgs/mylib-1.0.0/pkg.dk").is_file());

    // 3. `dark new myapp` (copies default/build.dk)
    let new_app = dark(&base, &["new", "myapp"]);
    assert!(new_app.contains("Created Dark project `myapp`"), "unexpected output:\n{new_app}");
    let myapp = base.join("myapp");
    let build_dk = std::fs::read_to_string(myapp.join("build.dk")).unwrap();
    assert!(
        build_dk.contains("w.plugin(b.plugin.build)") && build_dk.contains("src/main.dk"),
        "expected default/build.dk copy, got:\n{build_dk}"
    );

    // 4. `dark add mylib --version ^1.0`
    let add_out = dark(&myapp, &["add", "mylib", "--version", "^1.0"]);
    assert!(add_out.contains("Added dependency `mylib`"), "unexpected add output:\n{add_out}");
    let updated_build = std::fs::read_to_string(myapp.join("build.dk")).unwrap();
    assert!(
        updated_build.contains("_ = w.dependency(\"mylib\", .version(\"^1.0\"))"),
        "expected dependency line in build.dk, got:\n{updated_build}"
    );

    // 5. Run the scaffolded app using the published registry package!
    std::fs::write(
        myapp.join("src/main.dk"),
        r#"
use std.io.{ println }
use mylib.{ add }

main :: fn() {
    println(f"SCAFFOLD_SUM={add(20, 22)}")
}
"#,
    )
    .unwrap();
    let out = Command::new(env!("CARGO_BIN_EXE_dark"))
        .current_dir(&myapp)
        .env("DARK_REGISTRY", &registry)
        .args(["run"])
        .output()
        .expect("run dark");
    let combined = format!(
        "{}{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    assert!(
        out.status.success() && combined.contains("SCAFFOLD_SUM=42"),
        "expected scaffolded app + published registry dep to run and print SCAFFOLD_SUM=42, got:\n{combined}"
    );

    let _ = std::fs::remove_dir_all(&base);
}

#[test]
fn fmt_plugin_formats_checks_diffs_and_custom_indent() {
    let base = std::env::temp_dir().join(format!("dark_fmt_plugin_test_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&base);
    std::fs::create_dir_all(base.join("src")).unwrap();

    let ugly = "use std.io.{println}\n\n\n\nadd::fn(a:i64,b:i64)->i64{\nres:=a+b\nreturn res\n}\n\nmain::fn(){\nprintln(f\"{add(2,3)}\")\n}\n";
    let main_path = base.join("src/main.dk");
    std::fs::write(&main_path, ugly).unwrap();

    // 1. `dark fmt --check --diff` exits non-zero and shows diff without modifying the file.
    let check_out = Command::new(env!("CARGO_BIN_EXE_dark"))
        .current_dir(&base)
        .args(["fmt", "--check", "--diff"])
        .output()
        .expect("run dark fmt --check");
    let check_text = format!(
        "{}{}",
        String::from_utf8_lossy(&check_out.stdout),
        String::from_utf8_lossy(&check_out.stderr)
    );
    assert!(
        !check_out.status.success()
            && check_text.contains("would reformat src/main.dk")
            && check_text.contains("+add :: fn(a: i64, b: i64) -> i64 {"),
        "expected dark fmt --check --diff to fail with diff, got:\n{check_text}"
    );
    assert_eq!(std::fs::read_to_string(&main_path).unwrap(), ugly);

    // 2. `dark fmt` formats in place and then `dark fmt --check` passes!
    let fmt_out = dark(&base, &["fmt"]);
    assert!(fmt_out.contains("formatted src/main.dk"), "unexpected dark fmt output:\n{fmt_out}");
    let after = std::fs::read_to_string(&main_path).unwrap();
    assert!(
        after.contains("use std.io.{ println }\n\nadd :: fn(a: i64, b: i64) -> i64 {\n    res := a + b\n"),
        "unexpected formatted file:\n{after}"
    );

    let check_ok = Command::new(env!("CARGO_BIN_EXE_dark"))
        .current_dir(&base)
        .args(["fmt", "--check"])
        .output()
        .expect("run dark fmt --check after formatting");
    assert!(
        check_ok.status.success(),
        "expected dark fmt --check to succeed after formatting:\n{}{}",
        String::from_utf8_lossy(&check_ok.stdout),
        String::from_utf8_lossy(&check_ok.stderr)
    );

    // 3. Custom `FmtPlugin.{ indent = 2 }` configured directly in `build.dk`
    std::fs::write(
        base.join("build.dk"),
        r#"
b :: use std.build

build :: fn(w: inout b.Workspace) {
    w.package(path = "src", entry = "main.dk")
    w.plugin(b.FmtPlugin.{ indent = 2 })
}
"#,
    )
    .unwrap();
    let _ = dark(&base, &["fmt", "src/main.dk"]);
    let after_2 = std::fs::read_to_string(&main_path).unwrap();
    assert!(
        after_2.contains("add :: fn(a: i64, b: i64) -> i64 {\n  res := a + b\n"),
        "expected 2-space indent from build.dk FmtPlugin.{{ indent = 2 }}, got:\n{after_2}"
    );

    let _ = std::fs::remove_dir_all(&base);
}

/// `contracts` is the build's own setting: off, a false `pre` stops nothing, in a native build as in any other.
#[test]
fn contracts_are_left_out_where_the_build_says_so() {
    let build = |line: &str| {
        format!("use std.build.{{ Workspace }}\n\nbuild :: fn(w: inout Workspace) {{\n{line}    _ = w.addExecutable(.{{ name = \"app\", entry = \"main.dk\" }})\n}}\n")
    };
    let main = "use std.io.{ println }\n\npos :: fn(n: i64) -> i64 pre n > 0 = n\n\nmain :: fn() { println(f\"got {pos(-1)}\") }\n";
    // checked unless said otherwise, safety checks or not
    let root = project("contracts_on", &[("build.dk", &build("    w.setSafety(.off)\n")), ("main.dk", main)]);
    let said = dark(&root, &["run"]);
    assert!(said.contains("pre n > 0") && !said.contains("got -1"), "{said}");
    // the command line says it for one build
    let said = dark(&root, &["run", "--contracts", "off"]);
    assert!(said.contains("got -1"), "{said}");
    std::fs::remove_dir_all(&root).ok();

    let root = project("contracts_off", &[("build.dk", &build("    w.setContracts(.off)\n")), ("main.dk", main)]);
    let said = dark(&root, &["run"]);
    assert!(said.contains("got -1"), "{said}");
    std::fs::remove_dir_all(&root).ok();
}

/// A debug build compiles the functions in units, each on its own: the generics a unit calls have to be made in it, and
/// an edit to a generic body has to reach the units that call it.
#[test]
fn a_generic_function_is_made_in_each_unit_that_calls_it() {
    let held = |step: &str| {
        format!(
            "Held :: struct($T: type) {{ value: T, seen: usize }}\n\nextend Held($T) {{\n    \
             new :: fn(value: T) -> Held(T) {{ return .{{ value = value, seen = 0usize }} }}\n    \
             get :: fn(in self) -> T {{ return self.value {step} }}\n}}\n"
        )
    };
    // (the dictionary brings in enough of the library for the build to be split into units)
    let main = "use std.io.{ println }\nuse std.collections.{ Dict }\nuse .held.{ Held }\n\nmain :: fn() {\n    \
                a := Held(i64).new(40i64)\n    d := Dict(i64, i64).new()\n    d.insert(1, a.get())\n    \
                println(f\"{d.get(1).unwrapOr(0)}\")\n}\n";
    let build = "use std.build.{ Workspace }\n\nbuild :: fn(w: inout Workspace) {\n    \
                 w.package(\"app\", path = \"src\")\n    w.executable(\"app\", entry = \"main.dk\")\n}\n";
    let root = project("generic-units", &[("build.dk", build), ("src/main.dk", main), ("src/held.dk", &held("+ 1"))]);
    let run = |expected: &str| {
        let out = dark(&root, &["build"]);
        let said = dark(&root, &["run"]);
        assert!(said.lines().any(|line| line == expected), "{out}\n{said}");
    };
    run("41");
    std::fs::write(root.join("src/held.dk"), held("+ 2")).unwrap();
    run("42");
}
