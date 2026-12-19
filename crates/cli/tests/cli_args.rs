//! `std.cli`: a struct's fields are a program's options, read from its arguments.

use std::process::Command;

fn dark(name: &str, source: &str, mode: &str, args: &[&str]) -> String {
    static RUN: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    let run = RUN.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!("dark-{name}-{}-{run}{mode}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let file = dir.join("main.dk");
    std::fs::write(&file, source).unwrap();
    let lib = concat!(env!("CARGO_MANIFEST_DIR"), "/../frontend/src/stdlib");
    let mut command = Command::new(env!("CARGO_BIN_EXE_dark"));
    command.arg(&file).args(["--lib-dir", lib, "--run", "main", mode]);
    for arg in args {
        command.args(["--arg", arg]);
    }
    let out = command.output().unwrap();
    std::fs::remove_dir_all(&dir).ok();
    String::from_utf8_lossy(&out.stdout).into_owned() + &String::from_utf8_lossy(&out.stderr)
}

const FORGE: &str = r#"cli :: use std.cli
use std.io.{ println }
use std.collections.{ Vec }

App :: struct {
    /// Say more
    #[cli.opt(short = 'v')]
    verbose: cli.Count,
    #[cli.opt(short = 'o', valueName = "FILE", help = "Output path")]
    output: ?str,
    /// How many jobs
    #[cli.opt(short = 'j')]
    jobs: u32 = 4,
    include: Vec(str),
    dryRun: bool,
    /// Build target
    #[cli.pos]
    target: str,
}

main :: fn(args: []str) -> i32 {
    app := cli.parse(App, args, .{ name = "forge", version = "0.4.2", about = "Build and package tool" }) ?? { |err|
        return cli.report(err)
    }
    o := app.output ?? "-"
    println(f"verbose={app.verbose.n} output={o} jobs={app.jobs} include={app.include.len()} dry={app.dryRun} target={app.target}")
    return 0
}
"#;

const HELP: &[&str] = &["forge 0.4.2", "USAGE: forge [OPTIONS] <target>", "  -v, --verbose  Say more", "  -o, --output <FILE>  Output path", "--dry-run"];

const REFUSED: [(&[&str], &str); 6] = [
    (&["-j", "abc", "app"], "error: `-j`: not a number"),
    (&["--nope", "app"], "error: unknown argument `--nope`"),
    (&["--output"], "error: `--output` needs a value"),
    (&["--dry-run=1", "app"], "it takes no value"),
    (&["app", "extra"], "error: unexpected argument `extra`"),
    (&[], "error: `target` is required"),
];

#[test]
fn a_programs_arguments_are_read_into_its_struct() {
    // each run compiles the program again, and with the JIT that is most of the time: the runs go side by side
    std::thread::scope(|scope| {
        for mode in ["--no-jit", "--jit-eager"] {
            let run = move |args: &[&str]| dark("cli-args", FORGE, mode, args);
            scope.spawn(move || {
                let said = run(&["-vvv", "--output=x.bin", "-j8", "--include", "a", "--include=b", "-v", "--dry-run", "app"]);
                assert!(said.starts_with("verbose=4 output=x.bin jobs=8 include=2 dry=true target=app\n"), "{mode}: {said}");
            });
            scope.spawn(move || {
                let said = run(&["--", "-v"]);
                assert!(said.starts_with("verbose=0 output=- jobs=4 include=0 dry=false target=-v\n"), "{mode}: {said}");
            });
            scope.spawn(move || {
                let said = run(&["--help"]);
                for line in HELP {
                    assert!(said.contains(line), "{mode}: {line}: {said}");
                }
            });
            for (args, what) in REFUSED {
                scope.spawn(move || {
                    let said = run(args);
                    assert!(said.contains(what), "{mode} {args:?}: {said}");
                });
            }
        }
    });
}

#[test]
fn using_embedded_struct_flattens_into_cli_options() {
    let src = r#"cli :: use std.cli
use std.io.{ println }

BaseFlags :: struct {
    /// Build in release mode
    release: bool = false,
    /// Output path
    #[cli.opt(short = 'o', valueName = "PATH")]
    output: ?str = .none,
}

TestCmd :: struct {
    using base: BaseFlags = .{},
    /// Filter tests by substring
    filter: ?str = .none,
    skipSlow: bool = false,
    #[cli.pos]
    suite: str = "all",
}

main :: fn(args: []str) -> i32 {
    cmd := cli.parse(TestCmd, args, .{ name = "mytest", about = "Run tests" }) ?? { |err|
        return cli.report(err)
    }
    out := cmd.output ?? "-"
    flt := cmd.filter ?? "-"
    println(f"release={cmd.release} output={out} filter={flt} skipSlow={cmd.skipSlow} suite={cmd.suite}")
    return 0
}
"#;
    let run = |args: &[&str]| dark("cli-using", src, "--no-jit", args);
    let said = run(&["--release", "-o", "bin/t", "--filter=math", "--skip-slow", "unit"]);
    assert!(
        said.starts_with("release=true output=bin/t filter=math skipSlow=true suite=unit\n"),
        "unexpected parse result: {said}"
    );
    let defaults = run(&[]);
    assert!(
        defaults.starts_with("release=false output=- filter=- skipSlow=false suite=all\n"),
        "unexpected defaults: {defaults}"
    );
    let help = run(&["--help"]);
    for needle in ["--release", "-o, --output <PATH>", "--filter <filter>", "--skip-slow", "<suite>"] {
        assert!(help.contains(needle), "help missing `{needle}`:\n{help}");
    }
}
