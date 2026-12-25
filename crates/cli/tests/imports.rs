//! `dark --emit-dilm` and `dark --import`: a program made of several files.

use std::{path::PathBuf, process::Command};

const LIB: &str = "func.func @inc(%a: i64) -> i64 {\n %one = arith.constant 1 : i64\n %r = arith.addi %a, %one : i64\n func.return %r : i64\n}\n\
    func.func @twice(%a: i64) -> i64 {\n %b = func.call @inc(%a) : (i64) -> i64\n %c = func.call @inc(%b) : (i64) -> i64\n func.return %c : i64\n}\n\
    func.func @unused(%a: i64) -> i64 {\n func.return %a : i64\n}\n";
const MAIN: &str = "func.func @go(%n: i64) -> i64 {\n %r = func.call @lib::@twice(%n) : (i64) -> i64\n func.return %r : i64\n}\n";

fn dir(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("dark-cli-{name}-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn dark(args: &[&str]) -> (bool, String, String) {
    let out = Command::new(env!("CARGO_BIN_EXE_dark")).args(args).output().unwrap();
    (out.status.success(), String::from_utf8_lossy(&out.stdout).into_owned(), String::from_utf8_lossy(&out.stderr).into_owned())
}

#[test]
fn a_program_imports_a_dilm_file_and_a_source_file() {
    let d = dir("imports");
    let (lib, main, file) = (d.join("lib.dil"), d.join("main.dil"), d.join("lib.dilm"));
    std::fs::write(&lib, LIB).unwrap();
    std::fs::write(&main, MAIN).unwrap();
    let (lib, main, file) = (lib.to_str().unwrap(), main.to_str().unwrap(), file.to_str().unwrap());

    let (ok, _, error) = dark(&[lib, "--check", "--emit-dilm", file]);
    assert!(ok, "{error}");
    assert!(std::fs::metadata(file).unwrap().len() > 0);

    // the file: only what the program reaches is read
    let (ok, out, error) = dark(&[main, "--import", &format!("lib={file}"), "--check", "--dump-ir"]);
    assert!(ok, "{error}");
    assert!(out.contains("module @lib") && out.contains("func.func @twice") && out.contains("func.func @inc"), "{out}");
    assert!(!out.contains("unused"), "{out}");

    // the source: all of it
    let (ok, out, error) = dark(&[main, "--import", &format!("lib={lib}"), "--check", "--dump-ir"]);
    assert!(ok, "{error}");
    assert!(out.contains("module @lib") && out.contains("unused"), "{out}");

    // without the import the name is not defined
    let (ok, _, error) = dark(&[main, "--check"]);
    assert!(!ok && error.contains("E063"), "{error}");
    // and a file that is not there is an error, not a crash
    let (ok, _, error) = dark(&[main, "--import", "lib=/no/such/file.dilm", "--check"]);
    assert!(!ok && error.contains("--import"), "{error}");

    // and the program runs: in the VM, and with the JIT taking what is hot
    for extra in [&["--no-jit"][..], &[][..]] {
        for import in [format!("lib={lib}"), format!("lib={file}")] {
            let mut args = vec![main, "--import", import.as_str(), "--run", "go", "--arg", "5"];
            args.extend_from_slice(extra);
            let (ok, out, error) = dark(&args);
            assert!(ok, "{import} {extra:?}: {error}");
            assert!(out.lines().any(|l| l == "7"), "{import} {extra:?}: {out}");
        }
    }
}

/// The examples of the repository: virtual dispatch through tables of function pointers, and a program that imports the library of it.
#[test]
fn the_vtable_examples_run_in_the_vm_and_in_the_jit() {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let at = |p: &str| root.join(p).to_string_lossy().into_owned();
    let (vtable, main, shapes) = (at("examples/dil/vtable.dil"), at("examples/dil/imports/main.dil"), at("examples/dil/imports/shapes.dil"));
    let file = dir("vtable").join("shapes.dilm");
    let file = file.to_str().unwrap();
    let (ok, _, error) = dark(&[&shapes, "--check", "--emit-dilm", file]);
    assert!(ok, "{error}");
    for extra in [&["--no-jit"][..], &[][..], &["--diff"][..]] {
        let mut args = vec![vtable.as_str(), "--run", "main", "--arg", "3", "--arg", "4"];
        args.extend_from_slice(extra);
        let (ok, out, error) = dark(&args);
        assert!(ok && out.contains("55"), "vtable {extra:?}: {out}{error}");
        for import in [format!("shapes={shapes}"), format!("shapes={file}")] {
            let mut args = vec![main.as_str(), "--import", import.as_str(), "--run", "main", "--arg", "3", "--arg", "4"];
            args.extend_from_slice(extra);
            let (ok, out, error) = dark(&args);
            assert!(ok && out.contains("21"), "imports {import} {extra:?}: {out}{error}");
        }
    }
}

#[test]
fn the_jump_table_example_runs_in_the_vm_and_in_the_jit() {
    let table = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../examples/dil/jump_table.dil");
    let table = table.to_string_lossy().into_owned();
    for extra in [&["--no-jit"][..], &[][..], &["--diff"][..]] {
        let mut args = vec![table.as_str(), "--run", "run", "--arg", "3"];
        args.extend_from_slice(extra);
        let (ok, out, error) = dark(&args);
        assert!(ok && out.contains("-126"), "{extra:?}: {out}{error}");
    }
}

