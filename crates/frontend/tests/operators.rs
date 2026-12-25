//! `@operator` declarations (frontend-syntax.md section 22).

use dark_lang_diagnostics::consumer::StringConsumer;
use dark_lang_dil::vm::{Value, Vm};
use dark_lang_frontend::ids::EntityId;
use dark_lang_frontend::lower::lower;
use dark_lang_frontend::sched::Outcome;
use dark_lang_frontend::session::Frontend;
use dark_lang_frontend::units::entity::EntityKind;
use dark_lang_frontend::units::{FileStage, UnitId};
use dark_lang_frontend::workspace::Workspace;

fn run_packages(pkgs: &[(&str, &[(&str, &str)])]) -> Result<Value, String> {
    let consumer = StringConsumer::new();
    let mut fe = Frontend::new(consumer.clone());
    let std_pkg = fe.add_package("std");
    fe.set_workspace(Workspace::std(std_pkg));
    fe.add_dir(std_pkg, std::path::Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/src/stdlib/std")))
        .expect("std");
    let mut last_file = None;
    let mut user_files = Vec::new();
    for &(pkg_name, files) in pkgs {
        let pkg = fe.add_package(pkg_name);
        for &(name, src) in files {
            let f = fe.add_file(pkg, name, src);
            user_files.push(f);
            last_file = Some(f);
        }
    }
    let main_file = last_file.expect("at least one file");
    let keys: Vec<_> = user_files.iter().map(|&f| fe.key(UnitId::File(f), FileStage::Imported)).collect();
    assert!(matches!(fe.run(&keys), Outcome::Done));
    let main = (0..fe.session.entities.len())
        .map(|i| EntityId::new(i as i32))
        .find(|&e| {
            let ent = fe.session.entities.get(e);
            ent.file == main_file
                && matches!(ent.kind, EntityKind::Function(_))
                && ent.name.is_some_and(|n| fe.session.stores.identifiers().get(n) == "main")
        })
        .expect("main");
    let lowered = lower(&mut fe, &[main]);
    let report = consumer.take();
    let lowered = match lowered {
        Ok(p) => p,
        Err(e) => return Err(format!("{e}\n{report}")),
    };
    if !report.is_empty() {
        return Err(report);
    }
    let vm = Vm::new();
    vm.set_leak_report(false);
    vm.add_built(&lowered.built).map_err(|e| format!("loads: {e}"))?;
    vm.call(&lowered.roots[0].1, &[])
}

fn run(files: &[(&str, &str)]) -> Result<Value, String> {
    run_packages(&[("app", files)])
}

const OPS: &str = "\
<+> :: @operator(.infix, group = .addition)
<+> :: fn.op(a: i64, b: i64) -> i64 = a * 10 + b
<?> :: @operator(.prefix)
<?> :: fn.op.prefix(a: i64) -> i64 = a + 100
~~> :: @operator(.postfix)
~~> :: fn.op.postfix(a: i64) -> i64 = a * 2
";

#[test]
fn a_declared_operator_has_its_fixity_and_group() {
    let main = format!("{OPS}main :: fn() -> i64 {{\n    a: i64 = 1\n    return (a <+> 2 <+> 3) * 1000 + (<?>a <+> 2 * 3) + a~~> * 1000000\n}}\n");
    // (1*10+2)*10+3 = 123; (101)*10+6 = 1016; 2
    assert_eq!(run(&[("main.dk", &main)]), Ok(Value::Int(2_124_016)));
}

#[test]
fn a_syntax_import_brings_operators_and_use_their_functions() {
    let main = "use.syntax .ops\nuse .ops.{ <+> }\nmain :: fn() -> i64 {\n    a: i64 = 1\n    return a <+> 2\n}\n";
    assert_eq!(run(&[("ops.dk", OPS), ("main.dk", main)]), Ok(Value::Int(12)));
}

#[test]
fn an_operator_is_in_force_below_its_declaration_to_the_end_of_the_block() {
    let above = "main :: fn() -> i64 {\n    a: i64 = 1\n    return a <+> 2\n}\n<+> :: @operator(.infix, group = .addition)\n";
    let err = run(&[("main.dk", above)]).unwrap_err();
    assert!(err.contains("E250"), "{err}");
    let inner = "main :: fn() -> i64 {\n    { <+> :: @operator(.infix, group = .addition) }\n    a: i64 = 1\n    return a <+> 2\n}\n";
    let err = run(&[("main.dk", inner)]).unwrap_err();
    assert!(err.contains("E250"), "{err}");
}

#[test]
fn an_operator_is_declared_once_for_each_fixity() {
    let twice = "<+> :: @operator(.infix, group = .addition)\n<+> :: @operator(.infix, group = .shift)\nmain :: fn() -> i64 = 0\n";
    let err = run(&[("main.dk", twice)]).unwrap_err();
    assert!(err.contains("E374"), "{err}");
    let regrouped = "+ :: @operator(.infix, group = .shift)\nmain :: fn() -> i64 = 0\n";
    let err = run(&[("main.dk", regrouped)]).unwrap_err();
    assert!(err.contains("E374"), "{err}");
    let other_fixity = "<+> :: @operator(.infix, group = .addition)\n<+> :: @operator(.prefix)\nmain :: fn() -> i64 = 0\n";
    assert_eq!(run(&[("main.dk", other_fixity)]), Ok(Value::Int(0)));
}

#[test]
fn literal_ranges_slice() {
    // an untyped `1..4` is a range of `usize` where a slice takes one, and never the element index
    let main = "main :: fn() -> i64 {
    xs: []i64 = [10i64, 20, 30, 40, 50]
    a := [1i64, 2, 3, 4]
    mid := xs[1..4]
    end := a[..=1]
    return mid[0] * 10000 + xs[3..][0] * 100 + xs[(2..)][0] + a[1..3][1] * 1000000 + end[1] * 10000000 + xs[..2][1] * 100000000
}
";
    // 20*10000 + 40*100 + 30 + 3*1000000 + 2*10000000 + 20*100000000
    assert_eq!(run(&[("main.dk", main)]), Ok(Value::Int(2_023_204_030)));
}

#[test]
fn an_unrolled_char_is_a_char() {
    let main = "main :: fn() -> i64 {
    n: i64 = 0
    #for v in ('a', 'b') {
        c: char = v
        if c == 'b' { n += 10 } else { n += 1 }
    }
    return n
}
";
    assert_eq!(run(&[("main.dk", main)]), Ok(Value::Int(11)));
}

#[test]
fn a_trait_method_result_picks_an_overload_in_the_instance() {
    let main = "Speaks :: trait { speak :: fn(self) -> i64 }
Dog :: struct {}
extend Dog { speak :: fn(self) -> i64 = 3 }
say :: fn(x: str) -> i64 = 1
say :: fn(x: i64) -> i64 = x * 10
hear :: fn(a: some Speaks) -> i64 = say(a.speak())
main :: fn() -> i64 = hear(Dog.{})
";
    assert_eq!(run(&[("main.dk", main)]), Ok(Value::Int(30)));
}

#[test]
fn a_key_path_written_where_a_function_is_wanted_is_one() {
    let main = "P :: struct { x: i64, a: A }
A :: struct { y: i64 }
f :: fn(g: fn(P) -> i64) -> i64 = g(.{ x = 4, a = .{ y = 9 } })
main :: fn() -> i64 {
    h: fn(P) -> i64 = \\.x
    return f(\\.x) + f(\\P.a.y) * 10 + h(.{ x = 3, a = .{ y = 1 } }) * 100
}
";
    assert_eq!(run(&[("main.dk", main)]), Ok(Value::Int(394)));
}

#[test]
fn a_choice_of_types_literals_and_variants_is_one_function_each() {
    let main = "f :: fn(x: i32 | .wrap | 3 | \"123\") -> i64 {
    #if x.Type == i32 { return 1 }
    else #if x == .wrap { return 2 }
    else #if x == \"123\" { return 3 }
}
g :: fn(m: .a | .b) -> i64 {
    #if m != .b { return 4 } else { return 5 }
}
main :: fn() -> i64 {
    n: i32 = 7
    return f(n) + f(.wrap) * 10 + f(3) * 100 + f(\"123\") * 1000 + g(.a) * 10000 + g(.b) * 100000
}
";
    assert_eq!(run(&[("main.dk", main)]), Ok(Value::Int(543121)));
}

#[test]
fn an_enum_takes_operators_from_its_traits() {
    let main = "E :: enum { a, b }
extend E: BitOr {
    Output :: i64
    bitOr :: fn(in self, rhs: in E) -> i64 = 7
}
extend E: Add {
    Output :: i64
    add :: fn(in self, rhs: in E) -> i64 = 5
}
main :: fn() -> i64 {
    x := E.a
    y := E.b
    return (x | y) * 10 + (x + y)
}
";
    assert_eq!(run(&[("main.dk", main)]), Ok(Value::Int(75)));
}
