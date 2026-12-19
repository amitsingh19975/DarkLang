//! `@semantics(...)` end to end: what the optimizer does with a function the author tagged (`loans.md`, section 8).

use std::sync::Arc;

use dark_lang_diagnostics::consumer::{Consumer, StringConsumer};
use dark_lang_dil::parser::{
    pass::{PassManager, PassRegistry, Pipeline},
    passes::{OPT, register_standard},
};
use dark_lang_dil::vm::{Value, Vm};
use dark_lang_frontend::ids::EntityId;
use dark_lang_frontend::lower::lower;
use dark_lang_frontend::sched::Outcome;
use dark_lang_frontend::session::Frontend;
use dark_lang_frontend::units::entity::EntityKind;
use dark_lang_frontend::units::{FileStage, UnitId};
use dark_lang_frontend::workspace::{BuildConfig, BuildMode, Workspace};

fn compile_with_config(
    src: &str,
    mode: BuildMode,
    safety_checks: bool,
) -> (Result<(dark_lang_dil::builder::Built, String), String>, String) {
    let consumer = StringConsumer::new();
    let mut fe = Frontend::new(consumer.clone());
    let mut cfg = BuildConfig::default();
    cfg.mode = mode;
    cfg.safety_checks = safety_checks;
    fe.set_build_config(cfg);
    let core = fe.add_package("std");
    fe.set_workspace(Workspace::core(core));
    fe.add_dir_under(
        core,
        "core",
        std::path::Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/src/stdlib/std/core")),
    )
    .expect("the core library");
    let app = fe.add_package("app");
    let file = fe.add_file(app, "main.dk", src);
    assert!(matches!(
        fe.run(&[fe.key(UnitId::File(file), FileStage::Imported)]),
        Outcome::Done
    ));
    let main = (0..fe.session.entities.len())
        .map(|i| EntityId::new(i as i32))
        .find(|&e| {
            let entity = fe.session.entities.get(e);
            entity.file == file
                && matches!(entity.kind, EntityKind::Function(_))
                && entity
                    .name
                    .is_some_and(|n| fe.session.stores.identifiers().get(n) == "main")
        })
        .expect("`main` declared");
    let lowered = lower(&mut fe, &[main]);
    let report = consumer.take();
    let res = lowered.map(|p| (p.built, p.roots[0].1.clone()));
    (res, report)
}

fn compile(src: &str) -> (Result<(dark_lang_dil::builder::Built, String), String>, String) {
    compile_with_config(src, BuildMode::Debug, true)
}

fn optimize(built: &mut dark_lang_dil::builder::Built) {
    let mut registry = PassRegistry::new();
    register_standard(&mut registry);
    let pipeline = Pipeline::parse(OPT, &registry).expect("valid OPT pipeline");
    let mut manager = PassManager::new();
    manager.set_pipeline(pipeline);
    let codes = dark_lang_diagnostics::code_registry();
    let capture = StringConsumer::new();
    let consumer: Arc<dyn Consumer> = capture.clone();
    manager
        .run(&built.ctx, &mut built.module, &consumer, &codes)
        .unwrap_or_else(|e| panic!("OPT failed: {e:?}\n{}\nIR:\n{}", capture.take(), built.text()));
}

fn calls_of(src: &str, callee: &str) -> usize {
    let (built, report) = compile_with_config(src, BuildMode::Release, true);
    assert!(report.is_empty(), "diagnostics:\n{report}");
    let (mut built, _main) = built.expect("lowered");
    optimize(&mut built);
    let text = built.text();
    // inside `@main`-like exported functions only, not the callee's own body
    let marker = "func.func @export_main(";
    let start = text.find(marker).unwrap_or_else(|| panic!("missing {marker}:\n{text}"));
    let rest = &text[start..];
    let end = rest[1..].find("\nfunc.func ").map(|i| i + 1).unwrap_or(rest.len());
    let body = &rest[..end];
    body.matches(callee).count()
}

const CHECK: &str = "
use std.core.base
use std.core.ops

@inline(never)
%TAG%
inRange :: fn(i: i64, n: i64) {
    assert(i >= 0 && i < n, \"index out of range\")
}

@export
export_main :: fn(x: i64, n: i64) -> i64 {
    inRange(x, n)
    inRange(x, n)
    inRange(x + 1, n)
    return n
}

main :: fn() -> i64 = export_main(3, 10)
";

#[test]
fn a_check_the_same_values_already_made_is_not_made_again() {
    let tagged = calls_of(&CHECK.replace("%TAG%", "@semantics(check)"), "func.call @\"inRange$");
    let plain = calls_of(&CHECK.replace("%TAG%", ""), "func.call @\"inRange$");
    assert_eq!(plain, 3, "an untagged function is called each time");
    assert_eq!(tagged, 2, "the second identical call is redundant, the one with another index is not");
}

fn lowered_text(src: &str) -> (String, String) {
    let (built, report) = compile_with_config(src, BuildMode::Release, true);
    let Ok((built, _)) = built else {
        return (String::new(), report);
    };
    // the ownership checks run when the program is loaded
    let loaded = Vm::new().add_built(&built).err().unwrap_or_default();
    (built.text(), format!("{report}{loaded}"))
}

#[test]
fn semantics_kinds_reach_the_ir_as_attributes() {
    let src = "
use std.core.base
use std.core.ops

@inline(never)
@semantics(writes(dst), reads(src), no_unwind)
copyInto :: fn(dst: i64, src: i64) -> i64 = dst + src

@inline(never)
@semantics(check(in_bounds), allocates)
inRange :: fn(i: i64, n: i64) {
    assert(i >= 0 && i < n, \"index out of range\")
}

main :: fn() -> i64 {
    inRange(1, 2)
    return copyInto(1, 2)
}
";
    let (text, report) = lowered_text(src);
    assert!(report.is_empty(), "diagnostics:\n{report}");
    assert!(text.contains("effects = \"r:1;w:0;f:\""), "{text}");
    assert!(text.contains("semantics = \"no_unwind\""), "{text}");
    assert!(text.contains("check_kind = \"in_bounds\""), "{text}");
    assert!(text.contains("semantics = \"check,allocates\""), "{text}");
}

#[test]
fn a_semantics_tag_that_names_nothing_real_is_refused() {
    let (_, report) = lowered_text(
        "
use std.core.base
@semantics(check(in_bounz))
f :: fn(i: i64) {}
@semantics(writes(nope))
g :: fn(i: i64) {}
@semantics(sparkles)
h :: fn() {}
main :: fn() -> i64 {
    f(1)
    g(1)
    h()
    return 0
}
",
    );
    assert!(report.contains("in_bounds"), "{report}");
    assert!(report.contains("writes(nope)"), "{report}");
    assert!(report.contains("sparkles"), "{report}");
}

const GROW: &str = "
use std.core.base
use std.core.ops
use std.core.index

%TAG%
grow :: fn(inout a: [4]i64) { a[0] = 1 }

main :: fn() -> i64 {
    a: [4]i64 = [1, 2, 3, 4]
    v := a.asSlice()
    grow(&a)
    return v[0]
}
";

#[test]
fn a_call_tagged_invalidates_views_says_it_may_reallocate() {
    let (_, tagged) = lowered_text(&GROW.replace("%TAG%", "@semantics(invalidates_views)"));
    assert!(tagged.contains("cannot call `grow` on `a` because it may reallocate"), "{tagged}");
    // untagged it is an ordinary write under a borrow
    let (_, plain) = lowered_text(&GROW.replace("%TAG%", ""));
    assert!(plain.contains("cannot assign to `a` because it is borrowed"), "{plain}");
    // `writes_elements` is the author's word that the layout stays: the view survives the call
    let (_, kept) = lowered_text(&GROW.replace("%TAG%", "@semantics(writes_elements)"));
    assert!(kept.is_empty(), "{kept}");
}

const FACTS: &str = "
use std.core.base
use std.core.ops

@inline(never)
dec :: fn(n: i64) -> i64
pre n > 0
post result >= 0
= n - 1

@export
export_main :: fn(x: i64) -> i64 {
    if dec(x) < 0 {
        return 1
    }
    return 2
}

main :: fn(n: i64) -> i64 = dec(n) + export_main(n)
";

#[test]
fn pre_and_post_are_checked_by_the_vm_and_used_by_the_optimizer() {
    let (built, report) = compile_with_config(FACTS, BuildMode::Debug, true);
    assert!(report.is_empty(), "diagnostics:\n{report}");
    let (built, main) = built.expect("lowered");
    let vm = Vm::new();
    vm.add_built(&built).expect("loads");
    assert_eq!(vm.call(&main, &[Value::Int(5)]).map_err(|e| e.to_string()), Ok(Value::Int(6)));
    let broken = vm.call(&main, &[Value::Int(0)]).expect_err("0 is not positive");
    assert!(broken.to_string().contains("pre n > 0"), "{broken}");

    // the result is known to be `>= 0`, so `dec(x) < 0` is false: the branch is gone and the function is `return 2`
    let (built, _) = compile_with_config(FACTS, BuildMode::Release, true);
    let (mut built, _) = built.expect("lowered");
    optimize(&mut built);
    let text = built.text();
    let start = text.find("func.func @export_main(").expect("exported");
    let rest = &text[start..];
    let body = &rest[..rest[1..].find("\nfunc.func ").map(|i| i + 1).unwrap_or(rest.len())];
    assert!(!body.contains("arith.cmpi") && !body.contains("cf.cond_br"), "{body}");
}

#[test]
fn a_predicate_that_does_not_exist_is_refused() {
    let (_, report) = lowered_text(
        "
use std.core.base
f :: fn(n: i64) -> i64 post positiv(result) = n
g :: fn(n: i64) -> i64 pre m > 0 = n
main :: fn() -> i64 = f(1) + g(1)
",
    );
    assert!(report.contains("positiv"), "{report}");
    assert!(report.contains("no m here"), "{report}");
}

#[test]
fn no_unwind_and_no_alloc_are_held_to_the_body() {
    let src = |tag: &str, body: &str| {
        format!(
            "
use std.core.base
use std.core.ops

@inline(never)
@semantics({tag})
f :: fn(i: i64, n: i64) -> i64 {{
    {body}
}}

main :: fn() -> i64 = f(1, 2)
"
        )
    };
    let (_, ok) = lowered_text(&src("no_unwind", "return i + n"));
    assert!(ok.is_empty(), "{ok}");
    let (_, broken) = lowered_text(&src("no_unwind", "assert(i < n, \"no\")\n    return i + n"));
    assert!(broken.contains("E364") && broken.contains("no_unwind"), "{broken}");
    let (_, ok) = lowered_text(&src("no_alloc", "return i + n"));
    assert!(ok.is_empty(), "{ok}");
}

#[test]
fn a_contract_that_names_a_parameter_keeps_the_views_of_it() {
    let src = |attr: &str| {
        format!(
            "
use std.core.base
use std.core.ops
use std.core.index

@unsafe
{attr}
touch :: fn(inout a: [4]i64, inout b: [4]i64) {{ a[0] = 1 }}

main :: fn() -> i64 {{
    a: [4]i64 = [1, 2, 3, 4]
    b: [4]i64 = [5, 6, 7, 8]
    v := a.asSlice()
    unsafe {{ touch(&a, &b) }}
    return v[0]
}}
"
        )
    };
    let (_, kept) = lowered_text(&src("@contract(no_resize(a))"));
    assert!(kept.is_empty(), "{kept}");
    // the other parameter: this one is still a write under the view
    let (_, other) = lowered_text(&src("@contract(no_resize(b))"));
    assert!(other.contains("E176"), "{other}");
    // only an `@unsafe` function may promise, and only to a parameter it has
    let (_, bad) = lowered_text(&src("@contract(no_resize(zzz))"));
    assert!(bad.contains("zzz"), "{bad}");
}

#[test]
fn pre_and_post_take_comparisons_with_constants() {
    let src = "
use std.core.base
use std.core.ops

@inline(never)
dec :: fn(n: i64) -> i64
pre n > 0 && n <= 100
post result >= 0 && result < 100
= n - 1

@inline(never)
up :: fn(k: usize) -> usize
pre k >= 1
post result != 0
= k + 1

main :: fn(n: i64) -> i64 = dec(n) + up(1).to(i64)
";
    let (built, report) = compile_with_config(src, BuildMode::Debug, true);
    assert!(report.is_empty(), "diagnostics:\n{report}");
    let (built, main) = built.expect("lowered");
    let vm = Vm::new();
    vm.add_built(&built).expect("loads");
    let run = |n: i64| vm.call(&main, &[Value::Int(n)]).map_err(|e| e.to_string());
    assert_eq!(run(5), Ok(Value::Int(6)));
    assert_eq!(run(100), Ok(Value::Int(101)));
    assert!(run(0).unwrap_err().contains("pre n > 0 && n <= 100"));
    assert!(run(101).unwrap_err().contains("pre n > 0 && n <= 100"));
}

#[test]
fn a_condition_that_is_not_a_comparison_with_a_constant_is_refused() {
    let (_, report) = lowered_text(
        "
use std.core.base
Tr :: trait {
    f :: fn(self, a: i64, b: i64) -> i64 pre a < b
    g :: fn(self, a: i64) -> i64 pre a < 1 || a > 5
    h :: fn(self, a: i64) -> i64 post a > 1
}
S :: struct { n: i64 }
extend S: Tr {
    f :: fn(self, a: i64, b: i64) -> i64 = a
    g :: fn(self, a: i64) -> i64 = a
    h :: fn(self, a: i64) -> i64 = a
}
main :: fn() -> i64 = S.{ n = 0 }.f(1, 2)
",
    );
    assert!(report.contains("comparison of a parameter"), "{report}");
    assert!(report.contains("`result`") || report.contains("found `a`"), "{report}");
}

const ASSUME: &str = "
use std.core.base
use std.core.ops
use std.core.assert.{ assume }

@export
export_pick :: fn(n: i64) -> i64 {
    assume(n > 0 && n < 100)
    if n <= 0 {
        return 1
    }
    return 2
}

main :: fn(n: i64) -> i64 = export_pick(n)
";

#[test]
fn assume_is_an_assert_with_safety_checks_and_a_fact_without() {
    // with safety checks: a false assumption is caught
    let (built, report) = compile_with_config(ASSUME, BuildMode::Debug, true);
    assert!(report.is_empty(), "diagnostics:\n{report}");
    let (built, main) = built.expect("lowered");
    let vm = Vm::new();
    vm.add_built(&built).expect("loads");
    assert_eq!(vm.call(&main, &[Value::Int(5)]).map_err(|e| e.to_string()), Ok(Value::Int(2)));
    let broken = vm.call(&main, &[Value::Int(0)]).expect_err("n > 0 does not hold").to_string();
    assert!(broken.contains("assumption does not hold"), "{broken}");

    // without: it is a fact, and the branch `n <= 0` is gone
    let (built, report) = compile_with_config(ASSUME, BuildMode::Release, false);
    assert!(report.is_empty(), "diagnostics:\n{report}");
    let (mut built, _) = built.expect("lowered");
    optimize(&mut built);
    let text = built.text();
    let start = text.find("func.func @export_pick(").expect("exported");
    let rest = &text[start..];
    let body = &rest[..rest[1..].find("\nfunc.func ").map(|i| i + 1).unwrap_or(rest.len())];
    assert!(!body.contains("cf.cond_br"), "{body}");
}

#[test]
fn a_block_that_promises_no_resize_keeps_the_views_of_that_local() {
    let src = |promise: &str, outside: &str| {
        format!(
            "
use std.core.base
use std.core.ops
use std.core.index

main :: fn() -> i64 {{
    a: [4]i64 = [1, 2, 3, 4]
    b: [4]i64 = [5, 6, 7, 8]
    v := a.asSlice()
    {promise} unsafe {{
        a[0] = 9
    }}
    {outside}
    return v[0] + b[0]
}}
"
        )
    };
    // inside the block, for the local it names: the view stays good and sees the write
    let (_, kept) = lowered_text(&src("@contract(no_resize(a))", ""));
    assert!(kept.is_empty(), "{kept}");
    // a block that names another local promises nothing about `a`
    let (_, other) = lowered_text(&src("@contract(no_resize(b))", ""));
    assert!(other.contains("E176"), "{other}");
    // outside the block it is an ordinary write under a view
    let (_, outside) = lowered_text(&src("@contract(no_resize(a))", "a[1] = 7"));
    assert!(outside.contains("E176"), "{outside}");
}

#[test]
fn an_implementation_inherits_the_attributes_of_its_trait_method() {
    let src = |on_trait: &str, on_impl: &str| {
        format!(
            "
use std.core.base
use std.core.ops
use std.core.index

Grower :: trait {{
    {on_trait}
    bump :: fn(inout self)
}}

Buf :: struct {{ items: [4]i64 }}

extend Buf: Grower {{
    {on_impl}
    bump :: fn(inout self) {{
        self.items[0] = 9
    }}
}}

main :: fn() -> i64 {{
    b := Buf.{{ items = [1, 2, 3, 4] }}
    v := b.items.asSlice()
    b.bump()
    return v[0]
}}
"
        )
    };
    // nothing says the call keeps the view: an ordinary write under it
    let (_, none) = lowered_text(&src("", ""));
    assert!(none.contains("E176"), "{none}");
    // the trait says it, the implementation does not repeat it
    let (_, inherited) = lowered_text(&src("@loans(keep)", ""));
    assert!(inherited.is_empty(), "{inherited}");
    // the implementation says it
    let (_, own) = lowered_text(&src("", "@loans(keep)"));
    assert!(own.is_empty(), "{own}");
}

#[test]
fn a_call_through_dyn_has_the_attributes_of_the_trait_method() {
    let src = |on_trait: &str| {
        format!(
            "
use std.core.base
use std.core.ops
use std.core.index
use std.core.dyn.{{ Dyn }}

Grower :: trait {{
    {on_trait}
    bump :: fn(inout self)
}}

Buf :: struct {{ items: [4]i64 }}

extend Buf: Grower {{
    bump :: fn(inout self) {{
        self.items[0] = 9
    }}
}}

main :: fn() -> i64 {{
    b := Buf.{{ items = [1, 2, 3, 4] }}
    d := b.asDyn(Grower)
    d.bump()
    return b.items[0]
}}
"
        )
    };
    let (text, report) = lowered_text(&src("@loans(keep)\n    @semantics(writes_elements)"));
    assert!(report.is_empty(), "{report}");
    let call = text.lines().find(|l| l.contains("dyn.call")).unwrap_or_else(|| panic!("a dyn call:\n{text}"));
    assert!(call.contains("loans = \"keep\"") && call.contains("recv = \"mut\"") && call.contains("writes_elements"), "{call}");
    // nothing on the trait: nothing on the call
    let (text, _) = lowered_text(&src(""));
    let call = text.lines().find(|l| l.contains("dyn.call")).expect("a dyn call");
    assert!(!call.contains("loans"), "{call}");
}

#[test]
fn a_local_declared_in_the_block_with_the_same_name_is_not_the_one_promised() {
    let (_, report) = lowered_text(
        "
use std.core.base
use std.core.ops
use std.core.index

main :: fn() -> i64 {
    a: [4]i64 = [1, 2, 3, 4]
    v := a.asSlice()
    @contract(no_resize(a)) unsafe {
        a[0] = 9
        a: [4]i64 = [5, 6, 7, 8]
        a[1] = 1
    }
    return v[0]
}
",
    );
    // the block declares an `a` of its own, so a promise about `a` is not read as one about the outer local (the first write is to it)
    assert!(report.contains("E176"), "{report}");
}

#[test]
fn a_conflict_over_a_field_names_what_is_written_not_the_value_stored() {
    let (_, report) = lowered_text(
        "
use std.core.base
use std.core.ops
use std.core.index

Arena :: struct { buf: [8]i64, top: usize }

extend Arena {
    @borrows(self)
    view :: fn(self) -> Slice(i64) = self.buf.asSlice()
}

main :: fn() -> i64 {
    arena := Arena.{ buf = [1, 2, 3, 4, 5, 6, 7, 8], top = 0 }
    p := arena.view()
    arena.buf = [0, 0, 0, 0, 0, 0, 0, 0]
    return p[0]
}
",
    );
    assert!(report.contains("cannot assign to `arena`"), "{report}");
    assert!(!report.contains("`0`"), "{report}");
}

#[test]
fn a_container_holds_the_loan_of_the_allocator_handle_it_was_made_with() {
    // `examples/loans/region.dk`: the accepted functions run (they are in the example test); the commented one is refused
    let example = include_str!("../../../examples/loans/region.dk");
    // only the block after the marker is uncommented
    let marker = example.find("// Refused (E176)").expect("the refused example");
    let (before, after) = example.split_at(marker);
    let end = after.find("\nmain ::").expect("main follows it");
    let block: String = after[..end]
        .lines()
        .skip(1)
        .map(|l| l.strip_prefix("// ").or_else(|| l.strip_prefix("//")).unwrap_or(l))
        .collect::<Vec<_>>()
        .join("\n");
    let refused = format!("{before}{block}{}", &after[end..])
        .replace("println(f\"in scope {inScope(&arena)}, nested {nested(&arena)}\")", "println(f\"{leaks(&arena)}\")");
    let (_, report) = lowered_text(&refused);
    assert!(report.contains("E176"), "{report}");
}

#[test]
fn a_dyn_handle_holds_a_loan_of_the_object_it_was_made_from() {
    let src = |between: &str, after: &str| {
        format!(
            "
use std.core.base
use std.core.ops
use std.core.index
use std.core.dyn.{{ Dyn }}

Pool :: trait {{
    take :: fn(inout self) -> i64
}}

Arena :: struct {{ top: i64 }}

extend Arena: Pool {{
    take :: fn(inout self) -> i64 {{
        self.top = self.top + 1
        return self.top
    }}
}}

main :: fn() -> i64 {{
    arena := Arena.{{ top = 0 }}
    d := arena.asDyn(Pool)
    {between}
    r := d.take()
    {after}
    return r
}}
"
        )
    };
    // a write to the object while the handle is still used
    let (_, refused) = lowered_text(&src("arena.top = 5", ""));
    assert!(refused.contains("E176"), "{refused}");
    // after the handle's last use the object is its owner's again
    let (_, fine) = lowered_text(&src("", "arena.top = 5"));
    assert!(fine.is_empty(), "{fine}");
}

const REGION: &str = "
use std.core.base
use std.core.ops
use std.core.index
use std.core.dyn.{ Dyn }

// the attributes are on the trait once; `Arena` and every call through `Dyn(Region)` have them
Region :: trait {
    mark :: fn(in self) -> usize
    @loans(end, since = m)
    rewind :: fn(inout self, m: usize)
}

Arena :: struct { top: usize }

extend Arena: Region {
    mark :: fn(in self) -> usize = self.top
    rewind :: fn(inout self, m: usize) {
        self.top = m
    }
}

// a container keeps the allocator handle it was made with
Bag :: struct { alloc: Dyn(Region), n: i64 }

extend Bag {
    new :: fn(alloc: Dyn(Region), n: i64) -> Bag = Bag.{ alloc = alloc, n = n }
    size :: fn(self) -> i64 = self.n
}

main :: fn() -> i64 {
    arena := Arena.{ top = 0 }
    %BODY%
}
";

#[test]
fn a_container_with_a_dyn_allocator_field_cannot_outlive_a_rewind_of_it() {
    let run = |body: &str| lowered_text(&REGION.replace("%BODY%", body)).1;
    // made after the mark, used after the rewind
    let leak = run("m := arena.mark()\n    bag := Bag.new(arena.asDyn(Region), 1)\n    arena.rewind(m)\n    return bag.size()");
    assert!(leak.contains("E176"), "{leak}");
    // made before the mark: the rewind only ends what was made after it
    let older = run("bag := Bag.new(arena.asDyn(Region), 1)\n    m := arena.mark()\n    arena.rewind(m)\n    return bag.size()");
    assert!(older.is_empty(), "{older}");
    // a plain value comes out of the scope
    let plain = run("m := arena.mark()\n    bag := Bag.new(arena.asDyn(Region), 1)\n    n := bag.size()\n    arena.rewind(m)\n    return n");
    assert!(plain.is_empty(), "{plain}");
}

#[test]
fn a_rewind_through_a_dyn_handle_ends_only_what_was_made_after_its_mark() {
    let run = |body: &str| lowered_text(&REGION.replace("%BODY%", body)).1;
    // the container was made after the mark and is used after the rewind, which goes through the handle
    let leak = run("m := arena.mark()\n    d := arena.asDyn(Region)\n    bag := Bag.new(d, 1)\n    d.rewind(m)\n    return bag.size()");
    assert!(leak.contains("E176"), "{leak}");
    // made before the mark: the rewind through the handle leaves it
    let older = run("d := arena.asDyn(Region)\n    bag := Bag.new(d, 1)\n    m := d.mark()\n    d.rewind(m)\n    return bag.size()");
    assert!(older.is_empty(), "{older}");
}

/// A trait method's ranges are its implementations' too, by position: they have no clauses of their own here.
#[test]
fn a_trait_methods_range_clauses_are_inherited() {
    let src = "
use std.core.base
use std.core.ops

Tr :: trait {
    half :: fn(self, n: i64) -> i64 pre n > 0
}
S :: struct { k: i64 }
extend S: Tr {
    half :: fn(self, value: i64) -> i64 = value / 2
}
main :: fn(n: i64) -> i64 = S.{ k = 0 }.half(n)
";
    let (built, report) = compile_with_config(src, BuildMode::Debug, true);
    assert!(report.is_empty(), "diagnostics:\n{report}");
    let (built, main) = built.expect("lowered");
    let vm = Vm::new();
    vm.add_built(&built).expect("loads");
    assert_eq!(vm.call(&main, &[Value::Int(8)]).map_err(|e| e.to_string()), Ok(Value::Int(4)));
    let broken = vm.call(&main, &[Value::Int(0)]).expect_err("0 is not positive");
    assert!(broken.to_string().contains("argument 1"), "{broken}");
}
