use std::sync::Arc;

use dark_lang_diagnostics::consumer::{Consumer, StringConsumer};

use crate::{
    parser::{
        pass::{PassManager, PassRegistry, Pipeline},
        passes::register_standard,
    },
    testing::convert::run,
};

/// The report of `verify-ownership` (or the strict one) over `src`, and whether it passed.
fn check(src: &str, pass: &str) -> (String, bool) {
    let mut c = run(src);
    assert!(
        !c.has_error,
        "the source itself converts: {}",
        c.diagnostics
    );
    let capture = StringConsumer::new();
    let consumer: Arc<dyn Consumer> = capture.clone();
    let codes = dark_lang_diagnostics::code_registry();
    let mut registry = PassRegistry::new();
    register_standard(&mut registry);
    let pipeline = Pipeline::parse(pass, &registry).expect("a known pipeline");
    let mut manager = PassManager::new();
    manager.set_pipeline(pipeline).keep_going(true);
    let ok = manager
        .run(&c.ctx, &mut c.module, &consumer, &codes)
        .is_ok();
    (capture.take(), ok)
}

const DECLS: &str = "func.func private @take(memref<?xi32> {own})\n\
    func.func private @peek(memref<?xi32> {borrow}) -> i32\n\
    func.func private @fill(memref<?xi32> {mut})\n\
    func.func private @init(memref<i32> {out})\n\
    func.func private @both(memref<?xi32> {mut}, memref<?xi32> {borrow})\n";

fn ok(body: &str) {
    let (report, ok) = check(&format!("{DECLS}{body}"), "verify-ownership");
    assert!(ok, "{report}");
}

fn fails(body: &str, code: &str) {
    let (report, ok) = check(&format!("{DECLS}{body}"), "verify-ownership");
    assert!(!ok && report.contains(code), "{code}: {report}");
}

#[test]
fn an_owned_value_is_used_then_consumed_once() {
    ok(
        "func.func @f(%n: index) {\n %b = memref.alloc(%n) : memref<?xi32>\n \
        %v = func.call @peek(%b) : (memref<?xi32>) -> i32\n func.call @fill(%b) : (memref<?xi32>) -> ()\n \
        func.call @take(%b) : (memref<?xi32>) -> ()\n func.return\n}",
    );
    ok(
        "func.func @f(%n: index) {\n %b = memref.alloc(%n) : memref<?xi32>\n memref.dealloc %b : memref<?xi32>\n func.return\n}",
    );
}

#[test]
fn use_after_a_move_and_a_second_consume_are_reported() {
    fails(
        "func.func @f(%b: memref<?xi32> {own}) {\n func.call @take(%b) : (memref<?xi32>) -> ()\n \
        %v = func.call @peek(%b) : (memref<?xi32>) -> i32\n func.return\n}",
        "E163",
    );
    fails(
        "func.func @f(%b: memref<?xi32> {own}) {\n memref.dealloc %b : memref<?xi32>\n memref.dealloc %b : memref<?xi32>\n func.return\n}",
        "E163",
    );
}

#[test]
fn a_borrow_is_read_only_and_cannot_be_consumed() {
    fails(
        "func.func @f(%b: memref<?xi32> {borrow}, %i: index, %x: i32) {\n memref.store %x, %b[%i] : memref<?xi32>\n func.return\n}",
        "E165",
    );
    fails(
        "func.func @f(%b: memref<?xi32> {borrow}) {\n memref.dealloc %b : memref<?xi32>\n func.return\n}",
        "E164",
    );
    fails(
        "func.func @f(%b: memref<?xi32> {borrow}) {\n func.call @take(%b) : (memref<?xi32>) -> ()\n func.return\n}",
        "E164",
    );
    fails(
        "func.func @f(%b: memref<?xi32> {borrow}) {\n func.call @fill(%b) : (memref<?xi32>) -> ()\n func.return\n}",
        "E165",
    );
    // a mut is written and read, but not consumed
    ok(
        "func.func @f(%b: memref<?xi32> {mut}, %i: index, %x: i32) {\n memref.store %x, %b[%i] : memref<?xi32>\n func.return\n}",
    );
    fails(
        "func.func @f(%b: memref<?xi32> {mut}) {\n memref.dealloc %b : memref<?xi32>\n func.return\n}",
        "E164",
    );
}

#[test]
fn an_exclusive_argument_cannot_be_passed_twice() {
    fails(
        "func.func @f(%b: memref<?xi32> {own}) {\n func.call @both(%b, %b) : (memref<?xi32>, memref<?xi32>) -> ()\n \
        memref.dealloc %b : memref<?xi32>\n func.return\n}",
        "E166",
    );
}

#[test]
fn an_out_parameter_is_written_before_it_is_read_and_before_every_return() {
    ok(
        "func.func @f(%s: memref<i32> {out}, %v: i32) {\n memref.store %v, %s[] : memref<i32>\n func.return\n}",
    );
    fails(
        "func.func @f(%s: memref<i32> {out}) {\n func.return\n}",
        "E167",
    );
    fails(
        "func.func @f(%s: memref<i32> {out}) {\n %v = memref.load %s[] : memref<i32>\n func.return\n}",
        "E168",
    );
    // a call that takes it as out writes it
    ok(
        "func.func @f(%s: memref<i32> {out}) {\n func.call @init(%s) : (memref<i32>) -> ()\n func.return\n}",
    );
    // written on one path only
    fails(
        "func.func @f(%s: memref<i32> {out}, %c: i1, %v: i32) {\n cf.cond_br %c, ^a, ^b\n^a:\n memref.store %v, %s[] : memref<i32>\n cf.br ^b\n^b:\n func.return\n}",
        "E167",
    );
}

#[test]
fn a_buffer_nobody_drops_is_a_leak_unless_it_is_leaked_on_purpose() {
    fails(
        "func.func @f(%n: index) {\n %b = memref.alloc(%n) : memref<?xi32>\n func.return\n}",
        "E169",
    );
    ok(
        "func.func @f(%n: index) {\n %b = memref.alloc(%n) : memref<?xi32>\n memref.leak %b : memref<?xi32>\n func.return\n}",
    );
    // consumed on one path only: the other path leaks
    fails(
        "func.func @f(%b: memref<?xi32> {own}, %c: i1) {\n cf.cond_br %c, ^a, ^b\n^a:\n memref.dealloc %b : memref<?xi32>\n cf.br ^b\n^b:\n func.return\n}",
        "E169",
    );
    // leaked on that path instead
    ok(
        "func.func @f(%b: memref<?xi32> {own}, %c: i1) {\n cf.cond_br %c, ^a, ^b\n^a:\n memref.dealloc %b : memref<?xi32>\n func.return\n^b:\n memref.leak %b : memref<?xi32>\n func.return\n}",
    );
}

#[test]
fn leaking_gives_up_the_value_and_only_an_owner_can_leak() {
    // gone after: a use, a free, a second leak
    fails(
        "func.func @f(%b: memref<?xi32> {own}, %i: index) -> i32 {\n memref.leak %b : memref<?xi32>\n %v = memref.load %b[%i] : memref<?xi32>\n func.return %v : i32\n}",
        "E163",
    );
    fails(
        "func.func @f(%b: memref<?xi32> {own}) {\n memref.leak %b : memref<?xi32>\n memref.dealloc %b : memref<?xi32>\n func.return\n}",
        "E163",
    );
    fails(
        "func.func @f(%b: memref<?xi32> {own}) {\n memref.leak %b : memref<?xi32>\n memref.leak %b : memref<?xi32>\n func.return\n}",
        "E163",
    );
    // what is not owned is not leaked
    fails(
        "func.func @f(%b: memref<?xi32> {borrow}) {\n memref.leak %b : memref<?xi32>\n func.return\n}",
        "E164",
    );
    fails(
        "func.func @f() {\n %s = memref.alloca() : memref<4xi32>\n memref.leak %s : memref<4xi32>\n func.return\n}",
        "E173",
    );
}

#[test]
fn views_taken_before_a_leak_stay_valid_and_the_view_it_returns_is_never_freed() {
    // the parent never dies, so a view of it can be used after
    ok(
        "func.func @f(%i: index, %x: i32) {\n %s = memref.alloc() : memref<struct<a: i32, b: i32>>\n %a = memref.field %s, a : memref<struct<a: i32, b: i32>> to memref<i32>\n \
        memref.leak %s : memref<struct<a: i32, b: i32>>\n memref.store %x, %a[] : memref<i32>\n func.return\n}",
    );
    // the result is read, written, stored and returned, and not freed or given away
    ok(
        "func.func @f(%n: index) -> memref<?xi32> {\n %b = memref.alloc(%n) : memref<?xi32>\n %s = memref.leak %b : memref<?xi32>\n func.return %s : memref<?xi32>\n}",
    );
    fails(
        "func.func @f(%n: index) {\n %b = memref.alloc(%n) : memref<?xi32>\n %s = memref.leak %b : memref<?xi32>\n memref.dealloc %s : memref<?xi32>\n func.return\n}",
        "E164",
    );
    fails(
        "func.func @f(%n: index) {\n %b = memref.alloc(%n) : memref<?xi32>\n %s = memref.leak %b : memref<?xi32>\n func.call @take(%s) : (memref<?xi32>) -> ()\n func.return\n}",
        "E164",
    );
}

#[test]
fn an_owned_result_is_owned_by_the_caller_and_a_return_moves_it() {
    let decl = "func.func private @make(index) -> memref<?xi32> attributes {res_attrs = [{own}]}\n";
    let (report, ok1) = check(
        &format!(
            "{DECLS}{decl}func.func @f(%n: index) {{\n %b = func.call @make(%n) : (index) -> memref<?xi32>\n \
        func.call @take(%b) : (memref<?xi32>) -> ()\n func.return\n}}"
        ),
        "verify-ownership",
    );
    assert!(ok1, "{report}");
    let (report, ok2) = check(
        &format!(
            "{DECLS}{decl}func.func @f(%n: index) {{\n %b = func.call @make(%n) : (index) -> memref<?xi32>\n func.return\n}}"
        ),
        "verify-ownership",
    );
    assert!(!ok2 && report.contains("E169"), "{report}");
    // returned as {own}: moved out, so not a leak and not usable afterwards
    ok(
        "func.func @g(%n: index) -> memref<?xi32> attributes {res_attrs = [{own}]} {\n %b = memref.alloc(%n) : memref<?xi32>\n func.return %b : memref<?xi32>\n}",
    );
}

#[test]
fn a_cast_moves_ownership_and_a_branch_passes_it_on() {
    ok(
        "func.func @f(%b: memref<4xi32> {own}) {\n %c = memref.cast %b : memref<4xi32> to memref<?xi32>\n func.call @take(%c) : (memref<?xi32>) -> ()\n func.return\n}",
    );
    fails(
        "func.func @f(%b: memref<4xi32> {own}) {\n %c = memref.cast %b : memref<4xi32> to memref<?xi32>\n memref.dealloc %b : memref<4xi32>\n func.return\n}",
        "E163",
    );
    ok(
        "func.func @f(%b: memref<?xi32> {own}) {\n cf.br ^next(%b : memref<?xi32>)\n^next(%c: memref<?xi32>):\n memref.dealloc %c : memref<?xi32>\n func.return\n}",
    );
}

#[test]
fn a_mode_on_a_scalar_or_two_modes_are_reported() {
    let (report, ok) = check("func.func private @f(i32 {own})", "verify-ownership");
    assert!(!ok && report.contains("E171"), "{report}");
    let (report, ok) = check(
        "func.func private @f(memref<4xi32> {own, borrow})",
        "verify-ownership",
    );
    assert!(!ok && report.contains("E171"), "{report}");
}

const VIEWS: &str = "func.func private @two(memref<i32> {mut}, memref<i32> {mut})\nfunc.func private @mix(memref<i32> {mut}, memref<i32> {borrow})\n\
    func.func private @whole(memref<struct<a: i32, b: i32>> {mut}, memref<i32> {mut})\n";
const S: &str = "memref<struct<a: i32, b: i32>>";

#[test]
fn two_fields_of_one_struct_are_lent_at_once_without_a_conflict() {
    ok(&format!(
        "{VIEWS}func.func @f() {{\n %s = memref.alloc() : {S}\n %a = memref.field %s, a : {S} to memref<i32>\n %b = memref.field %s, b : {S} to memref<i32>\n \
        func.call @two(%a, %b) : (memref<i32>, memref<i32>) -> ()\n memref.dealloc %s : {S}\n func.return\n}}"
    ));
    // the same of a struct that was given
    ok(&format!(
        "{VIEWS}func.func @f(%s: {S} {{mut}}) {{\n %a = memref.field %s, a : {S} to memref<i32>\n %b = memref.field %s, b : {S} to memref<i32>\n \
        func.call @two(%a, %b) : (memref<i32>, memref<i32>) -> ()\n func.return\n}}"
    ));
}

#[test]
fn the_same_field_twice_or_a_field_and_its_whole_conflict() {
    fails(
        &format!(
            "{VIEWS}func.func @f(%s: {S} {{mut}}) {{\n %x = memref.field %s, a : {S} to memref<i32>\n %y = memref.field %s, a : {S} to memref<i32>\n \
        func.call @mix(%x, %y) : (memref<i32>, memref<i32>) -> ()\n func.return\n}}"
        ),
        "E166",
    );
    fails(
        &format!(
            "{VIEWS}func.func @f(%s: {S} {{mut}}) {{\n %x = memref.field %s, a : {S} to memref<i32>\n \
        func.call @whole(%s, %x) : ({S}, memref<i32>) -> ()\n func.return\n}}"
        ),
        "E166",
    );
}

/// A struct in memory is passed by the address of a field, and its first field by its own address: what each parameter says it
/// points at (`dereferenceable`) is what the callee reaches, so two that are apart are two arguments.
#[test]
fn addresses_into_one_slot_conflict_only_where_their_bytes_overlap() {
    let program = |at: u32| {
        format!(
            "func.func private @two(!llvm.ptr {{borrow, dereferenceable = 16 : i64}}, !llvm.ptr {{mut, dereferenceable = 8 : i64}})
func.func @f() {{
  %one = arith.constant 1 : i64
  %s = llvm.alloca %one x struct<a: i64, b: i64, c: i64> : (i64) -> !llvm.ptr
  %p = llvm.getelementptr %s[{at}] {{inbounds}} : (!llvm.ptr) -> !llvm.ptr, i8
  func.call @two(%p, %s) : (!llvm.ptr, !llvm.ptr) -> ()
  func.return
}}"
        )
    };
    ok(&program(8));
    fails(&program(4), "E166");
}

#[test]
fn a_view_of_a_field_has_the_rights_of_its_whole_but_cannot_be_freed() {
    // read only whole: no write through the field
    fails(
        &format!(
            "func.func @f(%s: {S} {{borrow}}, %x: i32) {{\n %a = memref.field %s, a : {S} to memref<i32>\n memref.store %x, %a[] : memref<i32>\n func.return\n}}"
        ),
        "E165",
    );
    // an owned whole: the field can be written, not freed
    ok(&format!(
        "func.func @f(%s: {S} {{mut}}, %x: i32) {{\n %a = memref.field %s, a : {S} to memref<i32>\n memref.store %x, %a[] : memref<i32>\n func.return\n}}"
    ));
    fails(
        &format!(
            "func.func @f() {{\n %s = memref.alloc() : {S}\n %a = memref.field %s, a : {S} to memref<i32>\n memref.dealloc %a : memref<i32>\n memref.dealloc %s : {S}\n func.return\n}}"
        ),
        "E164",
    );
    // a view of a stack slot does not leave the frame
    fails(
        &format!(
            "func.func @f() -> memref<i32> {{\n %s = memref.alloca() : {S}\n %a = memref.field %s, a : {S} to memref<i32>\n func.return %a : memref<i32>\n}}"
        ),
        "E173",
    );
}

const P: &str = "struct<a: memref<?xi32>, b: memref<?xi32>>";

fn pair(body: &str) -> String {
    format!(
        "func.func @f(%n: index) {{\n %x = memref.alloc(%n) : memref<?xi32>\n %y = memref.alloc(%n) : memref<?xi32>\n {body}\n}}"
    )
}

#[test]
fn a_struct_owns_the_buffers_moved_into_it_and_the_leak_check_sees_them() {
    // dropped by taking it apart
    ok(&pair(&format!(
        "%s = struct.make %x, %y : {P}\n %a, %b = struct.unpack %s : {P}\n memref.dealloc %a : memref<?xi32>\n memref.dealloc %b : memref<?xi32>\n func.return"
    )));
    // nobody took it apart
    fails(
        &pair(&format!("%s = struct.make %x, %y : {P}\n func.return")),
        "E169",
    );
    // a buffer in two structs
    fails(
        &pair(&format!(
            "%s = struct.make %x, %y : {P}\n %t = struct.make %x, %y : {P}\n func.return"
        )),
        "E163",
    );
    // used after it moved in
    fails(
        &pair(&format!(
            "%s = struct.make %x, %y : {P}\n memref.dealloc %x : memref<?xi32>\n func.return"
        )),
        "E163",
    );
}

#[test]
fn a_buffer_can_be_lent_to_a_struct_and_stays_owned() {
    ok(&pair(&format!(
        "%s = struct.make %x, %y {{borrow = [\"a\"], mut = [\"b\"]}} : {P}\n %v = struct.extract %s, a : {P}\n \
         %r = func.call @peek(%v) : (memref<?xi32>) -> i32\n memref.dealloc %x : memref<?xi32>\n memref.dealloc %y : memref<?xi32>\n func.return"
    )));
    // the lent buffer is still the owner's to free
    fails(
        &pair(&format!(
            "%s = struct.make %x, %y {{borrow = [\"a\", \"b\"]}} : {P}\n func.return"
        )),
        "E169",
    );
}

#[test]
fn a_view_stays_a_view_inside_a_struct() {
    let decl = format!(
        "func.func @f(%x: memref<?xi32> {{borrow}}, %y: memref<?xi32> {{mut}}) {{\n %s = struct.make %x, %y : {P}\n "
    );
    // lent for the call, so it cannot be given away through the struct
    ok(&format!(
        "{decl}%a = struct.extract %s, a : {P}\n %b = struct.extract %s, b {{mut}} : {P}\n func.call @fill(%b) : (memref<?xi32>) -> ()\n func.return\n}}"
    ));
    fails(
        &format!("{decl}%a = struct.extract %s, a {{own}} : {P}\n func.return\n}}"),
        "E164",
    );
    fails(
        &format!(
            "{decl}%a = struct.extract %s, a : {P}\n func.call @fill(%a) : (memref<?xi32>) -> ()\n func.return\n}}"
        ),
        "E165",
    );
    fails(
        &format!(
            "{decl}%a, %b = struct.unpack %s : {P}\n func.call @take(%a) : (memref<?xi32>) -> ()\n func.return\n}}"
        ),
        "E164",
    );
}

#[test]
fn taking_a_field_out_leaves_the_struct_partly_moved() {
    let make =
        format!("%s = struct.make %x, %y : {P}\n %a = struct.extract %s, a {{own}} : {P}\n ");
    // the one left is still owned
    fails(
        &pair(&format!(
            "{make}memref.dealloc %a : memref<?xi32>\n func.return"
        )),
        "E169",
    );
    // both taken
    ok(&pair(&format!(
        "{make}%b = struct.extract %s, b {{own}} : {P}\n memref.dealloc %a : memref<?xi32>\n memref.dealloc %b : memref<?xi32>\n func.return"
    )));
    // the same field twice, and the whole after a part
    fails(
        &pair(&format!(
            "{make}%c = struct.extract %s, a : {P}\n func.return"
        )),
        "E163",
    );
    fails(
        &pair(&format!(
            "{make}%p, %q = struct.unpack %s : {P}\n func.return"
        )),
        "E163",
    );
    // the other field is still there to read
    ok(&pair(&format!(
        "{make}%v = struct.extract %s, b : {P}\n %r = func.call @peek(%v) : (memref<?xi32>) -> i32\n \
        %b = struct.extract %s, b {{own}} : {P}\n memref.dealloc %a : memref<?xi32>\n memref.dealloc %b : memref<?xi32>\n func.return"
    )));
}

#[test]
fn inserting_over_an_owned_field_leaks_it() {
    let make = format!("%s = struct.make %x, %y : {P}\n %z = memref.alloc(%n) : memref<?xi32>\n ");
    fails(
        &pair(&format!(
            "{make}%t = struct.insert %z into %s, a : {P}\n func.return"
        )),
        "E175",
    );
    // taken out first, then replaced
    ok(&pair(&format!(
        "{make}%old = struct.extract %s, a {{own}} : {P}\n memref.dealloc %old : memref<?xi32>\n %t = struct.insert %z into %s, a : {P}\n \
         %p, %q = struct.unpack %t : {P}\n memref.dealloc %p : memref<?xi32>\n memref.dealloc %q : memref<?xi32>\n func.return"
    )));
}

#[test]
fn a_mode_on_a_struct_applies_to_the_buffers_in_it() {
    // owned: take it apart, or give it on
    ok(&format!(
        "func.func private @eat({P} {{own}})\nfunc.func @f(%s: {P} {{own}}) {{\n func.call @eat(%s) : ({P}) -> ()\n func.return\n}}"
    ));
    fails(
        &format!("func.func @f(%s: {P} {{own}}) {{\n func.return\n}}"),
        "E169",
    );
    fails(
        &format!(
            "func.func private @eat({P} {{own}})\nfunc.func @f(%s: {P} {{borrow}}) {{\n func.call @eat(%s) : ({P}) -> ()\n func.return\n}}"
        ),
        "E164",
    );
    // a struct of plain data has no buffer for a mode to describe
    fails(
        "func.func @f(%s: struct<a: i32, b: i32> {own}) {\n func.return\n}",
        "E171",
    );
}

#[test]
fn a_struct_cannot_carry_a_stack_slot_out_of_its_frame() {
    fails(
        &format!(
            "func.func @f(%n: index) -> {P} {{\n %x = memref.alloca(%n) : memref<?xi32>\n %y = memref.alloca(%n) : memref<?xi32>\n %s = struct.make %x, %y : {P}\n func.return %s : {P}\n}}"
        ),
        "E173",
    );
}

const A: &str = "struct<m: memref<?xi32>>";
const B: &str = "struct<a: struct<m: memref<?xi32>>, v: memref<?xi32>>";
const FIELD: &str = "memref<struct<a: i32, b: i32>>";

fn one(body: &str) -> String {
    format!("func.func @f(%n: index) {{\n %x = memref.alloc(%n) : memref<?xi32>\n {body}\n}}")
}

#[test]
fn a_struct_that_holds_a_mut_loan_forbids_a_borrow_of_the_same_buffer() {
    // struct A lends x exclusively, and struct B holds A and a borrow of x
    fails(
        &one(&format!(
            "%a = struct.make %x {{mut = [\"m\"]}} : {A}\n %b = struct.make %a, %x {{borrow = [\"v\"]}} : {B}\n memref.dealloc %x : memref<?xi32>\n func.return"
        )),
        "E176",
    );
    // the other way round: the borrow is held while A takes the buffer exclusively
    fails(
        &one(&format!(
            "%v = struct.make %x {{borrow = [\"m\"]}} : {A}\n %a = struct.make %x {{mut = [\"m\"]}} : {A}\n %r = struct.extract %v, m : {A}\n \
         %s = struct.extract %a, m : {A}\n memref.dealloc %x : memref<?xi32>\n func.return"
        )),
        "E176",
    );
    // A is finished with before x is borrowed again
    ok(&one(&format!(
        "%a = struct.make %x {{mut = [\"m\"]}} : {A}\n %m = struct.extract %a, m {{mut}} : {A}\n func.call @fill(%m) : (memref<?xi32>) -> ()\n \
         %v = struct.make %x {{borrow = [\"m\"]}} : {A}\n %r = struct.extract %v, m : {A}\n %p = func.call @peek(%r) : (memref<?xi32>) -> i32\n \
         memref.dealloc %x : memref<?xi32>\n func.return"
    )));
}

#[test]
fn a_loan_stops_the_owner_from_freeing_writing_or_reading_while_it_is_held() {
    let lend = format!("%s = struct.make %x {{mut = [\"m\"]}} : {A}\n ");
    let later = format!(
        "%v = struct.extract %s, m : {A}\n %r = func.call @peek(%v) : (memref<?xi32>) -> i32\n "
    );
    // freed, read and written while the loan is used afterwards
    fails(
        &one(&format!(
            "{lend}memref.dealloc %x : memref<?xi32>\n {later}func.return"
        )),
        "E176",
    );
    fails(
        &one(&format!(
            "{lend}%p = func.call @peek(%x) : (memref<?xi32>) -> i32\n {later}memref.dealloc %x : memref<?xi32>\n func.return"
        )),
        "E176",
    );
    fails(
        &one(&format!(
            "{lend}func.call @fill(%x) : (memref<?xi32>) -> ()\n {later}memref.dealloc %x : memref<?xi32>\n func.return"
        )),
        "E176",
    );
    // the same after the last use of the loan
    ok(&one(&format!(
        "{lend}{later}func.call @fill(%x) : (memref<?xi32>) -> ()\n memref.dealloc %x : memref<?xi32>\n func.return"
    )));
    // a loan that is only read allows reading
    ok(&one(&format!(
        "%s = struct.make %x {{borrow = [\"m\"]}} : {A}\n %p = func.call @peek(%x) : (memref<?xi32>) -> i32\n {later}memref.dealloc %x : memref<?xi32>\n func.return"
    )));
    fails(
        &one(&format!(
            "%s = struct.make %x {{borrow = [\"m\"]}} : {A}\n func.call @fill(%x) : (memref<?xi32>) -> ()\n {later}memref.dealloc %x : memref<?xi32>\n func.return"
        )),
        "E176",
    );
}

#[test]
fn a_view_of_a_buffer_a_struct_owns_is_held_until_its_last_use() {
    let make = format!("%s = struct.make %x : {A}\n %v = struct.extract %s, m : {A}\n ");
    // the struct is taken apart while the view of its field is still used
    fails(
        &one(&format!(
            "{make}%q = struct.unpack %s : {A}\n %r = func.call @peek(%v) : (memref<?xi32>) -> i32\n memref.dealloc %q : memref<?xi32>\n func.return"
        )),
        "E176",
    );
    ok(&one(&format!(
        "{make}%r = func.call @peek(%v) : (memref<?xi32>) -> i32\n %q = struct.unpack %s : {A}\n memref.dealloc %q : memref<?xi32>\n func.return"
    )));
}

#[test]
fn views_of_one_buffer_are_checked_against_each_other_by_what_they_name() {
    let head = format!("func.func @f(%s: {FIELD} {{mut}}) {{\n");
    // different fields of a struct do not conflict, however long they live
    ok(&format!(
        "{head} %a = memref.field %s, a : {FIELD} to memref<i32>\n %b = memref.field %s, b : {FIELD} to memref<i32>\n \
        %x = memref.load %a[] : memref<i32>\n memref.store %x, %b[] : memref<i32>\n memref.store %x, %a[] : memref<i32>\n func.return\n}}"
    ));
    // the same field twice, the first still used
    fails(
        &format!(
            "{head} %a = memref.field %s, a : {FIELD} to memref<i32>\n %b = memref.field %s, a : {FIELD} to memref<i32>\n \
        %x = memref.load %b[] : memref<i32>\n memref.store %x, %a[] : memref<i32>\n func.return\n}}"
        ),
        "E176",
    );
    // the first is finished with
    ok(&format!(
        "{head} %a = memref.field %s, a : {FIELD} to memref<i32>\n %x = memref.load %a[] : memref<i32>\n \
        %b = memref.field %s, a : {FIELD} to memref<i32>\n memref.store %x, %b[] : memref<i32>\n func.return\n}}"
    ));
}

#[test]
fn a_returned_view_must_be_of_memory_the_caller_lent() {
    let ret = "-> memref<i32> attributes {res_attrs = [{mut}]}";
    // a view of a lent struct
    ok(&format!(
        "func.func @f(%s: {FIELD} {{mut}}) {ret} {{\n %a = memref.field %s, a : {FIELD} to memref<i32>\n func.return %a : memref<i32>\n}}"
    ));
    // a view of what this function owns, or of its stack
    fails(
        &format!(
            "func.func @f() {ret} {{\n %s = memref.alloc() : {FIELD}\n %a = memref.field %s, a : {FIELD} to memref<i32>\n func.return %a : memref<i32>\n}}"
        ),
        "E177",
    );
    fails(
        &format!(
            "func.func @f() {ret} {{\n %s = memref.alloca() : {FIELD}\n %a = memref.field %s, a : {FIELD} to memref<i32>\n func.return %a : memref<i32>\n}}"
        ),
        "E177",
    );
    fails(
        &format!(
            "func.func @f(%s: {FIELD} {{own}}) {ret} {{\n %a = memref.field %s, a : {FIELD} to memref<i32>\n func.return %a : memref<i32>\n}}"
        ),
        "E177",
    );
    // a struct that holds a view of a local carries the same problem out
    fails(
        &format!(
            "func.func @f(%n: index) -> {A} {{\n %x = memref.alloc(%n) : memref<?xi32>\n %s = struct.make %x {{borrow = [\"m\"]}} : {A}\n func.return %s : {A}\n}}"
        ),
        "E177",
    );
    // the buffer itself, given away, is not a view
    ok(
        "func.func @f(%n: index) -> memref<?xi32> attributes {res_attrs = [{own}]} {\n %x = memref.alloc(%n) : memref<?xi32>\n func.return %x : memref<?xi32>\n}",
    );
}

#[test]
fn a_view_a_call_returns_holds_a_loan_of_what_it_was_lent() {
    let pick = "func.func private @pick(memref<?xi32> {mut}) -> memref<?xi32> attributes {res_attrs = [{mut}]}\n";
    let call = "%v = func.call @pick(%x) : (memref<?xi32>) -> memref<?xi32>\n ";
    // freed while the returned view is still used
    fails(
        &format!(
            "{pick}{}",
            one(&format!(
                "{call}memref.dealloc %x : memref<?xi32>\n func.call @fill(%v) : (memref<?xi32>) -> ()\n func.return"
            ))
        ),
        "E176",
    );
    ok(&format!(
        "{pick}{}",
        one(&format!(
            "{call}func.call @fill(%v) : (memref<?xi32>) -> ()\n memref.dealloc %x : memref<?xi32>\n func.return"
        ))
    ));
}

const W: &str = "memref<4xi32, strided<[1], offset: ?>>";
const WIN: &str = "func.func private @poke(memref<4xi32, strided<[1], offset: ?>> {mut})\n\
    func.func private @two(memref<4xi32, strided<[1], offset: ?>> {mut}, memref<4xi32, strided<[1], offset: ?>> {mut})\n";

/// A function over a buffer of eight, with `body` after the windows it names.
fn windows(body: &str) -> String {
    format!(
        "{WIN}func.func @f(%i: index) {{\n %x = memref.alloc() : memref<8xi32>\n {body}\n memref.dealloc %x : memref<8xi32>\n func.return\n}}"
    )
}

fn view(name: &str, offset: &str, size: &str, stride: &str) -> String {
    let ty = if size == "4" {
        W.to_owned()
    } else {
        format!("memref<{size}xi32, strided<[{stride}], offset: ?>>")
    };
    format!("%{name} = memref.subview %x[{offset}][{size}][{stride}] : memref<8xi32> to {ty}\n ")
}

fn poke(names: &[&str]) -> String {
    names
        .iter()
        .map(|n| format!("func.call @poke(%{n}) : ({W}) -> ()\n "))
        .collect()
}

#[test]
fn windows_onto_one_buffer_conflict_only_where_they_share_an_element() {
    let (lo, hi) = (view("lo", "0", "4", "1"), view("hi", "4", "4", "1"));
    // apart: both lent exclusively at once
    ok(&windows(&format!("{lo}{hi}{}", poke(&["lo", "hi", "lo"]))));
    ok(&windows(&format!(
        "{lo}{hi}func.call @two(%lo, %hi) : ({W}, {W}) -> ()"
    )));
    // overlapping: the first is still used when the second is taken
    let mid = view("mid", "2", "4", "1");
    fails(
        &windows(&format!("{lo}{mid}{}", poke(&["mid", "lo"]))),
        "E176",
    );
    // the first is finished with
    ok(&windows(&format!(
        "{lo}{}{mid}{}",
        poke(&["lo"]),
        poke(&["mid"])
    )));
    // the same elements twice
    fails(
        &windows(&format!("{lo}{hi}{mid}{}", poke(&["hi", "mid", "lo"]))),
        "E176",
    );
}

#[test]
fn windows_that_step_over_each_other_do_not_conflict() {
    // elements 0, 2, 4, 6 and 1, 3, 5, 7
    let (even, odd) = (view("even", "0", "4", "2"), view("odd", "1", "4", "2"));
    ok(&windows(&format!(
        "{even}{odd}func.call @two(%even, %odd) : ({W}, {W}) -> ()"
    ))
    .replace("strided<[1]", "strided<[2]"));
    // elements 0, 2, 4, 6 and 2, 5, 8..: they meet at 2
    let (a, b) = (view("a", "0", "4", "2"), view("b", "2", "4", "2"));
    fails(
        &windows(&format!("{a}{b}func.call @two(%a, %b) : ({W}, {W}) -> ()"))
            .replace("strided<[1]", "strided<[2]"),
        "E166",
    );
}

#[test]
fn a_window_whose_place_is_only_known_at_run_time_may_be_anywhere() {
    let (lo, dynamic) = (view("lo", "0", "4", "1"), view("any", "%i", "4", "1"));
    fails(
        &windows(&format!("{lo}{dynamic}{}", poke(&["any", "lo"]))),
        "E176",
    );
}

#[test]
fn a_window_onto_a_window_is_a_window_onto_the_buffer() {
    let small = "memref<2xi32, strided<[1], offset: ?>>";
    let decls = format!("func.func private @poke2({small} {{mut}})\n");
    let head = format!(
        "{}{}",
        view("lo", "0", "4", "1"),
        format!("%two = memref.subview %lo[2][2][1] : {W} to {small}\n ")
    );
    let tail = |win: &str| {
        format!(
            "{decls}{}",
            windows(&format!(
                "{head}{win}func.call @poke2(%two) : ({small}) -> ()"
            ))
        )
    };
    // elements 2 and 3 of the buffer are apart from 4 to 7
    ok(&tail(&format!(
        "{}func.call @poke(%hi) : ({W}) -> ()\n ",
        view("hi", "4", "4", "1")
    )));
    // but not from 3 to 6
    fails(
        &tail(&format!(
            "{}func.call @poke(%mid) : ({W}) -> ()\n ",
            view("mid", "3", "4", "1")
        )),
        "E176",
    );
}

#[test]
fn a_window_is_never_freed_and_keeps_its_buffer_alive() {
    let lo = view("lo", "0", "4", "1");
    // freed while the window is still used
    fails(
        &format!(
            "{WIN}func.func @f() {{\n %x = memref.alloc() : memref<8xi32>\n {lo}memref.dealloc %x : memref<8xi32>\n {}func.return\n}}",
            poke(&["lo"])
        ),
        "E176",
    );
    fails(&windows(&format!("{lo}memref.dealloc %lo : {W}")), "E164");
    // returned: a window onto what this function owns
    fails(
        &format!(
            "func.func @f() -> {W} attributes {{res_attrs = [{{mut}}]}} {{\n %x = memref.alloc() : memref<8xi32>\n {}func.return %lo : {W}\n}}",
            view("lo", "0", "4", "1")
        ),
        "E177",
    );
    // a window onto something that was lent may be returned
    ok(&format!(
        "func.func @f(%x: memref<8xi32> {{mut}}) -> {W} attributes {{res_attrs = [{{mut}}]}} {{\n {}func.return %lo : {W}\n}}",
        view("lo", "0", "4", "1")
    ));
}

#[test]
fn windows_that_start_at_the_same_value_are_compared_by_their_constants() {
    let w2 = "memref<2xi32, strided<[1], offset: ?>>";
    let decl = format!(
        "func.func private @poke2({w2} {{mut}})\nfunc.func private @pair({w2} {{mut}}, {w2} {{mut}})\n"
    );
    let at = |name: &str, offset: &str| {
        format!("%{name} = memref.subview %x[{offset}][2][1] : memref<8xi32> to {w2}\n ")
    };
    let head = "%c1 = arith.constant 1 : index\n %c2 = arith.constant 2 : index\n %j = arith.addi %i, %c2 : index\n ";
    let call = |names: &[&str]| {
        names
            .iter()
            .map(|n| format!("func.call @poke2(%{n}) : ({w2}) -> ()\n "))
            .collect::<String>()
    };
    let body = |wins: String, names: &[&str]| {
        format!("{decl}{}", windows(&format!("{head}{wins}{}", call(names))))
    };
    // %i and %i + 2 are two apart, whatever %i is
    ok(&body(
        format!("{}{}", at("a", "%i"), at("b", "%j")),
        &["a", "b"],
    ));
    // %i and %i + 1 are not
    fails(
        &body(
            format!("{}{}", at("a", "%i"), at("c", "%j").replace("%j", "%k")).replace("%k", "%i"),
            &["a", "c"],
        ),
        "E176",
    );
    // a constant held in a value is the constant
    ok(&body(
        format!("{}{}", at("a", "0"), at("b", "%c2")),
        &["a", "b"],
    ));
    // a value of unknown relation to the other
    fails(
        &format!(
            "{decl}func.func @f(%i: index, %j: index) {{\n %x = memref.alloc() : memref<8xi32>\n {}{}{}memref.dealloc %x : memref<8xi32>\n func.return\n}}",
            at("a", "%i"),
            at("b", "%j"),
            call(&["a", "b"])
        ),
        "E176",
    );
}

#[test]
fn a_window_that_steps_backwards_covers_the_elements_it_visits() {
    // the source has no negative numbers in a layout, but a front end can build one
    let dims = |text: &str| super::window_dims(text).expect("a window");
    // 1, 0 and 5, 4
    assert!(super::windows_disjoint(&dims("#1:2:-1"), &dims("#5:2:-1")));
    // 1, 0 and 2, 1
    assert!(!super::windows_disjoint(&dims("#1:2:-1"), &dims("#2:2:-1")));
    // 6, 4, 2, 0 and 5, 3, 1: interleaved
    assert!(super::windows_disjoint(&dims("#6:4:-2"), &dims("#5:3:-2")));
    // 0, 2 and 1: the ranges meet, the cells do not
    assert!(super::windows_disjoint(&dims("#0:2:2"), &dims("#1:1:1")));
    // 4, 6 and 5
    assert!(super::windows_disjoint(&dims("#4:2:2"), &dims("#5:1:1")));
    // 0, 2 and 2
    assert!(!super::windows_disjoint(&dims("#0:2:2"), &dims("#2:1:1")));
    // a step of zero is unknown
    assert!(!super::windows_disjoint(&dims("#0:2:0"), &dims("#5:2:1")));
}

#[test]
fn views_that_are_only_read_do_not_exclude_each_other() {
    let head = format!("func.func @f(%s: {FIELD} {{mut}}) {{\n");
    let read = |name: &str| format!("%{name} = memref.field %s, a : {FIELD} to memref<i32>\n ");
    // both are loaded from
    ok(&format!(
        "{head} {}{}%x = memref.load %a[] : memref<i32>\n %y = memref.load %b[] : memref<i32>\n %z = memref.load %a[] : memref<i32>\n func.return\n}}",
        read("a"),
        read("b")
    ));
    // one of them is written
    fails(
        &format!(
            "{head} {}{}%x = memref.load %b[] : memref<i32>\n memref.store %x, %a[] : memref<i32>\n %y = memref.load %b[] : memref<i32>\n func.return\n}}",
            read("a"),
            read("b")
        ),
        "E176",
    );
    // reading the whole while a view is only read
    ok(&format!("func.func @f(%s: {FIELD} {{mut}}) {{\n {}%x = memref.load %a[] : memref<i32>\n func.call @whole(%s, %a) : ({FIELD}, memref<i32>) -> ()\n func.return\n}}", read("a")).replace("func.func @f", &format!("{VIEWS}func.func @f")).replace("@whole(%s, %a) : (memref<struct<a: i32, b: i32>>, memref<i32>)", "@peek1(%a) : (memref<i32>)").replace(&format!("{VIEWS}"), "func.func private @peek1(memref<i32> {borrow})\n"));
}

#[test]
fn a_result_can_say_which_parameters_it_is_a_view_of() {
    let w = "memref<?xi32>";
    let pick = format!(
        "func.func private @pick({w} {{mut}}, {w} {{borrow}}) -> {w} attributes {{res_attrs = [{{mut, from = [0]}}]}}\n"
    );
    let call = |tail: &str| {
        format!(
            "{pick}func.func @f(%n: index) {{\n %x = memref.alloc(%n) : {w}\n %y = memref.alloc(%n) : {w}\n %v = func.call @pick(%x, %y) : ({w}, {w}) -> {w}\n {tail}\n func.return\n}}"
        )
    };
    // only %x is lent to the result: %y may go while the result is used
    ok(&call(&format!(
        "memref.dealloc %y : {w}\n func.call @fill(%v) : ({w}) -> ()\n memref.dealloc %x : {w}"
    )));
    fails(
        &call(&format!(
            "memref.dealloc %x : {w}\n func.call @fill(%v) : ({w}) -> ()\n memref.dealloc %y : {w}"
        )),
        "E176",
    );
    // the callee keeps to what it says
    let decl = format!(
        "func.func @g(%a: {w} {{mut}}, %b: {w} {{mut}}) -> {w} attributes {{res_attrs = [{{mut, from = [0]}}]}} {{\n func.return %{{}} : {w}\n}}"
    );
    ok(&decl.replace("%{}", "%a"));
    ok(&decl
        .replace("%{}", "%b")
        .replace("func.return %b", "func.return %b")
        .replace(&format!("{{mut, from = [0]}}"), "{mut}"));
    let views = |p: &str| {
        format!(
            "func.func @g(%a: memref<8xi32> {{mut}}, %b: memref<8xi32> {{mut}}) -> {W} attributes {{res_attrs = [{{mut, from = [0]}}]}} {{\n %x = memref.subview %{p}[0][4][1] : memref<8xi32> to {W}\n func.return %x : {W}\n}}"
        )
    };
    ok(&views("a"));
    fails(&views("b"), "E178");
}

#[test]
fn strip_removes_the_markers_of_aggregate_ops() {
    let src = one(&format!(
        "%s = struct.make %x {{mut = [\"m\"]}} : {A}\n %v = struct.extract %s, m {{mut}} : {A}\n func.call @fill(%v) : (memref<?xi32>) -> ()\n memref.dealloc %x : memref<?xi32>\n func.return"
    ));
    let (report, passed) = check(
        &format!("{DECLS}{src}"),
        "verify-ownership, strip-ownership",
    );
    assert!(passed, "{report}");
    let mut c = run(&format!("{DECLS}{src}"));
    let capture = StringConsumer::new();
    let consumer: Arc<dyn Consumer> = capture.clone();
    let codes = dark_lang_diagnostics::code_registry();
    let mut registry = PassRegistry::new();
    register_standard(&mut registry);
    let mut manager = PassManager::new();
    manager
        .set_pipeline(
            Pipeline::parse("verify-ownership, strip-ownership", &registry).expect("known"),
        )
        .keep_going(true);
    manager
        .run(&c.ctx, &mut c.module, &consumer, &codes)
        .expect("passes");
    let mut text = String::new();
    crate::parser::ir::dumper::Writer::new(&mut text)
        .write_module(&c.ctx, &c.module)
        .expect("prints");
    assert!(
        text.contains("struct.make") && !text.contains("mut = ") && !text.contains("{mut}"),
        "{text}"
    );
}

const SLOT: &str = "memref<memref<?xi32>>";
const HOLDER: &str = "memref<struct<a: memref<?xi32>, k: i32>>";

fn slot(body: &str) -> String {
    format!(
        "func.func @f(%n: index) {{\n %b = memref.alloc(%n) : memref<?xi32>\n %c = memref.alloc() : {SLOT}\n {body}\n}}"
    )
}

#[test]
fn a_buffer_stored_in_memory_is_owned_by_it_until_it_is_moved_out() {
    let put = format!("memref.store %b, %c[] : {SLOT}\n ");
    let free = format!("memref.dealloc %c : {SLOT}\n func.return");
    // moved out, freed, then the memory
    ok(&slot(&format!(
        "{put}%got = memref.load %c[] {{own}} : {SLOT}\n memref.dealloc %got : memref<?xi32>\n {free}"
    )));
    // the memory is freed with the buffer still in it
    fails(&slot(&format!("{put}{free}")), "E180");
    // read through a borrow in between
    ok(&slot(&format!(
        "{put}%v = memref.load %c[] : {SLOT}\n %r = func.call @peek(%v) : (memref<?xi32>) -> i32\n %got = memref.load %c[] {{own}} : {SLOT}\n memref.dealloc %got : memref<?xi32>\n {free}"
    )));
    // a buffer that was moved out is not in the slot any more, and not freed twice
    fails(
        &slot(&format!(
            "{put}%got = memref.load %c[] {{own}} : {SLOT}\n %again = memref.load %c[] : {SLOT}\n memref.dealloc %got : memref<?xi32>\n {free}"
        )),
        "E179",
    );
    // nothing was stored
    fails(
        &slot(&format!(
            "%got = memref.load %c[] : {SLOT}\n memref.dealloc %b : memref<?xi32>\n {free}"
        )),
        "E179",
    );
    // a second buffer over the first
    fails(
        &slot(&format!(
            "{put}%d = memref.alloc(%n) : memref<?xi32>\n memref.store %d, %c[] : {SLOT}\n {free}"
        )),
        "E175",
    );
}

#[test]
fn a_borrow_of_what_memory_owns_is_held_until_its_last_use() {
    let put = format!("memref.store %b, %c[] : {SLOT}\n %v = memref.load %c[] : {SLOT}\n ");
    // the memory is freed, and the buffer lost, while the view is used
    fails(
        &slot(&format!(
            "{put}memref.dealloc %c : {SLOT}\n %r = func.call @peek(%v) : (memref<?xi32>) -> i32\n func.return"
        )),
        "E176",
    );
    // moved out under a view
    fails(
        &slot(&format!(
            "{put}%got = memref.load %c[] {{own}} : {SLOT}\n %r = func.call @peek(%v) : (memref<?xi32>) -> i32\n memref.dealloc %got : memref<?xi32>\n memref.dealloc %c : {SLOT}\n func.return"
        )),
        "E176",
    );
}

#[test]
fn the_fields_of_a_struct_in_memory_are_slots_of_their_own() {
    let head = format!(
        "func.func @f(%n: index) {{\n %b = memref.alloc(%n) : memref<?xi32>\n %s = memref.alloc() : {HOLDER}\n %a = memref.field %s, a : {HOLDER} to {SLOT}\n "
    );
    let put = format!("memref.store %b, %a[] : {SLOT}\n ");
    ok(&format!(
        "{head}{put}%got = memref.load %a[] {{own}} : {SLOT}\n memref.dealloc %got : memref<?xi32>\n memref.dealloc %s : {HOLDER}\n func.return\n}}"
    ));
    fails(
        &format!("{head}{put}memref.dealloc %s : {HOLDER}\n func.return\n}}"),
        "E180",
    );
    fails(
        &format!(
            "{head}%got = memref.load %a[] : {SLOT}\n memref.dealloc %b : memref<?xi32>\n memref.dealloc %s : {HOLDER}\n func.return\n}}"
        ),
        "E179",
    );
}

#[test]
fn a_struct_stored_in_memory_is_taken_out_whole() {
    let st = "struct<a: memref<?xi32>, k: i32>";
    let head = format!(
        "func.func @f(%n: index, %k: i32) {{\n %b = memref.alloc(%n) : memref<?xi32>\n %t = struct.make %b, %k : {st}\n %m = memref.alloc() : {HOLDER}\n memref.store %t, %m[] : {HOLDER}\n "
    );
    // the struct came out owning the buffer again
    ok(&format!(
        "{head}%u = memref.load %m[] {{own}} : {HOLDER}\n %x, %y = struct.unpack %u : {st}\n memref.dealloc %x : memref<?xi32>\n memref.dealloc %m : {HOLDER}\n func.return\n}}"
    ));
    // still in the memory when it is freed
    fails(
        &format!("{head}memref.dealloc %m : {HOLDER}\n func.return\n}}"),
        "E180",
    );
    // loaded without moving it: a borrow, which cannot be taken apart into owners
    fails(
        &format!(
            "{head}%u = memref.load %m[] : {HOLDER}\n %x, %y = struct.unpack %u : {st}\n memref.dealloc %x : memref<?xi32>\n func.return\n}}"
        ),
        "E164",
    );
}

#[test]
fn memory_on_the_stack_cannot_take_what_it_owns_with_it() {
    fails(
        "func.func @f(%n: index) {\n %b = memref.alloc(%n) : memref<?xi32>\n %c = memref.alloca() : memref<memref<?xi32>>\n memref.store %b, %c[] : memref<memref<?xi32>>\n func.return\n}",
        "E180",
    );
    ok(
        "func.func @f(%n: index) {\n %b = memref.alloc(%n) : memref<?xi32>\n %c = memref.alloca() : memref<memref<?xi32>>\n memref.store %b, %c[] : memref<memref<?xi32>>\n \
        %got = memref.load %c[] {own} : memref<memref<?xi32>>\n memref.dealloc %got : memref<?xi32>\n func.return\n}",
    );
}

#[test]
fn memory_given_to_a_callee_that_may_change_it_is_not_followed() {
    let fill = format!("func.func private @fill_slot({SLOT} {{mut}})\n");
    // the callee may store a buffer in it, so loading from it is not known to be empty
    ok(&format!(
        "{fill}{}",
        slot(&format!(
            "func.call @fill_slot(%c) : ({SLOT}) -> ()\n %got = memref.load %c[] {{own}} : {SLOT}\n memref.dealloc %got : memref<?xi32>\n memref.dealloc %b : memref<?xi32>\n memref.dealloc %c : {SLOT}\n func.return"
        ))
    ));
}

#[test]
fn unpack_takes_the_struct_unless_it_is_asked_to_only_lend_the_fields() {
    let make = format!("%s = struct.make %x, %y : {P}\n ");
    // the default: the fields are owners, the struct is gone
    fails(
        &pair(&format!(
            "{make}%a, %b = struct.unpack %s : {P}\n %c, %d = struct.unpack %s : {P}\n func.return"
        )),
        "E163",
    );
    // {borrow}: views, and the struct is still there to take apart
    ok(&pair(&format!(
        "{make}%a, %b = struct.unpack %s {{borrow}} : {P}\n %r = func.call @peek(%a) : (memref<?xi32>) -> i32\n \
         %p, %q = struct.unpack %s : {P}\n memref.dealloc %p : memref<?xi32>\n memref.dealloc %q : memref<?xi32>\n func.return"
    )));
    // views cannot be freed, and what the struct owns is still its to drop
    fails(
        &pair(&format!(
            "{make}%a, %b = struct.unpack %s {{borrow}} : {P}\n memref.dealloc %a : memref<?xi32>\n func.return"
        )),
        "E164",
    );
    fails(
        &pair(&format!(
            "{make}%a, %b = struct.unpack %s {{borrow}} : {P}\n func.return"
        )),
        "E169",
    );
}

const BUF: &str = "memref<?xi32>";

/// A function over `%n`, a bound and a buffer `%x`, with `body` between the constants and the free.
fn looped(body: &str, tail: &str) -> String {
    format!(
        "func.func @f(%n: index, %go: i1) {{\n %c0 = arith.constant 0 : index\n %c1 = arith.constant 1 : index\n %x = memref.alloc(%n) : {BUF}\n {body}\n {tail}\n func.return\n}}"
    )
}

#[test]
fn a_loop_body_runs_again_so_what_it_moves_it_moves_twice() {
    let free_x = format!("memref.dealloc %x : {BUF}");
    // read in the body, freed after the loop
    ok(&looped(
        &format!(
            "scf.for %i = %c0 to %n step %c1 {{\n %r = func.call @peek(%x) : ({BUF}) -> i32\n }}"
        ),
        &free_x,
    ));
    // freed in the body: the second pass frees it again
    fails(
        &looped(
            &format!("scf.for %i = %c0 to %n step %c1 {{\n {free_x}\n }}"),
            "",
        ),
        "E163",
    );
    // freed after the loop, and used after it is gone
    fails(
        &looped(
            &format!("scf.for %i = %c0 to %n step %c1 {{\n }}\n {free_x}"),
            &format!("func.call @fill(%x) : ({BUF}) -> ()"),
        ),
        "E163",
    );
}

#[test]
fn what_a_loop_body_allocates_is_dropped_by_the_end_of_the_body() {
    let free_x = format!("memref.dealloc %x : {BUF}");
    let each = |inside: &str| {
        format!(
            "scf.for %i = %c0 to %n step %c1 {{\n %t = memref.alloc(%n) : {BUF}\n {inside}\n }}"
        )
    };
    ok(&looped(
        &each(&format!("memref.dealloc %t : {BUF}")),
        &free_x,
    ));
    fails(&looped(&each(""), &free_x), "E169");
}

#[test]
fn a_buffer_a_loop_carries_is_the_loops_value_afterwards() {
    let carry = |body: &str| {
        format!(
            "%r = scf.for %i = %c0 to %n step %c1 iter_args(%acc = %x) -> ({BUF}) {{\n {body}\n }}"
        )
    };
    // filled each time round, yielded, and freed as the loop's result
    ok(&looped(
        &carry(&format!(
            "func.call @fill(%acc) : ({BUF}) -> ()\n scf.yield %acc : {BUF}"
        )),
        &format!("memref.dealloc %r : {BUF}"),
    ));
    // the initial value moved into the loop
    fails(
        &looped(
            &carry(&format!("scf.yield %acc : {BUF}")),
            &format!("memref.dealloc %x : {BUF}"),
        ),
        "E163",
    );
    // replaced each time: the old one is freed, a new one yielded
    ok(&looped(
        &carry(&format!(
            "memref.dealloc %acc : {BUF}\n %new = memref.alloc(%n) : {BUF}\n scf.yield %new : {BUF}"
        )),
        &format!("memref.dealloc %r : {BUF}"),
    ));
    // the result is owned, so it is a leak when nobody frees it
    fails(
        &looped(&carry(&format!("scf.yield %acc : {BUF}")), ""),
        "E169",
    );
}

#[test]
fn a_while_loop_forwards_what_it_owns_through_its_condition() {
    let run = |tail: &str| {
        looped(
            &format!(
                "%r = scf.while (%a = %x) : ({BUF}) -> {BUF} {{\n scf.condition(%go) %a : {BUF}\n }} do {{\n ^bb0(%b: {BUF}):\n func.call @fill(%b) : ({BUF}) -> ()\n scf.yield %b : {BUF}\n }}"
            ),
            tail,
        )
    };
    ok(&run(&format!("memref.dealloc %r : {BUF}")));
    fails(&run(""), "E169");
    fails(&run(&format!("memref.dealloc %x : {BUF}")), "E163");
}

#[test]
fn a_loan_used_inside_a_loop_is_held_through_all_of_it() {
    let lend = format!("%s = struct.make %x {{mut = [\"m\"]}} : {A}\n ");
    let use_s =
        format!("%v = struct.extract %s, m : {A}\n %r = func.call @peek(%v) : ({BUF}) -> i32\n ");
    let write_x = format!("func.call @fill(%x) : ({BUF}) -> ()\n ");
    let free_x = format!("memref.dealloc %x : {BUF}");
    let in_loop = |body: &str| format!("scf.for %i = %c0 to %n step %c1 {{\n {body}\n }}");
    // the loan is used in the body, so it is still held when the next pass writes the buffer
    fails(
        &looped(
            &format!("{lend}{}", in_loop(&format!("{write_x}{use_s}"))),
            &free_x,
        ),
        "E176",
    );
    // finished with before the loop
    ok(&looped(
        &format!("{lend}{use_s}{}", in_loop(&write_x)),
        &free_x,
    ));
    // taken inside the body and finished with there
    ok(&looped(
        &in_loop(&format!("{lend}{use_s}")),
        &format!("{write_x}{free_x}"),
    ));
    // held across the loop and used after it
    fails(
        &looped(
            &format!("{lend}{}", in_loop(&write_x)),
            &format!("{use_s}{free_x}"),
        ),
        "E176",
    );
}

#[test]
fn a_region_of_several_blocks_is_followed_along_all_its_paths() {
    let body = |free_in_keep: &str| {
        format!(
            "scf.for %i = %c0 to %n step %c1 {{\n %t = memref.alloc(%n) : {BUF}\n cf.cond_br %go, ^free, ^keep\n ^free:\n memref.dealloc %t : {BUF}\n cf.br ^done\n \
             ^keep:\n {free_in_keep}\n cf.br ^done\n ^done:\n scf.yield\n }}"
        )
    };
    let free_x = format!("memref.dealloc %x : {BUF}");
    // freed on both paths
    ok(&looped(
        &body(&format!("memref.dealloc %t : {BUF}")),
        &free_x,
    ));
    // one path leaves it
    fails(&looped(&body(""), &free_x), "E169");
    // an outer buffer freed on one path of the body is freed again by the next pass
    fails(
        &looped(
            &format!(
                "scf.for %i = %c0 to %n step %c1 {{\n cf.cond_br %go, ^free, ^done\n ^free:\n {free_x}\n cf.br ^done\n ^done:\n scf.yield\n }}"
            ),
            "",
        ),
        "E163",
    );
}

#[test]
fn a_loan_carried_round_a_loop_is_held_while_the_carrier_is_used() {
    let lend = format!("%s = struct.make %x {{mut = [\"m\"]}} : {A}\n ");
    let write_x = format!("func.call @fill(%x) : ({BUF}) -> ()\n ");
    let carry = |body: &str| {
        format!(
            "%r = scf.for %i = %c0 to %n step %c1 iter_args(%acc = %s) -> ({A}) {{\n {body}\n }}\n "
        )
    };
    let use_r =
        format!("%v = struct.extract %r, m : {A}\n %p = func.call @peek(%v) : ({BUF}) -> i32\n ");
    let free_x = format!("memref.dealloc %x : {BUF}");
    // the carrier is used after the loop, so the buffer cannot be written in between
    fails(
        &looped(
            &format!(
                "{lend}{}{write_x}{use_r}",
                carry("scf.yield %acc : struct<m: memref<?xi32>>")
            ),
            &free_x,
        ),
        "E176",
    );
    fails(
        &looped(
            &format!(
                "{lend}{}",
                carry(&format!(
                    "{write_x}%v = struct.extract %acc, m : {A}\n scf.yield %acc : {A}"
                ))
            ),
            &free_x,
        ),
        "E176",
    );
    // finished with before it is written
    ok(&looped(
        &format!(
            "{lend}{}{use_r}{write_x}",
            carry(&format!("scf.yield %acc : {A}"))
        ),
        &free_x,
    ));
}

#[test]
fn a_slot_that_may_be_empty_on_some_path_cannot_be_loaded() {
    let c = |join: &str| {
        format!(
            "func.func @f(%n: index, %go: i1) {{\n %b = memref.alloc(%n) : {BUF}\n %c = memref.alloc() : {SLOT}\n cf.cond_br %go, ^put, ^join\n ^put:\n \
             memref.store %b, %c[] : {SLOT}\n cf.br ^join\n ^join:\n {join}\n func.return\n}}"
        )
    };
    let load = format!("%v = memref.load %c[] : {SLOT}\n memref.dealloc %c : {SLOT}");
    let (report, passed) = check(&format!("{DECLS}{}", c(&load)), "verify-ownership");
    assert!(
        !passed && report.contains("E179") && report.contains("may hold no buffer"),
        "{report}"
    );
    // stored on both paths
    let both = format!(
        "func.func @f(%n: index, %go: i1) {{\n %b = memref.alloc(%n) : {BUF}\n %c = memref.alloc() : {SLOT}\n cf.cond_br %go, ^put, ^other\n ^put:\n \
         memref.store %b, %c[] : {SLOT}\n cf.br ^join\n ^other:\n memref.store %b, %c[] : {SLOT}\n cf.br ^join\n ^join:\n \
         %v = memref.load %c[] {{own}} : {SLOT}\n memref.dealloc %v : {BUF}\n memref.dealloc %c : {SLOT}\n func.return\n}}"
    );
    ok(&both);
}

#[test]
fn a_callee_is_the_one_its_path_names_from_where_the_call_is_made() {
    // two modules with a `take` each, taking and borrowing: each call means its own
    ok(&format!(
        "module @a {{\n func.func private @take({BUF} {{own}})\n func.func @f(%n: index) {{\n %x = memref.alloc(%n) : {BUF}\n func.call @take(%x) : ({BUF}) -> ()\n func.return\n }}\n}}\n\
         module @b {{\n func.func private @take({BUF} {{borrow}})\n func.func @g(%n: index) {{\n %x = memref.alloc(%n) : {BUF}\n func.call @take(%x) : ({BUF}) -> ()\n memref.dealloc %x : {BUF}\n func.return\n }}\n}}"
    ));
    // a module inside this one, by its path: its `take` owns what it is given
    fails(
        &format!(
            "module @inner {{\n func.func private @take({BUF} {{own}})\n}}\nfunc.func @g(%n: index) {{\n %x = memref.alloc(%n) : {BUF}\n \
             func.call @inner::@take(%x) : ({BUF}) -> ()\n memref.dealloc %x : {BUF}\n func.return\n}}"
        ),
        "E163",
    );
}

#[test]
fn the_fields_of_a_struct_can_have_modes_of_their_own() {
    let both = format!(
        "func.func private @eat(struct<a: {BUF}, b: {BUF}> {{own = [\"a\"], borrow = [\"b\"]}})\n"
    );
    let st = format!("struct<a: {BUF}, b: {BUF}>");
    let make = format!("%s = struct.make %x, %y : {st}\n ");
    // `a` goes to the callee; `b` is only lent, so it is still the caller's to drop
    ok(&format!(
        "{both}{}",
        pair(&format!(
            "{make}func.call @eat(%s) : ({st}) -> ()\n %b = struct.extract %s, b {{own}} : {st}\n memref.dealloc %b : {BUF}\n func.return"
        ))
    ));
    fails(
        &format!(
            "{both}{}",
            pair(&format!(
                "{make}func.call @eat(%s) : ({st}) -> ()\n func.return"
            ))
        ),
        "E169",
    );
    fails(
        &format!(
            "{both}{}",
            pair(&format!(
                "{make}func.call @eat(%s) : ({st}) -> ()\n %a = struct.extract %s, a : {st}\n func.return"
            ))
        ),
        "E163",
    );
    // inside the callee: a is owned, b is a borrow
    let callee = |body: &str| {
        format!(
            "func.func @g(%s: {st} {{own = [\"a\"], borrow = [\"b\"]}}) {{\n {body}\n func.return\n}}"
        )
    };
    ok(&callee(&format!(
        "%a = struct.extract %s, a {{own}} : {st}\n memref.dealloc %a : {BUF}"
    )));
    fails(&callee(""), "E169");
    fails(
        &callee(&format!(
            "%a = struct.extract %s, a {{own}} : {st}\n %b = struct.extract %s, b {{own}} : {st}\n memref.dealloc %a : {BUF}"
        )),
        "E164",
    );
    // a field the struct does not have
    fails(
        &format!("func.func private @bad(struct<a: {BUF}, b: i32> {{own = [\"zzz\"]}})"),
        "E171",
    );
    fails(
        &format!("func.func private @bad(struct<a: {BUF}, b: i32> {{own = [\"b\"]}})"),
        "E171",
    );
}

#[test]
fn a_struct_result_can_own_some_fields_and_lend_others() {
    let st = format!("struct<a: {BUF}, b: {BUF}>");
    let res = "attributes {res_attrs = [{own = [\"a\"], borrow = [\"b\"]}]}";
    // returned as it came in: the owned field leaves with it
    ok(&format!(
        "func.func @f(%s: {st} {{own = [\"a\"], borrow = [\"b\"]}}) -> {st} {res} {{\n func.return %s : {st}\n}}"
    ));
    // a field the result says it owns, that the function only borrowed
    fails(
        &format!("func.func @f(%s: {st} {{borrow}}) -> {st} {res} {{\n func.return %s : {st}\n}}"),
        "E164",
    );
    // what the caller gets: an owned `a` to drop, and a `b` it cannot free
    let make = format!("func.func private @mk() -> {st} {res}\n");
    ok(&format!(
        "{make}func.func @f() {{\n %s = func.call @mk() : () -> {st}\n %a = struct.extract %s, a {{own}} : {st}\n memref.dealloc %a : {BUF}\n func.return\n}}"
    ));
    fails(
        &format!("{make}func.func @f() {{\n %s = func.call @mk() : () -> {st}\n func.return\n}}"),
        "E169",
    );
}

const ARR: &str = "memref<4xmemref<?xi32>>";

fn array(body: &str, tail: &str) -> String {
    format!(
        "func.func @f(%n: index, %i: index) {{\n %c0 = arith.constant 0 : index\n %c1 = arith.constant 1 : index\n %b = memref.alloc(%n) : {BUF}\n %d = memref.alloc(%n) : {BUF}\n \
         %a = memref.alloc() : {ARR}\n {body}\n {tail}\n func.return\n}}"
    )
}

#[test]
fn a_store_at_a_run_time_index_over_a_full_array_may_overwrite_an_owner() {
    let put = |buf: &str, at: &str| format!("memref.store %{buf}, %a[%{at}] : {ARR}\n ");
    let free_a = format!("memref.dealloc %a : {ARR}");
    // element 0 is full, and %i may be 0
    fails(
        &array(&format!("{}{}", put("b", "c0"), put("d", "i")), &free_a),
        "E175",
    );
}

#[test]
fn the_elements_of_an_array_of_buffers_are_slots_of_their_own() {
    let put = |buf: &str, at: &str| format!("memref.store %{buf}, %a[%{at}] : {ARR}\n ");
    let take = |at: &str, name: &str| {
        format!(
            "%{name} = memref.load %a[%{at}] {{own}} : {ARR}\n memref.dealloc %{name} : {BUF}\n "
        )
    };
    let free_a = format!("memref.dealloc %a : {ARR}");
    let free_d = format!("memref.dealloc %d : {BUF}");
    // two elements, both moved out again; the others were never filled
    ok(&array(
        &format!(
            "{}{}{}{}{free_d}",
            put("b", "c0"),
            put("d", "c1"),
            take("c0", "x"),
            take("c1", "y")
        )
        .replace(&format!("{free_d}"), ""),
        &free_a,
    ));
    // an element left in the array when it is freed
    fails(&array(&put("b", "c0"), &free_a), "E180");
    // the same element twice
    fails(
        &array(&format!("{}{}", put("b", "c0"), put("d", "c0")), &free_a),
        "E175",
    );
    // an element nothing was stored in
    fails(
        &array(
            &format!("%v = memref.load %a[%c1] : {ARR}"),
            &format!("{free_a}\n memref.dealloc %b : {BUF}\n {free_d}"),
        ),
        "E179",
    );
    // an element that is empty on no path is loaded without a complaint
    ok(&array(
        &format!("{}{}", put("b", "c0"), take("c0", "x")),
        &format!("{free_a}\n {free_d}"),
    ));
}

#[test]
fn an_element_at_an_index_only_known_at_run_time_may_be_any() {
    let put = format!("memref.store %b, %a[%i] : {ARR}\n ");
    // it may still be there: the array is freed with something in it
    fails(
        &array(
            &put,
            &format!("memref.dealloc %a : {ARR}\n memref.dealloc %d : {BUF}"),
        ),
        "E180",
    );
    // handed to a function that takes it, which drops what it holds
    let drop = format!("func.func private @drop_all({ARR} {{own}})\n");
    ok(&format!(
        "{drop}{}",
        array(
            &put,
            &format!("func.call @drop_all(%a) : ({ARR}) -> ()\n memref.dealloc %d : {BUF}")
        )
    ));
}

#[test]
fn a_view_of_one_element_does_not_hold_the_others() {
    let put = |buf: &str, at: &str| format!("memref.store %{buf}, %a[%{at}] : {ARR}\n ");
    let rest = format!(
        "%u = memref.load %a[%c0] {{own}} : {ARR}\n memref.dealloc %u : {BUF}\n %w = memref.load %a[%c1] {{own}} : {ARR}\n memref.dealloc %w : {BUF}\n memref.dealloc %a : {ARR}"
    );
    let view = format!("%v = memref.load %a[%c0] : {ARR}\n ");
    let read = format!("%r = func.call @peek(%v) : ({BUF}) -> i32\n ");
    // another element is stored while the view of the first is used
    ok(&array(
        &format!("{}{view}{}{read}", put("b", "c0"), put("d", "c1")),
        &rest,
    ));
    // the same element
    fails(
        &array(
            &format!(
                "{}{view}{}{read}",
                put("b", "c0"),
                "memref.dealloc %d : memref<?xi32>\n %e = memref.alloc(%n) : memref<?xi32>\n memref.store %e, %a[%c0] : memref<4xmemref<?xi32>>\n "
            ),
            &rest,
        ),
        "E176",
    );
}

#[test]
fn memory_that_is_someone_elses_can_be_read_and_neither_emptied_nor_changed() {
    let head = |mode: &str| format!("func.func @f(%c: {SLOT} {{{mode}}}) {{\n");
    let view = format!(
        "%v = memref.load %c[] : {SLOT}\n %r = func.call @peek(%v) : ({BUF}) -> i32\n func.return\n}}"
    );
    ok(&format!("{}{view}", head("borrow")));
    ok(&format!("{}{view}", head("mut")));
    // moving the buffer out of memory the caller keeps
    fails(
        &format!(
            "{}%v = memref.load %c[] {{own}} : {SLOT}\n memref.dealloc %v : {BUF}\n func.return\n}}",
            head("mut")
        ),
        "E164",
    );
    // a buffer lent exclusively out of memory that is only borrowed
    fails(
        &format!(
            "{}%v = memref.load %c[] {{mut}} : {SLOT}\n func.call @fill(%v) : ({BUF}) -> ()\n func.return\n}}",
            head("borrow")
        ),
        "E165",
    );
    ok(&format!(
        "{}%v = memref.load %c[] {{mut}} : {SLOT}\n func.call @fill(%v) : ({BUF}) -> ()\n func.return\n}}",
        head("mut")
    ));
    // memory that was given: its buffer can be taken
    ok(&format!(
        "{}%v = memref.load %c[] {{own}} : {SLOT}\n memref.dealloc %v : {BUF}\n memref.dealloc %c : {SLOT}\n func.return\n}}",
        head("own")
    ));
}

#[test]
fn a_view_stored_in_memory_is_held_as_long_as_the_memory_lives() {
    let st = format!("struct<a: {BUF}>");
    let head = format!(
        "%x = memref.alloc(%n) : {BUF}\n %s = struct.make %x : {st}\n %v = struct.extract %s, a : {st}\n "
    );
    // in memory this function does not own: the view would outlive what it views
    fails(
        &format!(
            "func.func @f(%c: {SLOT} {{mut}}, %n: index) {{\n {head}memref.store %v, %c[] : {SLOT}\n %q = struct.unpack %s : {st}\n memref.dealloc %q : {BUF}\n func.return\n}}"
        ),
        "E181",
    );
    // a view of what the caller lent is fine
    ok(&format!(
        "func.func @f(%c: {SLOT} {{mut}}, %v: {BUF} {{borrow}}) {{\n memref.store %v, %c[] : {SLOT}\n func.return\n}}"
    ));
    // in local memory, the struct is held while the memory is read
    fails(
        &format!(
            "func.func @f(%n: index) {{\n {head}%m = memref.alloc() : {SLOT}\n memref.store %v, %m[] : {SLOT}\n %q = struct.unpack %s : {st}\n memref.dealloc %q : {BUF}\n %w = memref.load %m[] : {SLOT}\n %t = func.call @peek(%w) : ({BUF}) -> i32\n memref.dealloc %m : {SLOT}\n func.return\n}}"
        ),
        "E176",
    );
    // freeing the memory does not read the view in it
    ok(&format!(
        "func.func @f(%n: index) {{\n {head}%m = memref.alloc() : {SLOT}\n memref.store %v, %m[] : {SLOT}\n %q = struct.unpack %s : {st}\n memref.dealloc %q : {BUF}\n memref.dealloc %m : {SLOT}\n func.return\n}}"
    ));
    // the memory is finished with first
    ok(&format!(
        "func.func @f(%n: index) {{\n {head}%m = memref.alloc() : {SLOT}\n memref.store %v, %m[] : {SLOT}\n memref.dealloc %m : {SLOT}\n %q = struct.unpack %s : {st}\n memref.dealloc %q : {BUF}\n func.return\n}}"
    ));
    // and a view of local memory cannot leave in a container that is returned
    fails(
        &format!(
            "func.func @f(%n: index) -> {SLOT} attributes {{res_attrs = [{{own}}]}} {{\n {head}%m = memref.alloc() : {SLOT}\n memref.store %v, %m[] : {SLOT}\n func.return %m : {SLOT}\n}}"
        ),
        "E177",
    );
}

#[test]
fn an_element_of_a_buffer_is_checked_against_the_windows_that_are_held() {
    let (lo, poke) = (
        view("lo", "0", "4", "1"),
        format!("func.call @poke(%lo) : ({W}) -> ()\n "),
    );
    let store = |at: &str| {
        format!(
            "%c2 = arith.constant 2 : index\n %c6 = arith.constant 6 : index\n %z = arith.constant 0 : i32\n memref.store %z, %x[%{at}] : memref<8xi32>\n "
        )
    };
    // outside the window: the elements 0 to 3 are not touched
    ok(&windows(&format!("{lo}{}{poke}", store("c6"))));
    // inside it
    fails(&windows(&format!("{lo}{}{poke}", store("c2"))), "E176");
    // somewhere only known at run time
    fails(&windows(&format!("{lo}{}{poke}", store("i"))), "E176");
    // an element of the window is an element of the buffer
    let inner = format!(
        "%z = arith.constant 0 : i32\n %c1 = arith.constant 1 : index\n memref.store %z, %lo[%c1] : {W}\n "
    );
    ok(&windows(&format!("{lo}{inner}{poke}")));
}

#[test]
fn offsets_that_differ_by_a_subtraction_are_compared_by_the_difference() {
    let w2 = "memref<2xi32, strided<[1], offset: ?>>";
    let decl = format!("func.func private @poke2({w2} {{mut}})\n");
    let at = |name: &str, offset: &str| {
        format!("%{name} = memref.subview %x[{offset}][2][1] : memref<8xi32> to {w2}\n ")
    };
    let call = |names: &[&str]| {
        names
            .iter()
            .map(|n| format!("func.call @poke2(%{n}) : ({w2}) -> ()\n "))
            .collect::<String>()
    };
    let head = "%c4 = arith.constant 4 : index\n %j = arith.subi %i, %c4 : index\n ";
    // %i - 4 and %i are four apart
    ok(&format!(
        "{decl}{}",
        windows(&format!(
            "{head}{}{}{}",
            at("a", "%j"),
            at("b", "%i"),
            call(&["a", "b"])
        ))
    ));
}

#[test]
fn strip_gives_no_hints_for_modes_on_fields_of_a_struct() {
    let src = format!(
        "func.func private @f(struct<a: {BUF}, b: {BUF}> {{own = [\"a\"], borrow = [\"b\"]}}, {BUF} {{borrow}})"
    );
    let mut c = run(&src);
    assert!(!c.has_error, "{}", c.diagnostics);
    let capture = StringConsumer::new();
    let consumer: Arc<dyn Consumer> = capture.clone();
    let codes = dark_lang_diagnostics::code_registry();
    let mut registry = PassRegistry::new();
    register_standard(&mut registry);
    let mut manager = PassManager::new();
    manager
        .set_pipeline(Pipeline::parse("strip-ownership", &registry).expect("known"))
        .keep_going(true);
    manager
        .run(&c.ctx, &mut c.module, &consumer, &codes)
        .expect("passes");
    let mut text = String::new();
    crate::parser::ir::dumper::Writer::new(&mut text)
        .write_module(&c.ctx, &c.module)
        .expect("prints");
    // the borrowed buffer is readonly; the struct, which is not a pointer, has nothing to claim
    assert_eq!(text.matches("readonly").count(), 1, "{text}");
    assert!(
        !text.contains("noalias") && !text.contains("own") && !text.contains("borrow"),
        "{text}"
    );
}

#[test]
fn an_alias_parameter_may_be_the_same_memory_as_another_argument() {
    let decl = format!(
        "func.func private @both_alias({BUF} {{alias}}, {BUF} {{alias}})\nfunc.func private @alias_and_mut({BUF} {{alias}}, {BUF} {{mut}})\n"
    );
    let call = |name: &str, x: &str| {
        format!("func.call @{name}(%{x}, %{x}) : ({BUF}, {BUF}) -> ()\n memref.dealloc %x : {BUF}")
    };
    // the same buffer twice, to aliases, and to an alias and an exclusive one
    ok(&format!("{decl}{}", looped("", &call("both_alias", "x"))));
    ok(&format!(
        "{decl}{}",
        looped("", &call("alias_and_mut", "x"))
    ));
    // two exclusive ones are still two ways to change it
    fails(
        &format!(
            "func.func private @two_mut({BUF} {{mut}}, {BUF} {{mut}})\n{}",
            looped("", &call("two_mut", "x"))
        ),
        "E166",
    );
    // in the function: read and written, never freed or given away
    let body =
        |text: &str| format!("func.func @g(%a: {BUF} {{alias}}) {{\n {text}\n func.return\n}}");
    ok(&body(&format!(
        "%r = func.call @peek(%a) : ({BUF}) -> i32\n func.call @fill(%a) : ({BUF}) -> ()"
    )));
    fails(&body(&format!("memref.dealloc %a : {BUF}")), "E164");
    fails(
        &body(&format!("func.call @take(%a) : ({BUF}) -> ()")),
        "E164",
    );
    // a view of it is not held against anything: the memory may be reached some other way
    ok(&body(&format!(
        "%r = func.call @peek(%a) : ({BUF}) -> i32\n %s = memref.cast %a : {BUF} to {BUF}\n func.call @fill(%a) : ({BUF}) -> ()\n %t = func.call @peek(%s) : ({BUF}) -> i32"
    )));
}

#[test]
fn an_unchecked_op_is_trusted() {
    let free_borrowed = |attr: &str| {
        format!(
            "func.func @g(%a: {BUF} {{borrow}}) {{\n memref.dealloc %a {attr}: {BUF}\n func.return\n}}"
        )
    };
    fails(&free_borrowed(""), "E164");
    ok(&free_borrowed("{unchecked} "));
    // given to an {own} parameter without owning it
    let give = |attr: &str| {
        format!(
            "func.func @g(%a: {BUF} {{borrow}}) {{\n func.call @take(%a) {attr}: ({BUF}) -> ()\n func.return\n}}"
        )
    };
    fails(&give(""), "E164");
    ok(&give("{unchecked} "));
    // written through a borrow, and held against a loan
    let write = |attr: &str| {
        format!(
            "func.func @g(%a: {BUF} {{borrow}}) {{\n func.call @fill(%a) {attr}: ({BUF}) -> ()\n func.return\n}}"
        )
    };
    fails(&write(""), "E165");
    ok(&write("{unchecked} "));
    let lend =
        format!("%s = struct.make %x {{mut = [\"m\"]}} : {A}\n %v = struct.extract %s, m : {A}\n ");
    let touch = |attr: &str| {
        format!(
            "func.call @fill(%x) {attr}: ({BUF}) -> ()\n %w = struct.extract %s, m : {A}\n %r = func.call @peek(%w) : ({BUF}) -> i32\n "
        )
    };
    let free = format!("memref.dealloc %x : {BUF}");
    fails(&looped(&format!("{lend}{}", touch("")), &free), "E176");
    ok(&looped(&format!("{lend}{}", touch("{unchecked} ")), &free));
    // what an unchecked free moves is moved: the buffer is not also leaked, and not freed twice
    ok(&looped(
        "",
        &format!("memref.dealloc %x {{unchecked}} : {BUF}"),
    ));
    fails(
        &looped(
            &format!("memref.dealloc %x {{unchecked}} : {BUF}"),
            &format!("memref.dealloc %x : {BUF}"),
        ),
        "E163",
    );
}

#[test]
fn loops_nested_deeply_cost_what_they_do_once() {
    // each level used to run its body again for every pass of the level outside it: nine times a
    // level, so twelve levels did not finish
    let mut inner = format!("%r = func.call @peek(%x) : ({BUF}) -> i32");
    let mut with_alloc = inner.clone();
    for k in 0..12 {
        inner = format!("scf.for %i{k} = %c0 to %n step %c1 {{\n {inner}\n }}");
        with_alloc = format!(
            "scf.for %i{k} = %c0 to %n step %c1 {{\n %t{k} = memref.alloc(%n) : {BUF}\n {with_alloc}\n memref.dealloc %t{k} : {BUF}\n }}"
        );
    }
    let free = format!("memref.dealloc %x : {BUF}");
    let started = std::time::Instant::now();
    ok(&looped(&inner, &free));
    ok(&looped(&with_alloc, &free));
    // a mistake at the bottom of the nest is still found, once
    let bad = looped(
        &inner.replace(
            "%r = func.call @peek(%x) : (memref<?xi32>) -> i32",
            &format!("memref.dealloc %x : {BUF}"),
        ),
        "",
    );
    fails(&bad, "E163");
    assert!(
        started.elapsed() < std::time::Duration::from_secs(20),
        "took {:?}",
        started.elapsed()
    );
}

#[test]
fn many_loans_held_at_once_are_found_without_looking_at_each_one() {
    // windows of every other element of a buffer, held at once, none of them meeting another
    let n = 300;
    let w = "memref<1xi32, strided<[1], offset: ?>>";
    let program = |extra: &str| {
        let mut text = format!(
            "func.func private @poke({w} {{borrow}}) -> i32\nfunc.func @wins() {{\n %x = memref.alloc() : memref<{n}xi32>\n"
        );
        for i in (0..n).step_by(2) {
            text += &format!(" %w{i} = memref.subview %x[{i}][1][1] : memref<{n}xi32> to {w}\n");
        }
        text += extra;
        for i in (0..n).step_by(2) {
            text += &format!(" %r{i} = func.call @poke(%w{i}) : ({w}) -> i32\n");
        }
        text + &format!(" memref.dealloc %x : memref<{n}xi32>\n func.return\n}}")
    };
    let store = |at: usize| {
        format!(
            " %c = arith.constant {at} : index\n %z = arith.constant 0 : i32\n memref.store %z, %x[%c] : memref<{n}xi32>\n"
        )
    };
    let started = std::time::Instant::now();
    ok(&program(""));
    // an element between the windows is free to write; one a window visits is held
    ok(&program(&store(77)));
    fails(&program(&store(78)), "E176");
    // one only known at run time may be any of them
    fails(
        &program(" %z = arith.constant 0 : i32\n memref.store %z, %x[%i] : memref<300xi32>\n")
            .replace("@wins() {", "@wins(%i: index) {"),
        "E176",
    );
    assert!(
        started.elapsed() < std::time::Duration::from_secs(20),
        "took {:?}",
        started.elapsed()
    );
    // the same, of fields: three hundred views of one field held at once
    let f = "memref<struct<a: i32, b: i32>>";
    let views = |more: &str| {
        let mut text = format!(
            "func.func private @p(memref<i32> {{borrow}}) -> i32\nfunc.func private @m(memref<i32> {{mut}})\nfunc.func @views() {{\n %s = memref.alloc() : {f}\n"
        );
        for i in 0..n {
            text += &format!(" %v{i} = memref.field %s, a : {f} to memref<i32>\n");
        }
        text += more;
        for i in 0..n {
            text += &format!(" %r{i} = func.call @p(%v{i}) : (memref<i32>) -> i32\n");
        }
        text + &format!(" memref.dealloc %s : {f}\n func.return\n}}")
    };
    ok(&views(""));
    // another field is apart from all of them; the same field lent mutably is not
    ok(&views(&format!(
        " %q = memref.field %s, b : {f} to memref<i32>\n func.call @m(%q) : (memref<i32>) -> ()\n"
    )));
    fails(
        &views(&format!(
            " %q = memref.field %s, a : {f} to memref<i32>\n func.call @m(%q) : (memref<i32>) -> ()\n"
        )),
        "E176",
    );
}

#[test]
fn loans_held_across_deeply_nested_loops_are_still_found() {
    let lend = format!("%s = struct.make %x {{mut = [\"m\"]}} : {A}\n ");
    let use_s =
        format!("%v = struct.extract %s, m : {A}\n %r = func.call @peek(%v) : ({BUF}) -> i32\n ");
    let write_x = format!("func.call @fill(%x) : ({BUF}) -> ()\n ");
    let free = format!("memref.dealloc %x : {BUF}");
    let nest = |body: &str| {
        let mut text = body.to_owned();
        for k in 0..30 {
            text = format!("scf.for %i{k} = %c0 to %n step %c1 {{\n {text}\n }}");
        }
        text
    };
    let started = std::time::Instant::now();
    // the loan is used at the bottom, the write is at the top of the nest: held through all of it
    fails(
        &looped(
            &format!("{lend}{}", nest(&format!("{write_x}{use_s}"))),
            &free,
        ),
        "E176",
    );
    ok(&looped(&format!("{lend}{use_s}{}", nest(&write_x)), &free));
    assert!(
        started.elapsed() < std::time::Duration::from_secs(20),
        "took {:?}",
        started.elapsed()
    );
}

#[test]
fn a_parameter_can_say_which_region_its_views_are_of() {
    let st = format!("struct<a: {BUF}, b: {BUF}>");
    let sig = format!("%x: {BUF} {{mut, region = \"a\"}}, %s: {st} {{borrow, holds = [\"a\"]}}");
    let callee = |body: &str| format!("func.func @g({sig}) {{\n {body}\n func.return\n}}");
    let read_s =
        format!("%v = struct.extract %s, a : {st}\n %r = func.call @peek(%v) : ({BUF}) -> i32\n ");
    let write_x = format!("func.call @fill(%x) : ({BUF}) -> ()\n ");
    // inside: the struct is a view of the memory %x is, so %x cannot be written while it is used
    fails(&callee(&format!("{write_x}{read_s}")), "E176");
    ok(&callee(&format!("{read_s}{write_x}")));
    // the same with no region: the callee cannot know, and the call is rejected on its own terms
    ok(&format!(
        "func.func @g(%x: {BUF} {{mut}}, %s: {st} {{borrow}}) {{\n {write_x}{read_s}\n func.return\n}}"
    ));
}

#[test]
fn a_call_passes_the_memory_a_region_names() {
    let st = format!("struct<a: {BUF}, b: {BUF}>");
    let decl = format!(
        "func.func private @use({BUF} {{mut, region = \"a\"}}, {st} {{borrow, holds = [\"a\"]}})\n"
    );
    let make =
        |of: &str| format!("%s = struct.make %{of}, %{of} {{borrow = [\"a\", \"b\"]}} : {st}\n ");
    let body = |of: &str| {
        format!(
            "{decl}func.func @f(%n: index) {{\n %x = memref.alloc(%n) : {BUF}\n %y = memref.alloc(%n) : {BUF}\n %o = memref.alloc(%n) : {BUF}\n {}\
             func.call @use(%x, %s) : ({BUF}, {st}) -> ()\n memref.dealloc %x : {BUF}\n memref.dealloc %y : {BUF}\n memref.dealloc %o : {BUF}\n func.return\n}}",
            make(of)
        )
    };
    // views of the memory that is passed for the region: the callee may write it, and read them
    ok(&body("x"));
    // views of other memory
    fails(&body("y"), "E183");
}

#[test]
fn a_result_can_hold_a_region() {
    let sig = format!("%x: {BUF} {{mut, region = \"a\"}}, %y: {BUF} {{mut}}");
    let res = "attributes {res_attrs = [{mut, holds = [\"a\"]}]}";
    let f = |returned: &str| {
        format!("func.func @f({sig}) -> {BUF} {res} {{\n func.return %{returned} : {BUF}\n}}")
    };
    ok(&f("x"));
    fails(&f("y"), "E178");
    // the caller holds only the region's argument against the result
    let pick = format!(
        "func.func private @pick({BUF} {{mut, region = \"a\"}}, {BUF} {{mut}}) -> {BUF} {res}\n"
    );
    let call = |tail: &str| {
        format!(
            "{pick}func.func @c(%n: index) {{\n %x = memref.alloc(%n) : {BUF}\n %y = memref.alloc(%n) : {BUF}\n %v = func.call @pick(%x, %y) : ({BUF}, {BUF}) -> {BUF}\n {tail}\n func.return\n}}"
        )
    };
    ok(&call(&format!(
        "memref.dealloc %y : {BUF}\n func.call @fill(%v) : ({BUF}) -> ()\n memref.dealloc %x : {BUF}"
    )));
    fails(
        &call(&format!(
            "memref.dealloc %x : {BUF}\n func.call @fill(%v) : ({BUF}) -> ()\n memref.dealloc %y : {BUF}"
        )),
        "E176",
    );
}

#[test]
fn a_region_has_to_be_named_once_and_held_only_if_named() {
    fails(
        &format!(
            "func.func private @f({BUF} {{mut, region = \"a\"}}, {BUF} {{borrow, holds = [\"b\"]}})"
        ),
        "E171",
    );
    fails(
        &format!(
            "func.func private @f({BUF} {{mut, region = \"a\"}}, {BUF} {{mut, region = \"a\"}})"
        ),
        "E171",
    );
    ok(&format!(
        "func.func private @f({BUF} {{mut, region = \"a\"}}, {BUF} {{borrow, holds = [\"a\"]}})"
    ));
}

// What the fuzz tests against the reference interpreter (`testing::ownership_fuzz`) found, kept as cases.

#[test]
fn one_buffer_cannot_be_put_in_a_struct_twice_if_one_of_them_can_change_it() {
    let st = format!("struct<a: {BUF}, b: {BUF}>");
    let make = |attrs: &str| {
        one(&format!(
            "%s = struct.make %x, %x {attrs}: {st}\n %p, %q = struct.unpack %s : {st}\n func.return"
        ))
    };
    // moved in and lent mutably, or lent mutably and read only
    fails(&make("{mut = [\"a\"]} "), "E182");
    fails(&make("{borrow = [\"a\"], mut = [\"b\"]} "), "E182");
    // read only twice is two readers
    let twice = one(&format!(
        "%s = struct.make %x, %x {{borrow = [\"a\", \"b\"]}} : {st}\n %v = struct.extract %s, a : {st}\n %r = func.call @peek(%v) : ({BUF}) -> i32\n memref.dealloc %x : {BUF}\n func.return"
    ));
    ok(&twice);
}

#[test]
fn a_call_cannot_use_a_buffer_and_an_exclusive_view_of_it_together() {
    let lend = format!(
        "%s = struct.make %x {{mut = [\"a\"]}} : struct<a: {BUF}>\n %v = struct.extract %s, a {{mut}} : struct<a: {BUF}>\n "
    );
    let both = |args: &str| {
        format!(
            "func.func private @peek2({BUF} {{borrow}}, {BUF} {{borrow}}) -> i32\n{}",
            one(&format!(
                "{lend}%r = func.call @peek2({args}) : ({BUF}, {BUF}) -> i32\n memref.dealloc %x : {BUF}\n func.return"
            ))
        )
    };
    // the view may be changed through, so the buffer cannot be read beside it
    fails(&both("%x, %v"), "E176");
    // a view that is only read leaves the buffer free to be read
    let shared = format!(
        "%s = struct.make %x {{borrow = [\"a\"]}} : struct<a: {BUF}>\n %v = struct.extract %s, a : struct<a: {BUF}>\n "
    );
    ok(&format!(
        "func.func private @peek2({BUF} {{borrow}}, {BUF} {{borrow}}) -> i32\n{}",
        one(&format!(
            "{shared}%r = func.call @peek2(%x, %v) : ({BUF}, {BUF}) -> i32\n memref.dealloc %x : {BUF}\n func.return"
        ))
    ));
}

#[test]
fn a_buffer_moved_out_of_a_slot_cannot_be_borrowed_after() {
    let slot = format!(
        "%c = memref.alloc() : {SLOT}\n memref.store %x, %c[] : {SLOT}\n %v = memref.load %c[] : {SLOT}\n "
    );
    let take = format!("%t = memref.load %c[] {{own}} : {SLOT}\n ");
    let read = format!("%r = func.call @peek(%v) : ({BUF}) -> i32\n ");
    let end = format!("memref.dealloc %t : {BUF}\n memref.dealloc %c : {SLOT}\n func.return");
    fails(&one(&format!("{slot}{take}{read}{end}")), "E176");
    ok(&one(&format!("{slot}{read}{take}{end}")));
}

#[test]
fn a_region_holder_used_after_the_callee_may_have_changed_its_region_is_a_conflict() {
    let st = format!("struct<a: {BUF}, b: {BUF}>");
    let decl = format!(
        "func.func private @use({BUF} {{mut, region = \"a\"}}, {st} {{borrow, holds = [\"a\"]}})\n"
    );
    let body = |after: &str| {
        format!(
            "{decl}{}",
            one(&format!(
                "%s = struct.make %x, %x {{borrow = [\"a\", \"b\"]}} : {st}\n func.call @use(%x, %s) : ({BUF}, {st}) -> ()\n {after}memref.dealloc %x : {BUF}\n func.return"
            ))
        )
    };
    ok(&body(""));
    fails(
        &body(&format!(
            "%v = struct.extract %s, a : {st}\n %r = func.call @peek(%v) : ({BUF}) -> i32\n "
        )),
        "E176",
    );
}

#[test]
fn a_result_that_names_a_region_cannot_return_another_parameter() {
    let f = |returned: &str| {
        format!(
            "func.func @f(%x: {BUF} {{mut, region = \"a\"}}, %y: {BUF} {{mut}}) -> {BUF} attributes {{res_attrs = [{{mut, holds = [\"a\"]}}]}} {{\n func.return %{returned} : {BUF}\n}}"
        )
    };
    ok(&f("x"));
    fails(&f("y"), "E178");
}

#[test]
fn each_field_of_a_struct_can_hold_a_region_of_its_own() {
    let st = format!("struct<a: {BUF}, b: {BUF}>");
    let sig = format!(
        "%x: {BUF} {{mut, region = \"a\"}}, %y: {BUF} {{mut, region = \"b\"}}, %s: {st} {{borrow, holds = {{a = [\"a\"], b = [\"b\"]}}}}"
    );
    let callee = |body: &str| format!("func.func @g({sig}) {{\n {body}\n func.return\n}}");
    let read_s =
        format!("%v = struct.extract %s, a : {st}\n %r = func.call @peek(%v) : ({BUF}) -> i32\n ");
    // y is the region of the field b: it is free once the struct is no longer used
    ok(&callee(&format!(
        "{read_s}func.call @fill(%y) : ({BUF}) -> ()"
    )));
    fails(
        &callee(&format!("func.call @fill(%y) : ({BUF}) -> ()\n {read_s}")),
        "E176",
    );
    // the call: the views in a are of what is passed for a, those in b of what is passed for b
    let decl = format!(
        "func.func private @two({BUF} {{mut, region = \"a\"}}, {BUF} {{mut, region = \"b\"}}, {st} {{borrow, holds = {{a = [\"a\"], b = [\"b\"]}}}})\n"
    );
    let call = |first: &str, second: &str| {
        format!(
            "{decl}func.func @c(%n: index) {{\n %x = memref.alloc(%n) : {BUF}\n %y = memref.alloc(%n) : {BUF}\n %s = struct.make %{first}, %{second} {{borrow = [\"a\", \"b\"]}} : {st}\n \
             func.call @two(%x, %y, %s) : ({BUF}, {BUF}, {st}) -> ()\n memref.dealloc %x : {BUF}\n memref.dealloc %y : {BUF}\n func.return\n}}"
        )
    };
    ok(&call("x", "y"));
    fails(&call("y", "x"), "E183");
    fails(&call("x", "x"), "E183");
}

#[test]
fn views_stored_in_memory_a_parameter_is_can_be_of_a_region() {
    let sig = format!("%x: {BUF} {{mut, region = \"a\"}}, %c: {SLOT} {{borrow, holds = [\"a\"]}}");
    let callee = |body: &str| format!("func.func @g({sig}) {{\n {body}\n func.return\n}}");
    let view = format!("%v = memref.load %c[] : {SLOT}\n ");
    let read = format!("%r = func.call @peek(%v) : ({BUF}) -> i32\n ");
    let write = format!("func.call @fill(%x) : ({BUF}) -> ()\n ");
    // what is loaded from it is a view of x
    fails(&callee(&format!("{view}{write}{read}")), "E176");
    ok(&callee(&format!("{view}{read}{write}")));
    // what the callee stores into memory that holds a region is a view of it
    let store = format!(
        "func.func @h(%x: {BUF} {{mut, region = \"a\"}}, %z: {BUF} {{mut}}, %c: {SLOT} {{mut, holds = [\"a\"]}}, %v: {BUF} {{borrow}}) {{\n memref.store %v, %c[] : {SLOT}\n func.return\n}}"
    );
    let _ = store;
    let into = |viewed: &str| {
        format!(
            "func.func @h(%x: {BUF} {{mut, region = \"a\"}}, %z: {BUF} {{mut}}, %c: {SLOT} {{mut, holds = [\"a\"]}}) {{\n %s = struct.make %{viewed} {{borrow = [\"a\"]}} : struct<a: {BUF}>\n %v = struct.extract %s, a : struct<a: {BUF}>\n memref.store %v, %c[] : {SLOT}\n func.return\n}}"
        )
    };
    ok(&into("x"));
    fails(&into("z"), "E183");
    // the call: what is stored in the memory passed has to be of what is passed for the region
    let decl = format!(
        "func.func private @use({BUF} {{mut, region = \"a\"}}, {SLOT} {{borrow, holds = [\"a\"]}})\n"
    );
    let caller = |viewed: &str| {
        format!(
            "{decl}func.func @c(%n: index) {{\n %x = memref.alloc(%n) : {BUF}\n %y = memref.alloc(%n) : {BUF}\n %s = struct.make %{viewed} {{borrow = [\"a\"]}} : struct<a: {BUF}>\n \
             %v = struct.extract %s, a : struct<a: {BUF}>\n %c = memref.alloc() : {SLOT}\n memref.store %v, %c[] : {SLOT}\n func.call @use(%x, %c) : ({BUF}, {SLOT}) -> ()\n \
             memref.dealloc %c : {SLOT}\n memref.dealloc %x : {BUF}\n memref.dealloc %y : {BUF}\n func.return\n}}"
        )
    };
    ok(&caller("x"));
    fails(&caller("y"), "E183");
}

#[test]
fn each_field_of_a_result_can_be_a_view_of_a_region() {
    let st = format!("struct<a: {BUF}, b: {BUF}>");
    let res = "attributes {res_attrs = [{borrow, holds = {a = [\"a\"], b = [\"b\"]}}]}";
    let sig = format!("%x: {BUF} {{mut, region = \"a\"}}, %y: {BUF} {{mut, region = \"b\"}}");
    let f = |first: &str, second: &str| {
        format!(
            "func.func @f({sig}) -> {st} {res} {{\n %s = struct.make %{first}, %{second} {{borrow = [\"a\", \"b\"]}} : {st}\n func.return %s : {st}\n}}"
        )
    };
    ok(&f("x", "y"));
    fails(&f("y", "x"), "E178");
    // the caller holds each field of the result against its own region
    let decl = format!(
        "func.func private @pair_of({BUF} {{mut, region = \"a\"}}, {BUF} {{mut, region = \"b\"}}) -> {st} {res}\n"
    );
    let caller = |tail: &str| {
        format!(
            "{decl}func.func @c(%n: index) {{\n %x = memref.alloc(%n) : {BUF}\n %y = memref.alloc(%n) : {BUF}\n %r = func.call @pair_of(%x, %y) : ({BUF}, {BUF}) -> {st}\n {tail}\n func.return\n}}"
        )
    };
    let use_r =
        format!("%v = struct.extract %r, a : {st}\n %p = func.call @peek(%v) : ({BUF}) -> i32\n ");
    ok(&caller(&format!(
        "{use_r}memref.dealloc %x : {BUF}\n memref.dealloc %y : {BUF}"
    )));
    fails(
        &caller(&format!(
            "memref.dealloc %x : {BUF}\n {use_r}memref.dealloc %y : {BUF}"
        )),
        "E176",
    );
}

#[test]
fn a_field_that_holds_regions_has_to_be_a_field_and_name_regions() {
    let st = format!("struct<a: {BUF}, b: {BUF}>");
    fails(
        &format!(
            "func.func private @f({BUF} {{mut, region = \"a\"}}, {st} {{borrow, holds = {{zzz = [\"a\"]}}}})"
        ),
        "E171",
    );
    fails(
        &format!(
            "func.func private @f({BUF} {{mut, region = \"a\"}}, {st} {{borrow, holds = {{a = [\"q\"]}}}})"
        ),
        "E171",
    );
    ok(&format!(
        "func.func private @f({BUF} {{mut, region = \"a\"}}, {st} {{borrow, holds = {{a = [\"a\"]}}}})"
    ));
}

#[test]
fn generic_code_is_checked_again_once_its_types_are_known() {
    // in the body `T` is not known to hold a buffer, so what is taken out of the struct is not followed
    let drops = |dropped: &str| {
        format!(
            "func.func private @sink_t(!gen.t<0> {{own}})\n\
             func.func @unwrap(%s: struct<a: !gen.t<0>> {{own}}) {{\n %y = struct.unpack %s : struct<a: !gen.t<0>>\n {dropped}func.return\n}}\n\
             func.func @main(%n: index) {{\n %b = memref.alloc(%n) : {BUF}\n %s = struct.make %b : struct<a: {BUF}>\n func.call @unwrap<{BUF}>(%s) : (struct<a: {BUF}>) -> ()\n func.return\n}}"
        )
    };
    let before = "verify-structure, verify-types, verify-ownership";
    let after =
        "verify-structure, verify-types, verify-ownership, specialize, verify-ownership-instances";
    // the field is never dropped: the generic body cannot tell, the instance can
    let bad = drops("");
    let (report, passed) = check(&bad, before);
    assert!(passed, "{report}");
    let (report, passed) = check(&bad, after);
    assert!(!passed && report.contains("E169"), "{report}");
    // dropped by a generic callee that takes it
    let good = drops("func.call @sink_t<!gen.t<0>>(%y) : (!gen.t<0>) -> ()\n ");
    let (report, passed) = check(&good, after);
    assert!(passed, "{report}");
}

/// What `pipeline` says (the text of `explain-ownership` or `audit-ownership`) about `src`.
fn said(src: &str, pipeline: &str) -> String {
    super::EXPLAINED.with(|c| *c.borrow_mut() = Some(String::new()));
    let _ = check(src, pipeline);
    super::EXPLAINED.with(|c| c.borrow_mut().take().unwrap_or_default())
}

#[test]
fn explain_says_what_the_check_made_of_each_value() {
    let st = format!("struct<a: {BUF}>");
    let src = format!(
        "{DECLS}func.func @f(%n: index) {{\n %x = memref.alloc(%n) : {BUF}\n %s = struct.make %x {{mut = [\"a\"]}} : {st}\n %v = struct.extract %s, a : {st}\n \
         %r = func.call @peek(%v) : ({BUF}) -> i32\n memref.dealloc %x : {BUF}\n func.return\n}}"
    );
    let text = said(&src, "explain-ownership");
    assert!(text.contains("@f"), "{text}");
    // the owner, the struct that lends it, and the view
    assert!(
        text.contains("%x") && text.contains("own") && text.contains("memref.alloc"),
        "{text}"
    );
    assert!(
        text.contains("%s") && text.contains("exclusive loan of %x"),
        "{text}"
    );
    assert!(text.contains("%v") && text.contains("borrow"), "{text}");
}

#[test]
fn audit_lists_where_the_program_says_it_knows_better() {
    let src = format!(
        "{DECLS}func.func private @shared({BUF} {{alias}})\nfunc.func @f(%n: index) {{\n %x = memref.alloc(%n) : {BUF}\n %y = memref.alloc(%n) : {BUF}\n \
         func.call @fill(%x) {{unchecked}} : ({BUF}) -> ()\n memref.leak %y : {BUF}\n memref.dealloc %x : {BUF}\n func.return\n}}"
    );
    let text = said(&src, "audit-ownership");
    assert!(text.contains("alias      @shared: parameter 1"), "{text}");
    assert!(text.contains("unchecked  @f: func.call"), "{text}");
    assert!(text.contains("leak       @f: memref.leak %y"), "{text}");
    assert!(text.contains("1 unchecked, 1 alias, 1 leak"), "{text}");
}

#[test]
fn a_slot_that_holds_a_view_cannot_give_it_away_as_an_owner() {
    let slot = format!(
        "%c = memref.alloc() : {SLOT}\n %y = memref.alloc(%n) : {BUF}\n %v = func.call @pick(%y) : ({BUF}) -> {BUF}\n memref.store %v, %c[] : {SLOT}\n "
    );
    let decl = format!(
        "func.func private @pick({BUF} {{mut, region = \"a\"}}) -> {BUF} attributes {{res_attrs = [{{mut, holds = [\"a\"]}}]}}\n"
    );
    let body = |take: &str| {
        format!(
            "{decl}{}",
            one(&format!(
                "{slot}{take}memref.dealloc %c : {SLOT}\n memref.dealloc %y : {BUF}\n memref.dealloc %x : {BUF}\n func.return"
            ))
        )
    };
    // taken out as an owner and freed: it is a view of %y
    fails(
        &body(&format!(
            "%t = memref.load %c[] {{own}} : {SLOT}\n memref.dealloc %t : {BUF}\n "
        )),
        "E164",
    );
    // read through, or lent, it is fine
    ok(&body(&format!(
        "%t = memref.load %c[] : {SLOT}\n %r = func.call @peek(%t) : ({BUF}) -> i32\n "
    )));
}

#[test]
fn strip_turns_the_modes_into_hints_and_leaves_other_attributes() {
    let src = "func.func private @f(memref<?xi32> {own, alignment = 16}, memref<?xi32> {borrow}, memref<?xi32> {mut}, memref<i32> {out}) -> memref<?xi32> attributes {res_attrs = [{own}]}";
    let mut c = run(src);
    assert!(!c.has_error, "{}", c.diagnostics);
    let capture = StringConsumer::new();
    let consumer: Arc<dyn Consumer> = capture.clone();
    let codes = dark_lang_diagnostics::code_registry();
    let mut registry = PassRegistry::new();
    register_standard(&mut registry);
    let pipeline = Pipeline::parse("strip-ownership, verify-structure", &registry).unwrap();
    let mut manager = PassManager::new();
    manager.set_pipeline(pipeline);
    manager
        .run(&c.ctx, &mut c.module, &consumer, &codes)
        .unwrap();
    let mut text = String::new();
    crate::parser::ir::dumper::Writer::new(&mut text)
        .write_module(&c.ctx, &c.module)
        .expect("prints");
    assert!(
        !text.contains("{own")
            && !text.contains("borrow")
            && !text.contains("{mut")
            && !text.contains("{out"),
        "{text}"
    );
    assert!(text.contains("alignment = 16"), "{text}");
    // own: noalias; borrow: readonly, nocapture; mut: noalias, nocapture; out: noalias, writeonly, nocapture
    assert!(
        text.contains("noalias") && text.contains("readonly, nocapture"),
        "{text}"
    );
    assert!(text.contains("noalias, writeonly, nocapture"), "{text}");
    // the result of a function that gives its caller a buffer is fresh
    assert!(text.contains("res_attrs = [{noalias}]"), "{text}");
    // a second run finds no mode and leaves the hints alone
    let before = text.clone();
    manager
        .run(&c.ctx, &mut c.module, &consumer, &codes)
        .unwrap();
    let mut again = String::new();
    crate::parser::ir::dumper::Writer::new(&mut again)
        .write_module(&c.ctx, &c.module)
        .expect("prints");
    assert_eq!(before, again);
}

#[test]
fn code_with_no_mode_is_not_looked_at() {
    let (report, ok) = check(
        "func.func @f(%b: memref<4xi32>) {\n memref.dealloc %b : memref<4xi32>\n memref.dealloc %b : memref<4xi32>\n func.return\n}",
        "verify-ownership",
    );
    assert!(ok, "{report}");
}

const RES: &str = "func.func private @open() -> !res.fd attributes {res_attrs = [{own}]}\n\
    func.func private @close(!res.fd {own})\n\
    func.func private @read(!res.fd {borrow}) -> i32\n\
    func.func private @seek(!res.fd {mut})\n";

#[test]
fn a_resource_is_owned_lent_and_released_like_a_buffer() {
    let run = |body: &str| {
        format!(
            "{RES}func.func @f() {{\n %f = func.call @open() : () -> !res.fd\n {body}\n func.return\n}}"
        )
    };
    let good = "%r = func.call @read(%f) : (!res.fd) -> i32\n func.call @seek(%f) : (!res.fd) -> ()\n func.call @close(%f) : (!res.fd) -> ()";
    let (report, passed) = check(&run(good), "verify-ownership");
    assert!(passed, "{report}");
    // nothing releases it
    let (report, passed) = check(
        &run("%r = func.call @read(%f) : (!res.fd) -> i32"),
        "verify-ownership",
    );
    assert!(!passed && report.contains("E169"), "{report}");
    // released twice
    let (report, passed) = check(
        &run("func.call @close(%f) : (!res.fd) -> ()\n func.call @close(%f) : (!res.fd) -> ()"),
        "verify-ownership",
    );
    assert!(!passed && report.contains("E163"), "{report}");
    // used after it was released
    let (report, passed) = check(
        &run(
            "func.call @close(%f) : (!res.fd) -> ()\n %r = func.call @read(%f) : (!res.fd) -> i32",
        ),
        "verify-ownership",
    );
    assert!(!passed && report.contains("E163"), "{report}");
}

#[test]
fn a_resource_in_a_struct_is_tracked_field_by_field() {
    let st = "struct<f: !res.fd, b: memref<?xi32>>";
    let src = |tail: &str| {
        format!(
            "{RES}func.func @f(%n: index) {{\n %f = func.call @open() : () -> !res.fd\n %b = memref.alloc(%n) : memref<?xi32>\n \
             %s = struct.make %f, %b : {st}\n {tail}\n func.return\n}}"
        )
    };
    let (report, passed) = check(
        &src(&format!(
            "%f2, %b2 = struct.unpack %s : {st}\n func.call @close(%f2) : (!res.fd) -> ()\n memref.dealloc %b2 : memref<?xi32>"
        )),
        "verify-ownership",
    );
    assert!(passed, "{report}");
    // the buffer is freed and the handle is forgotten inside the struct
    let (report, passed) = check(
        &src(&format!(
            "%b2 = struct.extract %s, b {{own}} : {st}\n memref.dealloc %b2 : memref<?xi32>"
        )),
        "verify-ownership",
    );
    assert!(!passed && report.contains("E169"), "{report}");
}

#[test]
fn only_resources_and_buffers_take_a_mode() {
    let (report, passed) = check("func.func private @f(!other.fd {own})", "verify-ownership");
    assert!(!passed && report.contains("E171"), "{report}");
    let (report, passed) = check("func.func private @f(!res.fd {own})", "verify-ownership");
    assert!(passed, "{report}");
}

#[test]
fn a_reshaped_or_transposed_view_borrows_the_buffer_like_a_window() {
    let body = |use_view: &str, free: &str| {
        format!(
            "func.func private @read2(memref<6xf32> {{borrow}}) -> f32\n\
             func.func @f() {{\n %a = memref.alloc() : memref<2x3xf32>\n \
             %v = memref.collapse_shape %a [[0, 1]] : memref<2x3xf32> into memref<6xf32>\n {use_view}{free}\n func.return\n}}"
        )
    };
    let read = "%r = func.call @read2(%v) : (memref<6xf32>) -> f32\n ";
    let free = "memref.dealloc %a : memref<2x3xf32>";
    // used, then the buffer freed
    let (report, ok) = check(&body(read, free), "verify-ownership");
    assert!(ok, "{report}");
    // freed while the view is used after
    let (report, ok) = check(&body("", &format!("{free}\n {read}")), "verify-ownership");
    assert!(!ok && report.contains("E176"), "{report}");
    // a view cannot be freed
    let (report, ok) = check(
        &body("", "memref.dealloc %v : memref<6xf32>"),
        "verify-ownership",
    );
    assert!(!ok && report.contains("E164"), "{report}");
    // the other two views behave the same
    let (report, ok) = check(
        "func.func @g() {\n %a = memref.alloc() : memref<2x3xf32>\n %t = memref.transpose %a [1, 0] : memref<2x3xf32> to memref<3x2xf32, strided<[1, 3], offset: 0>>\n \
         memref.dealloc %a : memref<2x3xf32>\n %c = arith.constant 0 : index\n %x = memref.load %t[%c, %c] : memref<3x2xf32, strided<[1, 3], offset: 0>>\n func.return\n}",
        "verify-ownership",
    );
    assert!(!ok && report.contains("E176"), "{report}");
}

#[test]
fn an_atomic_update_writes_and_realloc_moves_the_buffer() {
    let atomic = |mode: &str| {
        format!(
            "func.func @f(%m: memref<?xf32> {{{mode}}}, %i: index, %v: f32) {{\n %o = memref.atomic_rmw addf %v, %m[%i] : (f32, memref<?xf32>) -> f32\n func.return\n}}"
        )
    };
    let (report, ok) = check(&atomic("mut"), "verify-ownership");
    assert!(ok, "{report}");
    let (report, ok) = check(&atomic("borrow"), "verify-ownership");
    assert!(!ok && report.contains("E165"), "{report}");
    // the old buffer is gone, the new one is ours to free
    let grow = |tail: &str| {
        format!(
            "func.func @f(%n: index) {{\n %a = memref.alloc(%n) : memref<?xf32>\n %b = memref.realloc %a(%n) : memref<?xf32> to memref<?xf32>\n {tail}\n func.return\n}}"
        )
    };
    let (report, ok) = check(
        &grow("memref.dealloc %b : memref<?xf32>"),
        "verify-ownership",
    );
    assert!(ok, "{report}");
    let (report, ok) = check(
        &grow("memref.dealloc %a : memref<?xf32>\n memref.dealloc %b : memref<?xf32>"),
        "verify-ownership",
    );
    assert!(!ok && report.contains("E163"), "{report}");
    let (report, ok) = check(&grow(""), "verify-ownership");
    assert!(!ok && report.contains("E169"), "{report}");
}

#[test]
fn global_memory_is_shared_and_never_freed() {
    let decl = "memref.global @table : memref<2xf32>\n";
    let (report, ok) = check(
        &format!(
            "{decl}func.func @f(%v: f32) {{\n %g = memref.get_global @table : memref<2xf32>\n %c = arith.constant 0 : index\n memref.store %v, %g[%c] : memref<2xf32>\n func.return\n}}"
        ),
        "verify-ownership",
    );
    assert!(ok, "{report}");
    let (report, ok) = check(
        &format!(
            "{decl}func.func @f() {{\n %g = memref.get_global @table : memref<2xf32>\n memref.dealloc %g : memref<2xf32>\n func.return\n}}"
        ),
        "verify-ownership",
    );
    assert!(!ok && report.contains("E164"), "{report}");
}

#[test]
fn a_chosen_region_moves_what_every_choice_moves() {
    // an owner is given away on every way, so nothing is left to drop; on one way only, the other keeps it
    let switch = |first: &str, default: &str| {
        format!(
            "{DECLS}func.func @f(%i: index, %n: index) {{\n %a = memref.alloc(%n) : {BUF}\n \
             scf.index_switch %i\n case 1 {{\n {first}\n }}\n default {{\n {default}\n }}\n func.return\n}}"
        )
    };
    let take = format!("func.call @take(%a) : ({BUF}) -> ()");
    let fill = format!("func.call @fill(%a) : ({BUF}) -> ()");
    let (report, ok) = check(&switch(&take, &take), "verify-ownership");
    assert!(ok, "{report}");
    // one way keeps it: nothing frees it on that way
    let (report, ok) = check(&switch(&take, &fill), "verify-ownership");
    assert!(!ok && report.contains("E169"), "{report}");
    let (report, ok) = check(
        &switch(&take, &format!("{fill}\n memref.dealloc %a : {BUF}")),
        "verify-ownership",
    );
    assert!(ok, "{report}");
    // and used again after moving on every way
    let (report, ok) = check(
        &format!(
            "{DECLS}func.func @f(%i: index, %n: index) {{\n %a = memref.alloc(%n) : {BUF}\n \
             scf.execute_region {{\n {take}\n }}\n {fill}\n func.return\n}}"
        ),
        "verify-ownership",
    );
    assert!(!ok && report.contains("E163"), "{report}");
}

#[test]
fn the_body_of_a_parallel_loop_runs_again_for_every_iteration() {
    // an owner made outside and given away inside moves again on the next iteration
    let (report, ok) = check(
        &format!(
            "{DECLS}func.func @f(%n: index) {{\n %c0 = arith.constant 0 : index\n %c1 = arith.constant 1 : index\n %a = memref.alloc(%n) : {BUF}\n \
             scf.forall (%i) in (%n) {{\n func.call @take(%a) : ({BUF}) -> ()\n }}\n func.return\n}}"
        ),
        "verify-ownership",
    );
    assert!(!ok && report.contains("E163"), "{report}");
    // one made and freed inside is fine
    let (report, ok) = check(
        &format!(
            "{DECLS}func.func @f(%n: index) {{\n scf.parallel (%i) = (%n) to (%n) step (%n) {{\n %t = memref.alloc(%n) : {BUF}\n memref.dealloc %t : {BUF}\n }}\n func.return\n}}"
        ),
        "verify-ownership",
    );
    assert!(ok, "{report}");
}

#[test]
fn a_dma_reads_its_source_and_writes_its_destination() {
    let copy = |dst: &str| {
        format!(
            "func.func @f(%s: memref<64xf32> {{borrow}}, %d: memref<64xf32> {{{dst}}}, %t: memref<1xi32> {{mut}}, %i: index, %n: index, %k: index) {{\n \
             memref.dma_start %s[%i], %d[%i], %n, %t[%k] : memref<64xf32>, memref<64xf32>, memref<1xi32>\n func.return\n}}"
        )
    };
    let (report, ok) = check(&copy("mut"), "verify-ownership");
    assert!(ok, "{report}");
    let (report, ok) = check(&copy("borrow"), "verify-ownership");
    assert!(!ok && report.contains("E165"), "{report}");
}

#[test]
fn a_vector_store_writes_and_a_vector_load_reads() {
    let at = |mode: &str, op: &str| {
        format!(
            "func.func @f(%m: memref<?xf32> {{{mode}}}, %i: index, %v: vector<4xf32>) {{\n {op}\n func.return\n}}"
        )
    };
    let store = "vector.store %v, %m[%i] : memref<?xf32>, vector<4xf32>";
    let load = "%l = vector.load %m[%i] : memref<?xf32>, vector<4xf32>";
    let (report, ok) = check(&at("mut", store), "verify-ownership");
    assert!(ok, "{report}");
    let (report, ok) = check(&at("borrow", store), "verify-ownership");
    assert!(!ok && report.contains("E165"), "{report}");
    let (report, ok) = check(&at("borrow", load), "verify-ownership");
    assert!(ok, "{report}");
}

#[test]
fn a_window_inside_a_window_keeps_only_its_own_cells_alive() {
    let w = |sizes: &str| format!("memref<{sizes}xi32, strided<[1], offset: ?>>");
    let body = |write: &str| {
        format!(
            "func.func private @poke({}  {{mut}})\nfunc.func @f() {{\n %c3 = arith.constant 3 : index\n %c4 = arith.constant 4 : index\n %z = arith.constant 0 : i32\n %b = memref.alloc() : memref<8xi32>\n \
             %outer = memref.subview %b[3][2][1] : memref<8xi32> to {}\n %inner = memref.subview %outer[1][1][1] : {} to {}\n \
             memref.store %z, %b[{write}] : memref<8xi32>\n func.call @poke(%inner) : ({}) -> ()\n memref.dealloc %b : memref<8xi32>\n func.return\n}}",
            w("1"),
            w("2"),
            w("2"),
            w("1"),
            w("1")
        )
    };
    // cell 3 is in the outer window but not in the inner one, which is what is used after
    let (report, ok) = check(&body("%c3"), "verify-ownership");
    assert!(ok, "{report}");
    // cell 4 is the inner window's
    let (report, ok) = check(&body("%c4"), "verify-ownership");
    assert!(!ok && report.contains("E176"), "{report}");
}

#[test]
fn a_loan_that_is_live_on_one_way_only_is_held_where_it_is_made() {
    // %b is borrowed twice, the two windows overlapping at cell 7: one way uses the first, the other the second. The
    // check holds a loan from where it is made to its last use on any path, so it rejects what no single run does wrong
    let src = "func.func private @peek(memref<1xi32, strided<[1], offset: ?>> {borrow})\nfunc.func private @poke(memref<2xi32, strided<[2], offset: ?>> {mut})\n\
        func.func @f(%g: i1) {\n %b = memref.alloc() : memref<8xi32>\n %first = memref.subview %b[6][2][1] : memref<8xi32> to memref<2xi32, strided<[1], offset: ?>>\n \
        %second = memref.subview %b[5][2][2] : memref<8xi32> to memref<2xi32, strided<[2], offset: ?>>\n cf.cond_br %g, ^a, ^b\n^a:\n \
        %cell = memref.subview %first[1][1][1] : memref<2xi32, strided<[1], offset: ?>> to memref<1xi32, strided<[1], offset: ?>>\n func.call @peek(%cell) : (memref<1xi32, strided<[1], offset: ?>>) -> ()\n cf.br ^done\n^b:\n \
        func.call @poke(%second) : (memref<2xi32, strided<[2], offset: ?>>) -> ()\n cf.br ^done\n^done:\n memref.dealloc %b : memref<8xi32>\n func.return\n}";
    let (report, ok) = check(src, "verify-ownership");
    assert!(!ok && report.contains("E176"), "{report}");
}

#[test]
fn naming_the_parameters_of_a_declaration_points_at_the_name() {
    let c = crate::testing::convert::run("func.func private @body(%e: !llvm.ptr, %x: i64) -> i64\n");
    assert!(c.has_error);
    // the caret is under `%e`, not under the keyword that begins the line
    let line = c
        .diagnostics
        .lines()
        .find(|l| l.contains('^'))
        .expect("a marker");
    let text = c.diagnostics.lines().find(|l| l.contains("func.func private")).expect("the line");
    let at = line.find('^').unwrap() - line.find('┆').unwrap();
    let start = text.find("func.func").unwrap() - text.find('|').unwrap();
    assert!(at > start, "{}", c.diagnostics);
}

/// A buffer lent to a function whose result is a buffer of its own can be freed right after the call:
/// the result is not a view of what was lent, so freeing the lent buffer before returning the result is valid.
#[test]
fn a_buffer_lent_to_a_function_with_an_owned_result_can_be_freed_after_the_call() {
    let source = "func.func @copy(%x: memref<4xi64> {borrow}) -> memref<4xi64> attributes {res_attrs = [{own}]} {\n %r = memref.alloc() : memref<4xi64>\n memref.copy %x, %r : memref<4xi64> to memref<4xi64>\n func.return %r : memref<4xi64>\n}\n\
        func.func @make() -> memref<4xi64> attributes {res_attrs = [{own}]} {\n %m = memref.alloc() : memref<4xi64>\n %r = func.call @copy(%m) : (memref<4xi64>) -> memref<4xi64>\n memref.dealloc %m : memref<4xi64>\n func.return %r : memref<4xi64>\n}";
    let (report, ok) = check(source, "ownership");
    assert!(ok && !report.contains("E169"), "{report}");
}

#[test]
fn moving_a_container_with_a_full_slot_into_local_storage_or_a_branch_is_rejected() {
    // Storing an owner whose own slot is full into an outer slot would hide the inner buffer after load {own}.
    fails(
        "func.func @nested_slot_leak() {\n \
         %outer = memref.alloc() : memref<memref<memref<4xi32>>>\n \
         %mid = memref.alloc() : memref<memref<4xi32>>\n \
         %inner = memref.alloc() : memref<4xi32>\n \
         memref.store %inner, %mid[] : memref<memref<4xi32>>\n \
         memref.store %mid, %outer[] : memref<memref<memref<4xi32>>>\n \
         %m = memref.load %outer[] {own} : memref<memref<memref<4xi32>>>\n \
         memref.dealloc %m : memref<memref<4xi32>>\n \
         memref.dealloc %outer : memref<memref<memref<4xi32>>>\n \
         func.return\n}",
        "E180",
    );
    // Packing a full-slot container into a struct would hide the inner buffer after struct.extract {own}.
    fails(
        "func.func @struct_slot_leak() {\n \
         %mid = memref.alloc() : memref<memref<4xi32>>\n \
         %inner = memref.alloc() : memref<4xi32>\n \
         memref.store %inner, %mid[] : memref<memref<4xi32>>\n \
         %s = struct.make %mid : struct<f: memref<memref<4xi32>>>\n \
         %m = struct.extract %s, f {own} : struct<f: memref<memref<4xi32>>>\n \
         memref.dealloc %m : memref<memref<4xi32>>\n \
         func.return\n}",
        "E180",
    );
    // Passing a full-slot container as a block argument would hide the inner buffer in the target block.
    fails(
        "func.func @br_slot_leak() {\n \
         %mid = memref.alloc() : memref<memref<4xi32>>\n \
         %inner = memref.alloc() : memref<4xi32>\n \
         memref.store %inner, %mid[] : memref<memref<4xi32>>\n \
         cf.br ^bb1(%mid : memref<memref<4xi32>>)\n\
         ^bb1(%m: memref<memref<4xi32>>):\n \
         memref.dealloc %m : memref<memref<4xi32>>\n \
         func.return\n}",
        "E180",
    );
    // Empty-slot containers may still move freely into outer slots, structs, or branches.
    ok(
        "func.func @empty_container_moves() {\n \
         %outer = memref.alloc() : memref<memref<memref<4xi32>>>\n \
         %mid = memref.alloc() : memref<memref<4xi32>>\n \
         memref.store %mid, %outer[] : memref<memref<memref<4xi32>>>\n \
         %m = memref.load %outer[] {own} : memref<memref<memref<4xi32>>>\n \
         memref.dealloc %m : memref<memref<4xi32>>\n \
         memref.dealloc %outer : memref<memref<memref<4xi32>>>\n \
         func.return\n}",
    );
}

#[test]
fn stack_slot_inside_a_loop_cannot_leak_its_owned_buffer() {
    fails(
        "func.func @loop_alloca_slot_leak() {\n \
         %c0 = arith.constant 0 : index\n \
         %c1 = arith.constant 1 : index\n \
         %c2 = arith.constant 2 : index\n \
         scf.for %i = %c0 to %c2 step %c1 {\n \
           %s = memref.alloca() : memref<memref<4xi32>>\n \
           %inner = memref.alloc() : memref<4xi32>\n \
           memref.store %inner, %s[] : memref<memref<4xi32>>\n \
           scf.yield\n \
         }\n \
         func.return\n}",
        "E180",
    );
}

#[test]
fn reading_an_uninitialized_out_parameter_through_a_subview_is_rejected() {
    fails(
        "func.func @read_uninit_via_subview(%dst: memref<4xi32> {out}) -> i32 {\n \
         %c0 = arith.constant 0 : index\n \
         %v0 = arith.constant 0 : i32\n \
         %v = memref.subview %dst[0][2][1] : memref<4xi32> to memref<2xi32, strided<[1], offset: ?>>\n \
         %x = memref.load %v[%c0] : memref<2xi32, strided<[1], offset: ?>>\n \
         memref.store %v0, %dst[%c0] : memref<4xi32>\n \
         func.return %x : i32\n}",
        "E168",
    );
    // Writing only a subview does not initialize the whole {out} parameter.
    fails(
        "func.func @partial_subview_write_does_not_init_out(%dst: memref<4xi32> {out}) {\n \
         %c0 = arith.constant 0 : index\n \
         %v0 = arith.constant 0 : i32\n \
         %v = memref.subview %dst[0][2][1] : memref<4xi32> to memref<2xi32, strided<[1], offset: ?>>\n \
         memref.store %v0, %v[%c0] : memref<2xi32, strided<[1], offset: ?>>\n \
         func.return\n}",
        "E167",
    );
}

#[test]
fn loan_conflict_and_slot_take_diagnostics_use_correct_grammar() {
    let (report, ok) = check(
        "func.func @f() -> i32 {\n \
         %c0 = arith.constant 0 : index\n \
         %buf = memref.alloc() : memref<4xi32>\n \
         %v = memref.subview %buf[0][2][1] : memref<4xi32> to memref<2xi32, strided<[1], offset: ?>>\n \
         memref.dealloc %buf : memref<4xi32>\n \
         %x = memref.load %v[%c0] : memref<2xi32, strided<[1], offset: ?>>\n \
         func.return %x : i32\n}",
        "verify-ownership",
    );
    assert!(!ok && report.contains("still holds a read-only loan of it"), "{report}");
    let (report, ok) = check(
        "func.func @g(%slot: memref<memref<4xi32>> {mut}) {\n \
         %m = memref.load %slot[] {own} : memref<memref<4xi32>>\n \
         memref.dealloc %m : memref<4xi32>\n \
         func.return\n}",
        "verify-ownership",
    );
    assert!(!ok && report.contains("cannot be taken out of its slot"), "{report}");
}

/// A result slot a pass adds (a plain pointer, no mode): returning a buffer stores it there, which is not a loan the
/// slot held before, so the reads of the buffer ahead of that store are no conflict.
#[test]
fn a_result_slot_with_no_mode_holds_nothing_before_its_store() {
    ok("func.func private @len(%m: memref<?xi8> {borrow}) -> index {\n \
        %c0 = arith.constant 0 : index\n \
        %n = memref.dim %m, %c0 : memref<?xi8>\n \
        func.return %n : index\n}\n\
        func.func @f(%buf: memref<?xi8> {mut}, %slot: !llvm.ptr) {\n \
        %n = func.call @len(%buf) : (memref<?xi8>) -> (index)\n \
        llvm.store %buf, %slot : memref<?xi8>, !llvm.ptr\n \
        func.return\n}");
}

/// A store over a slot replaces the view it held: the first buffer may be written while the slot views the second. Where
/// only one path replaced it, both are still held.
#[test]
fn a_view_stored_over_another_releases_the_first_buffer() {
    const V: &str = "memref<2xi32, strided<[1], offset: ?>>";
    let f = |replace: &str| {
        format!(
            "func.func @f(%x: memref<4xi32> {{mut}}, %y: memref<4xi32> {{mut}}, %c: i1) -> i32 {{\n \
             %c0 = arith.constant 0 : index\n \
             %one = arith.constant 1 : i32\n \
             %slot = memref.alloca() : memref<{V}>\n \
             %v = memref.subview %x[0][2][1] : memref<4xi32> to {V}\n \
             memref.store %v, %slot[] : memref<{V}>\n \
             %w = memref.subview %y[0][2][1] : memref<4xi32> to {V}\n \
             {replace}\n \
             memref.store %one, %x[%c0] : memref<4xi32>\n \
             %b = memref.load %slot[] : memref<{V}>\n \
             %r = memref.load %b[%c0] : {V}\n \
             func.return %r : i32\n}}"
        )
    };
    ok(&f(&format!("memref.store %w, %slot[] : memref<{V}>")));
    fails(&f(""), "E176");
    fails(
        &f(&format!("cf.cond_br %c, ^set, ^done\n ^set:\n memref.store %w, %slot[] : memref<{V}>\n cf.br ^done\n ^done:")),
        "E176",
    );
}

/// A local slot reassigned (`v = r.view()`): the store replaces the view it held, so writing the buffer before the new
/// view is stored is no conflict. Reading the old view back through the slot after the write still is.
#[test]
fn a_slot_overwritten_with_a_new_view_ends_the_loan_of_the_old_one() {
    const V: &str = "memref<2xi32, strided<[1], offset: ?>>";
    let body = |reassign: bool| {
        format!(
            "func.func @f(%buf: memref<4xi32> {{mut}}) -> i32 {{\n \
             %c0 = arith.constant 0 : index\n \
             %one = arith.constant 1 : i32\n \
             %slot = memref.alloca() : memref<{V}>\n \
             %v = memref.subview %buf[0][2][1] : memref<4xi32> to {V}\n \
             memref.store %v, %slot[] : memref<{V}>\n \
             %a = memref.load %slot[] : memref<{V}>\n \
             %x = memref.load %a[%c0] : {V}\n \
             memref.store %one, %buf[%c0] : memref<4xi32>\n \
             {}\
             %b = memref.load %slot[] : memref<{V}>\n \
             %y = memref.load %b[%c0] : {V}\n \
             %r = arith.addi %x, %y : i32\n \
             func.return %r : i32\n}}",
            if reassign {
                format!("%w = memref.subview %buf[0][2][1] : memref<4xi32> to {V}\n memref.store %w, %slot[] : memref<{V}>\n ")
            } else {
                String::new()
            }
        )
    };
    ok(&body(true));
    fails(&body(false), "E176");
}

#[test]
fn putting_an_exclusive_buffer_into_two_struct_fields_is_rejected() {
    // Putting a `{mut}` parameter into two fields of one struct without `{borrow}` would allow
    // two simultaneous mutable extracts of the same memory (`E182`).
    fails(
        "func.func @alias_mut_in_struct(%m: memref<4xi32> {mut}) {\n \
         %c0 = arith.constant 0 : index\n \
         %v1 = arith.constant 1 : i32\n \
         %s = struct.make %m, %m : struct<a: memref<4xi32>, b: memref<4xi32>>\n \
         %a = struct.extract %s, a {mut} : struct<a: memref<4xi32>, b: memref<4xi32>>\n \
         %b = struct.extract %s, b {mut} : struct<a: memref<4xi32>, b: memref<4xi32>>\n \
         memref.store %v1, %a[%c0] : memref<4xi32>\n \
         memref.store %v1, %b[%c0] : memref<4xi32>\n \
         memref.store %v1, %a[%c0] : memref<4xi32>\n \
         func.return\n}",
        "E182",
    );
    // Inserting `%m` into field `b` while field `a` already holds `%m` as `{mut}` is also `E182`.
    fails(
        "func.func @alias_mut_in_insert(%m: memref<4xi32> {mut}, %other: memref<4xi32> {mut}) {\n \
         %s0 = struct.make %m, %other : struct<a: memref<4xi32>, b: memref<4xi32>>\n \
         %s1 = struct.insert %m into %s0, b : struct<a: memref<4xi32>, b: memref<4xi32>>\n \
         func.return\n}",
        "E182",
    );
    // Lending `%m` read-only in BOTH fields is still allowed.
    ok(
        "func.func @shared_borrow_in_both_fields(%m: memref<4xi32> {mut}) -> i32 {\n \
         %c0 = arith.constant 0 : index\n \
         %s = struct.make %m, %m {borrow = [\"a\", \"b\"]} : struct<a: memref<4xi32>, b: memref<4xi32>>\n \
         %a = struct.extract %s, a : struct<a: memref<4xi32>, b: memref<4xi32>>\n \
         %b = struct.extract %s, b : struct<a: memref<4xi32>, b: memref<4xi32>>\n \
         %x = memref.load %a[%c0] : memref<4xi32>\n \
         %y = memref.load %b[%c0] : memref<4xi32>\n \
         %r = arith.addi %x, %y : i32\n \
         func.return %r : i32\n}",
    );
}

#[test]
fn dynamic_index_load_cannot_double_take_or_load_maybe_empty_array_slot() {
    // Loading at a runtime index when only `[0]` was stored may hit an empty slot (`E179`)
    // and must not permit taking `{own}` twice (which would double-free `%b`).
    fails(
        "func.func @dyn_array_double_free(%i: index) {\n \
         %c0 = arith.constant 0 : index\n \
         %arr = memref.alloc() : memref<4xmemref<4xi32>>\n \
         %b = memref.alloc() : memref<4xi32>\n \
         memref.store %b, %arr[%c0] : memref<4xmemref<4xi32>>\n \
         %x1 = memref.load %arr[%i] {own} : memref<4xmemref<4xi32>>\n \
         %x2 = memref.load %arr[%i] {own} : memref<4xmemref<4xi32>>\n \
         memref.dealloc %x1 : memref<4xi32>\n \
         memref.dealloc %x2 : memref<4xi32>\n \
         %rest = memref.load %arr[%c0] {own} : memref<4xmemref<4xi32>>\n \
         memref.dealloc %rest : memref<4xi32>\n \
         memref.dealloc %arr : memref<4xmemref<4xi32>>\n \
         func.return\n}",
        "E179",
    );
    // Storing at a dynamic index then overwriting an already-materialized constant index is `E175`.
    fails(
        "func.func @dyn_then_const_overwrite(%i: index) -> memref<4xmemref<4xi32>> attributes {res_attrs = [{own}]} {\n \
         %c0 = arith.constant 0 : index\n \
         %arr = memref.alloc() : memref<4xmemref<4xi32>>\n \
         %a = memref.alloc() : memref<4xi32>\n \
         memref.store %a, %arr[%c0] : memref<4xmemref<4xi32>>\n \
         %a2 = memref.load %arr[%c0] {own} : memref<4xmemref<4xi32>>\n \
         memref.dealloc %a2 : memref<4xi32>\n \
         %b = memref.alloc() : memref<4xi32>\n \
         memref.store %b, %arr[%i] : memref<4xmemref<4xi32>>\n \
         %c = memref.alloc() : memref<4xi32>\n \
         memref.store %c, %arr[%c0] : memref<4xmemref<4xi32>>\n \
         func.return %arr : memref<4xmemref<4xi32>>\n}",
        "E175",
    );
}

#[test]
fn cfg_back_edge_reallocating_live_owner_is_rejected_and_freed_loop_is_accepted() {
    // Re-executing `memref.alloc` on a CFG back-edge without freeing the previous iteration's buffer leaks (`E169`).
    fails(
        "func.func @cf_loop_leak(%n: i32) {\n \
         %c0 = arith.constant 0 : i32\n \
         %c1 = arith.constant 1 : i32\n \
         cf.br ^loop(%c0 : i32)\n\
         ^loop(%i: i32):\n \
         %x = memref.alloc() : memref<4xi32>\n \
         %next = arith.addi %i, %c1 : i32\n \
         %more = arith.cmpi slt, %next, %n : i32\n \
         cf.cond_br %more, ^loop(%next : i32), ^exit\n\
         ^exit:\n \
         memref.dealloc %x : memref<4xi32>\n \
         func.return\n}",
        "E169",
    );
    // Freeing `%x` inside each iteration before looping back is accepted.
    ok(
        "func.func @cf_loop_ok(%n: i32) {\n \
         %c0 = arith.constant 0 : i32\n \
         %c1 = arith.constant 1 : i32\n \
         cf.br ^loop(%c0 : i32)\n\
         ^loop(%i: i32):\n \
         %x = memref.alloc() : memref<4xi32>\n \
         memref.dealloc %x : memref<4xi32>\n \
         %next = arith.addi %i, %c1 : i32\n \
         %more = arith.cmpi slt, %next, %n : i32\n \
         cf.cond_br %more, ^loop(%next : i32), ^exit\n\
         ^exit:\n \
         func.return\n}",
    );
}

fn strip_text(src: &str) -> String {
    let mut c = run(src);
    assert!(!c.has_error, "{}", c.diagnostics);
    let capture = StringConsumer::new();
    let consumer: Arc<dyn Consumer> = capture.clone();
    let codes = dark_lang_diagnostics::code_registry();
    let mut registry = PassRegistry::new();
    register_standard(&mut registry);
    let pipeline = Pipeline::parse("verify-ownership, strip-ownership, verify-structure", &registry)
        .expect("pipeline");
    let mut manager = PassManager::new();
    manager.set_pipeline(pipeline);
    manager
        .run(&c.ctx, &mut c.module, &consumer, &codes)
        .unwrap_or_else(|_| panic!("{}", capture.take()));
    let mut text = String::new();
    crate::parser::ir::dumper::Writer::new(&mut text)
        .write_module(&c.ctx, &c.module)
        .expect("prints");
    text
}

#[test]
fn strip_omits_nocapture_when_parameter_is_captured_or_returned() {
    // 1. `from = [0]` captures param 0, not param 1; return value must not get `readonly`/`nocapture`.
    let t1 = strip_text(
        "func.func private @pick(memref<?xi32> {borrow}, memref<?xi32> {borrow}) -> memref<?xi32> attributes {res_attrs = [{borrow, from = [0]}]}",
    );
    assert!(
        t1.contains("memref<?xi32> {readonly}, memref<?xi32> {readonly, nocapture}"),
        "{t1}"
    );
    assert!(!t1.contains("res_attrs"), "{t1}");

    // 2. `holds = ["a"]` on result captures param with `region = "a"`, not `"b"`.
    let t2 = strip_text(
        "func.func private @pick_reg(memref<?xi32> {borrow, region = \"a\"}, memref<?xi32> {borrow, region = \"b\"}) -> memref<?xi32> attributes {res_attrs = [{borrow, holds = [\"a\"]}]}",
    );
    assert!(
        t2.contains("memref<?xi32> {readonly}, memref<?xi32> {readonly, nocapture}"),
        "{t2}"
    );
    assert!(!t2.contains("res_attrs"), "{t2}");

    // 3. Unqualified `{borrow}` return can alias any borrowed param → omit `nocapture`.
    let t3 = strip_text(
        "func.func @id(%a: memref<?xi32> {borrow}) -> memref<?xi32> attributes {res_attrs = [{borrow}]} {\n func.return %a : memref<?xi32>\n}",
    );
    assert!(t3.contains("%a: memref<?xi32> {readonly}"), "{t3}");
    assert!(!t3.contains("nocapture") && !t3.contains("res_attrs"), "{t3}");

    // 4. Sibling param `holds = ["a"]`: `%dst` omits `noalias`, `%src` omits `nocapture`.
    let t4 = strip_text(
        "func.func @stash(%dst: memref<memref<?xi32>> {mut, holds = [\"a\"]}, %src: memref<?xi32> {borrow, region = \"a\"}) {\n memref.store %src, %dst[] : memref<memref<?xi32>>\n func.return\n}",
    );
    assert!(
        t4.contains("%dst: memref<memref<?xi32>> {nocapture}")
            && t4.contains("%src: memref<?xi32> {readonly}"),
        "{t4}"
    );
    assert!(!t4.contains("noalias"), "{t4}");

    // 5. Body storing `%src` into `%dst` even without `holds` still omits `nocapture` on `%src`.
    let t5 = strip_text(
        "func.func @sneaky(%dst: memref<memref<?xi32>> {mut}, %src: memref<?xi32> {borrow}) {\n memref.store %src, %dst[] : memref<memref<?xi32>>\n func.return\n}",
    );
    assert!(t5.contains("%src: memref<?xi32> {readonly}"), "{t5}");
}

#[test]
fn strip_omits_noalias_when_sibling_is_alias() {
    let t1 = strip_text(
        "func.func private @f(memref<?xi32> {mut}, memref<?xi32> {alias})",
    );
    assert!(t1.contains("memref<?xi32> {nocapture}"), "{t1}");
    assert!(!t1.contains("noalias"), "{t1}");

    let t2 = strip_text(
        "func.func private @g(memref<?xi32> {own}, memref<?xi32> {alias})",
    );
    assert!(!t2.contains("noalias"), "{t2}");
}

#[test]
fn strip_omits_writeonly_when_out_param_is_read_after_write() {
    // Body writes `%o` then reads `%o` → valid in DIL, but LLVM `writeonly` would be UB!
    let t1 = strip_text(
        "func.func @write_then_read(%o: memref<4xf32> {out}, %v: f32) -> f32 {\n \
         %c0 = arith.constant 0 : index\n \
         memref.store %v, %o[%c0] : memref<4xf32>\n \
         %r = memref.load %o[%c0] : memref<4xf32>\n \
         func.return %r : f32\n}",
    );
    assert!(t1.contains("%o: memref<4xf32> {noalias, nocapture}"), "{t1}");
    assert!(!t1.contains("writeonly"), "{t1}");

    // Pure write-only `{out}` body still receives `writeonly`.
    let t2 = strip_text(
        "func.func @write_only(%o: memref<4xf32> {out}, %v: f32) {\n \
         %c0 = arith.constant 0 : index\n \
         memref.store %v, %o[%c0] : memref<4xf32>\n \
         func.return\n}",
    );
    assert!(
        t2.contains("%o: memref<4xf32> {noalias, writeonly, nocapture}"),
        "{t2}"
    );
}


/// Stripping the modes asks what each callee does with a buffer. A callee is analysed once, not once per path to it:
/// thirty functions, each calling the next twice, are 2^30 paths.
#[test]
fn strip_analyses_each_callee_once() {
    const DEPTH: usize = 30;
    let mut src = format!("func.func @f{DEPTH}(%b: memref<?xi32> {{borrow}}) {{\n  func.return\n}}\n");
    for i in (0..DEPTH).rev() {
        let call = format!("  func.call @f{}(%b) : (memref<?xi32>) -> ()\n", i + 1);
        src.push_str(&format!("func.func @f{i}(%b: memref<?xi32> {{borrow}}) {{\n{call}{call}  func.return\n}}\n"));
    }
    let (report, ok) = check(&src, "strip-ownership");
    assert!(ok, "{report}");
}

/// `@loans(keep)` (`loans = "keep"`): a call that changes its argument while a view of it is live is allowed, because the
/// callee's author claims it never moves or frees what the view points at. Without it the call is a write under a loan.
#[test]
fn a_call_that_keeps_loans_may_change_what_a_view_borrows() {
    const V: &str = "memref<2xi32, strided<[1], offset: ?>>";
    let f = |decl: &str| {
        format!(
            "{decl}\nfunc.func @f(%x: memref<4xi32> {{mut}}) -> i32 {{\n \
             %c0 = arith.constant 0 : index\n \
             %v = memref.subview %x[0][2][1] : memref<4xi32> to {V}\n \
             func.call @bump(%x) : (memref<4xi32>) -> ()\n \
             %r = memref.load %v[%c0] : {V}\n \
             func.return %r : i32\n}}"
        )
    };
    ok(&f("func.func private @bump(memref<4xi32> {mut}) attributes {loans = \"keep\"}"));
    fails(&f("func.func private @bump(memref<4xi32> {mut})"), "E176");
}

/// `@contract(may_overlap(a, b))` (`may_overlap = "0,1"`): the callee handles both arguments being the same memory, so a
/// call that passes one buffer as an exclusive and a shared argument is allowed. Without it the call is E166.
#[test]
fn a_call_whose_contract_allows_overlap_may_pass_one_buffer_twice() {
    let f = |decl: &str| {
        format!("{decl}\nfunc.func @f(%x: memref<?xi32> {{mut}}) {{\n func.call @both(%x, %x) : (memref<?xi32>, memref<?xi32>) -> ()\n func.return\n}}")
    };
    let plain = "func.func private @both2(memref<?xi32> {mut}, memref<?xi32> {borrow})\n";
    let with = "func.func private @both2(memref<?xi32> {mut}, memref<?xi32> {borrow}) attributes {may_overlap = \"0,1\"}\n";
    let call = |decl: &str| f(decl).replace("@both(", "@both2(").replace("@both,", "@both2,");
    fails(&call(plain), "E166");
    ok(&call(with));
}

/// `semantics = "writes_elements"` (`@semantics(writes_elements)`) changes values and never layout, so for loans it is the
/// same as `@loans(keep)`; `invalidates_views` is the default behaviour of a write and changes nothing.
#[test]
fn a_function_that_only_writes_elements_may_change_what_a_view_borrows() {
    const V: &str = "memref<2xi32, strided<[1], offset: ?>>";
    let f = |decl: &str| {
        format!(
            "{decl}\nfunc.func @f(%x: memref<4xi32> {{mut}}) -> i32 {{\n \
             %c0 = arith.constant 0 : index\n \
             %v = memref.subview %x[0][2][1] : memref<4xi32> to {V}\n \
             func.call @bump(%x) : (memref<4xi32>) -> ()\n \
             %r = memref.load %v[%c0] : {V}\n \
             func.return %r : i32\n}}"
        )
    };
    let decl = |tag: &str| format!("func.func private @bump(memref<4xi32> {{mut}}) attributes {{semantics = \"{tag}\"}}");
    ok(&f(&decl("writes_elements")));
    fails(&f(&decl("invalidates_views")), "E176");
    fails(&f(&decl("pure_read")), "E176");
}

/// `no_resize = "0"` (`@contract(no_resize(a))`): the function never moves or frees the storage of its first parameter, so a view of
/// that argument survives the call. Named for another parameter it does nothing for this one.
#[test]
fn a_call_that_does_not_resize_an_argument_keeps_the_views_of_it() {
    const V: &str = "memref<2xi32, strided<[1], offset: ?>>";
    let f = |attrs: &str| {
        format!(
            "func.func private @bump(memref<4xi32> {{mut}}, memref<4xi32> {{mut}}){attrs}\nfunc.func @f(%x: memref<4xi32> {{mut}}, %y: memref<4xi32> {{mut}}) -> i32 {{\n \
             %c0 = arith.constant 0 : index\n \
             %v = memref.subview %x[0][2][1] : memref<4xi32> to {V}\n \
             func.call @bump(%x, %y) : (memref<4xi32>, memref<4xi32>) -> ()\n \
             %r = memref.load %v[%c0] : {V}\n \
             func.return %r : i32\n}}"
        )
    };
    ok(&f(" attributes {no_resize = \"0\"}"));
    fails(&f(" attributes {no_resize = \"1\"}"), "E176");
    fails(&f(""), "E176");
}

/// A view put in a pointer slot (`llvm.store %v, %slot`) each round of a loop, read before the next round replaces it:
/// the buffer may be written at the top of the loop. Without the store in the loop the slot still holds the view.
#[test]
fn a_view_stored_over_a_pointer_slot_each_round_does_not_hold_the_buffer_at_the_top() {
    const V: &str = "memref<2xi32, strided<[1], offset: ?>>";
    let f = |store: &str| {
        format!(
            "func.func @f(%x: memref<4xi32> {{mut}}, %c: i1) -> i32 {{\n \
             %c0 = arith.constant 0 : index\n \
             %one = arith.constant 1 : i32\n \
             %n = arith.constant 1 : i64\n \
             %slot = llvm.alloca %n x {V} : (i64) -> !llvm.ptr\n \
             %v0 = memref.subview %x[0][2][1] : memref<4xi32> to {V}\n \
             llvm.store %v0, %slot : {V}, !llvm.ptr\n \
             cf.br ^top\n \
             ^top:\n \
             memref.store %one, %x[%c0] : memref<4xi32>\n \
             {store}\n \
             %b = llvm.load %slot : !llvm.ptr -> {V}\n \
             %r = memref.load %b[%c0] : {V}\n \
             cf.cond_br %c, ^top, ^done\n \
             ^done:\n \
             func.return %r : i32\n}}"
        )
    };
    ok(&f(&format!(
        "%v = memref.subview %x[0][2][1] : memref<4xi32> to {V}\n llvm.store %v, %slot : {V}, !llvm.ptr"
    )));
    fails(&f(""), "E176");
}

/// Symbolic split subviews (`[0..%mid)` vs `[%mid..%rem)`) are provably disjoint, whereas
/// `[0..%mid+1)` vs `[%mid..%rem)` overlap and are refused.
#[test]
fn symbolic_split_subviews_are_disjoint() {
    const V: &str = "memref<?xi32, strided<[1], offset: ?>>";
    let ok_src = format!(
        "func.func private @fill_sub({V} {{mut}})\n\
         func.func @f(%x: memref<?xi32> {{mut}}, %mid: index, %rem: index) -> i32 {{\n \
         %c0 = arith.constant 0 : index\n \
         %left = memref.subview %x[0][%mid][1] : memref<?xi32> to {V}\n \
         %right = memref.subview %x[%mid][%rem][1] : memref<?xi32> to {V}\n \
         func.call @fill_sub(%left) : ({V}) -> ()\n \
         %r = memref.load %right[%c0] : {V}\n \
         func.return %r : i32\n}}"
    );
    ok(&ok_src);
    let bad_src = format!(
        "func.func private @fill_sub({V} {{mut}})\n\
         func.func @f(%x: memref<?xi32> {{mut}}, %mid: index, %rem: index) -> i32 {{\n \
         %c0 = arith.constant 0 : index\n \
         %c1 = arith.constant 1 : index\n \
         %mid1 = arith.addi %mid, %c1 : index\n \
         %left = memref.subview %x[0][%mid1][1] : memref<?xi32> to {V}\n \
         %right = memref.subview %x[%mid][%rem][1] : memref<?xi32> to {V}\n \
         func.call @fill_sub(%left) : ({V}) -> ()\n \
         %r = memref.load %right[%c0] : {V}\n \
         func.return %r : i32\n}}"
    );
    fails(&bad_src, "E176");
}

/// Overwriting a single field of a local struct holding views releases only that field's old loan
/// while keeping sibling fields' loans intact.
#[test]
fn overwriting_one_struct_field_releases_only_that_fields_loan() {
    const V: &str = "memref<2xi32, strided<[1], offset: ?>>";
    const W: &str = "struct<s: memref<2xi32, strided<[1], offset: ?>>, other: memref<2xi32, strided<[1], offset: ?>>>";
    let make = |mutate: &str| {
        format!(
            "func.func @f(%a: memref<4xi32> {{mut}}, %b: memref<4xi32> {{mut}}, %c: memref<4xi32> {{mut}}) -> i32 {{\n \
             %c0 = arith.constant 0 : index\n \
             %one = arith.constant 1 : i32\n \
             %n = arith.constant 1 : i64\n \
             %w = llvm.alloca %n x {W} : (i64) -> !llvm.ptr\n \
             %va = memref.subview %a[0][2][1] : memref<4xi32> to {V}\n \
             %vb = memref.subview %b[0][2][1] : memref<4xi32> to {V}\n \
             %vc = memref.subview %c[0][2][1] : memref<4xi32> to {V}\n \
             %init = struct.make %va, %vb : {W}\n \
             llvm.store %init, %w : {W}, !llvm.ptr\n \
             %ps = llvm.getelementptr %w[0, 0] {{inbounds}} : (!llvm.ptr) -> !llvm.ptr, {W}\n \
             llvm.store %vc, %ps : {V}, !llvm.ptr\n \
             memref.store %one, {mutate}[%c0] : memref<4xi32>\n \
             %cur = llvm.load %w : !llvm.ptr -> {W}\n \
             %s = struct.extract %cur, s : {W}\n \
             %r1 = memref.load %s[%c0] : {V}\n \
             %o = struct.extract %cur, other : {W}\n \
             %r2 = memref.load %o[%c0] : {V}\n \
             %sum = arith.addi %r1, %r2 : i32\n \
             func.return %sum : i32\n}}"
        )
    };
    ok(&make("%a"));
    fails(&make("%b"), "E176");
    fails(&make("%c"), "E176");
}

/// A borrowing closure capturing a loop-local scalar (`llvm.alloca` only initialized inside `scf.for`)
/// and stored into an outer slot called after the loop is refused with `E372`.
#[test]
fn borrowing_closure_escaping_scf_for_body_is_refused() {
    let src = r#"
func.func private @cl(%env: !llvm.ptr, %ctx: !llvm.ptr) -> i64 {
  %p = llvm.getelementptr %env[8] {inbounds} : (!llvm.ptr) -> !llvm.ptr, i8
  %xp = llvm.load %p : !llvm.ptr -> !llvm.ptr
  %v = llvm.load %xp : !llvm.ptr -> i64
  func.return %v : i64
}
func.func @f(%ctx: !llvm.ptr) -> i64 {
  %c0 = arith.constant 0 : index
  %c2 = arith.constant 2 : index
  %c1 = arith.constant 1 : index
  %n = arith.constant 1 : i64
  %fslot = llvm.alloca %n x tuple<!llvm.ptr, !llvm.ptr> : (i64) -> !llvm.ptr
  %eslot = llvm.alloca %n x tuple<!llvm.ptr, !llvm.ptr> : (i64) -> !llvm.ptr
  %x = llvm.alloca %n x i64 : (i64) -> !llvm.ptr
  %null = llvm.mlir.zero : !llvm.ptr
  %cf = func.constant @cl : (!llvm.ptr, !llvm.ptr) -> (i64)
  %cp = builtin.unrealized_conversion_cast %cf : (!llvm.ptr, !llvm.ptr) -> (i64) to !llvm.ptr
  scf.for %i = %c0 to %c2 step %c1 {
    %k = arith.constant 7 : i64
    llvm.store %k, %x : i64, !llvm.ptr
    llvm.store %null, %eslot : !llvm.ptr, !llvm.ptr
    %ep = llvm.getelementptr %eslot[8] {inbounds} : (!llvm.ptr) -> !llvm.ptr, i8
    llvm.store %x, %ep : !llvm.ptr, !llvm.ptr
    %pair = struct.make %cp, %eslot : tuple<!llvm.ptr, !llvm.ptr>
    llvm.store %pair, %fslot : tuple<!llvm.ptr, !llvm.ptr>, !llvm.ptr
    scf.yield
  }
  %cur = llvm.load %fslot : !llvm.ptr -> tuple<!llvm.ptr, !llvm.ptr>
  %code = struct.extract %cur, 0 : tuple<!llvm.ptr, !llvm.ptr>
  %env = struct.extract %cur, 1 : tuple<!llvm.ptr, !llvm.ptr>
  %fn = builtin.unrealized_conversion_cast %code : !llvm.ptr to (!llvm.ptr, !llvm.ptr) -> (i64)
  %r = func.call_indirect %fn(%env, %ctx) : (!llvm.ptr, !llvm.ptr) -> (i64)
  func.return %r : i64
}
"#;
    fails(src, "E372");
}

/// A global with its address handed to `@bump`, which `body` is the rest of.
fn global_to_bump(mode: &str, body: &str) -> String {
    format!(
        "llvm.mlir.global private @g(0 : i32) : i32\n\
         llvm.mlir.global private constant @k(0 : i32) : i32\n\
         func.func private @poke() {{\n %a = llvm.mlir.addressof @g : !llvm.ptr\n %z = arith.constant 0 : i32\n \
         llvm.store %z, %a : i32, !llvm.ptr\n func.return\n }}\n\
         func.func private @peek() {{\n %a = llvm.mlir.addressof @g : !llvm.ptr\n %v = llvm.load %a : !llvm.ptr -> i32\n func.return\n }}\n\
         func.func private @bump(%x: !llvm.ptr {{{mode}}}, %f: () -> ()) {{\n {body}\n func.return\n }}\n\
         func.func @main() {{\n %a = llvm.mlir.addressof @g : !llvm.ptr\n %f = func.constant @poke : () -> ()\n \
         func.call @bump(%a, %f) : (!llvm.ptr, () -> ()) -> ()\n func.return\n }}"
    )
}

#[test]
fn a_global_given_by_reference_is_not_also_reached_by_name() {
    let report = |mode: &str, body: &str| check(&global_to_bump(mode, body), "verify-ownership").0;
    for (mode, body) in [
        ("mut", "func.call @peek() : () -> ()"),
        ("mut", "func.call @poke() : () -> ()"),
        ("borrow", "func.call @poke() : () -> ()"),
        ("mut", "func.call_indirect %f() : () -> ()"),
    ] {
        assert!(report(mode, body).contains("E378"), "{mode} {body}: {}", report(mode, body));
    }
    // nothing else reaches it, or a read-only parameter whose global is only read
    for (mode, body) in [("mut", ""), ("borrow", "func.call @peek() : () -> ()")] {
        assert!(!report(mode, body).contains("E378"), "{mode} {body}: {}", report(mode, body));
    }
}
