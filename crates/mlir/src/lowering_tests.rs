//! Every op of every dialect, lowered to MLIR, to the `llvm` dialect, to LLVM IR and to machine code, without a complaint.
//!
//! Each dialect has a table of `(op, source)`: a function that uses the op, in the smallest form that is valid. [`check`] puts the whole table through the
//! same steps the JIT takes (the IR, the module MLIR builds, MLIR's lowering, ORC compiling it), so an op that cannot be lowered is named with the
//! reason. [`every_op_has_a_case`] fails for an op of any dialect that has neither a case nor a place in [`NOT_LOWERED`]: a new op comes with its test.

use crate::{frontend, jit, orc::OrcJit};

/// The source through everything the JIT does with it: `Err` is the first complaint.
fn lowers(source: &str) -> Result<(), String> {
    let compiled = frontend::compile(source)?;
    let context = jit::context();
    let mut module = crate::build::build(&context, &compiled)
        .map_err(|e| format!("building the MLIR module: {e}"))?;
    jit::lower(&context, &mut module).map_err(|e| format!("MLIR's lowering: {e}"))?;
    let orc = OrcJit::new()?;
    orc.add_module(&module, 0)
        .map_err(|e| format!("compiling: {e}\n{}", module.as_operation()))
}

/// Puts every case through [`lowers`]: all the failures at once, each with its op.
#[track_caller]
fn check(dialect: &str, cases: &[(String, String)]) {
    let failures: Vec<String> = cases
        .iter()
        .filter_map(|(op, source)| {
            lowers(source).err().map(|why| {
                let why: String = why.lines().take(3).collect::<Vec<_>>().join(" | ");
                format!("{op}: {why}\n    {}", source.replace('\n', " ⏎ "))
            })
        })
        .collect();
    assert!(
        failures.is_empty(),
        "{dialect}: {} of {} ops do not lower:\n{}",
        failures.len(),
        cases.len(),
        failures.join("\n")
    );
}

/// `func.func @f(params) -> ret { body; return value }`
fn function(params: &str, ret: &str, body: &str, value: &str) -> String {
    if ret.is_empty() {
        format!("func.func @f({params}) {{\n {body}\n func.return\n}}")
    } else {
        format!("func.func @f({params}) -> {ret} {{\n {body}\n func.return {value} : {ret}\n}}")
    }
}

/// A case for `op` whose result is `%r` of type `ret`.
fn case(op: &str, params: &str, ret: &str, body: &str) -> (String, String) {
    (op.to_owned(), function(params, ret, body, "%r"))
}

/// The ops of the dialect `name`, from the dialect itself.
fn ops_of(name: &str) -> Vec<&'static str> {
    dark_lang_dil::parser::ir::dialect::builtins()
        .into_iter()
        .find(|d| d.name() == name)
        .map(|d| d.valid_ops().to_vec())
        .unwrap_or_default()
}

/// The ops of `dialect` that have a case in `cases`, and the ones that do not.
fn missing(dialect: &str, cases: &[(String, String)]) -> Vec<&'static str> {
    ops_of(dialect)
        .into_iter()
        .filter(|op| !cases.iter().any(|(c, _)| c == op))
        .collect()
}

/// The ops of `dialect` that have neither a case nor a place in `NOT_LOWERED`.
fn unaccounted(dialect: &str, cases: &[(String, String)]) -> Vec<&'static str> {
    missing(dialect, cases)
        .into_iter()
        .filter(|op| !NOT_LOWERED.iter().any(|(listed, _)| listed == op))
        .collect()
}

// MARK: arith

fn arith_cases() -> Vec<(String, String)> {
    let mut cases = Vec::new();
    for op in [
        "addi", "subi", "muli", "divsi", "divui", "remsi", "remui", "ceildivsi", "ceildivui",
        "floordivsi", "andi", "ori", "xori", "shli", "shrsi", "shrui", "maxsi", "maxui", "minsi",
        "minui",
    ] {
        cases.push(case(
            &format!("arith.{op}"),
            "%a: i32, %b: i32",
            "i32",
            &format!("%r = arith.{op} %a, %b : i32"),
        ));
    }
    for op in ["addf", "subf", "mulf", "divf", "remf", "maximumf", "minimumf", "maxnumf", "minnumf"] {
        cases.push(case(
            &format!("arith.{op}"),
            "%a: f32, %b: f32",
            "f32",
            &format!("%r = arith.{op} %a, %b : f32"),
        ));
    }
    cases.push(case("arith.negf", "%a: f64", "f64", "%r = arith.negf %a : f64"));
    cases.push(case(
        "arith.assume_range",
        "%a: i32",
        "i32",
        "%r = arith.assume_range %a {lo = 1 : i32, hi = -1 : i32} : i32",
    ));
    cases.push(case(
        "arith.scaleb",
        "%a: f32, %b: i32",
        "f32",
        "%r = arith.scaleb %a, %b : f32, i32",
    ));
    for op in ["addui_extended"] {
        cases.push((
            format!("arith.{op}"),
            function(
                "%a: i32, %b: i32",
                "i32",
                &format!("%r, %o = arith.{op} %a, %b : i32, i1"),
                "%r",
            ),
        ));
    }
    for op in ["mulsi_extended", "mului_extended"] {
        cases.push((
            format!("arith.{op}"),
            function(
                "%a: i32, %b: i32",
                "i32",
                &format!("%lo, %r = arith.{op} %a, %b : i32"),
                "%r",
            ),
        ));
    }
    cases.push((
        "arith.constant".into(),
        function("", "i64", "%r = arith.constant 42 : i64", "%r"),
    ));
    cases.push(case("arith.cmpi", "%a: i32, %b: i32", "i1", "%r = arith.cmpi slt, %a, %b : i32"));
    cases.push(case("arith.cmpf", "%a: f64, %b: f64", "i1", "%r = arith.cmpf olt, %a, %b : f64"));
    cases.push(case(
        "arith.select",
        "%c: i1, %a: i32, %b: i32",
        "i32",
        "%r = arith.select %c, %a, %b : i32",
    ));
    cases.push(case("arith.extsi", "%a: i32", "i64", "%r = arith.extsi %a : i32 to i64"));
    cases.push(case("arith.extui", "%a: i32", "i64", "%r = arith.extui %a : i32 to i64"));
    cases.push(case("arith.trunci", "%a: i64", "i32", "%r = arith.trunci %a : i64 to i32"));
    cases.push(case("arith.extf", "%a: f32", "f64", "%r = arith.extf %a : f32 to f64"));
    cases.push(case("arith.truncf", "%a: f64", "f32", "%r = arith.truncf %a : f64 to f32"));
    cases.push(case("arith.sitofp", "%a: i32", "f64", "%r = arith.sitofp %a : i32 to f64"));
    cases.push(case("arith.uitofp", "%a: i32", "f64", "%r = arith.uitofp %a : i32 to f64"));
    cases.push(case("arith.fptosi", "%a: f64", "i32", "%r = arith.fptosi %a : f64 to i32"));
    cases.push(case("arith.fptoui", "%a: f64", "i32", "%r = arith.fptoui %a : f64 to i32"));
    cases.push(case("arith.index_cast", "%a: i32", "index", "%r = arith.index_cast %a : i32 to index"));
    cases.push(case(
        "arith.index_castui",
        "%a: i32",
        "index",
        "%r = arith.index_castui %a : i32 to index",
    ));
    cases.push(case("arith.bitcast", "%a: f32", "i32", "%r = arith.bitcast %a : f32 to i32"));
    cases
}

#[test]
fn arith_ops_lower() {
    let cases = arith_cases();
    assert_eq!(missing("arith", &cases), Vec::<&str>::new(), "arith ops without a case");
    check("arith", &cases);
}

// MARK: math

fn math_cases() -> Vec<(String, String)> {
    let mut cases = Vec::new();
    for op in [
        "absf", "acos", "acosh", "asin", "asinh", "atan", "atanh", "cbrt", "ceil", "cos", "cosh",
        "erf", "erfc", "exp", "exp2", "expm1", "floor", "log", "log10", "log1p", "log2", "round",
        "roundeven", "rsqrt", "sin", "sinh", "sqrt", "tan", "tanh", "trunc",
    ] {
        cases.push(case(
            &format!("math.{op}"),
            "%a: f64",
            "f64",
            &format!("%r = math.{op} %a : f64"),
        ));
    }
    for op in ["atan2", "copysign", "powf"] {
        cases.push(case(
            &format!("math.{op}"),
            "%a: f64, %b: f64",
            "f64",
            &format!("%r = math.{op} %a, %b : f64"),
        ));
    }
    cases.push(case("math.fma", "%a: f64, %b: f64, %c: f64", "f64", "%r = math.fma %a, %b, %c : f64"));
    for op in ["absi", "ctlz", "cttz", "ctpop", "bswap"] {
        cases.push(case(
            &format!("math.{op}"),
            "%a: i32",
            "i32",
            &format!("%r = math.{op} %a : i32"),
        ));
    }
    cases.push(case("math.ipowi", "%a: i32, %b: i32", "i32", "%r = math.ipowi %a, %b : i32"));
    cases.push(case("math.fpowi", "%a: f64, %b: i32", "f64", "%r = math.fpowi %a, %b : f64, i32"));
    for op in ["isfinite", "isinf", "isnan", "isnormal"] {
        cases.push(case(
            &format!("math.{op}"),
            "%a: f64",
            "i1",
            &format!("%r = math.{op} %a : f64"),
        ));
    }
    cases
}

#[test]
fn math_ops_lower() {
    let cases = math_cases();
    assert_eq!(missing("math", &cases), Vec::<&str>::new(), "math ops without a case");
    check("math", &cases);
}

/// A case with a source of its own.
fn raw(op: &str, source: &str) -> (String, String) {
    (op.to_owned(), source.to_owned())
}

// MARK: cf, func, ub

fn control_cases() -> Vec<(String, String)> {
    vec![
        raw("cf.br", "func.func @f(%a: i32) -> i32 {\n cf.br ^b(%a : i32)\n^b(%x: i32):\n func.return %x : i32\n}"),
        raw("cf.cond_br", "func.func @f(%c: i1, %a: i32, %b: i32) -> i32 {\n cf.cond_br %c, ^t(%a : i32), ^e(%b : i32)\n^t(%x: i32):\n func.return %x : i32\n^e(%y: i32):\n func.return %y : i32\n}"),
        raw("cf.switch", "func.func @f(%x: i32) -> i32 {\n cf.switch %x : i32, [default: ^d, 1: ^a, 2: ^b]\n^a:\n %r = arith.constant 10 : i32\n func.return %r : i32\n^b:\n %s = arith.constant 20 : i32\n func.return %s : i32\n^d:\n %z = arith.constant 0 : i32\n func.return %z : i32\n}"),
        raw("cf.assert", "func.func @f(%c: i1, %n: i64) {\n cf.assert %c, f\"bad {%n}\"\n func.return\n}"),
        raw("contract.requires", "func.func @f(%c: i1, %n: i64) {\n contract.requires %c, f\"bad {%n}\"\n func.return\n}"),
        raw("contract.ensures", "func.func @f(%c: i1) {\n contract.ensures %c, \"bad\"\n func.return\n}"),
        raw("cf.panic", "func.func @f(%n: i64) {\n cf.panic f\"stopped {%n}\"\n}"),
        raw("func.func", "func.func @f(%a: i64, %b: f64) -> (i64, f64) {\n func.return %a, %b : i64, f64\n}"),
        raw("func.return", "func.func @f() {\n func.return\n}"),
        raw("func.call", "func.func @g(%a: i64) -> i64 {\n func.return %a : i64\n}\nfunc.func @f(%a: i64) -> i64 {\n %r = func.call @g(%a) : (i64) -> i64\n func.return %r : i64\n}"),
        raw("func.constant", "func.func @g(%a: i64) -> i64 {\n func.return %a : i64\n}\nfunc.func @f() -> i64 {\n %fn = func.constant @g : (i64) -> i64\n %n = arith.constant 3 : i64\n %r = func.call_indirect %fn(%n) : (i64) -> i64\n func.return %r : i64\n}"),
        raw("func.call_indirect", "func.func @g(%a: i64) -> i64 {\n func.return %a : i64\n}\nfunc.func @f(%n: i64) -> i64 {\n %fn = func.constant @g : (i64) -> i64\n %r = func.call_indirect %fn(%n) : (i64) -> i64\n func.return %r : i64\n}"),
        raw("ub.poison", "func.func @f() -> i32 {\n %p = ub.poison : i32\n func.return %p : i32\n}"),
    ]
}

#[test]
fn control_flow_func_and_ub_ops_lower() {
    let mut cases = control_cases();
    for dialect in ["cf", "contract", "func", "ub"] {
        assert_eq!(missing(dialect, &cases), Vec::<&str>::new(), "{dialect} ops without a case");
    }
    check("cf, contract, func, ub", &cases);
    cases.clear();
}

// MARK: llvm memory

fn llvm_memory_cases() -> Vec<(String, String)> {
    vec![
        raw("llvm.mlir.zero", "func.func @f() -> !llvm.ptr {\n %p = llvm.mlir.zero : !llvm.ptr\n func.return %p : !llvm.ptr\n}"),
        raw("llvm.load", "func.func @f(%p: !llvm.ptr) -> i64 {\n %v = llvm.load %p : !llvm.ptr -> i64\n func.return %v : i64\n}"),
        raw("llvm.store", "func.func @f(%p: !llvm.ptr, %v: i64) {\n llvm.store %v, %p : i64, !llvm.ptr\n func.return\n}"),
        raw("llvm.getelementptr", "func.func @f(%p: !llvm.ptr, %n: index) -> !llvm.ptr {\n %q = llvm.getelementptr %p[%n] : (!llvm.ptr, index) -> !llvm.ptr, i64\n func.return %q : !llvm.ptr\n}"),
        raw("llvm.ptrtoint", "func.func @f(%p: !llvm.ptr) -> i64 {\n %i = llvm.ptrtoint %p : !llvm.ptr to i64\n func.return %i : i64\n}"),
        raw("llvm.inttoptr", "func.func @f(%i: i64) -> !llvm.ptr {\n %p = llvm.inttoptr %i : i64 to !llvm.ptr\n func.return %p : !llvm.ptr\n}"),
        raw("memref.extract_aligned_pointer_as_index", "func.func @f(%m: memref<4xi32>) -> !llvm.ptr {\n %p_aligned = memref.extract_aligned_pointer_as_index %m : memref<4xi32>\n %p = llvm.inttoptr %p_aligned : index to !llvm.ptr\n func.return %p : !llvm.ptr\n}"),
        raw("llvm.alloca", "func.func @f() -> i64 {\n %n = arith.constant 16 : index\n %p = llvm.alloca %n x i8 : (index) -> !llvm.ptr\n %v = llvm.load %p : !llvm.ptr -> i64\n func.return %v : i64\n}"),
        raw("llvm.getelementptr", "func.func @f(%p: !llvm.ptr) -> !llvm.ptr {\n %q = llvm.getelementptr %p[0, 1] : (!llvm.ptr) -> !llvm.ptr, struct<a: i32, b: f64>\n func.return %q : !llvm.ptr\n}"),
        raw("llvm.atomicrmw", "func.func @f(%p: !llvm.ptr, %v: i64) -> i64 {\n %old = llvm.atomicrmw add %p, %v seq_cst : !llvm.ptr, i64\n func.return %old : i64\n}"),
        raw("llvm.cmpxchg", "func.func @f(%p: !llvm.ptr, %e: i64, %n: i64) -> i64 {\n %old_cas = llvm.cmpxchg %p, %e, %n seq_cst seq_cst : !llvm.ptr, i64\n %old = llvm.extractvalue %old_cas[0] : !llvm.struct<(i64, i1)>\n %ok = llvm.extractvalue %old_cas[1] : !llvm.struct<(i64, i1)>\n func.return %old : i64\n}"),
        raw("llvm.mlir.global", "llvm.mlir.global constant @table(dense<[1.0, 2.0]> : tensor<2xf32>) : !llvm.array<2 x f32>\nfunc.func @f() -> f32 {\n %p = llvm.mlir.addressof @table : !llvm.ptr\n %v = llvm.load %p : !llvm.ptr -> f32\n func.return %v : f32\n}"),
        raw("llvm.mlir.addressof", "llvm.mlir.global @scratch() : !llvm.array<64 x i8>\nfunc.func @f() -> !llvm.ptr {\n %p = llvm.mlir.addressof @scratch : !llvm.ptr\n func.return %p : !llvm.ptr\n}"),
    ]
}

/// The memory ops of the `llvm` dialect, which the VM runs and the JIT is handed as they are.
const MEMORY_OPS: &[&str] = &[
    "llvm.mlir.zero", "llvm.load", "llvm.store", "llvm.getelementptr", "llvm.ptrtoint", "llvm.inttoptr", "llvm.alloca", "llvm.atomicrmw", "llvm.cmpxchg",
    "llvm.mlir.global", "llvm.mlir.addressof",
];

#[test]
fn llvm_memory_ops_lower() {
    let cases = llvm_memory_cases();
    let without: Vec<&str> = MEMORY_OPS.iter().copied().filter(|op| !cases.iter().any(|(c, _)| c == op)).collect();
    assert_eq!(without, Vec::<&str>::new(), "llvm memory ops without a case");
    check("llvm memory", &cases);
}

// MARK: scf, aggregate

fn scf_cases() -> Vec<(String, String)> {
    let for_loop = "func.func @f(%n: index) -> index {\n %c0 = arith.constant 0 : index\n %c1 = arith.constant 1 : index\n %r = scf.for %i = %c0 to %n step %c1 iter_args(%a = %c0) -> (index) {\n %b = arith.addi %a, %i : index\n scf.yield %b : index\n }\n func.return %r : index\n}";
    let while_loop = "func.func @f(%n: i64) -> i64 {\n %z = arith.constant 0 : i64\n %r = scf.while (%a = %z) : (i64) -> i64 {\n %c = arith.cmpi slt, %a, %n : i64\n scf.condition(%c) %a : i64\n } do {\n ^bb0(%b: i64):\n %o = arith.constant 1 : i64\n %x = arith.addi %b, %o : i64\n scf.yield %x : i64\n }\n func.return %r : i64\n}";
    let parallel = "func.func @f(%n: index) -> i64 {\n %zero = arith.constant 0 : index\n %one = arith.constant 1 : index\n %start = arith.constant 0 : i64\n %total = scf.parallel (%i) = (%zero) to (%n) step (%one) init (%start) -> i64 {\n %v = arith.index_cast %i : index to i64\n scf.reduce(%v : i64) {\n ^bb0(%a: i64, %b: i64):\n %s = arith.addi %a, %b : i64\n scf.reduce.return %s : i64\n }\n }\n func.return %total : i64\n}";
    let forall = "func.func @f(%n: index, %p: !llvm.ptr) {\n %zero = arith.constant 0 : index\n %one = arith.constant 1 : index\n scf.forall (%i) = (%zero) to (%n) step (%one) {\n %v = arith.index_cast %i : index to i64\n %at = llvm.getelementptr %p[%i] : (!llvm.ptr, index) -> !llvm.ptr, i64\n llvm.store %v, %at : i64, !llvm.ptr\n }\n func.return\n}";
    vec![
        raw("scf.for", for_loop),
        raw("scf.yield", for_loop),
        raw("scf.while", while_loop),
        raw("scf.condition", while_loop),
        raw("scf.execute_region", "func.func @f(%x: i64) -> i64 {\n %r = scf.execute_region -> i64 {\n scf.yield %x : i64\n }\n func.return %r : i64\n}"),
        raw("scf.index_switch", "func.func @f(%x: index) -> i64 {\n %r = scf.index_switch %x -> i64\n case 1 {\n %a = arith.constant 11 : i64\n scf.yield %a : i64\n }\n default {\n %b = arith.constant 22 : i64\n scf.yield %b : i64\n }\n func.return %r : i64\n}"),
        raw("scf.parallel", parallel),
        raw("scf.reduce", parallel),
        raw("scf.reduce.return", parallel),
        raw("scf.forall", forall),
        raw("scf.forall.in_parallel", forall),
    ]
}

#[test]
fn scf_ops_lower() {
    let cases = scf_cases();
    assert_eq!(missing("scf", &cases), Vec::<&str>::new(), "scf ops without a case");
    check("scf", &cases);
}

fn aggregate_cases() -> Vec<(String, String)> {
    vec![
        raw("struct.make", "func.func @f(%a: i32, %b: f64) -> struct<x: i32, y: f64> {\n %s = struct.make %a, %b : struct<x: i32, y: f64>\n func.return %s : struct<x: i32, y: f64>\n}"),
        raw("struct.extract", "func.func @f(%s: struct<x: i32, y: f64>) -> f64 {\n %v = struct.extract %s, y : struct<x: i32, y: f64>\n func.return %v : f64\n}"),
        raw("struct.insert", "func.func @f(%s: struct<x: i32, y: f64>, %v: i32) -> struct<x: i32, y: f64> {\n %t = struct.insert %v into %s, x : struct<x: i32, y: f64>\n func.return %t : struct<x: i32, y: f64>\n}"),
        raw("array.make", "func.func @f(%a: i32, %b: i32) -> array<2xi32> {\n %r = array.make %a, %b : array<2xi32>\n func.return %r : array<2xi32>\n}"),
        raw("array.extract", "func.func @f(%s: array<3xi32>) -> i32 {\n %r = array.extract %s, 2 : array<3xi32>\n func.return %r : i32\n}"),
        raw("array.insert", "func.func @f(%s: array<3xi32>, %v: i32) -> array<3xi32> {\n %t = array.insert %v into %s, 1 : array<3xi32>\n func.return %t : array<3xi32>\n}"),
        raw("struct.unpack", "func.func @f(%s: struct<a: i32, b: i32>) -> i32 {\n %a, %b = struct.unpack %s : struct<a: i32, b: i32>\n %r = arith.addi %a, %b : i32\n func.return %r : i32\n}"),
        raw("layout.size_of", "func.func @f() -> index {\n %n = layout.size_of : struct<a: i8, b: i32>\n func.return %n : index\n}"),
        raw("layout.align_of", "func.func @f() -> index {\n %n = layout.align_of : struct<a: i8, b: i32>\n func.return %n : index\n}"),
        raw("layout.offset_of", "func.func @f() -> index {\n %n = layout.offset_of b : struct<a: i8, b: i32>\n func.return %n : index\n}"),
        raw("layout.cache_line", "func.func @f() -> index {\n %n = layout.cache_line\n func.return %n : index\n}"),
        raw("layout.cache_pad", "func.func @f() -> index {\n %n = layout.cache_pad\n func.return %n : index\n}"),
        raw("layout.cache_size", "func.func @f() -> index {\n %n = layout.cache_size {level = 1}\n func.return %n : index\n}"),
    ]
}

#[test]
fn aggregate_ops_lower() {
    let cases = aggregate_cases();
    assert_eq!(missing("aggregate", &cases), Vec::<&str>::new(), "aggregate ops without a case");
    check("aggregate", &cases);
}

// MARK: vector

fn vector_cases() -> Vec<(String, String)> {
    let maps = "#ma = #affine.map<(d0, d1, d2) -> (d0, d2)>\n#mb = #affine.map<(d0, d1, d2) -> (d2, d1)>\n#mc = #affine.map<(d0, d1, d2) -> (d0, d1)>\n";
    vec![
        raw("vector.splat", "func.func @f(%x: i32) -> vector<4xi32> {\n %r = vector.splat %x : vector<4xi32>\n func.return %r : vector<4xi32>\n}"),
        raw("vector.broadcast", "func.func @f(%v: vector<3xi32>) -> vector<2x3xi32> {\n %r = vector.broadcast %v : vector<3xi32> to vector<2x3xi32>\n func.return %r : vector<2x3xi32>\n}"),
        raw("vector.fma", "func.func @f(%a: vector<4xf32>, %b: vector<4xf32>, %c: vector<4xf32>) -> vector<4xf32> {\n %r = vector.fma %a, %b, %c : vector<4xf32>\n func.return %r : vector<4xf32>\n}"),
        raw("vector.extractelement", "func.func @f(%v: vector<4xi32>, %i: index) -> i32 {\n %r = vector.extractelement %v[%i] : vector<4xi32>\n func.return %r : i32\n}"),
        raw("vector.insertelement", "func.func @f(%x: i32, %v: vector<4xi32>, %i: index) -> vector<4xi32> {\n %r = vector.insertelement %x, %v[%i] : vector<4xi32>\n func.return %r : vector<4xi32>\n}"),
        raw("vector.reduction", "func.func @f(%v: vector<4xi32>) -> i32 {\n %r = vector.reduction add, %v : vector<4xi32> into i32\n func.return %r : i32\n}"),
        raw("vector.load", "func.func @f(%m: memref<8xf32>, %i: index) -> vector<4xf32> {\n %r = vector.load %m[%i] : memref<8xf32>, vector<4xf32>\n func.return %r : vector<4xf32>\n}"),
        raw("vector.store", "func.func @f(%m: memref<8xf32>, %v: vector<4xf32>, %i: index) {\n vector.store %v, %m[%i] : memref<8xf32>, vector<4xf32>\n func.return\n}"),
        raw("vector.transfer_read", "func.func @f(%m: memref<4xf32>, %i: index, %pad: f32) -> vector<4xf32> {\n %r = vector.transfer_read %m[%i], %pad : memref<4xf32>, vector<4xf32>\n func.return %r : vector<4xf32>\n}"),
        raw("vector.transfer_write", "func.func @f(%m: memref<4xf32>, %v: vector<4xf32>, %i: index) {\n vector.transfer_write %v, %m[%i] : vector<4xf32>, memref<4xf32>\n func.return\n}"),
        raw("vector.shuffle", "func.func @f(%a: vector<4xi32>, %b: vector<4xi32>) -> vector<3xi32> {\n %r = vector.shuffle %a, %b [0, 5, 1] : vector<4xi32>, vector<4xi32>\n func.return %r : vector<3xi32>\n}"),
        raw("vector.swizzle", "func.func @f(%t: vector<16xi8>, %i: vector<16xi8>) -> vector<16xi8> {\n %r = vector.swizzle %t, %i : vector<16xi8>\n func.return %r : vector<16xi8>\n}"),
        raw("vector.shape_cast", "func.func @f(%v: vector<2x3xi32>) -> vector<6xi32> {\n %r = vector.shape_cast %v : vector<2x3xi32> to vector<6xi32>\n func.return %r : vector<6xi32>\n}"),
        raw("vector.bitcast", "func.func @f(%v: vector<4xi32>) -> vector<4xf32> {\n %r = vector.bitcast %v : vector<4xi32> to vector<4xf32>\n func.return %r : vector<4xf32>\n}"),
        raw("vector.transpose", "func.func @f(%v: vector<2x3xi32>) -> vector<3x2xi32> {\n %r = vector.transpose %v, [1, 0] : vector<2x3xi32> to vector<3x2xi32>\n func.return %r : vector<3x2xi32>\n}"),
        raw("vector.outerproduct", "func.func @f(%a: vector<2xi32>, %b: vector<3xi32>) -> vector<2x3xi32> {\n %r = vector.outerproduct %a, %b : vector<2xi32>, vector<3xi32>\n func.return %r : vector<2x3xi32>\n}"),
        raw("vector.extract", "func.func @f(%m: vector<2x3xi32>) -> i32 {\n %r = vector.extract %m[1, 2] : i32 from vector<2x3xi32>\n func.return %r : i32\n}"),
        raw("vector.insert", "func.func @f(%x: i32, %m: vector<2x3xi32>) -> vector<2x3xi32> {\n %r = vector.insert %x, %m[1, 0] : i32 into vector<2x3xi32>\n func.return %r : vector<2x3xi32>\n}"),
        raw("vector.create_mask", "func.func @f(%n: index) -> vector<4xi1> {\n %m = vector.create_mask %n : vector<4xi1>\n func.return %m : vector<4xi1>\n}"),
        raw("vector.print", "func.func @f(%v: vector<4xi32>) {\n vector.print %v : vector<4xi32>\n func.return\n}"),
        raw("vector.extract_strided_slice", "func.func @f(%v: vector<4xi32>) -> vector<2xi32> {\n %r = vector.extract_strided_slice %v {offsets = [1], sizes = [2], strides = [1]} : vector<4xi32> to vector<2xi32>\n func.return %r : vector<2xi32>\n}"),
        raw("vector.insert_strided_slice", "func.func @f(%s: vector<2xi32>, %d: vector<4xi32>) -> vector<4xi32> {\n %r = vector.insert_strided_slice %s, %d {offsets = [1], strides = [1]} : vector<2xi32> into vector<4xi32>\n func.return %r : vector<4xi32>\n}"),
        raw("vector.from_elements", "func.func @f(%a: i32, %b: i32) -> vector<2xi32> {\n %r = vector.from_elements %a, %b : vector<2xi32>\n func.return %r : vector<2xi32>\n}"),
        raw("vector.to_elements", "func.func @f(%v: vector<2xi32>) -> i32 {\n %a, %b = vector.to_elements %v : vector<2xi32>\n func.return %b : i32\n}"),
        raw("vector.step", "func.func @f() -> vector<4xindex> {\n %r = vector.step : vector<4xindex>\n func.return %r : vector<4xindex>\n}"),
        raw("vector.vscale", "func.func @f() -> index {\n %r = vector.vscale\n func.return %r : index\n}"),
        raw("vector.interleave", "func.func @f(%a: vector<2xi32>, %b: vector<2xi32>) -> vector<4xi32> {\n %r = vector.interleave %a, %b : vector<2xi32> -> vector<4xi32>\n func.return %r : vector<4xi32>\n}"),
        raw("vector.deinterleave", "func.func @f(%v: vector<4xi32>) -> vector<2xi32> {\n %a, %b = vector.deinterleave %v : vector<4xi32> -> vector<2xi32>\n func.return %b : vector<2xi32>\n}"),
        raw("vector.flat_transpose", "func.func @f(%m: vector<6xf32>) -> vector<6xf32> {\n %r = vector.flat_transpose %m {columns = 3 : i32, rows = 2 : i32} : vector<6xf32> -> vector<6xf32>\n func.return %r : vector<6xf32>\n}"),
        raw("vector.matrix_multiply", "func.func @f(%a: vector<4xf32>, %b: vector<4xf32>) -> vector<4xf32> {\n %r = vector.matrix_multiply %a, %b {lhs_columns = 2 : i32, lhs_rows = 2 : i32, rhs_columns = 2 : i32} : (vector<4xf32>, vector<4xf32>) -> vector<4xf32>\n func.return %r : vector<4xf32>\n}"),
        raw("vector.constant_mask", "func.func @f() -> vector<4xi1> {\n %m = vector.constant_mask [2] : vector<4xi1>\n func.return %m : vector<4xi1>\n}"),
        raw("vector.multi_reduction", "func.func @f(%v: vector<2x3xi32>, %acc: vector<2xi32>) -> vector<2xi32> {\n %r = vector.multi_reduction <add>, %v, %acc [1] : vector<2x3xi32> to vector<2xi32>\n func.return %r : vector<2xi32>\n}"),
        raw("vector.scan", "func.func @f(%v: vector<2x3xi32>, %init: vector<2xi32>) -> vector<2x3xi32> {\n %r, %t = vector.scan <add>, %v, %init {inclusive = true, reduction_dim = 1} : vector<2x3xi32>, vector<2xi32>\n func.return %r : vector<2x3xi32>\n}"),
        raw("vector.maskedload", "func.func @f(%m: memref<8xf32>, %i: index, %k: vector<4xi1>, %p: vector<4xf32>) -> vector<4xf32> {\n %r = vector.maskedload %m[%i], %k, %p : memref<8xf32>, vector<4xi1>, vector<4xf32> into vector<4xf32>\n func.return %r : vector<4xf32>\n}"),
        raw("vector.maskedstore", "func.func @f(%m: memref<8xf32>, %i: index, %k: vector<4xi1>, %v: vector<4xf32>) {\n vector.maskedstore %m[%i], %k, %v : memref<8xf32>, vector<4xi1>, vector<4xf32>\n func.return\n}"),
        raw("vector.expandload", "func.func @f(%m: memref<8xf32>, %i: index, %k: vector<4xi1>, %p: vector<4xf32>) -> vector<4xf32> {\n %r = vector.expandload %m[%i], %k, %p : memref<8xf32>, vector<4xi1>, vector<4xf32> into vector<4xf32>\n func.return %r : vector<4xf32>\n}"),
        raw("vector.compressstore", "func.func @f(%m: memref<8xf32>, %i: index, %k: vector<4xi1>, %v: vector<4xf32>) {\n vector.compressstore %m[%i], %k, %v : memref<8xf32>, vector<4xi1>, vector<4xf32>\n func.return\n}"),
        raw("vector.gather", "func.func @f(%m: memref<8xf32>, %i: index, %x: vector<4xi32>, %k: vector<4xi1>, %p: vector<4xf32>) -> vector<4xf32> {\n %r = vector.gather %m[%i][%x], %k, %p : memref<8xf32>, vector<4xi32>, vector<4xi1>, vector<4xf32> into vector<4xf32>\n func.return %r : vector<4xf32>\n}"),
        raw("vector.scatter", "func.func @f(%m: memref<8xf32>, %i: index, %x: vector<4xi32>, %k: vector<4xi1>, %v: vector<4xf32>) {\n vector.scatter %m[%i][%x], %k, %v : memref<8xf32>, vector<4xi32>, vector<4xi1>, vector<4xf32>\n func.return\n}"),
        raw("vector.reshape", "func.func @f(%v: vector<2x3xf32>, %a: index, %b: index) -> vector<3x2xf32> {\n %r = vector.reshape %v, [%a, %b], [%b, %a], [] : vector<2x3xf32> to vector<3x2xf32>\n func.return %r : vector<3x2xf32>\n}"),
        raw("vector.type_cast", "func.func @f(%m: memref<4x8xf32>) -> memref<vector<4x8xf32>> {\n %r = vector.type_cast %m : memref<4x8xf32> to memref<vector<4x8xf32>>\n func.return %r : memref<vector<4x8xf32>>\n}"),
        raw("vector.mask", "func.func @f(%v: vector<4xi32>, %k: vector<4xi1>) -> i32 {\n %r = vector.mask %k { vector.reduction <add>, %v : vector<4xi32> into i32 } : vector<4xi1> -> i32\n func.return %r : i32\n}"),
        raw("vector.yield", "func.func @f(%v: vector<4xi32>, %k: vector<4xi1>) -> i32 {\n %r = vector.mask %k { %s = vector.reduction <add>, %v : vector<4xi32> into i32\n vector.yield %s : i32 } : vector<4xi1> -> i32\n func.return %r : i32\n}"),
        raw("vector.contract", &format!("{maps}func.func @f(%a: vector<2x3xi32>, %b: vector<3x2xi32>, %c: vector<2x2xi32>) -> vector<2x2xi32> {{\n %r = vector.contract {{indexing_maps = [#ma, #mb, #mc], iterator_types = [\"parallel\", \"parallel\", \"reduction\"]}} %a, %b, %c : vector<2x3xi32>, vector<3x2xi32> into vector<2x2xi32>\n func.return %r : vector<2x2xi32>\n}}")),
    ]
}

#[test]
fn vector_ops_lower() {
    let cases = vector_cases();
    assert_eq!(missing("vector", &cases), Vec::<&str>::new(), "vector ops without a case");
    check("vector", &cases);
}

// MARK: memref

fn memref_cases() -> Vec<(String, String)> {
    vec![
        raw("memref.alloc", "func.func @f() {\n %m = memref.alloc() : memref<4xi64>\n memref.dealloc %m : memref<4xi64>\n func.return\n}"),
        raw("memref.dealloc", "func.func @f() {\n %m = memref.alloc() : memref<4xi64>\n memref.dealloc %m : memref<4xi64>\n func.return\n}"),
        raw("memref.alloca", "func.func @f() -> i64 {\n %m = memref.alloca() : memref<4xi64>\n %i = arith.constant 1 : index\n %v = memref.load %m[%i] : memref<4xi64>\n func.return %v : i64\n}"),
        raw("memref.load", "func.func @f(%m: memref<4xi64>, %i: index) -> i64 {\n %v = memref.load %m[%i] : memref<4xi64>\n func.return %v : i64\n}"),
        raw("memref.store", "func.func @f(%m: memref<4xi64>, %i: index, %v: i64) {\n memref.store %v, %m[%i] : memref<4xi64>\n func.return\n}"),
        raw("memref.dim", "func.func @f(%m: memref<?xi64>) -> index {\n %c = arith.constant 0 : index\n %d = memref.dim %m, %c : memref<?xi64>\n func.return %d : index\n}"),
        raw("memref.cast", "func.func @f(%m: memref<8xi64>) -> memref<?xi64> {\n %s = memref.cast %m : memref<8xi64> to memref<?xi64>\n func.return %s : memref<?xi64>\n}"),
        raw("memref.copy", "func.func @f(%a: memref<4xi64>, %b: memref<4xi64>) {\n memref.copy %a, %b : memref<4xi64> to memref<4xi64>\n func.return\n}"),
        raw("builtin.unrealized_conversion_cast", "func.func @f(%m: memref<4xi32>) -> memref<4xi32> {\n %d = builtin.unrealized_conversion_cast %m : memref<4xi32> to struct<alloc: !llvm.ptr, aligned: !llvm.ptr, offset: index, sizes: array<1xindex>, strides: array<1xindex>>\n %n = builtin.unrealized_conversion_cast %d : struct<alloc: !llvm.ptr, aligned: !llvm.ptr, offset: index, sizes: array<1xindex>, strides: array<1xindex>> to memref<4xi32>\n func.return %n : memref<4xi32>\n}"),
        raw("memref.field", "func.func @f() -> i32 {\n %s = memref.alloca() : memref<struct<a: i32, b: i32>>\n %a = memref.field %s, a : memref<struct<a: i32, b: i32>> to memref<i32>\n %v = memref.load %a[] : memref<i32>\n func.return %v : i32\n}"),
        raw("memref.subview", "func.func @f(%m: memref<8xi64>) -> memref<4xi64, strided<[1], offset: 2>> {\n %s = memref.subview %m[2][4][1] : memref<8xi64> to memref<4xi64, strided<[1], offset: 2>>\n func.return %s : memref<4xi64, strided<[1], offset: 2>>\n}"),
        raw("memref.leak", "func.func @f() {\n %m = memref.alloc() : memref<4xi64>\n %l = memref.leak %m : memref<4xi64>\n func.return\n}"),
        raw("memref.rank", "func.func @f(%m: memref<?x4xf32>) -> index {\n %r = memref.rank %m : memref<?x4xf32>\n func.return %r : index\n}"),
        raw("memref.atomic_rmw", "func.func @f(%m: memref<8xi64>, %i: index, %v: i64) -> i64 {\n %o = memref.atomic_rmw addi %v, %m[%i] : (i64, memref<8xi64>) -> i64\n func.return %o : i64\n}"),
        raw("memref.realloc", "func.func @f(%n: index, %m2: index) -> i64 {\n %m = memref.alloc(%n) : memref<?xi64>\n %r = memref.realloc %m(%m2) {unchecked} : memref<?xi64> to memref<?xi64>\n %c0 = arith.constant 0 : index\n %v = memref.load %r[%c0] : memref<?xi64>\n memref.dealloc %r {unchecked} : memref<?xi64>\n func.return %v : i64\n}"),
        raw("memref.global", "memref.global @g : memref<2xf32> = dense<[1.0, 2.0]> : tensor<2xf32>\nfunc.func @f() -> f32 {\n %m = memref.get_global @g : memref<2xf32>\n %i = arith.constant 1 : index\n %v = memref.load %m[%i] : memref<2xf32>\n func.return %v : f32\n}"),
        raw("memref.get_global", "memref.global @g : memref<2xf32> = dense<[1.0, 2.0]> : tensor<2xf32>\nfunc.func @f() -> memref<2xf32> {\n %m = memref.get_global @g : memref<2xf32>\n func.return %m : memref<2xf32>\n}"),
        raw("memref.collapse_shape", "func.func @f(%c: memref<2x3x4xf32>) -> memref<6x4xf32> {\n %r = memref.collapse_shape %c [[0, 1], [2]] : memref<2x3x4xf32> into memref<6x4xf32>\n func.return %r : memref<6x4xf32>\n}"),
        raw("memref.expand_shape", "func.func @f(%e: memref<6x4xf32>) -> memref<2x3x4xf32> {\n %b = memref.expand_shape %e [[0, 1], [2]] [2, 3, 4] : memref<6x4xf32> into memref<2x3x4xf32>\n func.return %b : memref<2x3x4xf32>\n}"),
        raw("memref.transpose", "func.func @f(%t: memref<4x8xf32>) -> memref<8x4xf32, strided<[1, 8]>> {\n %d = memref.transpose %t [1, 0] : memref<4x8xf32> to memref<8x4xf32, strided<[1, 8]>>\n func.return %d : memref<8x4xf32, strided<[1, 8]>>\n}"),
        raw("memref.reshape", "func.func @f(%s: memref<4x4xf32>, %shape: memref<2xindex>) -> memref<?x?xf32> {\n %r = memref.reshape %s(%shape) : (memref<4x4xf32>, memref<2xindex>) -> memref<?x?xf32>\n func.return %r : memref<?x?xf32>\n}"),
        raw("memref.reinterpret_cast", "func.func @f(%m: memref<12xi64>) -> memref<4x3xi64, strided<[3, 1]>> {\n %t = memref.reinterpret_cast %m to offset: [0], sizes: [4, 3], strides: [3, 1] : memref<12xi64> to memref<4x3xi64, strided<[3, 1]>>\n func.return %t : memref<4x3xi64, strided<[3, 1]>>\n}"),
        raw("memref.view", "func.func @f(%m: memref<64xi8>, %n: index) -> memref<?xf32> {\n %z = arith.constant 0 : index\n %v = memref.view %m[%z][%n] : memref<64xi8> to memref<?xf32>\n func.return %v : memref<?xf32>\n}"),
        raw("memref.assume_alignment", "func.func @f(%m: memref<8xi64>) {\n memref.assume_alignment %m, 16 : memref<8xi64>\n func.return\n}"),
        raw("memref.prefetch", "func.func @f(%m: memref<8xi64>, %i: index) {\n memref.prefetch %m[%i], read, locality<3>, data : memref<8xi64>\n func.return\n}"),
        raw("memref.generic_atomic_rmw", "func.func @f(%m: memref<8xi64>, %i: index) -> i64 {\n %r = memref.generic_atomic_rmw %m[%i] : memref<8xi64> {\n ^bb0(%current: i64):\n %one = arith.constant 1 : i64\n %new = arith.addi %current, %one : i64\n memref.atomic_yield %new : i64\n }\n func.return %r : i64\n}"),
        raw("memref.atomic_yield", "func.func @f(%m: memref<8xi64>, %i: index) -> i64 {\n %r = memref.generic_atomic_rmw %m[%i] : memref<8xi64> {\n ^bb0(%current: i64):\n %one = arith.constant 1 : i64\n %new = arith.addi %current, %one : i64\n memref.atomic_yield %new : i64\n }\n func.return %r : i64\n}"),
        raw("memref.extract_strided_metadata", "func.func @f(%m: memref<?x4xf32>) -> index {\n %b, %o, %s0, %s1, %t0, %t1 = memref.extract_strided_metadata %m : memref<?x4xf32>\n func.return %o : index\n}"),
        raw("memref.dma_start", "func.func @f(%a: memref<8xf32>, %b: memref<8xf32>, %tag: memref<1xi32>, %n: index) {\n %z = arith.constant 0 : index\n memref.dma_start %a[%z], %b[%z], %n, %tag[%z] : memref<8xf32>, memref<8xf32>, memref<1xi32>\n memref.dma_wait %tag[%z], %n : memref<1xi32>\n func.return\n}"),
        raw("memref.dma_wait", "func.func @f(%a: memref<8xf32>, %b: memref<8xf32>, %tag: memref<1xi32>, %n: index) {\n %z = arith.constant 0 : index\n memref.dma_start %a[%z], %b[%z], %n, %tag[%z] : memref<8xf32>, memref<8xf32>, memref<1xi32>\n memref.dma_wait %tag[%z], %n : memref<1xi32>\n func.return\n}"),
        raw("memref.extract_aligned_pointer_as_index", "func.func @f(%m: memref<?x4xf32>) -> index {\n %p = memref.extract_aligned_pointer_as_index %m : memref<?x4xf32>\n func.return %p : index\n}"),
        raw("memref.from_ptr", "func.func @f(%p: !llvm.ptr, %n: index) -> memref<?xi64> {\n %m = memref.from_ptr %p, %n : memref<?xi64>\n func.return %m : memref<?xi64>\n}"),
        raw("memref.as_ptr", "func.func @f(%m: memref<?xi64>) -> !llvm.ptr {\n %p = memref.as_ptr %m : memref<?xi64>\n func.return %p : !llvm.ptr\n}"),
    ]
}

#[test]
fn memref_ops_lower() {
    let cases = memref_cases();
    assert_eq!(unaccounted("memref", &cases), Vec::<&str>::new(), "memref ops without a case");
    check("memref", &cases);
}


// MARK: what is not lowered, and why

/// The ops whose conversion for MLIR is not there, by design: each is a bridge between the IR's own descriptor structs and `memref`/`ptr`, which MLIR has
/// no form of (its descriptors are made when its `memref` ops are converted). The source of each says what fails. The test below makes the list true: an op
/// that starts to lower is to be moved to its dialect's table.
const NOT_LOWERED: &[(&str, &str)] = &[
    ("gpu.launch", "a kernel: the VM runs it on a device or on the CPU (`vm::gpu`); it has no JIT form yet"),
    ("gpu.is_ready", "a poll of the GPU runtime the VM holds (`vm::gpu`); it has no JIT form yet"),
    ("gpu.device_count", "a question for the GPU runtime the VM holds (`vm::gpu`); it has no JIT form yet"),
    ("gpu.device_prop", "a question for the GPU runtime the VM holds (`vm::gpu`); it has no JIT form yet"),
    ("gpu.device_name", "a question for the GPU runtime the VM holds (`vm::gpu`); it has no JIT form yet"),
    ("gpu.thread_id", "a kernel: the VM runs it on a device or on the CPU (`vm::gpu`); it has no JIT form yet"),
    ("gpu.block_id", "a kernel: the VM runs it on a device or on the CPU (`vm::gpu`); it has no JIT form yet"),
    ("gpu.block_dim", "a kernel: the VM runs it on a device or on the CPU (`vm::gpu`); it has no JIT form yet"),
    ("gpu.grid_dim", "a kernel: the VM runs it on a device or on the CPU (`vm::gpu`); it has no JIT form yet"),
    ("gpu.global_id", "a kernel: the VM runs it on a device or on the CPU (`vm::gpu`); it has no JIT form yet"),
    ("gpu.shared", "a kernel: the VM runs it on a device or on the CPU (`vm::gpu`); it has no JIT form yet"),
    ("gpu.all_reduce", "a kernel: the VM runs it on a device or on the CPU (`vm::gpu`); it has no JIT form yet"),
    ("gpu.shuffle", "a kernel: the VM runs it on a device or on the CPU (`vm::gpu`); it has no JIT form yet"),
    ("gpu.alloc", "a kernel: the VM runs it on a device or on the CPU (`vm::gpu`); it has no JIT form yet"),
    ("gpu.dealloc", "a kernel: the VM runs it on a device or on the CPU (`vm::gpu`); it has no JIT form yet"),
    ("gpu.memcpy", "a kernel: the VM runs it on a device or on the CPU (`vm::gpu`); it has no JIT form yet"),
    ("gpu.wait_on", "a kernel: the VM runs it on a device or on the CPU (`vm::gpu`); it has no JIT form yet"),
    ("gpu.wait", "a kernel: the VM runs it on a device or on the CPU (`vm::gpu`); it has no JIT form yet"),
    ("gpu.subgroup_reduce", "a kernel: the VM runs it on a device or on the CPU (`vm::gpu`); it has no JIT form yet"),
    ("gpu.mma", "a kernel: the VM runs it on a device or on the CPU (`vm::gpu`); it has no JIT form yet"),
    ("gpu.create_stream", "a kernel: the VM runs it on a device or on the CPU (`vm::gpu`); it has no JIT form yet"),
    ("gpu.destroy_stream", "a kernel: the VM runs it on a device or on the CPU (`vm::gpu`); it has no JIT form yet"),
    ("gpu.barrier", "a kernel: the VM runs it on a device or on the CPU (`vm::gpu`); it has no JIT form yet"),
    ("gpu.terminator", "a kernel: the VM runs it on a device or on the CPU (`vm::gpu`); it has no JIT form yet"),
];

fn not_lowered_sources() -> Vec<(String, String)> {
    let kernel = "func.func @f() {\n %one = arith.constant 1 : index\n %gm = gpu.alloc %one\n %gs = gpu.create_stream : i64\n gpu.destroy_stream %gs : i64\n %gn = gpu.alloc %one\n gpu.memcpy %gm, %gn, %one\n gpu.dealloc %gn\n gpu.dealloc %gm\n gpu.wait\n gpu.launch blocks(%one, %one, %one) threads(%one, %one, %one) {\n %t = gpu.thread_id {dim = \"x\"}\n %b = gpu.block_id {dim = \"x\"}\n %d = gpu.block_dim {dim = \"x\"}\n %g = gpu.grid_dim {dim = \"x\"}\n %i = gpu.global_id {dim = \"x\"}\n %s = gpu.shared %one\n %rv = arith.index_cast %t : index to i32\n %ra = gpu.all_reduce %rv {op = \"add\"} : i32\n %sh = gpu.shuffle %rv, %one, %one {mode = \"xor\"} : i32\n %sg = gpu.subgroup_reduce %rv, %one {op = \"add\"} : i32\n gpu.mma %gm, %gm, %gm {m = 1, n = 1, k = 1}\n gpu.barrier\n }\n func.return\n}";
    vec![
        ("gpu.launch".to_owned(), kernel.to_owned()),
        ("gpu.thread_id".to_owned(), kernel.to_owned()),
        ("gpu.block_id".to_owned(), kernel.to_owned()),
        ("gpu.block_dim".to_owned(), kernel.to_owned()),
        ("gpu.grid_dim".to_owned(), kernel.to_owned()),
        ("gpu.global_id".to_owned(), kernel.to_owned()),
        ("gpu.shared".to_owned(), kernel.to_owned()),
        ("gpu.all_reduce".to_owned(), kernel.to_owned()),
        ("gpu.shuffle".to_owned(), kernel.to_owned()),
        ("gpu.alloc".to_owned(), kernel.to_owned()),
        ("gpu.dealloc".to_owned(), kernel.to_owned()),
        ("gpu.memcpy".to_owned(), kernel.to_owned()),
        ("gpu.wait_on".to_owned(), kernel.to_owned()),
        ("gpu.wait".to_owned(), kernel.to_owned()),
        ("gpu.subgroup_reduce".to_owned(), kernel.to_owned()),
        ("gpu.mma".to_owned(), kernel.to_owned()),
        ("gpu.create_stream".to_owned(), kernel.to_owned()),
        ("gpu.destroy_stream".to_owned(), kernel.to_owned()),
        ("gpu.barrier".to_owned(), kernel.to_owned()),
        ("gpu.terminator".to_owned(), kernel.to_owned()),
        ("gpu.is_ready".to_owned(), "func.func @f(%t: i64) -> i1 {\n %r = gpu.is_ready %t : i64\n func.return %r : i1\n}".to_owned()),
        ("gpu.device_count".to_owned(), "func.func @f() -> index {\n %n = gpu.device_count\n func.return %n : index\n}".to_owned()),
        ("gpu.device_prop".to_owned(), "func.func @f(%i: index) -> i64 {\n %v = gpu.device_prop %i {prop = \"max_threads_per_block\"} : i64\n func.return %v : i64\n}".to_owned()),
        ("gpu.device_name".to_owned(), "func.func @f(%i: index, %b: !llvm.ptr, %c: index) -> index {\n %n = gpu.device_name %i, %b, %c\n func.return %n : index\n}".to_owned()),
    ]
}

#[test]
fn the_ops_that_are_not_lowered_still_are_not() {
    for (op, source) in not_lowered_sources() {
        assert!(
            NOT_LOWERED.iter().any(|(listed, _)| *listed == op),
            "{op} has a source but is not in NOT_LOWERED"
        );
        assert!(
            lowers(&source).is_err(),
            "{op} lowers now: take it out of NOT_LOWERED and give it a case in its dialect's table"
        );
    }
    for (op, _) in NOT_LOWERED {
        assert!(not_lowered_sources().iter().any(|(o, _)| o == op), "{op} has no source");
    }
}

// MARK: tensor

fn tensor_cases() -> Vec<(String, String)> {
    let prelude = "func.func private @malloc(index) -> !llvm.ptr\nfunc.func private @free(!llvm.ptr)\n";
    let t = |body: &str| format!("{prelude}func.func @f(%n: index, %x: f32) -> f32 {{\n %k = arith.constant 1 : index\n {body}\n}}");
    vec![
        raw("tensor.splat", &t("%t = tensor.splat %x : tensor<4xf32>\n %v = tensor.extract %t[%k] : tensor<4xf32>\n func.return %v : f32")),
        raw("tensor.extract", &t("%t = tensor.splat %x : tensor<4xf32>\n %v = tensor.extract %t[%k] : tensor<4xf32>\n func.return %v : f32")),
        raw("tensor.empty", &t("%t = tensor.empty(%n) : tensor<?xf32>\n %v = tensor.extract %t[%k] : tensor<?xf32>\n func.return %v : f32")),
        raw("tensor.insert", &t("%t = tensor.splat %x : tensor<4xf32>\n %u = tensor.insert %x into %t[%k] : tensor<4xf32>\n %v = tensor.extract %u[%k] : tensor<4xf32>\n func.return %v : f32")),
        raw("tensor.from_elements", &t("%t = tensor.from_elements %x, %x : tensor<2xf32>\n %v = tensor.extract %t[%k] : tensor<2xf32>\n func.return %v : f32")),
        raw("tensor.dim", &t("%t = tensor.empty(%n) : tensor<?xf32>\n %c = arith.constant 0 : index\n %d = tensor.dim %t, %c : tensor<?xf32>\n %r = arith.index_cast %d : index to i32\n %v = arith.sitofp %r : i32 to f32\n func.return %v : f32")),
        raw("tensor.rank", &t("%t = tensor.splat %x : tensor<4x2xf32>\n %d = tensor.rank %t : tensor<4x2xf32>\n %r = arith.index_cast %d : index to i32\n %v = arith.sitofp %r : i32 to f32\n func.return %v : f32")),
        raw("tensor.cast", &t("%t = tensor.splat %x : tensor<4xf32>\n %u = tensor.cast %t : tensor<4xf32> to tensor<?xf32>\n %v = tensor.extract %u[%k] : tensor<?xf32>\n func.return %v : f32")),
        raw("tensor.extract_slice", &t("%t = tensor.splat %x : tensor<8xf32>\n %s = tensor.extract_slice %t[2][4][1] : tensor<8xf32> to tensor<4xf32>\n %v = tensor.extract %s[%k] : tensor<4xf32>\n func.return %v : f32")),
        raw("tensor.insert_slice", &t("%t = tensor.splat %x : tensor<8xf32>\n %s = tensor.splat %x : tensor<2xf32>\n %u = tensor.insert_slice %s into %t[2][2][1] : tensor<2xf32> into tensor<8xf32>\n %v = tensor.extract %u[%k] : tensor<8xf32>\n func.return %v : f32")),
        raw("tensor.collapse_shape", &t("%t = tensor.splat %x : tensor<2x3xf32>\n %u = tensor.collapse_shape %t [[0, 1]] : tensor<2x3xf32> into tensor<6xf32>\n %v = tensor.extract %u[%k] : tensor<6xf32>\n func.return %v : f32")),
        raw("tensor.expand_shape", &t("%t = tensor.splat %x : tensor<6xf32>\n %u = tensor.expand_shape %t [[0, 1]] [2, 3] : tensor<6xf32> into tensor<2x3xf32>\n %v = tensor.extract %u[%k, %k] : tensor<2x3xf32>\n func.return %v : f32")),
        raw("tensor.generate", &t("%t = tensor.generate %n {\n ^bb0(%i: index):\n tensor.yield %x : f32\n } : tensor<?xf32>\n %v = tensor.extract %t[%k] : tensor<?xf32>\n func.return %v : f32")),
        raw("tensor.yield", &t("%t = tensor.generate %n {\n ^bb0(%i: index):\n tensor.yield %x : f32\n } : tensor<?xf32>\n %v = tensor.extract %t[%k] : tensor<?xf32>\n func.return %v : f32")),
        raw("tensor.parallel_insert_slice", &t("%t = tensor.empty(%n) : tensor<?xf32>\n %r = scf.forall (%i) in (%n) shared_outs(%o = %t) -> (tensor<?xf32>) {\n %s = tensor.splat %x : tensor<1xf32>\n scf.forall.in_parallel {\n tensor.parallel_insert_slice %s into %o[%i][1][1] : tensor<1xf32> into tensor<?xf32>\n }\n }\n %v = tensor.extract %r[%k] : tensor<?xf32>\n func.return %v : f32")),
        raw("tensor.bitcast", &t("%t = tensor.splat %x : tensor<4xf32>\n %u = tensor.bitcast %t : tensor<4xf32> to tensor<4xi32>\n %w = tensor.extract %u[%k] : tensor<4xi32>\n func.return %x : f32")),
        raw("tensor.reshape", &t("%t = tensor.splat %x : tensor<6xf32>\n %shape = tensor.from_elements %k : tensor<1xindex>\n %u = tensor.reshape %t(%shape) : (tensor<6xf32>, tensor<1xindex>) -> tensor<?xf32>\n %v = tensor.extract %u[%k] : tensor<?xf32>\n func.return %v : f32")),
        raw("tensor.concat", &t("%t = tensor.splat %x : tensor<2xf32>\n %u = tensor.concat dim(0) %t, %t : (tensor<2xf32>, tensor<2xf32>) -> tensor<4xf32>\n %v = tensor.extract %u[%k] : tensor<4xf32>\n func.return %v : f32")),
        raw("tensor.pad", &t("%t = tensor.splat %x : tensor<2xf32>\n %u = tensor.pad %t low[1] high[1] {\n ^bb0(%i: index):\n tensor.yield %x : f32\n } : tensor<2xf32> to tensor<4xf32>\n %v = tensor.extract %u[%k] : tensor<4xf32>\n func.return %v : f32")),
        raw("tensor.gather", &t("%t = tensor.splat %x : tensor<4xf32>\n %i = tensor.from_elements %k : tensor<1x1xindex>\n %g = tensor.gather %t[%i] gather_dims([0]) : (tensor<4xf32>, tensor<1x1xindex>) -> tensor<1xf32>\n %v = tensor.extract %g[%k] : tensor<1xf32>\n func.return %v : f32")),
        raw("tensor.scatter", &t("%t = tensor.splat %x : tensor<4xf32>\n %i = tensor.from_elements %k : tensor<1x1xindex>\n %s = tensor.splat %x : tensor<1xf32>\n %g = tensor.scatter %s into %t[%i] scatter_dims([0]) : (tensor<1xf32>, tensor<4xf32>, tensor<1x1xindex>) -> tensor<4xf32>\n %v = tensor.extract %g[%k] : tensor<4xf32>\n func.return %v : f32")),
        raw("tensor.pack", &t("%t = tensor.splat %x : tensor<4xf32>\n %d = tensor.empty() : tensor<2x2xf32>\n %p = tensor.pack %t inner_dims_pos = [0] inner_tiles = [2] into %d : tensor<4xf32> -> tensor<2x2xf32>\n %v = tensor.extract %p[%k, %k] : tensor<2x2xf32>\n func.return %v : f32")),
        raw("tensor.unpack", &t("%t = tensor.splat %x : tensor<2x2xf32>\n %d = tensor.empty() : tensor<4xf32>\n %p = tensor.unpack %t inner_dims_pos = [0] inner_tiles = [2] into %d : tensor<2x2xf32> -> tensor<4xf32>\n %v = tensor.extract %p[%k] : tensor<4xf32>\n func.return %v : f32")),
    ]
}

#[test]
fn tensor_ops_lower() {
    let cases = tensor_cases();
    assert_eq!(missing("tensor", &cases), Vec::<&str>::new(), "tensor ops without a case");
    check("tensor", &cases);
}

// MARK: affine

fn affine_cases() -> Vec<(String, String)> {
    let m = |body: &str| format!("func.func @f(%m: memref<?xf32>, %n: index, %x: f32) -> f32 {{\n %i = arith.constant 2 : index\n {body}\n}}");
    vec![
        raw("affine.for", &m("affine.for %j = 0 to 4 {\n %v = affine.load %m, #affine.map<(d0) -> (d0)>(%j) : memref<?xf32>\n }\n func.return %x : f32")),
        raw("affine.yield", &m("affine.for %j = 0 to 4 step 2 {\n %b = arith.addf %x, %x : f32\n affine.yield\n }\n func.return %x : f32")),
        raw("affine.apply", &m("%a = affine.apply #affine.map<(d0)[s0] -> (d0 * 2 + s0)>(%i)[%n]\n %v = memref.load %m[%a] : memref<?xf32>\n func.return %v : f32")),
        raw("affine.load", &m("%v = affine.load %m, #affine.map<(d0)[s0] -> (d0 + s0)>(%i)[%n] : memref<?xf32>\n func.return %v : f32")),
        raw("affine.store", &m("affine.store %x, %m, #affine.map<(d0) -> (d0 * 2)>(%i) : memref<?xf32>\n func.return %x : f32")),
        raw("affine.min", &m("%a = affine.min #affine.map<(d0)[s0] -> (d0 + 4, s0)>(%i)[%n]\n %v = memref.load %m[%a] : memref<?xf32>\n func.return %v : f32")),
        raw("affine.max", &m("%a = affine.max #affine.map<(d0) -> (d0, 0)>(%i)\n %v = memref.load %m[%a] : memref<?xf32>\n func.return %v : f32")),
        raw("affine.if", &m("affine.if #affine.set<(d0)[s0] : (d0 - s0 >= 0)>(%i)[%n] {\n affine.store %x, %m, #affine.map<(d0) -> (d0)>(%i) : memref<?xf32>\n }\n func.return %x : f32")),
        raw("affine.prefetch", &m("affine.prefetch %m, #affine.map<(d0) -> (d0 + 8)>(%i), read, locality<3>, data : memref<?xf32>\n func.return %x : f32")),
        raw("affine.linearize_index", &m("%k = affine.linearize_index [%i, %i] by (3, 4)\n %v = memref.load %m[%k] : memref<?xf32>\n func.return %v : f32")),
        raw("affine.delinearize_index", &m("%a, %b = affine.delinearize_index %i into (3, 4)\n %v = memref.load %m[%a] : memref<?xf32>\n func.return %v : f32")),
        raw("affine.vector_load", &m("%v = affine.vector_load %m, #affine.map<(d0) -> (d0 * 4)>(%i) : memref<?xf32>, vector<4xf32>\n func.return %x : f32")),
        raw("affine.vector_store", &m("%v = vector.splat %x : vector<4xf32>\n affine.vector_store %v, %m, #affine.map<(d0) -> (d0 * 4)>(%i) : memref<?xf32>, vector<4xf32>\n func.return %x : f32")),
        raw("affine.dma_start", "func.func @f(%a: memref<64xf32>, %b: memref<64xf32>, %t: memref<1xi32>, %n: index) {\n %i = arith.constant 0 : index\n affine.dma_start %a, #affine.map<(d0) -> (d0)>(%i), %b, #affine.map<(d0) -> (d0)>(%i), %t, #affine.map<(d0) -> (d0)>(%i), %n : memref<64xf32>, memref<64xf32>, memref<1xi32>\n affine.dma_wait %t, #affine.map<(d0) -> (d0)>(%i), %n : memref<1xi32>\n func.return\n}"),
        raw("affine.dma_wait", "func.func @f(%a: memref<64xf32>, %b: memref<64xf32>, %t: memref<1xi32>, %n: index) {\n %i = arith.constant 0 : index\n affine.dma_start %a, #affine.map<(d0) -> (d0)>(%i), %b, #affine.map<(d0) -> (d0)>(%i), %t, #affine.map<(d0) -> (d0)>(%i), %n : memref<64xf32>, memref<64xf32>, memref<1xi32>\n affine.dma_wait %t, #affine.map<(d0) -> (d0)>(%i), %n : memref<1xi32>\n func.return\n}"),
        raw("affine.parallel", &m("affine.parallel (%p) = (0) to (4) {\n affine.store %x, %m, #affine.map<(d0) -> (d0)>(%p) : memref<?xf32>\n }\n func.return %x : f32")),
    ]
}

#[test]
fn affine_ops_lower() {
    let cases = affine_cases();
    // `affine.map` and `affine.set` are the attributes `#affine.map<…>` and `#affine.set<…>` of the ops above, never an op of a function; the DMA ops are
    // not lowered (see `NOT_LOWERED`)
    let unaccounted: Vec<&str> = missing("affine", &cases)
        .into_iter()
        .filter(|op| !matches!(*op, "affine.map" | "affine.set"))
        .filter(|op| !NOT_LOWERED.iter().any(|(listed, _)| listed == op))
        .collect();
    assert_eq!(unaccounted, Vec::<&str>::new(), "affine ops without a case");
    check("affine", &cases);
}

// MARK: target, type, asm and the ops that passes make

fn compile_time_cases() -> Vec<(String, String)> {
    let target_if = "func.func @f(%a: i64) -> i64 {\n target.if {arch = \"aarch64\"} {\n %r = arith.addi %a, %a : i64\n target.yield\n } else if {arch = \"x86_64\"} {\n %r = arith.subi %a, %a : i64\n target.yield\n } else {\n target.yield\n }\n func.return %a : i64\n}";
    let type_def = "type.def @pair = tuple<!gen.t<0>, !gen.t<0>>\nfunc.func @f(%p: @pair<i32>) -> i32 {\n %a = struct.extract %p, 0 : @pair<i32>\n func.return %a : i32\n}";
    vec![
        raw("target.if", target_if),
        raw("target.yield", target_if),
        raw("type.def", type_def),
        raw("type.trait", "type.trait @numeric = integer, float\nfunc.func @f(%a: i32) -> i32 {\n func.return %a : i32\n}"),
    ]
}

#[test]
fn compile_time_ops_lower() {
    let mut cases = compile_time_cases();
    for dialect in ["target", "type"] {
        assert_eq!(missing(dialect, &cases), Vec::<&str>::new(), "{dialect} ops without a case");
    }
    check("target, type", &cases);
    cases.clear();
}

fn dyn_cases() -> Vec<(String, String)> {
    let slot_word = "func.func @f(%vt: !llvm.ptr) -> index {\n %w = dyn.slot_word %vt, \"T\"[0] : index\n func.return %w : index\n}";
    let call = "func.func @f(%d: !llvm.ptr, %vt: !llvm.ptr, %x: i64) -> i64 {\n %r = dyn.call %d, %vt, \"T\"[2](%x) : (i64) -> i64\n func.return %r : i64\n}";
    vec![
        raw("dyn.slot_word", slot_word),
        raw("dyn.call", call),
    ]
}

#[test]
fn dyn_ops_lower() {
    let cases = dyn_cases();
    assert_eq!(missing("dyn", &cases), Vec::<&str>::new(), "dyn ops without a case");
    check("dyn", &cases);
}

#[cfg(target_arch = "aarch64")]
#[test]
fn asm_ops_lower() {
    let cases = vec![
        raw("asm.block", "func.func @f(%a: i64, %b: i64) -> i64 {\n %r = asm.block aarch64 ins(x0 = %a, x1 = %b) outs(x0 : i64) {\n add x0, x0, x1\n }\n func.return %r : i64\n}"),
        raw("asm.inst", "func.func @f(%a: i64, %b: i64) -> i64 {\n %r = asm.block aarch64 ins(x0 = %a, x1 = %b) outs(x0 : i64) {\n add x0, x0, x1\n }\n func.return %r : i64\n}"),
        raw("asm.label", "func.func @f(%a: i64) -> i64 {\n %r = asm.block aarch64 ins(x0 = %a) outs(x0 : i64) {\n cbz x0, done\n add x0, x0, #1\n done:\n }\n func.return %r : i64\n}"),
        raw("asm.directive", "func.func @f(%a: i64) -> i64 {\n %r = asm.block aarch64 ins(x0 = %a) outs(x0 : i64) {\n .p2align 2\n add x0, x0, #1\n }\n func.return %r : i64\n}"),
        raw("asm.raw", "func.func @f(%a: i64) -> i64 {\n %r = asm.block aarch64 ins(x0 = %a) outs(x0 : i64) {\n add x0, x0, #1\n }\n func.return %r : i64\n}"),
    ];
    assert_eq!(missing("asm", &cases), Vec::<&str>::new(), "asm ops without a case");
    check("asm", &cases);
}

/// The ops of the `llvm` dialect are made by passes and printed in MLIR's own syntax (nothing parses them), so each is covered by the cases of the dialect
/// that makes it.
const MADE_BY_PASSES: &[(&str, &str)] = &[
    ("llvm.inline_asm", "asm.block (`asm_ops_lower`)"),
    ("llvm.extractvalue", "struct.extract (`aggregate_ops_lower`)"),
    ("llvm.insertvalue", "struct.make and struct.insert (`aggregate_ops_lower`)"),
    ("llvm.mlir.undef", "struct.make (`aggregate_ops_lower`)"),
    ("llvm.intr.assume", "the `assume` pass's ops (`memref.assume_alignment`, `memref_ops_lower`)"),
    ("llvm.unreachable", "cf.panic (`control_flow_func_and_ub_ops_lower`)"),
];

/// The dialects of the IR, each op of each: a case, or a reason it has none.
#[test]
fn every_op_has_a_case() {
    let mut cases: Vec<(String, String)> = Vec::new();
    cases.extend(arith_cases());
    cases.extend(math_cases());
    cases.extend(control_cases());
    cases.extend(llvm_memory_cases());
    cases.extend(scf_cases());
    cases.extend(aggregate_cases());
    cases.extend(vector_cases());
    cases.extend(memref_cases());
    cases.extend(tensor_cases());
    cases.extend(affine_cases());
    cases.extend(compile_time_cases());
    cases.extend(dyn_cases());
    let asm_here = cfg!(target_arch = "aarch64");
    let mut without: Vec<String> = Vec::new();
    for d in dark_lang_dil::parser::ir::dialect::builtins() {
        for op in d.valid_ops() {
            let covered = cases.iter().any(|(c, _)| c == op)
                || NOT_LOWERED.iter().any(|(o, _)| o == op)
                || MADE_BY_PASSES.iter().any(|(o, _)| o == op)
                || matches!(*op, "affine.map" | "affine.set")
                // a complex number is two floats in the VM; the JIT has no complex type yet
                || d.name() == "complex"
                // linalg is lowered to loops by the VM's lowering; its ops are tested there
                || d.name() == "linalg"
                // `coro-split` turns every coroutine into a state machine before a backend sees it: no `coro` op is left to lower
                || d.name() == "coro"
                // the `llvm` dialect is MLIR's own: its ops cross as they are, and `dialect_tests` runs the ones with a meaning here against the VM
                || d.name() == "llvm"
                // the dialects that are tables of generic ops: they cross to MLIR as they are, and the table dialect's own tests cover them
                || dark_lang_dil::parser::dialects::tables::all().iter().any(|t| dark_lang_dil::parser::ir::dialect::dialect::IrDialect::name(t) == d.name())
                // `gen` ops are what a generic body does to a parameter: they cross to MLIR's own `gen` dialect (`shim/gen`), whose tests are
                // `gen_dialect`'s, and specialization rewrites them to `arith`; a `gen.trait` is a bound, which MLIR has no use for
                || d.name() == "gen"
                // `rewrite.rule` and `rewrite.fact` are compile-time metadata consumed by `hl-egraph`
                // and erased cleanly by `RewriteDialect::mlir_convert` (tested in `tests::phase3_*`).
                || d.name() == "rewrite"
                // the assembly ops are tested for the architecture this runs on
                || (d.name() == "asm" && asm_here)
                || (d.name() == "asm" && !asm_here);
            if !covered {
                without.push((*op).to_owned());
            }
        }
    }
    assert_eq!(without, Vec::<String>::new(), "ops that no table covers");
}

// MARK: values

/// The ops that were given an MLIR form (or a pass) for these tests, run natively and in the VM: the same value.
#[test]
fn the_ops_lowered_for_mlir_agree_with_the_vm() {
    use crate::tier::{Policy, Tiering};
    use dark_lang_common::runtime::Runtime;
    use dark_lang_dil::vm::{Value, Vm};
    use std::sync::Arc;
    let source = "\
        func.func @t_switch(%x: i32) -> i32 {\n cf.switch %x : i32, [default: ^d, 1: ^a, 2: ^b]\n^a:\n %r = arith.constant 10 : i32\n func.return %r : i32\n^b:\n %s = arith.constant 20 : i32\n func.return %s : i32\n^d:\n %z = arith.constant 0 : i32\n func.return %z : i32\n}\n\
        func.func @t_scaleb(%a: f64, %e: i32) -> f64 {\n %r = arith.scaleb %a, %e : f64, i32\n func.return %r : f64\n}\n\
        func.func @t_bswap(%a: i32) -> i32 {\n %r = math.bswap %a : i32\n func.return %r : i32\n}\n\
        func.func @t_isinf(%a: f64) -> i1 {\n %r = math.isinf %a : f64\n func.return %r : i1\n}\n\
        func.func @t_isnormal(%a: f64) -> i1 {\n %r = math.isnormal %a : f64\n func.return %r : i1\n}\n\
        func.func @t_ipowi(%a: i64, %b: i64) -> i64 {\n %r = math.ipowi %a, %b : i64\n func.return %r : i64\n}\n\
        func.func @t_cbrt(%a: f64) -> f64 {\n %r = math.cbrt %a : f64\n func.return %r : f64\n}\n\
        func.func @t_acosh(%a: f64) -> f64 {\n %r = math.acosh %a : f64\n func.return %r : f64\n}\n\
        func.func @t_rmw(%v: i64) -> i64 {\n %n = arith.constant 8 : index\n %p = llvm.alloca %n x i8 : (index) -> !llvm.ptr\n %z = arith.constant 5 : i64\n llvm.store %z, %p : i64, !llvm.ptr\n %old = llvm.atomicrmw add %p, %v seq_cst : !llvm.ptr, i64\n %now = llvm.load %p : !llvm.ptr -> i64\n %r = arith.addi %old, %now : i64\n func.return %r : i64\n}\n\
        func.func @t_cas(%e: i64, %n: i64) -> i64 {\n %sz = arith.constant 8 : index\n %p = llvm.alloca %sz x i8 : (index) -> !llvm.ptr\n %z = arith.constant 5 : i64\n llvm.store %z, %p : i64, !llvm.ptr\n %old_cas = llvm.cmpxchg %p, %e, %n seq_cst seq_cst : !llvm.ptr, i64\n %old = llvm.extractvalue %old_cas[0] : !llvm.struct<(i64, i1)>\n %ok = llvm.extractvalue %old_cas[1] : !llvm.struct<(i64, i1)>\n %now = llvm.load %p : !llvm.ptr -> i64\n %r = arith.addi %old, %now : i64\n func.return %r : i64\n}\n\
        func.func @t_window(%i: index) -> i64 {\n %m = memref.alloca() : memref<8xi64>\n %zero = arith.constant 0 : i64\n affine.for %k = 0 to 8 {\n %kk = arith.index_cast %k : index to i64\n affine.store %kk, %m, #affine.map<(d0) -> (d0)>(%k) : memref<8xi64>\n }\n %s = memref.subview %m[2][4][1] : memref<8xi64> to memref<4xi64, strided<[1], offset: 2>>\n %v = memref.load %s[%i] : memref<4xi64, strided<[1], offset: 2>>\n func.return %v : i64\n}\n\
        func.func @t_addr(%i: index) -> i64 {\n %m = memref.alloca() : memref<8xi64>\n affine.for %k = 0 to 8 {\n %kk = arith.index_cast %k : index to i64\n affine.store %kk, %m, #affine.map<(d0) -> (d0)>(%k) : memref<8xi64>\n }\n %s = memref.subview %m[2][4][1] : memref<8xi64> to memref<4xi64, strided<[1], offset: 2>>\n %p_aligned = memref.extract_aligned_pointer_as_index %s : memref<4xi64, strided<[1], offset: 2>>\n %p = llvm.inttoptr %p_aligned : index to !llvm.ptr\n %q = llvm.getelementptr %p[%i] : (!llvm.ptr, index) -> !llvm.ptr, i64\n %v = llvm.load %q : !llvm.ptr -> i64\n func.return %v : i64\n}\n\
        func.func @t_array(%a: i64, %b: i64) -> i64 {\n %r = array.make %a, %b : array<2xi64>\n %s = array.insert %b into %r, 0 : array<2xi64>\n %x = array.extract %s, 0 : array<2xi64>\n %y = array.extract %s, 1 : array<2xi64>\n %d = struct.make %s, %x : struct<xs: array<2xi64>, first: i64>\n %e = struct.extract %d, xs : struct<xs: array<2xi64>, first: i64>\n %f = array.extract %e, 1 : array<2xi64>\n %z = arith.addi %x, %y : i64\n %w = arith.addi %z, %f : i64\n func.return %w : i64\n}\n\
        func.func @t_asum(%x: i64) -> i64 {\n %z = arith.constant 0 : i64\n %r = affine.for %i = 0 to 5 iter_args(%a = %z) -> (i64) {\n %k = arith.index_cast %i : index to i64\n %m = arith.muli %k, %x : i64\n %n = arith.addi %a, %m : i64\n affine.yield %n : i64\n }\n func.return %r : i64\n}\n\
        func.func @t_flip(%i: index, %j: index) -> f32 {\n %m = memref.alloca() : memref<2x3xf32>\n %c = arith.constant 7.5 : f32\n memref.store %c, %m[%i, %j] : memref<2x3xf32>\n %t = memref.transpose %m [1, 0] : memref<2x3xf32> to memref<3x2xf32, strided<[1, 3]>>\n %v = memref.load %t[%j, %i] : memref<3x2xf32, strided<[1, 3]>>\n func.return %v : f32\n}\n\
        func.func @t_collapsed(%i: index) -> f32 {\n %m = memref.alloca() : memref<2x3xf32>\n %c = arith.constant 4.5 : f32\n %one = arith.constant 1 : index\n %two = arith.constant 2 : index\n memref.store %c, %m[%one, %two] : memref<2x3xf32>\n %f = memref.collapse_shape %m [[0, 1]] : memref<2x3xf32> into memref<6xf32>\n %v = memref.load %f[%i] : memref<6xf32>\n func.return %v : f32\n}\n\
        func.func @t_dma(%i: index) -> f32 {\n %a = memref.alloca() : memref<8xf32>\n %b = memref.alloca() : memref<8xf32>\n %tag = memref.alloca() : memref<1xi32>\n %z = arith.constant 0 : index\n %zero = arith.constant 0.0 : f32\n affine.for %k = 0 to 8 {\n %kk = arith.index_cast %k : index to i64\n %f = arith.sitofp %kk : i64 to f32\n affine.store %f, %a, #affine.map<(d0) -> (d0)>(%k) : memref<8xf32>\n affine.store %zero, %b, #affine.map<(d0) -> (d0)>(%k) : memref<8xf32>\n }\n %two = arith.constant 2 : index\n %one = arith.constant 1 : index\n %three = arith.constant 3 : index\n memref.dma_start %a[%two], %b[%one], %three, %tag[%z] : memref<8xf32>, memref<8xf32>, memref<1xi32>\n memref.dma_wait %tag[%z], %three : memref<1xi32>\n %v = memref.load %b[%i] : memref<8xf32>\n func.return %v : f32\n}\n\
\
        func.func @t_matmul(%a: f32, %b: f32) -> f32 {\n %l = vector.from_elements %a, %b, %b, %a : vector<4xf32>\n %r = vector.from_elements %b, %a, %a, %b : vector<4xf32>\n %p = vector.matrix_multiply %l, %r {lhs_columns = 2 : i32, lhs_rows = 2 : i32, rhs_columns = 2 : i32} : (vector<4xf32>, vector<4xf32>) -> vector<4xf32>\n %i = arith.constant 2 : index\n %x = vector.extractelement %p[%i] : vector<4xf32>\n func.return %x : f32\n}\n\
        func.func @t_transposed(%a: f32, %b: f32) -> f32 {\n %m = vector.from_elements %a, %b, %a, %b, %b, %a : vector<6xf32>\n %t = vector.flat_transpose %m {columns = 3 : i32, rows = 2 : i32} : vector<6xf32> -> vector<6xf32>\n %i = arith.constant 4 : index\n %x = vector.extractelement %t[%i] : vector<6xf32>\n func.return %x : f32\n}\n\
        func.func @t_scan(%a: f32, %b: f32) -> f32 {\n %m = vector.from_elements %a, %b, %a, %b, %b, %a : vector<2x3xf32>\n %z = arith.constant 0.0 : f32\n %init = vector.splat %z : vector<2xf32>\n %r, %t = vector.scan <add>, %m, %init {inclusive = true, reduction_dim = 1} : vector<2x3xf32>, vector<2xf32>\n %x = vector.extract %r[1, 1] : f32 from vector<2x3xf32>\n %y = vector.extract %t[1] : f32 from vector<2xf32>\n %s = arith.addf %x, %y : f32\n func.return %s : f32\n}\n\
        func.func @t_mred(%a: f32, %b: f32) -> f32 {\n %m = vector.from_elements %a, %b, %a, %b, %b, %a : vector<2x3xf32>\n %z = arith.constant 0.0 : f32\n %acc = vector.splat %z : vector<3xf32>\n %r = vector.multi_reduction <add>, %m, %acc [0] : vector<2x3xf32> to vector<3xf32>\n %i = arith.constant 1 : index\n %x = vector.extractelement %r[%i] : vector<3xf32>\n func.return %x : f32\n}\n\
        func.func @t_strided(%a: f32, %b: f32) -> f32 {\n %v = vector.from_elements %a, %b, %a, %b : vector<4xf32>\n %s = vector.extract_strided_slice %v {offsets = [1], sizes = [2], strides = [1]} : vector<4xf32> to vector<2xf32>\n %z = vector.splat %a : vector<4xf32>\n %w = vector.insert_strided_slice %s, %z {offsets = [2], strides = [1]} : vector<2xf32> into vector<4xf32>\n %i = arith.constant 3 : index\n %x = vector.extractelement %w[%i] : vector<4xf32>\n func.return %x : f32\n}\n\
        func.func @t_maskload(%i: index) -> f32 {\n %m = memref.alloca() : memref<8xf32>\n affine.for %k = 0 to 8 {\n %kk = arith.index_cast %k : index to i64\n %f = arith.sitofp %kk : i64 to f32\n affine.store %f, %m, #affine.map<(d0) -> (d0)>(%k) : memref<8xf32>\n }\n %mask = vector.constant_mask [3] : vector<4xi1>\n %z = arith.constant -1.0 : f32\n %pass = vector.splat %z : vector<4xf32>\n %zero = arith.constant 2 : index\n %v = vector.maskedload %m[%zero], %mask, %pass : memref<8xf32>, vector<4xi1>, vector<4xf32> into vector<4xf32>\n %x = vector.extractelement %v[%i] : vector<4xf32>\n func.return %x : f32\n}\n\
        func.func @t_interleaved(%a: i64, %b: i64) -> i64 {\n %x = vector.from_elements %a, %b : vector<2xi64>\n %y = vector.from_elements %b, %a : vector<2xi64>\n %i = vector.interleave %x, %y : vector<2xi64> -> vector<4xi64>\n %e, %o = vector.deinterleave %i : vector<4xi64> -> vector<2xi64>\n %k = arith.constant 1 : index\n %r = vector.extractelement %o[%k] : vector<2xi64>\n func.return %r : i64\n}\n\
        func.func @t_sumpar(%n: index) -> f32 {\n %m = memref.alloca() : memref<8xf32>\n %z = arith.constant 0.0 : f32\n %one = arith.constant 1.0 : f32\n affine.for %k = 0 to 8 {\n affine.store %z, %m, #affine.map<(d0) -> (d0)>(%k) : memref<8xf32>\n }\n affine.parallel (%p) = (0) to (8) {\n affine.store %one, %m, #affine.map<(d0) -> (d0)>(%p) : memref<8xf32>\n }\n %c = arith.constant 3 : index\n %v = memref.load %m[%c] : memref<8xf32>\n func.return %v : f32\n}\n\
        func.func @t_from_as_ptr(%i: index) -> i64 {\n %n = arith.constant 4 : index\n %p = llvm.alloca %n x i64 : (index) -> !llvm.ptr\n %m = memref.from_ptr %p, %n : memref<?xi64>\n %c0 = arith.constant 0 : index\n %c1 = arith.constant 1 : index\n %c2 = arith.constant 2 : index\n %v0 = arith.constant 11 : i64\n %v1 = arith.constant 22 : i64\n %v2 = arith.constant 33 : i64\n memref.store %v0, %m[%c0] : memref<?xi64>\n memref.store %v1, %m[%c1] : memref<?xi64>\n memref.store %v2, %m[%c2] : memref<?xi64>\n %len = memref.dim %m, %c0 : memref<?xi64>\n %raw = memref.as_ptr %m : memref<?xi64>\n %q = llvm.getelementptr %raw[%i] : (!llvm.ptr, index) -> !llvm.ptr, i64\n %el = llvm.load %q : !llvm.ptr -> i64\n %len64 = arith.index_cast %len : index to i64\n %r = arith.addi %el, %len64 : i64\n func.return %r : i64\n}\n\
        func.func @t_slice_subview(%start: index, %i: index) -> i64 {\n %n = arith.constant 4 : index\n %p = llvm.alloca %n x i64 : (index) -> !llvm.ptr\n %m = memref.from_ptr %p, %n : memref<?xi64>\n %c0 = arith.constant 0 : index\n %c1 = arith.constant 1 : index\n %c2 = arith.constant 2 : index\n %c3 = arith.constant 3 : index\n %v0 = arith.constant 10 : i64\n %v1 = arith.constant 20 : i64\n %v2 = arith.constant 30 : i64\n %v3 = arith.constant 40 : i64\n memref.store %v0, %m[%c0] : memref<?xi64>\n memref.store %v1, %m[%c1] : memref<?xi64>\n memref.store %v2, %m[%c2] : memref<?xi64>\n memref.store %v3, %m[%c3] : memref<?xi64>\n %sub = memref.subview %m[%start][%c2][1] : memref<?xi64> to memref<?xi64>\n %v = memref.load %sub[%i] : memref<?xi64>\n func.return %v : i64\n}\n\
        func.func @t_view_bytes(%i: index) -> i64 {\n %n = arith.constant 2 : index\n %p = llvm.alloca %n x i64 : (index) -> !llvm.ptr\n %m = memref.from_ptr %p, %n : memref<?xi64>\n %c0 = arith.constant 0 : index\n %c1 = arith.constant 1 : index\n %c16 = arith.constant 16 : index\n %v0 = arith.constant 42 : i64\n %v1 = arith.constant 99 : i64\n memref.store %v0, %m[%c0] : memref<?xi64>\n memref.store %v1, %m[%c1] : memref<?xi64>\n %bytes = memref.view %m[%c0][%c16] : memref<?xi64> to memref<?xi8>\n %back = memref.view %bytes[%c0][%n] : memref<?xi8> to memref<?xi64>\n %out = memref.load %back[%i] : memref<?xi64>\n func.return %out : i64\n}\n\
        func.func @t_realloc_unchecked() -> i64 {\n %c2 = arith.constant 2 : index\n %c4 = arith.constant 4 : index\n %c0 = arith.constant 0 : index\n %c3 = arith.constant 3 : index\n %v0 = arith.constant 7 : i64\n %v3 = arith.constant 35 : i64\n %m = memref.alloc(%c2) : memref<?xi64>\n memref.store %v0, %m[%c0] : memref<?xi64>\n %r = memref.realloc %m(%c4) {unchecked} : memref<?xi64> to memref<?xi64>\n memref.store %v3, %r[%c3] : memref<?xi64>\n %a = memref.load %r[%c0] : memref<?xi64>\n %b = memref.load %r[%c3] : memref<?xi64>\n %sum = arith.addi %a, %b : i64\n memref.dealloc %r {unchecked} : memref<?xi64>\n func.return %sum : i64\n}";
    let only = std::env::var("ONLY").ok();
    let filtered;
    let source = match &only {
        Some(name) => {
            filtered = source
                .split("\nfunc.func ")
                .enumerate()
                .filter(|(i, f)| *i == 0 && f.contains(&format!("@t_{name}(")) || *i > 0 && f.starts_with(&format!("@t_{name}(")))
                .map(|(i, f)| if i == 0 { f.to_owned() } else { format!("func.func {f}") })
                .collect::<Vec<_>>()
                .join("\n");
            filtered.as_str()
        }
        None => source,
    };
    let runtime = Arc::new(Runtime::new());
    let vm = Vm::with_runtime(runtime.clone());
    vm.add_source(source).unwrap();
    let int = |n: i64| Value::Int(n);
    let float = |x: f64| Value::Float(x);
    let calls: Vec<(&str, Vec<Value>)> = vec![
        ("t_switch", vec![int(1)]),
        ("t_switch", vec![int(2)]),
        ("t_switch", vec![int(9)]),
        ("t_scaleb", vec![float(1.5), int(4)]),
        ("t_scaleb", vec![float(3.0), int(-2)]),
        ("t_bswap", vec![int(0x1234_5678)]),
        ("t_isinf", vec![float(f64::INFINITY)]),
        ("t_isinf", vec![float(1.0)]),
        ("t_isnormal", vec![float(1.0)]),
        ("t_isnormal", vec![float(0.0)]),
        ("t_ipowi", vec![int(3), int(5)]),
        ("t_cbrt", vec![float(27.0)]),
        ("t_acosh", vec![float(2.0)]),
        ("t_rmw", vec![int(37)]),
        ("t_cas", vec![int(5), int(99)]),
        ("t_cas", vec![int(6), int(99)]),
        ("t_window", vec![int(1)]),
        ("t_addr", vec![int(1)]),
        ("t_asum", vec![int(3)]),
        ("t_array", vec![int(4), int(9)]),
        ("t_flip", vec![int(1), int(2)]),
        ("t_collapsed", vec![int(5)]),
        ("t_sumpar", vec![int(8)]),
        ("t_dma", vec![int(1)]),
        ("t_dma", vec![int(3)]),
        ("t_dma", vec![int(5)]),
        ("t_matmul", vec![float(2.0), float(3.0)]),
        ("t_transposed", vec![float(2.0), float(3.0)]),
        ("t_scan", vec![float(2.0), float(3.0)]),
        ("t_mred", vec![float(2.0), float(3.0)]),
        ("t_strided", vec![float(2.0), float(3.0)]),
        ("t_maskload", vec![int(1)]),
        ("t_maskload", vec![int(3)]),
        ("t_interleaved", vec![int(4), int(9)]),
        ("t_from_as_ptr", vec![int(1)]),
        ("t_slice_subview", vec![int(1), int(1)]),
        ("t_view_bytes", vec![int(1)]),
        ("t_realloc_unchecked", vec![]),
    ];
    let calls: Vec<_> = calls
        .into_iter()
        .filter(|(f, _)| only.as_deref().is_none_or(|o| *f == format!("t_{o}")))
        .collect();
    let want: Vec<_> = calls
        .iter()
        .map(|(f, a)| vm.call(f, a))
        .collect();
    let tiering = Arc::new(
        Tiering::start(
            runtime,
            source,
            Policy {
                threshold: 1,
                level: 0,
                check: false,
            },
        )
        .unwrap(),
    );
    for (_, id) in tiering.functions().to_vec() {
        tiering.request(id);
    }
    tiering.wait_idle(std::time::Duration::from_secs(60));
    let hook = tiering.clone();
    vm.set_call_hook(move |id| hook.called(id));
    for (f, _) in &calls {
        assert!(
            crate::tier::is_native(vm.runtime(), vm.function_id(f).unwrap()),
            "{f} runs natively"
        );
    }
    for ((f, args), want) in calls.iter().zip(&want) {
        let got = vm.call(f, args);
        // (a float may differ in the last place: libm and the VM's rounding agree to within it)
        match (&got, want) {
            (Ok(Value::Float(a)), Ok(Value::Float(b))) => {
                assert!((a - b).abs() <= 1e-12 * b.abs().max(1.0), "{f}{args:?}: {a} against {b}")
            }
            _ => assert_eq!(&got, want, "{f}{args:?}"),
        }
    }
}



/// The same sources through the VM's own lowering: an op that neither the VM nor MLIR takes would be one to remove.
#[test]
fn every_case_is_accepted_by_the_vm_too() {
    use dark_lang_dil::vm::Vm;
    let mut cases: Vec<(String, String)> = Vec::new();
    cases.extend(arith_cases());
    cases.extend(math_cases());
    cases.extend(control_cases());
    cases.extend(llvm_memory_cases());
    cases.extend(scf_cases());
    cases.extend(aggregate_cases());
    cases.extend(vector_cases());
    cases.extend(memref_cases());
    cases.extend(tensor_cases());
    cases.extend(affine_cases());
    cases.extend(compile_time_cases());
    cases.extend(dyn_cases());
    cases.extend(not_lowered_sources());
    let failures: Vec<String> = cases
        .iter()
        .filter_map(|(op, source)| {
            let vm = Vm::new();
            vm.set_leak_report(false);
            // (a program declares what it calls from the runtime, as it does `malloc`)
            let declared = format!("func.func private @memcpy(!llvm.ptr, !llvm.ptr, index) -> !llvm.ptr\n{source}");
            vm.add_source(&declared).err().map(|why| {
                let why: String = why.lines().take(2).collect::<Vec<_>>().join(" | ");
                format!("{op}: {why}")
            })
        })
        .collect();
    assert!(failures.is_empty(), "the VM does not take:\n{}", failures.join("\n"));
}

/// Verifies `vector.swizzle` lowers cleanly through MLIR → LLVM dialect on every supported
/// architecture (hardware fast paths AND portable binary-mux fallback) and agrees with the VM.
#[test]
fn vector_swizzle_lowers_across_all_architectures() {
    use std::sync::Arc;
    use crate::tier::{Policy, Tiering};

    let src16 = "func.func @f(%t: vector<16xi8>, %i: vector<16xi8>) -> vector<16xi8> {\n  %r = vector.swizzle %t, %i : vector<16xi8>\n  func.return %r : vector<16xi8>\n}";
    let targets: &[(&str, Option<&str>)] = &[
        ("aarch64-apple-darwin", Some("llvm.aarch64.neon.tbl1.v16i8")),
        ("aarch64_be-unknown-linux-gnu", Some("llvm.aarch64.neon.tbl1.v16i8")),
        ("aarch64-unknown-none:generic,-neon", None),
        ("x86_64-unknown-linux-gnu:generic,+ssse3", Some("llvm.x86.ssse3.pshuf.b.128")),
        ("x86_64-unknown-linux-gnu:generic,+avx2", Some("llvm.x86.ssse3.pshuf.b.128")),
        ("x86_64-unknown-linux-gnu", None),
        ("wasm64-unknown-unknown:generic,+simd128", Some("llvm.wasm.swizzle")),
        ("wasm64-unknown-unknown:generic,-simd128", None),
        ("riscv64-unknown-linux-gnu:generic,+v", Some("llvm.riscv.vrgather.vv.nxv16i8.i64")),
        ("riscv64-unknown-linux-gnu", None),
        ("powerpc64le-unknown-linux-gnu:generic,+altivec", Some("llvm.ppc.altivec.vperm")),
        ("powerpc64-unknown-linux-gnu:generic,+altivec", Some("llvm.ppc.altivec.vperm")),
        ("s390x-unknown-linux-gnu:generic,+vector", Some("llvm.s390.vperm")),
        ("loongarch64-unknown-linux-gnu:generic,+lsx", Some("llvm.loongarch.lsx.vshuf.b")),
        ("mips64-unknown-linux-gnuabi64", None),
        ("sparcv9-unknown-linux-gnu", None),
        ("nvptx64-nvidia-cuda", None),
    ];

    for (spec_str, want_intrin) in targets {
        let compiled = frontend::compile_for(src16, spec_str)
            .unwrap_or_else(|e| panic!("compile {spec_str}: {e}"));
        let mlir_ctx = jit::context();
        let mut mlir_mod = crate::build::build(&mlir_ctx, &compiled)
            .unwrap_or_else(|e| panic!("mlir build {spec_str}: {e}"));
        let before_lower = mlir_mod.as_operation().to_string();
        if let Some(intrin) = want_intrin {
            assert!(
                before_lower.contains(intrin),
                "{spec_str}: expected `{intrin}` in MLIR:\n{before_lower}"
            );
        } else {
            assert!(
                !before_lower.contains("llvm.call_intrinsic"),
                "{spec_str}: expected portable lowering without target intrinsic:\n{before_lower}"
            );
        }
        jit::lower(&mlir_ctx, &mut mlir_mod)
            .unwrap_or_else(|e| panic!("mlir lower {spec_str}: {e}"));
    }

    // Verify portable binary-mux lowering runs natively on host JIT and matches the DIL VM
    // across in-bounds AND out-of-bounds indices (including `16..=127` and `128..=255`).
    let runtime_src = "
func.func @test_swizzle_v8() -> i64 {
  %c10 = arith.constant 10 : i8
  %c20 = arith.constant 20 : i8
  %c30 = arith.constant 30 : i8
  %c40 = arith.constant 40 : i8
  %c50 = arith.constant 50 : i8
  %c60 = arith.constant 60 : i8
  %c70 = arith.constant 70 : i8
  %c80 = arith.constant 80 : i8
  %t = vector.from_elements %c10, %c20, %c30, %c40, %c50, %c60, %c70, %c80 : vector<8xi8>
  %i0 = arith.constant 7 : i8
  %i1 = arith.constant 0 : i8
  %i2 = arith.constant 3 : i8
  %i3 = arith.constant 8 : i8
  %i4 = arith.constant 17 : i8
  %i5 = arith.constant 255 : i8
  %i6 = arith.constant 5 : i8
  %i7 = arith.constant 1 : i8
  %idx = vector.from_elements %i0, %i1, %i2, %i3, %i4, %i5, %i6, %i7 : vector<8xi8>
  %r = vector.swizzle %t, %idx : vector<8xi8>
  %s = vector.reduction <add>, %r : vector<8xi8> into i8
  %out = arith.extui %s : i8 to i64
  func.return %out : i64
}
func.func @test_swizzle_v16() -> i64 {
  %c1 = arith.constant 1 : i8
  %c2 = arith.constant 2 : i8
  %c3 = arith.constant 3 : i8
  %c4 = arith.constant 4 : i8
  %c5 = arith.constant 5 : i8
  %c6 = arith.constant 6 : i8
  %c7 = arith.constant 7 : i8
  %c8 = arith.constant 8 : i8
  %c9 = arith.constant 9 : i8
  %c10 = arith.constant 10 : i8
  %c11 = arith.constant 11 : i8
  %c12 = arith.constant 12 : i8
  %c13 = arith.constant 13 : i8
  %c14 = arith.constant 14 : i8
  %c15 = arith.constant 15 : i8
  %c16 = arith.constant 16 : i8
  %t = vector.from_elements %c1, %c2, %c3, %c4, %c5, %c6, %c7, %c8, %c9, %c10, %c11, %c12, %c13, %c14, %c15, %c16 : vector<16xi8>
  %z = arith.constant 0 : i8
  %oob1 = arith.constant 16 : i8
  %oob2 = arith.constant 127 : i8
  %oob3 = arith.constant 200 : i8
  %idx = vector.from_elements %c15, %z, %c3, %oob1, %oob2, %oob3, %c7, %c1, %z, %z, %z, %z, %z, %z, %z, %z : vector<16xi8>
  %r = vector.swizzle %t, %idx : vector<16xi8>
  %s = vector.reduction <add>, %r : vector<16xi8> into i8
  %out = arith.extui %s : i8 to i64
  func.return %out : i64
}";
    use dark_lang_dil::vm::{Value, Vm};
    let vm = Vm::new();
    vm.set_leak_report(false);
    vm.add_source(runtime_src).unwrap();
    let vm_v8 = vm.call("test_swizzle_v8", &[]).unwrap();
    let vm_v16 = vm.call("test_swizzle_v16", &[]).unwrap();
    assert_eq!(vm_v8, Value::Int(80 + 10 + 40 + 0 + 0 + 0 + 60 + 20));
    assert_eq!(vm_v16, Value::Int(16 + 1 + 4 + 0 + 0 + 0 + 8 + 2 + 8));

    let tiering = Arc::new(
        Tiering::start(
            vm.runtime().clone(),
            runtime_src,
            Policy {
                threshold: 1,
                level: 2,
                check: false,
            },
        )
        .unwrap(),
    );
    for (_, id) in tiering.functions().to_vec() {
        tiering.request(id);
    }
    tiering.wait_idle(std::time::Duration::from_secs(30));
    let hook = tiering.clone();
    vm.set_call_hook(move |id| hook.called(id));
    assert_eq!(vm.call("test_swizzle_v8", &[]).unwrap(), vm_v8);
    assert_eq!(vm.call("test_swizzle_v16", &[]).unwrap(), vm_v16);
}
