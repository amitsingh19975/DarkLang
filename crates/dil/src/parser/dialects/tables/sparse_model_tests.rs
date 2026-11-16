//! The storage `sparse_tensor` makes at run time, against the model in Rust ([`Storage`]).

use crate::{
    parser::dialects::tables::sparse_storage::{Encoding, Storage},
    vm::{Value, Vm},
};

/// A matrix of small integers, about 40% of them not zero, from a seed.
fn dense(seed: u64, count: usize) -> Vec<f64> {
    let mut x = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
    (0..count)
        .map(|_| {
            x = x.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let r = (x >> 33) % 10;
            if r < 4 { (r + 1) as f64 } else { 0.0 }
        })
        .collect()
}

fn list(values: &[f64]) -> String {
    values.iter().map(|v| format!("{v:.1}")).collect::<Vec<_>>().join(", ")
}

fn shape(dims: &[i64], elem: &str) -> String {
    format!("{}x{elem}", dims.iter().map(|d| d.to_string()).collect::<Vec<_>>().join("x"))
}

/// The weighted sum of an array and its length: what the probes return.
fn checksum(values: &[f64]) -> f64 {
    values.iter().enumerate().map(|(i, v)| v * (i + 1) as f64).sum::<f64>() + values.len() as f64 * 1_000_000.0
}

const SUMS: &str = "func.func @sumi(%m: memref<?xindex>) -> f64 {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %n = memref.dim %m, %c0 : memref<?xindex>
  %z = arith.constant 0.0 : f64
  %r = scf.for %i = %c0 to %n step %c1 iter_args(%a = %z) -> (f64) {
    %x = memref.load %m[%i] : memref<?xindex>
    %xi = arith.index_cast %x : index to i64
    %xf = arith.sitofp %xi : i64 to f64
    %j = arith.addi %i, %c1 : index
    %ji = arith.index_cast %j : index to i64
    %jf = arith.sitofp %ji : i64 to f64
    %w = arith.mulf %xf, %jf : f64
    %b = arith.addf %a, %w : f64
    scf.yield %b : f64
  }
  %ni = arith.index_cast %n : index to i64
  %nf = arith.sitofp %ni : i64 to f64
  %h = arith.constant 1000000.0 : f64
  %t = arith.mulf %nf, %h : f64
  %o = arith.addf %r, %t : f64
  func.return %o : f64
}
func.func @sumf(%m: memref<?xf64>) -> f64 {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %n = memref.dim %m, %c0 : memref<?xf64>
  %z = arith.constant 0.0 : f64
  %r = scf.for %i = %c0 to %n step %c1 iter_args(%a = %z) -> (f64) {
    %x = memref.load %m[%i] : memref<?xf64>
    %j = arith.addi %i, %c1 : index
    %ji = arith.index_cast %j : index to i64
    %jf = arith.sitofp %ji : i64 to f64
    %w = arith.mulf %x, %jf : f64
    %b = arith.addf %a, %w : f64
    scf.yield %b : f64
  }
  %ni = arith.index_cast %n : index to i64
  %nf = arith.sitofp %ni : i64 to f64
  %h = arith.constant 1000000.0 : f64
  %t = arith.mulf %nf, %h : f64
  %o = arith.addf %r, %t : f64
  func.return %o : f64
}
";

/// A program with the tensor made from a dense constant through a call (so its contents are not known where the op is), and one probe function for each
/// array of the storage, for `foreach`, and for the number of entries. Returns the source and what each probe should give.
fn program(enc_text: &str, dims: &[i64], seed: u64) -> (String, Vec<(String, f64)>) {
    let enc = Encoding::parse(&format!("<{enc_text}>")).unwrap();
    let data = dense(seed, dims.iter().product::<i64>() as usize);
    let st = Storage::pack(&enc, dims, &data, &0.0).unwrap();
    let ty = format!("tensor<{}, #E>", shape(dims, "f64"));
    let dty = format!("tensor<{}>", shape(dims, "f64"));
    let mut src = format!("#E = #sparse_tensor.encoding<{enc_text}>\n{SUMS}");
    src += &format!("func.func @mk(%d: {dty}) -> {ty} {{\n %s = sparse_tensor.convert %d : {dty} to {ty}\n func.return %s : {ty}\n}}\n");
    let mut probes: Vec<(String, f64)> = Vec::new();
    let mut add = |src: &mut String, name: &str, body: &str, want: f64| {
        *src += &format!("func.func @{name}() -> f64 {{\n %d = arith.constant dense<[{}]> : {dty}\n %s = func.call @mk(%d) : ({dty}) -> {ty}\n{body}\n}}\n", list(&data));
        probes.push((name.to_owned(), want));
    };
    add(&mut src, "vals", &format!(" %v = sparse_tensor.values %s : {ty} to memref<?xf64>\n %r = func.call @sumf(%v) : (memref<?xf64>) -> f64\n func.return %r : f64"), checksum(&st.values));
    for (l, lvl) in enc.levels.iter().enumerate() {
        if lvl.has_positions() {
            let want = checksum(&st.positions[l].iter().map(|&n| n as f64).collect::<Vec<_>>());
            add(&mut src, &format!("pos{l}"), &format!(" %v = sparse_tensor.positions %s level = {l} : {ty} to memref<?xindex>\n %r = func.call @sumi(%v) : (memref<?xindex>) -> f64\n func.return %r : f64"), want);
        }
        if lvl.has_coordinates() {
            let want = checksum(&st.coordinates[l].iter().map(|&n| n as f64).collect::<Vec<_>>());
            add(&mut src, &format!("crd{l}"), &format!(" %v = sparse_tensor.coordinates %s level = {l} : {ty} to memref<?xindex>\n %r = func.call @sumi(%v) : (memref<?xindex>) -> f64\n func.return %r : f64"), want);
        }
    }
    add(&mut src, "entries", &format!(" %n = sparse_tensor.number_of_entries %s : {ty}\n %i = arith.index_cast %n : index to i64\n %r = arith.sitofp %i : i64 to f64\n func.return %r : f64"), st.entries() as f64);
    // foreach: the sum of value * (1 + a number made from the coordinates)
    let rank = dims.len();
    let args: String = (0..rank).map(|d| format!("%i{d}: index, ")).collect();
    let mut weight = String::from("%w0 = arith.constant 0 : index\n");
    for d in 0..rank {
        weight += &format!("  %m{d} = arith.muli %w{d}, %c7 : index\n  %w{} = arith.addi %m{d}, %i{d} : index\n", d + 1);
    }
    let body = format!(
        " %z = arith.constant 0.0 : f64\n %sum = sparse_tensor.foreach in %s init(%z) : {ty}, f64 -> f64 do {{\n ^bb0({args}%x: f64, %acc: f64):\n  %c7 = arith.constant 7 : index\n  %c1 = arith.constant 1 : index\n  {weight}  %w = arith.addi %w{rank}, %c1 : index\n  %wi = arith.index_cast %w : index to i64\n  %wf = arith.sitofp %wi : i64 to f64\n  %p = arith.mulf %x, %wf : f64\n  %n = arith.addf %acc, %p : f64\n  sparse_tensor.yield %n : f64\n }}\n func.return %sum : f64"
    );
    let want: f64 = st
        .each_in_dimensions()
        .unwrap()
        .iter()
        .map(|(c, v)| {
            let w = c.iter().fold(0i64, |a, &x| a * 7 + x) + 1;
            v * w as f64
        })
        .sum();
    add(&mut src, "each", &body, want);
    (src, probes)
}

fn check(enc_text: &str, dims: &[i64], seed: u64) {
    let (src, probes) = program(enc_text, dims, seed);
    let vm = Vm::new();
    if let Err(e) = vm.add_source(&src) {
        panic!("{enc_text}: {e}\n{src}");
    }
    for (name, want) in probes {
        let got = vm.call(&name, &[]);
        assert_eq!(got, Ok(Value::Float(want)), "{enc_text} {dims:?} seed {seed}: {name}");
    }
}

const FORMATS_2D: &[&str] = &[
    "{ map = (d0, d1) -> (d0 : dense, d1 : compressed) }",
    "{ map = (d0, d1) -> (d1 : dense, d0 : compressed) }",
    "{ map = (d0, d1) -> (d0 : compressed, d1 : compressed) }",
    "{ map = (d0, d1) -> (d0 : dense, d1 : dense) }",
    "{ map = (d0, d1) -> (d0 : compressed, d1 : dense) }",
    "{ map = (d0, d1) -> (d0 : dense, d1 : loose_compressed) }",
    "{ map = (d0, d1) -> (d0 : compressed(nonunique), d1 : singleton) }",
    "{ map = (d0, d1) -> (d0 : compressed(nonunique), d1 : singleton(soa)) }",
    "{ map = (d0, d1) -> (d1 : compressed(nonunique), d0 : singleton) }",
    "{ map = (d0, d1) -> (d0 floordiv 2 : dense, d1 floordiv 2 : compressed, d0 mod 2 : dense, d1 mod 2 : dense) }",
];

#[test]
fn the_storage_made_at_run_time_is_the_models_for_every_2d_format() {
    for (i, enc) in FORMATS_2D.iter().enumerate() {
        for (dims, seed) in [([4i64, 4], 1u64), ([3, 5], 2), ([1, 6], 3), ([5, 1], 4)] {
            check(enc, &dims, seed + i as u64 * 10);
        }
    }
}

#[test]
fn the_storage_made_at_run_time_is_the_models_for_3d_formats() {
    for enc in [
        "{ map = (d0, d1, d2) -> (d0 : compressed, d1 : compressed, d2 : compressed) }",
        "{ map = (d0, d1, d2) -> (d0 : dense, d1 : compressed, d2 : compressed) }",
        "{ map = (d0, d1, d2) -> (d0 : dense, d1 : dense, d2 : compressed) }",
        "{ map = (d0, d1, d2) -> (d2 : compressed, d0 : compressed, d1 : dense) }",
        "{ map = (d0, d1, d2) -> (d0 : compressed(nonunique), d1 : singleton(nonunique), d2 : singleton) }",
        "{ map = (d0, d1, d2) -> (d0 : dense, d1 : compressed(nonunique), d2 : singleton) }",
    ] {
        check(enc, &[2, 3, 4], 7);
        check(enc, &[3, 2, 2], 8);
    }
}
