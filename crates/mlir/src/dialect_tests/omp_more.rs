//! More `omp` and `acc` programs of `dialect_tests`: cancellation, scans, iterators, the loop transformations, bounds, compute regions, the reduction ops, `acc.loop` tiles.

const PRELUDE: &str = "  %acc = memref.alloca() : memref<i32>
  %z = arith.constant 0 : i32
  %one = arith.constant 1 : i32
  %seven = arith.constant 7 : i32
  %ten = arith.constant 10 : i32
  memref.store %z, %acc[] : memref<i32>
";

/// `acc = acc * 7 + v`
fn step(v: &str) -> String {
    let name = v.trim_start_matches('%');
    format!("    %o_{name} = memref.load %acc[] : memref<i32>\n    %m_{name} = arith.muli %o_{name}, %seven : i32\n    %n_{name} = arith.addi %m_{name}, {v} : i32\n    memref.store %n_{name}, %acc[] : memref<i32>\n")
}

fn program(name: &str, body: &str) -> String {
    format!("func.func @{name}() -> i32 {{\n{PRELUDE}{body}\n  %r = memref.load %acc[] : memref<i32>\n  func.return %r : i32\n}}")
}

/// [`order_loop`] with the loop's own variables and bounds `index`.
fn index_loop(name: &str, clauses: &str) -> String {
    format!(
        "func.func @{name}() -> i32 {{
  %acc = memref.alloca() : memref<i32>
  %z = arith.constant 0 : index
  %one = arith.constant 1 : index
  %two = arith.constant 2 : index
  %three = arith.constant 3 : index
  %four = arith.constant 4 : index
  %seven = arith.constant 7 : i32
  %ten = arith.constant 10 : i32
  %zi = arith.constant 0 : i32
  memref.store %zi, %acc[] : memref<i32>
  acc.parallel {{
    acc.loop {clauses} control(%i : index, %j : index) = (%z, %z : index, index) to (%four, %three : index, index) step (%one, %one : index, index) {{
      %ii = arith.index_cast %i : index to i32
      %jj = arith.index_cast %j : index to i32
      %a = arith.muli %ii, %ten : i32
      %v = arith.addi %a, %jj : i32
      %o = memref.load %acc[] : memref<i32>
      %m = arith.muli %o, %seven : i32
      %n = arith.addi %m, %v : i32
      memref.store %n, %acc[] : memref<i32>
      acc.yield
    }}
    acc.yield
  }}
  %r = memref.load %acc[] : memref<i32>
  func.return %r : i32
}}"
    )
}

fn order_loop(name: &str, clauses: &str) -> String {
    format!(
        "func.func @{name}() -> i32 {{
  %acc = memref.alloca() : memref<i32>
  %z = arith.constant 0 : i32
  %one = arith.constant 1 : i32
  %two = arith.constant 2 : i32
  %three = arith.constant 3 : i32
  %four = arith.constant 4 : i32
  %seven = arith.constant 7 : i32
  %ten = arith.constant 10 : i32
  memref.store %z, %acc[] : memref<i32>
  acc.parallel {{
    acc.loop {clauses} control(%i : i32, %j : i32) = (%z, %z : i32, i32) to (%four, %three : i32, i32) step (%one, %one : i32, i32) {{
      %a = arith.muli %i, %ten : i32
      %v = arith.addi %a, %j : i32
      %o = memref.load %acc[] : memref<i32>
      %m = arith.muli %o, %seven : i32
      %n = arith.addi %m, %v : i32
      memref.store %n, %acc[] : memref<i32>
      acc.yield
    }}
    acc.yield
  }}
  %r = memref.load %acc[] : memref<i32>
  func.return %r : i32
}}"
    )
}

pub(super) fn programs() -> Vec<(&'static str, String)> {
    let plus = "omp.declare_reduction @tp_plus : i32 init {
^bb0(%arg: i32):
  %c = arith.constant 0 : i32
  omp.yield(%c : i32)
} combiner {
^bb0(%a: i32, %b: i32):
  %s = arith.addi %a, %b : i32
  omp.yield(%s : i32)
}
";
    vec![
        (
            "omp unroll",
            program(
                "t_omp_unroll",
                &format!(
                    "  %t1 = arith.constant 4 : i32
  %t2 = arith.constant 3 : i32
  %two = arith.constant 2 : i32
  %outer = omp.new_cli : !omp.cli
  %inner = omp.new_cli : !omp.cli
  omp.canonical_loop(%outer) %iv : i32 in range(%t1) {{
    omp.canonical_loop(%inner) %jv : i32 in range(%t2) {{
      %a = arith.muli %iv, %ten : i32
      %v = arith.addi %a, %jv : i32
{}      omp.terminator
    }}
    omp.terminator
  }}
  omp.unroll_partial(%inner) {{unroll_factor = 2 : i64}}",
                    step("%v")
                ),
            ),
        ),
        (
            "omp reverse",
            program(
                "t_omp_reverse",
                &format!(
                    "  %tc = arith.constant 5 : i32
  %a = omp.new_cli : !omp.cli
  %g = omp.new_cli : !omp.cli
  omp.canonical_loop(%a) %iv : i32 in range(%tc) {{
{}    omp.terminator
  }}
  omp.reverse (%g) <- (%a)",
                    step("%iv")
                ),
            ),
        ),
        (
            "omp fuse",
            program(
                "t_omp_fuse",
                &format!(
                    "  %tc = arith.constant 5 : i32
  %t2 = arith.constant 3 : i32
  %hundred = arith.constant 100 : i32
  %f1 = omp.new_cli : !omp.cli
  %f2 = omp.new_cli : !omp.cli
  %fg = omp.new_cli : !omp.cli
  omp.canonical_loop(%f1) %p : i32 in range(%t2) {{
{}    omp.terminator
  }}
  omp.canonical_loop(%f2) %q : i32 in range(%tc) {{
    %w = arith.addi %q, %hundred : i32
{}    omp.terminator
  }}
  omp.fuse (%fg) <- (%f1, %f2)",
                    step("%p"),
                    step("%w")
                ),
            ),
        ),
        (
            "omp iterator + ordered + interop",
            program(
                "t_omp_iterator",
                &format!(
                    "  %lb = arith.constant 0 : i32
  %ub = arith.constant 7 : i32
  %st = arith.constant 2 : i32
  %dev = arith.constant 0 : i32
  %h = memref.alloca() : memref<i32>
  %it = omp.iterator(%i: i32) = (%lb to %ub step %st) {{
    %o = memref.load %acc[] : memref<i32>
    %n = arith.addi %o, %i : i32
    memref.store %n, %acc[] : memref<i32>
    omp.yield(%i : i32)
  }} -> !omp.iterated<i32>
  %c = arith.index_cast %it : index to i32
  %tc = arith.constant 4 : i32
  omp.canonical_loop %iv : i32 in range(%tc) {{
    omp.ordered depend_type(source)
    omp.ordered depend_type(sink) depend_vec(%iv : i32) num_loops(1)
    omp.ordered.region {{
{}      omp.terminator
    }}
    omp.terminator
  }}
  omp.interop.init %h : memref<i32> interop_types(target) device(%dev : i32)
  omp.interop.use %h : memref<i32>
  omp.interop.destroy %h : memref<i32>
  %fin = memref.load %acc[] : memref<i32>
  %r2 = arith.addi %fin, %c : i32
  memref.store %r2, %acc[] : memref<i32>",
                    step("%iv")
                ),
            ),
        ),
        (
            "omp cancel",
            program(
                "t_omp_cancel",
                &format!(
                    "  %yes = arith.constant true
  %tc = arith.constant 6 : i32
  %three = arith.constant 3 : i32
  omp.parallel {{
    omp.wsloop {{
      omp.loop_nest (%i) : i32 = (%z) to (%tc) step (%one) {{
{}        %hit = arith.cmpi eq, %i, %three : i32
        omp.cancel cancellation_construct_type(loop) if(%hit)
{}        omp.yield
      }}
    }}
    omp.terminator
  }}
  omp.parallel {{
    omp.sections {{
      omp.section {{
{}        omp.cancellation_point cancellation_construct_type(sections)
        omp.cancel cancellation_construct_type(sections) if(%yes)
{}        omp.terminator
      }}
      omp.section {{
{}        omp.terminator
      }}
      omp.terminator
    }}
    omp.terminator
  }}
  omp.parallel {{
    omp.single {{
{}      omp.cancel cancellation_construct_type(parallel) if(%yes)
{}      omp.terminator
    }}
{}    omp.terminator
  }}",
                    step("%i"),
                    step("%ten"),
                    step("%one"),
                    step("%ten"),
                    step("%seven"),
                    step("%one"),
                    step("%ten"),
                    step("%seven")
                ),
            ),
        ),
        (
            "omp scan",
            format!(
                "{plus}func.func @t_omp_scan() -> i32 {{
  %s = memref.alloca() : memref<i32>
  %out = memref.alloca() : memref<5xi32>
  %z = arith.constant 0 : i32
  %one = arith.constant 1 : i32
  %five = arith.constant 5 : i32
  memref.store %z, %s[] : memref<i32>
  omp.parallel {{
    omp.wsloop reduction(mod: inscan, @tp_plus %s -> %x : memref<i32>) {{
      omp.loop_nest (%i) : i32 = (%z) to (%five) step (%one) {{
        %a = arith.addi %i, %one : i32
        %x2 = memref.load %x[] : memref<i32>
        %x3 = arith.addi %x2, %a : i32
        memref.store %x3, %x[] : memref<i32>
        omp.scan inclusive(%x : memref<i32>)
        %x1 = memref.load %x[] : memref<i32>
        %ix = arith.index_cast %i : i32 to index
        memref.store %x1, %out[%ix] : memref<5xi32>
        omp.yield
      }}
    }}
    omp.terminator
  }}
  %c3 = arith.constant 3 : index
  %o3 = memref.load %out[%c3] : memref<5xi32>
  %fin = memref.load %s[] : memref<i32>
  %k = arith.constant 100 : i32
  %f = arith.muli %fin, %k : i32
  %r = arith.addi %o3, %f : i32
  func.return %r : i32
}}"
            ),
        ),
        (
            "acc bounds",
            "func.func @t_acc_bounds() -> i32 {
  %lb = arith.constant 2 : index
  %ub = arith.constant 9 : index
  %st = arith.constant 3 : index
  %ext = arith.constant 5 : index
  %b = acc.bounds lowerbound(%lb : index) upperbound(%ub : index) stride(%st : index) -> !acc.data_bounds_ty
  %c = acc.bounds extent(%ext : index) -> !acc.data_bounds_ty
  %e = acc.get_extent %b : (!acc.data_bounds_ty) -> index
  %l = acc.get_lowerbound %b : (!acc.data_bounds_ty) -> index
  %u = acc.get_upperbound %c : (!acc.data_bounds_ty) -> index
  %s = acc.get_stride %b : (!acc.data_bounds_ty) -> index
  %k1 = arith.constant 1000 : index
  %k2 = arith.constant 100 : index
  %k3 = arith.constant 10 : index
  %p1 = arith.muli %e, %k1 : index
  %p2 = arith.muli %l, %k2 : index
  %p3 = arith.muli %u, %k3 : index
  %q1 = arith.addi %p1, %p2 : index
  %q2 = arith.addi %q1, %p3 : index
  %q3 = arith.addi %q2, %s : index
  %r = arith.index_cast %q3 : index to i32
  func.return %r : i32
}"
            .to_owned(),
        ),
        (
            "acc compute_region + shared memory + privatize",
            "func.func @t_acc_device() -> i32 {
  %c4 = arith.constant 4 : index
  %m = memref.alloca() : memref<i32>
  %w0 = acc.par_width %c4 par_dim(#acc.par_dim<thread_x>)
  %w1 = acc.par_width par_dim(#acc.par_dim<block_x>)
  %v = acc.compute_region launch(%a0 = %w0, %a1 = %w1) ins(%x = %m) : (memref<i32>) -> (i32) {
    %i0 = arith.index_cast %a0 : index to i32
    %i1 = arith.index_cast %a1 : index to i32
    %s = arith.addi %i0, %i1 : i32
    memref.store %s, %x[] : memref<i32>
    acc.yield %s : i32
  } <{origin = \"acc.parallel\"}>
  %o = memref.load %m[] : memref<i32>
  %sz = arith.constant 4 : index
  %c3 = arith.constant 3 : index
  %k = arith.constant 41 : i32
  %cache = acc.gpu_shared_memory(%sz) <{num_copies = 1 : i64, static_upper_bound_bytes = 16 : i64}> : (index) -> memref<?xi32>
  memref.store %k, %cache[%c3] : memref<?xi32>
  %cv = memref.load %cache[%c3] : memref<?xi32>
  %h = acc.privatize : () -> !acc.private_type<memref<i32>>
  %p = acc.private_local %h : (!acc.private_type<memref<i32>>) -> memref<i32>
  %kk = arith.constant 30 : i32
  memref.store %kk, %p[] : memref<i32>
  %pv = memref.load %p[] : memref<i32>
  %host = arith.constant 2 : i32
  %on = acc.on_device %host : i32 -> i1
  %onv = arith.extui %on : i1 to i32
  %t1 = arith.addi %o, %v : i32
  %t2 = arith.addi %t1, %cv : i32
  %t3 = arith.addi %t2, %pv : i32
  %t4 = arith.addi %t3, %onv : i32
  func.return %t4 : i32
}"
            .to_owned(),
        ),
        (
            "acc reduction ops",
            "func.func @t_acc_reduce_ops() -> i32 {
  %m = memref.alloca() : memref<i32>
  %arr = memref.alloca() : memref<3xi32>
  %part = memref.alloca() : memref<3xi32>
  %two = arith.constant 2 : i32
  %three = arith.constant 3 : i32
  %seven = arith.constant 7 : i32
  %c1 = arith.constant 1 : index
  %c2 = arith.constant 2 : index
  memref.store %two, %m[] : memref<i32>
  acc.reduction_accumulate %three to %m <mul> par_dims(#acc<par_dims[thread_x]>) : i32 -> memref<i32>
  acc.reduction_accumulate %seven to %m <add> : i32 -> memref<i32>
  %p = acc.reduction_init %m <add> : memref<i32> {
    %a = memref.alloca() : memref<i32>
    %c = arith.constant 100 : i32
    memref.store %c, %a[] : memref<i32>
    acc.yield %a : memref<i32>
  }
  %pv = memref.load %p[] : memref<i32>
  %ten = arith.constant 10 : i32
  %q = arith.addi %pv, %ten : i32
  memref.store %q, %p[] : memref<i32>
  acc.reduction_combine_region %p into %m : memref<i32> {
    %x = memref.load %p[] : memref<i32>
    %y = memref.load %m[] : memref<i32>
    %s = arith.addi %x, %y : i32
    memref.store %s, %m[] : memref<i32>
    acc.yield
  }
  linalg.fill ins(%two : i32) outs(%arr : memref<3xi32>)
  linalg.fill ins(%three : i32) outs(%part : memref<3xi32>)
  memref.store %seven, %part[%c1] : memref<3xi32>
  acc.reduction_combine %part into %arr <add> par_dims(#acc<par_dims[thread_x]>) : memref<3xi32>
  %a1 = memref.load %arr[%c1] : memref<3xi32>
  %a2 = memref.load %arr[%c2] : memref<3xi32>
  %mv = memref.load %m[] : memref<i32>
  %k = arith.constant 1000 : i32
  %h = arith.constant 100 : i32
  %x1 = arith.muli %mv, %k : i32
  %x2 = arith.muli %a1, %h : i32
  %x3 = arith.addi %x1, %x2 : i32
  %x4 = arith.addi %x3, %a2 : i32
  func.return %x4 : i32
}"
            .to_owned(),
        ),
        // (MLIR's tile makes an `affine.apply` of the loop variable, which it wants an `index`)
        ("acc.loop tile", index_loop("t_acc_tile", "tile(%two, %two : index, index)")),
        ("acc.loop gang worker vector", order_loop("t_acc_gang", "gang worker(%two : i32) vector(%four : i32)")),
    ]
}

/// What MLIR 22's own lowering does not do: `omp.tile`, `omp.stripe` and `omp.interchange` make an `affine.apply` of the loop variable, which wants an `index`, and
/// `omp.canonical_loop` has an integer one. (`acc.loop tile` lowers, with `index` controls.)
pub(super) fn upstream_gaps() -> Vec<(&'static str, String)> {
    vec![
        (
            "omp tile",
            program(
                "t_omp_tile",
                &format!(
                    "  %t1 = arith.constant 4 : i32
  %t2 = arith.constant 3 : i32
  %two = arith.constant 2 : i32
  %outer = omp.new_cli : !omp.cli
  %inner = omp.new_cli : !omp.cli
  %g0 = omp.new_cli : !omp.cli
  %g1 = omp.new_cli : !omp.cli
  %i0 = omp.new_cli : !omp.cli
  %i1 = omp.new_cli : !omp.cli
  omp.canonical_loop(%outer) %iv : i32 in range(%t1) {{
    omp.canonical_loop(%inner) %jv : i32 in range(%t2) {{
      %a = arith.muli %iv, %ten : i32
      %v = arith.addi %a, %jv : i32
{}      omp.terminator
    }}
    omp.terminator
  }}
  omp.tile (%g0, %g1, %i0, %i1) <- (%outer, %inner) sizes(%two, %two : i32, i32)",
                    step("%v")
                ),
            ),
        ),
        (
            "omp stripe",
            program(
                "t_omp_stripe",
                &format!(
                    "  %tc = arith.constant 5 : i32
  %three = arith.constant 3 : i32
  %s = omp.new_cli : !omp.cli
  %sg0 = omp.new_cli : !omp.cli
  %sg1 = omp.new_cli : !omp.cli
  omp.canonical_loop(%s) %sv : i32 in range(%tc) {{
{}    omp.terminator
  }}
  omp.stripe (%sg0, %sg1) <- (%s) sizes(%three : i32)",
                    step("%sv")
                ),
            ),
        ),
        (
            "omp interchange",
            program(
                "t_omp_interchange",
                &format!(
                    "  %t2 = arith.constant 3 : i32
  %outer = omp.new_cli : !omp.cli
  %inner = omp.new_cli : !omp.cli
  omp.canonical_loop(%outer) %ov : i32 in range(%t2) {{
    omp.canonical_loop(%inner) %nv : i32 in range(%t2) {{
      %x = arith.muli %ov, %ten : i32
      %y = arith.addi %x, %nv : i32
{}      omp.terminator
    }}
    omp.terminator
  }}
  omp.interchange <- (%outer, %inner) permutation(2, 1)",
                    step("%y")
                ),
            ),
        ),
    ]
}
