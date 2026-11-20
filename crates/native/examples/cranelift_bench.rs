//! How fast Cranelift makes an object file of the program `ir_vs_mlir` uses (functions of about 40 ops, a branch and a call), against `llc -O0` on the same program as LLVM IR text.
//!
//! ```text
//! cargo run --release -p dark-lang-native --example cranelift_bench -- 5000
//! ```

use std::time::{Duration, Instant};

use cranelift_codegen::{
    Context,
    ir::{AbiParam, InstBuilder, UserFuncName, types},
    isa::CallConv,
    settings::{self, Configurable},
};
use cranelift_frontend::{FunctionBuilder, FunctionBuilderContext};
use cranelift_module::{Linkage, Module};
use cranelift_object::{ObjectBuilder, ObjectModule};

const OPS: usize = 40;

fn make(functions: usize, level: &str, regalloc: &str) -> (Vec<u8>, Duration, Duration) {
    let mut flags = settings::builder();
    flags.set("opt_level", level).unwrap();
    flags.set("regalloc_algorithm", regalloc).unwrap();
    flags.set("is_pic", "true").unwrap();
    let isa = cranelift_codegen::isa::lookup(target_lexicon::Triple::host()).unwrap().finish(settings::Flags::new(flags)).unwrap();
    let mut module = ObjectModule::new(ObjectBuilder::new(isa, "bench", cranelift_module::default_libcall_names()).unwrap());
    let mut sig = module.make_signature();
    sig.call_conv = CallConv::AppleAarch64;
    for _ in 0..3 {
        sig.params.push(AbiParam::new(types::I32));
    }
    sig.returns.push(AbiParam::new(types::I32));
    let ids: Vec<_> = (0..functions).map(|k| module.declare_function(&format!("f{k}"), Linkage::Export, &sig).unwrap()).collect();
    let mut ctx = Context::new();
    let mut fb_ctx = FunctionBuilderContext::new();
    let (mut building, mut compiling) = (Duration::ZERO, Duration::ZERO);
    for k in 0..functions {
        let start = Instant::now();
        ctx.func = cranelift_codegen::ir::Function::with_name_signature(UserFuncName::user(0, k as u32), sig.clone());
        {
            let mut b = FunctionBuilder::new(&mut ctx.func, &mut fb_ctx);
            let entry = b.create_block();
            b.append_block_params_for_function_params(entry);
            let (x, y, join) = (b.create_block(), b.create_block(), b.create_block());
            b.append_block_param(join, types::I32);
            b.switch_to_block(entry);
            let (a, bb, c) = (b.block_params(entry)[0], b.block_params(entry)[1], b.block_params(entry)[2]);
            let seven = b.ins().iconst(types::I32, 7);
            let (mut last, mut other) = (a, bb);
            for i in 0..OPS / 2 {
                let v = match i % 6 {
                    0 => b.ins().iadd(last, other),
                    1 => b.ins().imul(last, other),
                    2 => b.ins().bxor(last, other),
                    3 => b.ins().isub(last, other),
                    4 => b.ins().band(last, other),
                    _ => b.ins().bor(last, other),
                };
                other = last;
                last = v;
            }
            b.ins().brif(c, x, &[], y, &[]);
            b.switch_to_block(x);
            let mut l = last;
            for _ in 0..OPS / 4 {
                l = b.ins().iadd(l, seven);
            }
            b.ins().jump(join, &[l.into()]);
            b.switch_to_block(y);
            let mut r = last;
            for _ in 0..OPS / 4 {
                r = b.ins().imul(r, seven);
            }
            b.ins().jump(join, &[r.into()]);
            b.switch_to_block(join);
            let joined = b.block_params(join)[0];
            if k > 0 {
                let callee = module.declare_func_in_func(ids[k - 1], b.func);
                let call = b.ins().call(callee, &[joined, joined, c]);
                let q = b.inst_results(call)[0];
                b.ins().return_(&[q]);
            } else {
                b.ins().return_(&[joined]);
            }
            b.seal_all_blocks();
            b.finalize(module.isa().frontend_config());
        }
        building += start.elapsed();
        let start = Instant::now();
        module.define_function(ids[k], &mut ctx).unwrap();
        compiling += start.elapsed();
        module.clear_context(&mut ctx);
    }
    let start = Instant::now();
    let bytes = module.finish().emit().unwrap();
    let emitting = start.elapsed();
    (bytes, building + compiling, emitting)
}

/// The same program as LLVM IR text.
fn llvm_ir(functions: usize) -> String {
    let mut out = String::from("target triple = \"arm64-apple-macosx\"\n");
    for k in 0..functions {
        out += &format!("define i32 @f{k}(i32 %a, i32 %b, i1 %c) {{\nentry:\n");
        let (mut last, mut other) = ("%a".to_owned(), "%b".to_owned());
        for i in 0..OPS / 2 {
            let name = ["add", "mul", "xor", "sub", "and", "or"][i % 6];
            out += &format!("  %t{i} = {name} i32 {last}, {other}\n");
            other = last;
            last = format!("%t{i}");
        }
        out += &format!("  br i1 %c, label %x, label %y\nx:\n");
        let mut l = last.clone();
        for i in 0..OPS / 4 {
            out += &format!("  %x{i} = add i32 {l}, 7\n");
            l = format!("%x{i}");
        }
        out += &format!("  br label %join\ny:\n");
        let mut r = last.clone();
        for i in 0..OPS / 4 {
            out += &format!("  %y{i} = mul i32 {r}, 7\n");
            r = format!("%y{i}");
        }
        out += &format!("  br label %join\njoin:\n  %j = phi i32 [ {l}, %x ], [ {r}, %y ]\n");
        if k > 0 {
            out += &format!("  %q = call i32 @f{}(i32 %j, i32 %j, i1 %c)\n  ret i32 %q\n}}\n", k - 1);
        } else {
            out += "  ret i32 %j\n}\n";
        }
    }
    out
}

fn main() {
    let functions: usize = std::env::args().nth(1).and_then(|a| a.parse().ok()).unwrap_or(1000);
    println!("{functions} functions of about {OPS} ops\n");
    for (level, regalloc) in [("none", "single_pass"), ("none", "backtracking"), ("speed", "backtracking")] {
        let mut best = (Duration::from_secs(1000), Duration::from_secs(1000), 0);
        for _ in 0..3 {
            let (bytes, compile, emit) = make(functions, level, regalloc);
            if compile + emit < best.0 + best.1 {
                best = (compile, emit, bytes.len());
            }
        }
        println!("cranelift opt={level:<6} regalloc={regalloc:<12} build+compile {:8.1} ms, object {:6.1} ms, {} KiB", best.0.as_secs_f64() * 1e3, best.1.as_secs_f64() * 1e3, best.2 / 1024);
    }
    if std::env::var_os("KEEP").is_some() {
        let (bytes, _, _) = make(functions, "none", "single_pass");
        std::fs::write("/tmp/cl_prog.o", bytes).unwrap();
        std::fs::write("/tmp/cl_prog.ll", llvm_ir(functions)).unwrap();
        return;
    }
    let dir = std::env::temp_dir().join(format!("cl-bench-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("p.ll"), llvm_ir(functions)).unwrap();
    for (opt, extra) in [("-O0", None), ("-O0", Some("-fast-isel")), ("-O2", None)] {
        let mut best = Duration::MAX;
        for _ in 0..3 {
            let start = Instant::now();
            let mut cmd = std::process::Command::new("/opt/homebrew/opt/llvm/bin/llc");
            cmd.arg(opt).arg("-filetype=obj").arg("-o").arg(dir.join("p.o")).arg(dir.join("p.ll"));
            if let Some(e) = extra {
                cmd.arg(e);
            }
            let out = cmd.output().unwrap();
            assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
            best = best.min(start.elapsed());
        }
        println!("llc {opt} {:<10} (parse text, compile, object, process start) {:8.1} ms", extra.unwrap_or(""), best.as_secs_f64() * 1e3);
    }
}
