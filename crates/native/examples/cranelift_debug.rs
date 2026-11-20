//! What Cranelift gives a debug-info writer: the source location of each instruction (as offsets in the code) and where each labelled value lives.
use cranelift_codegen::{
    Context,
    ir::{AbiParam, InstBuilder, SourceLoc, UserFuncName, ValueLabel, types},
    isa::CallConv,
    settings::{self, Configurable},
};
use cranelift_frontend::{FunctionBuilder, FunctionBuilderContext};

fn main() {
    let mut flags = settings::builder();
    flags.set("opt_level", "none").unwrap();
    flags.set("preserve_frame_pointers", "true").unwrap();
    let isa = cranelift_codegen::isa::lookup(target_lexicon::Triple::host()).unwrap().finish(settings::Flags::new(flags)).unwrap();
    let mut sig = cranelift_codegen::ir::Signature::new(CallConv::AppleAarch64);
    sig.params.push(AbiParam::new(types::I32));
    sig.returns.push(AbiParam::new(types::I32));
    let mut ctx = Context::new();
    ctx.func = cranelift_codegen::ir::Function::with_name_signature(UserFuncName::user(0, 0), sig);
    let mut fbc = FunctionBuilderContext::new();
    {
        let mut b = FunctionBuilder::new(&mut ctx.func, &mut fbc);
        let entry = b.create_block();
        b.append_block_params_for_function_params(entry);
        b.switch_to_block(entry);
        let a = b.block_params(entry)[0];
        b.set_val_label(a, ValueLabel::from_u32(0));
        b.set_srcloc(SourceLoc::new(100));
        let k = b.ins().iconst(types::I32, 42);
        b.set_srcloc(SourceLoc::new(200));
        let s = b.ins().iadd(a, k);
        b.set_val_label(s, ValueLabel::from_u32(1));
        b.set_srcloc(SourceLoc::new(300));
        b.ins().return_(&[s]);
        b.seal_all_blocks();
        b.finalize(isa.frontend_config());
    }
    ctx.set_disasm(true);
    ctx.compile(&*isa, &mut Default::default()).unwrap();
    let code = ctx.compiled_code().unwrap();
    println!("code: {} bytes", code.code_buffer().len());
    for r in code.buffer.get_srclocs_sorted() {
        println!("  srcloc {:?} at {}..{}", r.loc, r.start, r.end);
    }
    println!("value labels: {:?}", code.value_labels_ranges.keys().collect::<Vec<_>>());
    for (label, ranges) in &code.value_labels_ranges {
        println!("  {label:?}: {ranges:?}");
    }
    println!("{}", code.vcode.as_deref().unwrap_or(""));
}
