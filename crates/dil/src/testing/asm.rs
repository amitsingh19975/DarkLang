//! Assembly blocks: the block syntax, the shared instruction grammar over real arch tables
//! (aarch64, x86_64, riscv64, ptx), clobbers, errors and recovery.

use crate::parser::cst::CstOps;
use std::sync::Arc;

use super::*;
use crate::parser::cst::{
    asm::{AsmArch, AsmArchs, AsmWord},
    node::NodeKind as K,
};

/// All instructions in the body, as source text: `add x0 , x1`.
fn insts(p: &Parsed) -> Vec<String> {
    p.nodes(K::AsmInst).into_iter().map(|n| p.text(n)).collect()
}

fn operand_count(p: &Parsed, inst: NodeId) -> usize {
    p.cst
        .children_of(inst)
        .iter()
        .find_map(|c| match c {
            CstChild::Node(n) if p.cst.node(n).kind == K::OperandList => Some(n),
            _ => None,
        })
        .map(|ops| {
            p.cst
                .children_of(ops)
                .iter()
                .filter(
                    |c| matches!(c, CstChild::Node(n) if p.cst.node(*n).kind != K::AsmDecorator),
                )
                .count()
        })
        .unwrap_or(0)
}

mod block {
    use super::*;

    #[test]
    fn physical_registers() {
        let p = parse_ok(
            "%sum = asm.block aarch64 ins(x0 = %a, x1 = %b) outs(x0 : i64) clobbers(x9, nzcv) volatile {\n  adds x0, x0, x1\n}",
        );
        assert_eq!(p.count(K::AsmBindingList), 2);
        assert_eq!(p.count(K::AsmBinding), 3);
        assert_eq!(p.count(K::ClobberList), 1);
        assert_eq!(p.count(K::AsmBody), 1);
        assert_eq!(insts(&p), ["adds x0 , x0 , x1"]);
    }

    #[test]
    fn virtual_registers_with_a_class() {
        let p = parse_ok(
            "%r = asm.block aarch64 ins(gp64 $a = %a, gp64 $b = %b) outs(gp64 $r : i64) {\n  add $r, $a, $b\n}",
        );
        assert_eq!(p.count(K::AsmBinding), 3);
        let regs: Vec<_> = p.nodes(K::RegName).into_iter().map(|n| p.text(n)).collect();
        assert!(regs.contains(&"$ a".to_owned()), "{regs:?}");
        assert!(regs.contains(&"$ r".to_owned()), "{regs:?}");
    }

    #[test]
    fn physical_and_virtual_mixed() {
        parse_ok(
            "%r = asm.block aarch64 ins(x0 = %a, gp64 $t = %b) outs(x0 : i64) {\n  add x0, x0, $t\n}",
        );
    }

    #[test]
    fn several_results() {
        let p =
            parse_ok("%lo, %hi = asm.block x86_64 outs(eax : i32, edx : i32) volatile { rdtsc }");
        assert_eq!(p.count(K::AsmBinding), 2);
        assert_eq!(p.count(K::ResultBindList), 1);
    }

    #[test]
    fn no_clauses_at_all() {
        let p = parse_ok("asm.block aarch64 { nop }");
        assert_eq!(p.count(K::AsmBindingList), 0);
        assert_eq!(insts(&p), ["nop"]);
    }

    #[test]
    fn clauses_in_any_order_and_modifiers() {
        parse_ok(
            "asm.block aarch64 volatile outs(x0 : i64) pure ins(x1 = %a) readonly { mov x0, x1 }",
        );
    }

    #[test]
    fn with_attributes() {
        let p = parse_ok("asm.block aarch64 attributes {note = \"x\"} { nop }");
        assert_eq!(p.count(K::AttrDict), 1);
    }

    #[test]
    fn empty_body() {
        let p = parse_ok("asm.block aarch64 { }");
        assert_eq!(p.count(K::AsmInst), 0);
    }

    #[test]
    fn the_op_is_known_to_the_asm_dialect() {
        use crate::parser::cst::node::OpKind;
        let p = parse_ok("asm.block aarch64 { nop }");
        let op = p.nodes(K::Op)[0];
        assert!(matches!(
            p.cst.op_info(op).unwrap().kind,
            OpKind::Known { .. }
        ));
    }

    #[test]
    fn inside_a_function_with_ops_around_it() {
        let p = parse_ok(
            "test.func @f(%a: i64) -> i64 {\n  %r = asm.block aarch64 ins(x0 = %a) outs(x0 : i64) {\n    add x0, x0, #1\n  }\n  test.ret %r : i64\n}",
        );
        // test.func, asm.block, test.ret (instructions are not ops in the CST)
        assert_eq!(p.count(K::Op), 3);
    }
}

mod clobbers {
    use super::*;

    #[test]
    fn extra_clobbers() {
        let p = parse_ok("asm.block aarch64 clobbers(x9, memory) { nop }");
        assert_eq!(p.count(K::ClobberList), 1);
        let list = p.nodes(K::ClobberList)[0];
        assert!(!p.text(list).contains("exact"));
    }

    #[test]
    fn exact_list() {
        let p = parse_ok("asm.block aarch64 clobbers exact(x9, nzcv, memory) { nop }");
        let list = p.nodes(K::ClobberList)[0];
        assert!(
            p.text(list).starts_with("clobbers exact"),
            "{}",
            p.text(list)
        );
        assert_eq!(p.count(K::RegName), 3);
    }

    #[test]
    fn empty_exact_list_means_nothing_is_clobbered() {
        parse_ok("asm.block aarch64 clobbers exact() { nop }");
    }

    #[test]
    fn pseudo_registers_are_just_words_here() {
        parse_ok("asm.block x86_64 clobbers(flags, memory, cc) { nop }");
    }
}

/// The instruction grammar, one test per spelling that differs between ISAs.
mod instructions {
    use super::*;

    #[track_caller]
    fn body(arch: &str, src: &str) -> Parsed {
        parse_ok(&format!("asm.block {arch} {{\n{src}\n}}"))
    }

    #[test]
    fn aarch64_arithmetic_and_shifts() {
        let p = body(
            "aarch64",
            "add x0, x1, x2\nadd x0, x1, x2, lsl #2\nmovz x0, #0xffff, lsl #16\nsub w0, w1, #8",
        );
        assert_eq!(p.count(K::AsmInst), 4);
        assert_eq!(p.count(K::AsmShift), 2);
    }

    #[test]
    fn aarch64_memory_forms() {
        let p = body(
            "aarch64",
            "ldr x0, [x1]\nldr x0, [x1, #8]\nldr x0, [x1, #8]!\nldr x0, [x1, x2, lsl 3]\nldr x0, [x1], #8",
        );
        assert_eq!(p.count(K::AsmMemAddr), 5);
        assert_eq!(p.count(K::AsmPreIndex), 1);
        // the post-indexed form is two operands: `[x1]` and `#8`
        let last = *p.nodes(K::AsmInst).last().unwrap();
        assert_eq!(operand_count(&p, last), 3);
    }

    #[test]
    fn aarch64_vector_arrangements_and_lists() {
        let p = body(
            "aarch64",
            "add v0.4s, v1.4s, v2.4s\nld1 {v0.4s, v1.4s}, [x0], #32\nld1 {v0.4s - v3.4s}, [x0]\nfmov v0.s[1], w0",
        );
        assert_eq!(p.count(K::AsmRegList), 2);
        let names: Vec<_> = p.nodes(K::RegName).into_iter().map(|n| p.text(n)).collect();
        assert!(names.contains(&"v0 . 4 s".to_owned()), "{names:?}");
    }

    #[test]
    fn aarch64_condition_codes_and_barriers() {
        let p = body("aarch64", "b.eq .Lloop\ncsel x0, x1, x2, ne\ndmb ish");
        assert_eq!(p.count(K::AsmSymImm), 2);
        let insts = insts(&p);
        assert_eq!(insts[0], "b . eq . Lloop");
    }

    #[test]
    fn aarch64_floating_point_immediates() {
        let p = body("aarch64", "fmov d0, #1.5\nfmov s1, #-0.25");
        let lits: Vec<_> = p.nodes(K::Literal).into_iter().map(|n| p.text(n)).collect();
        // the lexer forms `0.25` itself after a minus, `1.5` after `#` stays glued tokens
        assert_eq!(lits, ["# 1 . 5", "# - 0.25"]);
    }

    #[test]
    fn x86_intel_operand_order_and_scaled_addressing() {
        let p = body(
            "x86_64",
            "mov rax, [rbx + rcx*4 + 8] : i64\nlea rdx, [rax + rax*2]\nmov [rdi] : i32, 1",
        );
        assert_eq!(p.count(K::AsmMemAddr), 3);
        assert_eq!(p.count(K::InfixOp), 5);
    }

    #[test]
    fn x86_prefixes() {
        let p = body("x86_64", "lock add [rdi] : i32, 1\nrep movsb\nrepne scasb");
        assert_eq!(p.count(K::AsmPrefix), 3);
        assert_eq!(p.count(K::AsmInst), 3);
    }

    #[test]
    fn x86_avx512_decorators() {
        let p = body("x86_64", "vaddps zmm0 {k1}{z}, zmm1, zmm2");
        assert_eq!(p.count(K::AsmDecorator), 2);
        let i = p.nodes(K::AsmInst)[0];
        assert_eq!(operand_count(&p, i), 3);
    }

    #[test]
    fn x86_zero_operand_instructions() {
        let p = body("x86_64", "rdtsc\ncpuid\nret");
        assert_eq!(p.count(K::AsmInst), 3);
    }

    #[test]
    fn riscv_abi_names_and_offset_base_memory() {
        let p = body(
            "riscv64",
            "addi a0, a0, 1\nld t0, 8(a1)\nsd t0, -16(sp)\nrdcycle a2",
        );
        assert_eq!(p.count(K::AsmInst), 4);
        // `offset(base)` is a memory operand, same node as `[base, #offset]`
        assert_eq!(p.count(K::AsmMemAddr), 2);
    }

    #[test]
    fn offset_base_memory_for_mips_and_powerpc() {
        parse_ok("asm.block mips {\n  lw $t0, 4($sp)\n}");
        parse_ok("asm.block powerpc {\n  lwz r3, 8(r1)\n}");
    }

    #[test]
    fn ptx_dotted_mnemonics_predicates_and_virtual_registers() {
        let p = parse_ok(
            "%r = asm.block ptx ins(f32 $a = %x, f32 $b = %y) outs(f32 $r : f32) {\n  .reg .pred %p1\n  setp.lt.f32 %p1, $a, $b\n  @%p1 mov.f32 $r, $a\n  @!%p1 mov.f32 $r, $b\n}",
        );
        assert_eq!(p.count(K::AsmDirective), 1);
        assert_eq!(p.count(K::AsmPredicate), 2);
        let i = insts(&p);
        assert!(i[0].starts_with("setp . lt . f32"), "{i:?}");
    }

    #[test]
    fn ptx_vector_register_lists_and_state_spaces() {
        let p = parse_ok("asm.block ptx {\n  ld.global.v4.f32 {%f1, %f2, %f3, %f4}, [%rd1+16]\n}");
        assert_eq!(p.count(K::AsmRegList), 1);
        assert_eq!(p.count(K::AsmMemAddr), 1);
    }

    #[test]
    fn mnemonics_keep_their_glued_suffixes_as_written() {
        let p = parse_ok("asm.block ptx {\n  add.s32 %r1, %r2, %r3\n}");
        let name = p
            .nodes(K::Name)
            .into_iter()
            .map(|n| p.text(n))
            .find(|t| t.starts_with("add"))
            .unwrap();
        assert_eq!(name, "add . s32");
    }
}

/// `.inst`: encoded words inserted as they are.
mod raw_instructions {
    use super::*;

    #[test]
    fn a_single_word() {
        let p = parse_ok("asm.block aarch64 volatile {\n  .inst 0xd503437f\n}");
        assert_eq!(p.count(K::AsmRawInst), 1);
        assert_eq!(p.count(K::AsmInst), 0);
        assert_eq!(p.count(K::Literal), 1);
    }

    #[test]
    fn several_words_and_decimal() {
        let p = parse_ok("asm.block aarch64 { .inst 0xd503437f, 0xd503427f, 3567587328 }");
        assert_eq!(p.count(K::Literal), 3);
    }

    #[test]
    fn mixed_with_ordinary_instructions_and_a_result() {
        // `rdvl x0, #1` as raw bytes, read back through x0
        let p = parse_ok(
            "%len = asm.block aarch64 outs(x0 : i64) {\n  .inst 0x04bf5020\n  add x0, x0, #1\n}",
        );
        assert_eq!(p.count(K::AsmRawInst), 1);
        assert_eq!(p.count(K::AsmInst), 1);
    }

    #[test]
    fn works_on_every_architecture() {
        for arch in ["aarch64", "riscv64", "mips", "powerpc"] {
            let p = parse_ok(&format!("asm.block {arch} {{ .inst 0x13 }}"));
            assert_eq!(p.count(K::AsmRawInst), 1, "{arch}");
        }
    }

    #[test]
    fn data_directives_are_ordinary_directives() {
        // x86 has no `.inst`: its encoded bytes are `.byte`
        let p = parse_ok("asm.block x86_64 {\n  .byte 0x0f, 0x05\n}");
        assert_eq!(p.count(K::AsmDirective), 1);
        assert_eq!(p.count(K::AsmRawInst), 0);
    }

    #[test]
    fn needs_at_least_one_integer_word() {
        for src in [
            "asm.block aarch64 { .inst }",
            "asm.block aarch64 {\n  .inst\n  nop\n}",
            "asm.block aarch64 { .inst x0 }",
            "asm.block aarch64 { .inst #1 }",
            "asm.block aarch64 { .inst 0x1, }",
        ] {
            let p = parse(src);
            assert!(p.has_error, "{src}");
            assert_lossless(&p);
        }
    }

    #[test]
    fn the_error_names_what_is_expected() {
        let p = parse("asm.block aarch64 { .inst x0 }");
        assert!(
            p.diagnostics.contains("encoded instruction word"),
            "{}",
            p.diagnostics
        );
        assert!(
            p.diagnostics.contains(".inst"),
            "syntax help: {}",
            p.diagnostics
        );
    }

    #[test]
    fn an_instruction_after_it_on_the_same_line_needs_a_separator() {
        let p = parse("asm.block aarch64 { .inst 0x1 nop }");
        assert!(p.has_error);
        let p = parse_ok("asm.block aarch64 { .inst 0x1; nop }");
        assert_eq!(p.count(K::AsmRawInst), 1);
    }
}

mod statements {
    use super::*;

    #[test]
    fn one_per_line() {
        let p = parse_ok("asm.block aarch64 {\n  nop\n  nop\n  nop\n}");
        assert_eq!(p.count(K::AsmInst), 3);
    }

    #[test]
    fn semicolons_separate_on_one_line() {
        let p = parse_ok("asm.block aarch64 { nop; nop; add x0, x0, x1 }");
        assert_eq!(p.count(K::AsmInst), 3);
    }

    #[test]
    fn newline_and_semicolon_mix() {
        let p = parse_ok("asm.block aarch64 {\n  nop; nop\n  nop\n}");
        assert_eq!(p.count(K::AsmInst), 3);
    }

    #[test]
    fn a_zero_operand_instruction_does_not_swallow_the_next_line() {
        let p = parse_ok("asm.block x86_64 {\n  ret\n  mov rax, rbx\n}");
        assert_eq!(insts(&p), ["ret", "mov rax , rbx"]);
    }

    #[test]
    fn two_instructions_on_one_line_need_a_separator() {
        let p = parse("asm.block aarch64 { add x0, x1 nop }");
        assert!(p.has_error);
        assert!(
            p.diagnostics.contains("newline or `;`"),
            "{}",
            p.diagnostics
        );
        assert_eq!(p.count(K::AsmInst), 2);
    }

    #[test]
    fn a_word_after_a_bare_mnemonic_is_its_operand() {
        // `b label` is an instruction with a label operand, so `nop nop` reads as that too; the
        // verifier (operand counts from the ISA blob) is what rejects a `nop` with an operand
        let p = parse_ok("asm.block aarch64 { nop nop }");
        assert_eq!(p.count(K::AsmInst), 1);
    }

    #[test]
    fn labels_named_and_numeric_and_dotted() {
        let p =
            parse_ok("asm.block aarch64 {\nstart:\n  nop\n1: ldaxr w1, [x0]\n.Ldone:\n  ret\n}");
        assert_eq!(p.count(K::AsmLabel), 3);
        assert_eq!(p.count(K::AsmInst), 3);
    }

    #[test]
    fn label_references_including_local_numeric() {
        let p = parse_ok(
            "asm.block aarch64 {\n1: nop\n  cbnz w3, 1b\n  b 1f\n  b .Lend\n  bl func\n1: ret\n}",
        );
        let names: Vec<_> = p.nodes(K::Name).into_iter().map(|n| p.text(n)).collect();
        assert!(names.contains(&"1 b".to_owned()), "{names:?}");
        assert!(names.contains(&"1 f".to_owned()), "{names:?}");
    }

    #[test]
    fn directives_with_commas_or_spaces() {
        let p = parse_ok("asm.block ptx {\n  .reg .pred %p1\n  .reg .f32 %f1, %f2\n}");
        assert_eq!(p.count(K::AsmDirective), 2);
        let p = parse_ok("asm.block aarch64 {\n  .align 4\n  nop\n}");
        assert_eq!(p.count(K::AsmDirective), 1);
    }

    #[test]
    fn comments_are_ignored() {
        let p = parse_ok(
            "asm.block aarch64 {\n  // add the inputs\n  add x0, x0, x1  // and return\n}",
        );
        assert_eq!(p.count(K::AsmInst), 1);
    }

    #[test]
    fn a_value_reference_is_not_allowed_in_the_body_but_is_an_operand_error_not_a_hang() {
        let p = parse("asm.block aarch64 {\n  add x0, x0, %v\n}");
        // `%v` parses as a PTX-style register spelling: the verifier, not the parser, rejects it
        assert_eq!(p.count(K::AsmInst), 1);
        assert_lossless(&p);
    }
}

mod architectures {
    use super::*;

    #[test]
    fn unknown_architecture_is_one_error_and_the_body_still_parses() {
        let p = parse("asm.block aarch65 {\n  add x0, x1\n  ret\n}\ntest.noop");
        assert_eq!(p.error_count(), 1, "{}", p.diagnostics);
        assert!(p.diagnostics.contains("aarch65"), "{}", p.diagnostics);
        assert!(
            p.diagnostics.contains("aarch64"),
            "did you mean: {}",
            p.diagnostics
        );
        assert_eq!(p.count(K::AsmInst), 2);
        assert_eq!(p.nodes(K::Op).len(), 2);
    }

    #[test]
    fn missing_architecture() {
        let p = parse("asm.block { nop }");
        assert!(p.has_error);
        assert_lossless(&p);
    }

    #[test]
    fn every_builtin_architecture_is_registered() {
        let ctx = crate::parser::ir::context::Context::new();
        let names = ctx.extension::<AsmArchs>().names();
        for arch in ["aarch64", "x86_64", "riscv64", "mips", "powerpc", "ptx"] {
            assert!(names.contains(&arch.to_owned()), "{names:?}");
        }
    }

    #[test]
    fn the_tables_classify_words() {
        let ctx = crate::parser::ir::context::Context::new();
        let archs = ctx.extension::<AsmArchs>();

        let a64 = archs.get("aarch64").unwrap();
        for (word, want) in [
            ("x0", AsmWord::Register),
            ("w30", AsmWord::Register),
            ("v31", AsmWord::Register),
            ("d0", AsmWord::Register),
            ("sp", AsmWord::Register),
            ("eq", AsmWord::SymImm),
            ("ish", AsmWord::SymImm),
            ("lsl", AsmWord::Shift),
            ("sxtw", AsmWord::Shift),
            ("done", AsmWord::Name),
        ] {
            assert_eq!(a64.classify(word), want, "aarch64 `{word}`");
        }
        assert!(a64.is_reg_class("gp64"));
        assert!(!a64.is_reg_class("bogus"));

        let x86 = archs.get("x86_64").unwrap();
        for word in ["rax", "eax", "r15", "xmm0", "ymm7", "zmm31", "k1"] {
            assert_eq!(x86.classify(word), AsmWord::Register, "x86_64 `{word}`");
        }
        assert!(x86.is_prefix("lock"));
        assert!(x86.is_prefix("rep"));
        assert!(!x86.is_prefix("mov"));

        let rv = archs.get("riscv64").unwrap();
        for word in ["a0", "t6", "x5", "zero", "sp", "ra"] {
            assert_eq!(rv.classify(word), AsmWord::Register, "riscv64 `{word}`");
        }
    }

    #[test]
    fn friendly_class_names_resolve_to_blob_classes() {
        use crate::parser::dialects::asm::arch::IsaArch;
        let ctx = crate::parser::ir::context::Context::new();
        let archs = ctx.extension::<AsmArchs>();
        // the trait object hides `blob_class`; check the contract through `is_reg_class`
        for (arch, class) in [
            ("aarch64", "gp32"),
            ("aarch64", "gp64"),
            ("aarch64", "fp64"),
            ("x86_64", "gp64"),
            ("x86_64", "xmm"),
            ("riscv64", "gp64"),
            ("ptx", "f32"),
            ("ptx", "pred"),
        ] {
            assert!(
                archs.get(arch).unwrap().is_reg_class(class),
                "{arch} {class}"
            );
        }
        let _ = std::any::type_name::<IsaArch>();
    }

    /// A plugin can add its own architecture and use the shared grammar.
    #[test]
    fn plugin_architectures() {
        struct Toy;
        impl AsmArch for Toy {
            fn name(&self) -> &str {
                "toy"
            }
            fn classify(&self, word: &str) -> AsmWord {
                if word.starts_with('r') && word[1..].bytes().all(|b| b.is_ascii_digit()) {
                    AsmWord::Register
                } else {
                    AsmWord::Name
                }
            }
        }
        // the harness context is private to `parse`, so go through the registry directly
        let archs = AsmArchs::default();
        archs.register(Arc::new(Toy));
        assert_eq!(archs.get("toy").unwrap().classify("r7"), AsmWord::Register);
        assert!(archs.get("nope").is_none());
        assert_eq!(archs.names(), ["toy"]);
    }

    #[test]
    fn lazy_registration_runs_the_loader_once() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        static LOADS: AtomicUsize = AtomicUsize::new(0);
        struct Toy;
        impl AsmArch for Toy {
            fn name(&self) -> &str {
                "toy"
            }
        }
        let archs = AsmArchs::default();
        archs.register_lazy("toy", || {
            LOADS.fetch_add(1, Ordering::SeqCst);
            Arc::new(Toy)
        });
        assert_eq!(
            LOADS.load(Ordering::SeqCst),
            0,
            "not loaded until first use"
        );
        archs.get("toy");
        archs.get("toy");
        assert_eq!(LOADS.load(Ordering::SeqCst), 1);
    }
}

mod errors {
    use super::*;

    #[test]
    fn missing_equals_in_an_input_binding() {
        let p = parse("asm.block aarch64 ins(x0 %a) { nop }");
        assert!(p.has_error);
        assert_lossless(&p);
    }

    #[test]
    fn missing_type_in_an_output_binding() {
        let p = parse("asm.block aarch64 outs(x0 :) { nop }");
        assert!(p.has_error);
    }

    #[test]
    fn missing_body() {
        let p = parse("asm.block aarch64 ins(x0 = %a)\ntest.noop");
        assert!(p.has_error);
        assert_eq!(p.nodes(K::Op).len(), 2);
    }

    #[test]
    fn junk_in_a_body_is_skipped_to_the_next_line() {
        let p = parse("asm.block aarch64 {\n  ) ) )\n  add x0, x0, x1\n  ? ?\n  ret\n}");
        assert!(p.has_error);
        assert_eq!(p.count(K::AsmInst), 2);
        assert_lossless(&p);
    }

    #[test]
    fn a_bad_operand_does_not_take_the_next_instruction() {
        let p = parse("asm.block aarch64 {\n  add x0, x1, ?\n  ret\n}");
        assert!(p.has_error);
        assert_eq!(p.count(K::AsmInst), 2);
    }

    #[test]
    fn an_unclosed_memory_operand() {
        let p = parse("asm.block aarch64 {\n  ldr x0, [x1\n  ret\n}");
        assert!(p.has_error || !p.diagnostics.is_empty());
        assert_lossless(&p);
    }

    #[test]
    fn errors_carry_asm_help() {
        let p = parse("asm.block aarch64 ins(x0 %a) { nop }");
        assert!(
            p.diagnostics.contains("syntax: asm.block"),
            "{}",
            p.diagnostics
        );

        let p = parse("asm.block aarch64 {\n  add x0, x1, ?\n}");
        assert!(p.diagnostics.contains("syntax:"), "{}", p.diagnostics);
    }

    #[test]
    fn one_mistake_one_diagnostic() {
        let p = parse("asm.block aarch64 {\n  add x0, x1, ? ? ?\n}");
        assert_eq!(p.error_count(), 1, "{}", p.diagnostics);
    }
}

mod termination {
    use super::*;

    #[test]
    fn junk() {
        for src in [
            "asm.block",
            "asm.block aarch64",
            "asm.block aarch64 {",
            "asm.block aarch64 ins",
            "asm.block aarch64 ins(",
            "asm.block aarch64 ins(x0",
            "asm.block aarch64 ins(x0 =",
            "asm.block aarch64 outs(x0 :",
            "asm.block aarch64 clobbers",
            "asm.block aarch64 clobbers exact",
            "asm.block aarch64 clobbers exact(",
            "asm.block aarch64 { [",
            "asm.block aarch64 { {",
            "asm.block aarch64 { @",
            "asm.block aarch64 { @!",
            "asm.block aarch64 { .",
            "asm.block aarch64 { 1:",
            "asm.block aarch64 { ldr x0, [",
            "asm.block aarch64 { ldr x0, [x1,",
            "asm.block aarch64 { ldr x0, [x1] :",
            "asm.block aarch64 { add x0, #",
            "asm.block aarch64 { add x0, $",
            "asm.block aarch64 { add x0, %",
            "asm.block aarch64 { add {v0",
            "asm.block aarch64 { add x0 {",
            "asm.block aarch64 { add x0 {k1",
            "asm.block aarch64 { 1b",
            "asm.block aarch64 { ; ; ;",
            "asm.block x86_64 { lock",
            "asm.block x86_64 { lock lock lock",
            "asm.block aarch64 { ldr x0, [x1, lsl",
            "asm.block aarch64 { add x0, -",
            "asm.block aarch64 { add x0, 1.",
            "asm.block ptx { @%",
        ] {
            let p = parse(src);
            assert_lossless(&p);
        }
    }

    #[test]
    fn long_bodies() {
        let body = "  add x0, x0, x1\n".repeat(3_000);
        let p = parse(&format!("asm.block aarch64 {{\n{body}}}"));
        assert!(p.is_clean(), "{}", p.diagnostics);
        assert_eq!(p.count(K::AsmInst), 3_000);
    }

    #[test]
    fn deeply_nested_memory_operands_do_not_overflow_the_stack() {
        let src = format!(
            "asm.block aarch64 {{\n  ldr x0, {}x1{}\n}}",
            "[".repeat(5_000),
            "]".repeat(5_000)
        );
        let p = parse(&src);
        assert!(p.has_error);
        assert_lossless(&p);
    }
}

mod program {
    use super::*;

    const PROGRAM: &str = r#"
test.func @f(%v: i64, %p: i64) -> i64 {
  %n = asm.block aarch64 ins(gp64 $x = %v) outs(gp64 $n : i64) {
    fmov  d0, $x
    cnt   v0.8b, v0.8b
    addv  b0, v0.8b
    fmov  $n, d0
  }
  %old = asm.block aarch64 ins(x0 = %p) outs(x1 : i32) volatile {
  1: ldaxr w1, [x0]
     add   w2, w1, 1
     stlxr w3, w2, [x0]
     cbnz  w3, 1b
  }
  %lo, %hi = asm.block x86_64 outs(eax : i32, edx : i32) volatile { rdtsc }
  %q = asm.block x86_64 ins(rdi = %p) outs(rax : i64) clobbers(flags) {
    mov rax, [rdi + 8] : i64
    lock add [rdi] : i32, 1
  }
  %r = asm.block ptx ins(f32 $a = %x, f32 $b = %y) outs(f32 $r : f32) {
    .reg .pred %p1
    setp.lt.f32 %p1, $a, $b
    @%p1  mov.f32 $r, $a
    @!%p1 mov.f32 $r, $b
  }
  test.ret %n : i64
}
"#;

    #[test]
    fn parses_cleanly() {
        let p = parse_ok(PROGRAM);
        assert_eq!(p.count(K::AsmBody), 5);
        assert_lossless(&p);
    }

    #[test]
    fn deleting_any_line_terminates_losslessly() {
        let lines: Vec<&str> = PROGRAM.lines().collect();
        for skip in 0..lines.len() {
            let src: String = lines
                .iter()
                .enumerate()
                .filter(|(i, _)| *i != skip)
                .map(|(_, l)| format!("{l}\n"))
                .collect();
            let p = parse(&src);
            assert_lossless(&p);
        }
    }
}
