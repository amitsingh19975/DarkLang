//! Invalid input: the parser terminates, reports once per mistake, and still returns a
//! complete, lossless tree.

use super::*;
use crate::parser::cst::node::NodeKind as K;

/// Inputs that exercise every grammar rule; prefixes and deletions of these are the fuzz corpus.
const CORPUS: &[&str] = &[
    "#a = 1;",
    "#a = {x = 1 : i32, y = [2, 3], z};",
    "#a = [[1], [2, 3], {k = \"v\"}];",
    "#a = 1; #b = #a; !c = i32;",
    "!\"n n\" = i1; #d.e.f = 'c'; #r = #\"raw {x} \\#n\"#;",
    "!t = i7; !g = !type.generic<\"T\", 0>; !u = !t; !f = (i32, f32) -> (i64);",
    "!s = tensor<4x?xf32>; !m = memref<8x8xf32, #l, 1>; !v = vector<4xf32>; !c = complex<f32>;",
    "#d = dense<[1, 2]> : tensor<2xi32>; #u = unit; #s = @a::@b; #q = @\"x y\";",
    "!p = !test.pair(a, b); #q = #test.attr(1, 2); #r = [!test.pair(x)];",
    "#m = #affine.map<(i, j)[n] -> (i * n + j, (i + j) floordiv 2 mod n, -i)>;",
    "#s = #affine.set<(d0)[s0] : (d0 - 5 >= 0, s0 == 0, d0 <= s0)>; #x = {l = #m};",
    "%a = test.binary %x, %y {k = 1} : i32 test.br ^bb1(%a : i32) loc(\"f\":1:2)",
    "module @m { test.func @f(%a: i32) -> i32 { ^bb0: %r = test.cmp slt, %a, %a : i32 test.cond_br %r, ^t, ^f ^t: test.ret %a : i32 ^f: test.noop } }",
    "%r:2 = \"d.op\"(%a, %b#1)[^bb1] <{p = 1}> ({ ^bb0(%z: i32): \"d.t\"() : () -> () }) {k = 2} : (i32) -> (i32, i32) loc(callsite(\"a\" at fused[\"b\", unknown]))",
    "%n = asm.block aarch64 ins(gp64 $x = %v) outs(gp64 $n : i64) clobbers exact(v0) volatile {\n  fmov d0, $x\n  ldr x1, [x2, #8]!\n1: cbnz w3, 1b\n  .inst 0xd503437f\n}",
    "asm.block x86_64 ins(rdi = %p) volatile { lock add [rdi] : i32, 1; mov rax, [rbx + rcx*4 + 8] : i64\n vaddps zmm0 {k1}{z}, zmm1, zmm2 }",
    "asm.block ptx ins(f32 $a = %x) outs(f32 $r : f32) {\n .reg .pred %p1\n @!%p1 mov.f32 $r, $a\n ld.global.v4.f32 {%f1, %f2}, [%rd1+16]\n}",
    "asm.block riscv64 { ld t0, 8(a1); sd t0, -16(sp) }",
];

mod single_mistakes {
    use super::*;

    #[test]
    fn missing_equals_still_parses_the_value() {
        let p = parse("#a 1;");
        assert_eq!(p.error_count(), 1, "{}", p.diagnostics);
        assert_eq!(p.count(K::AttrAlias), 1);
        assert_eq!(p.count(K::Literal), 1);
    }

    #[test]
    fn missing_value() {
        let p = parse("#a = ;\n#b = 2;");
        assert_eq!(p.error_count(), 1, "{}", p.diagnostics);
        assert_eq!(p.count(K::AttrAlias), 2);
    }

    #[test]
    fn missing_name() {
        let p = parse("# = 1;\n#b = 2;");
        assert!(p.has_error);
        assert_eq!(p.count(K::AttrAlias), 2);
    }

    #[test]
    fn missing_comma_in_list_keeps_both_elements() {
        let p = parse("#a = [1 2];");
        assert_eq!(p.error_count(), 1, "{}", p.diagnostics);
        assert_eq!(p.count(K::Literal), 2);
    }

    #[test]
    fn junk_between_list_elements_is_skipped() {
        let p = parse("#a = [1, = , 2];");
        assert_eq!(p.error_count(), 1, "{}", p.diagnostics);
        assert_eq!(p.count(K::Literal), 2);
        assert_eq!(p.count(K::Error), 1);
    }

    #[test]
    fn dict_entry_without_value_after_equals() {
        let p = parse("#a = {x = , y = 1};");
        assert!(p.has_error);
        assert_eq!(p.count(K::AttrEntry), 2);
    }

    #[test]
    fn a_result_list_without_an_op_name_is_skipped_to_the_next_item() {
        let p = parse("%x = 1;\n#a = 1;");
        assert_eq!(p.error_count(), 1, "{}", p.diagnostics);
        assert!(
            p.diagnostics.contains("an operation name"),
            "{}",
            p.diagnostics
        );
        assert_eq!(p.count(K::AttrAlias), 1);
    }

    #[test]
    fn type_alias_with_non_type_value() {
        let p = parse("!x = 1;\n#a = 1;");
        assert_eq!(p.error_count(), 1, "{}", p.diagnostics);
        assert_eq!(p.count(K::TypeAlias), 1);
        assert_eq!(p.count(K::AttrAlias), 1);
    }

    #[test]
    fn stray_symbol_at_top_level_is_one_error() {
        // MLIR has no symbol aliases: `@x = 1;` is junk up to the next item
        let p = parse("@x = 1;\n#a = 1;");
        assert_eq!(p.error_count(), 1, "{}", p.diagnostics);
        assert_eq!(p.count(K::AttrAlias), 1);
        assert_eq!(p.count(K::Error), 1);
    }

    #[test]
    fn missing_alias_names() {
        for src in ["! = i32;", "# = 1;", "!", "#"] {
            let p = parse(&format!("{src}\n#a = 1;"));
            assert!(p.has_error, "{src}");
            // an unnamed `#` alias swallows what follows as its value: `#` `#a`
            assert!(p.count(K::AttrAlias) >= 1, "{src}");
            assert_lossless(&p);
        }
    }

    #[test]
    fn garbage_item_is_one_error_node() {
        let p = parse("foo bar baz\n#a = 1;");
        assert_eq!(p.error_count(), 1, "{}", p.diagnostics);
        assert_eq!(p.count(K::Error), 1);
        assert_eq!(p.count(K::AttrAlias), 1);
    }

    #[test]
    fn one_mistake_one_diagnostic() {
        let p = parse("#a = [= = =];");
        assert_eq!(p.error_count(), 1, "cascade:\n{}", p.diagnostics);
    }
}

mod dialect_syntax {
    use super::*;

    #[test]
    fn error_inside_dialect_syntax_is_reported_once_and_recovers() {
        let p = parse("!x = !test.pair(a b);\n#n = 1;");
        assert_eq!(p.error_count(), 1, "{}", p.diagnostics);
        assert_eq!(p.count(K::AttrAlias), 1);
        assert_eq!(p.count(K::TypeAlias), 1);
        assert_lossless(&p);
    }

    #[test]
    fn missing_open_paren_in_dialect_syntax() {
        let p = parse("!x = !test.pair;\n#n = 1;");
        assert!(p.has_error);
        assert_eq!(p.count(K::AttrAlias), 1);
        assert_lossless(&p);
    }

    #[test]
    fn unclosed_dialect_syntax_terminates() {
        for src in [
            "!x = !test.pair(",
            "!x = !test.pair(a,",
            "#a = #test.attr(1,",
            "!x = !test.pair(a b c",
        ] {
            assert_complete(src);
        }
    }

    #[test]
    fn errors_inside_dialect_types_carry_the_type_syntax_help() {
        let p = parse("!x = !test.pair(a b);");
        assert!(
            p.diagnostics.contains("a type is one of"),
            "{}",
            p.diagnostics
        );
    }
}

mod duplicate_aliases {
    use super::*;

    #[test]
    fn each_namespace_reports_a_redefinition_once() {
        for (src, kind, label) in [
            ("#a = 1; #a = 2;", K::AttrAlias, "duplicate attribute alias"),
            ("!a = i32; !a = f32;", K::TypeAlias, "duplicate type alias"),
        ] {
            let p = parse(src);
            assert_eq!(p.error_count(), 1, "{src}\n{}", p.diagnostics);
            assert!(p.diagnostics.contains("E080"), "{src}\n{}", p.diagnostics);
            assert!(p.diagnostics.contains(label), "{src}\n{}", p.diagnostics);
            // the duplicate still parses: tree is complete, nothing is dropped
            assert_eq!(p.count(kind), 2, "{src}");
            assert_lossless(&p);
        }
    }

    #[test]
    fn diagnostic_points_back_at_the_first_definition() {
        let p = parse("#a = 1;\n#a = 2;");
        assert!(
            p.diagnostics.contains("first defined here"),
            "{}",
            p.diagnostics
        );
    }

    #[test]
    fn namespaces_do_not_collide() {
        parse_ok("#a = 1; !a = i32;");
    }

    #[test]
    fn first_definition_wins_for_references() {
        // references after a redefinition still resolve as alias references
        let p = parse("#a = 1; #a = 2; #b = #a;");
        assert_eq!(p.error_count(), 1, "{}", p.diagnostics);
        assert_eq!(p.count(K::AttrRef), 1);
    }

    #[test]
    fn many_duplicates_each_reported() {
        let p = parse("#a = 1;\n#a = 2;\n#a = 3;");
        assert_eq!(p.error_count(), 2, "{}", p.diagnostics);
    }
}

/// The innermost grammar rule's `syntax:` help is attached to the diagnostic.
mod syntax_help {
    use super::*;

    #[track_caller]
    fn help_contains(src: &str, needle: &str) {
        let p = parse(src);
        assert!(p.has_error, "{src:?} should be an error");
        assert!(
            p.diagnostics.contains(needle),
            "{src:?}: expected help containing {needle:?}\n{}",
            p.diagnostics
        );
    }

    #[test]
    fn items() {
        help_contains("foo", "#name = attribute");
        help_contains("foo", "!name = type");
    }

    #[test]
    fn aliases() {
        help_contains("#a 1;", "#name = attribute");
        help_contains("!a i32;", "!name = type");
    }

    #[test]
    fn containers() {
        help_contains("#a = [1 2];", "[ value, ... ]");
        help_contains("#a = {x = 1 y};", "key = value");
        help_contains("#a = x<1 2>;", "dialect.name<value, ...>");
    }

    #[test]
    fn types_and_symbols() {
        help_contains("!a = !;", "a type is one of");
        help_contains("#a = @;", "@outer::@inner");
    }

    #[test]
    fn attr_value_lists_the_forms() {
        help_contains("#a = [=];", "an attribute value is one of");
    }

    #[test]
    fn attr_value_help_is_one_form_per_line() {
        let p = parse("#a = [=];");
        let lines: Vec<_> = p
            .diagnostics
            .lines()
            .filter(|l| l.contains("dialect") || l.contains("symbol") || l.contains("literal"))
            .collect();
        assert!(
            lines.len() >= 3,
            "expected separate lines:\n{}",
            p.diagnostics
        );
    }

    #[test]
    fn duplicate_alias_has_no_syntax_help() {
        let p = parse("#a = 1; #a = 2;");
        assert!(!p.diagnostics.contains("syntax:"), "{}", p.diagnostics);
    }

    #[test]
    fn innermost_rule_wins() {
        // the list rule's help, not the enclosing alias rule's
        let p = parse("#a = [1 2];");
        assert!(
            p.diagnostics.contains("[ value, ... ]"),
            "{}",
            p.diagnostics
        );
        assert!(
            !p.diagnostics.contains("#name = attribute"),
            "{}",
            p.diagnostics
        );
    }
}

mod resync {
    use super::*;

    #[test]
    fn error_in_one_item_does_not_hide_the_next() {
        let p = parse("#a = [1, ] ] ];\n#b = 2;\n#c = 3;");
        assert!(p.has_error || !p.diagnostics.is_empty());
        assert_eq!(p.count(K::AttrAlias), 3);
    }

    #[test]
    fn lexer_closes_unbalanced_brackets_and_parsing_continues() {
        let p = parse("#a = [{x = 1, y = 2];\n#b = 1;");
        assert!(p.diagnostics.contains("E038"), "{}", p.diagnostics);
        assert_eq!(p.count(K::AttrList), 1);
        assert_eq!(p.count(K::AttrAlias), 2);
    }

    #[test]
    fn error_node_never_swallows_the_next_item_start() {
        let p = parse("#a = [1 2 3 ;\n#b = 2;");
        assert_eq!(p.count(K::AttrAlias), 2);
    }
}

mod termination {
    use super::*;

    #[test]
    fn unclosed_constructs() {
        for src in [
            "#a = [1, 2",
            "#a = {x = 1",
            "#a = [[[",
            "#a = {",
            "#a = [",
            "#a = x<",
        ] {
            assert_complete(src);
        }
    }

    #[test]
    fn junk_everywhere() {
        for src in [
            "",
            "; ; ;",
            "] ) } > 5 5 5",
            "! ! !",
            "% % %",
            "#",
            "# =",
            "#a",
            "#a =",
            "#a = #",
            "#a = [,,,];",
            "#a = [%%%];",
            "#a = {,,,};",
            "#a = {= = =};",
            "#a = [1 ) ) 2];",
            "!",
            "!t",
            "!t =",
            "!t = !",
            "!t = !x<",
            "@",
            "@a",
            "#a = @",
            "#a = @b::",
            "#a = @b::@",
            "!t = tensor<",
            "!t = tensor<4x",
            "!t = tensor<4x?xf32,",
            "!t = (i32",
            "!t = (i32) ->",
            "#a = dense<[1,",
            "#a = 1 :",
            "#a = #",
            "#a = #b.c<",
        ] {
            assert_complete(src);
        }
    }

    /// Every prefix of every corpus program (an editor-in-the-middle-of-typing).
    #[test]
    fn every_prefix_terminates_losslessly() {
        for src in CORPUS {
            for end in (0..=src.len()).filter(|&i| src.is_char_boundary(i)) {
                assert_complete(&src[..end]);
            }
        }
    }

    /// Every program with one character deleted.
    #[test]
    fn every_single_deletion_terminates_losslessly() {
        for src in CORPUS {
            for (i, c) in src.char_indices() {
                let mut s = src.to_string();
                s.replace_range(i..i + c.len_utf8(), "");
                assert_complete(&s);
            }
        }
    }

    /// Every program with one extra stray punctuation character inserted.
    #[test]
    fn every_single_insertion_terminates_losslessly() {
        for src in CORPUS {
            for i in (0..=src.len()).filter(|&i| src.is_char_boundary(i)) {
                for junk in ["]", "}", ")", ",", "=", "#", "!", "<", ">"] {
                    let mut s = src.to_string();
                    s.insert_str(i, junk);
                    assert_complete(&s);
                }
            }
        }
    }

    #[test]
    fn errors_are_flagged_not_hidden() {
        for src in ["#a", "#a =", "#a = [1 2", "foo"] {
            let p = parse(src);
            assert!(
                p.has_error || !p.diagnostics.is_empty(),
                "{src:?} reported nothing"
            );
        }
    }
}

/// Parser returned (no hang/panic), the root is a Module, and no token was lost or duplicated.
#[track_caller]
fn assert_complete(src: &str) {
    let p = parse(src);
    assert_eq!(p.cst.node(p.root()).kind, K::Module, "{src:?}");
    assert_lossless(&p);
}
