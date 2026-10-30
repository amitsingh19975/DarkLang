//! The Pratt driver (`cst/expr.rs`), exercised through the test dialect's `ToyExpr`:
//!
//! | level | operators                  |
//! |-------|----------------------------|
//! | 1     | `+ -`      left            |
//! | 2     | `* /`      left            |
//! | 3     | prefix `-`                 |
//! | 4     | `^`        right           |
//! | 5     | postfix `!` and `[ index ]` |

use super::*;
use crate::parser::cst::node::NodeKind as K;

/// Shape of the expression inside `test.expr<…>`.
#[track_caller]
fn shape(src: &str) -> String {
    let p = parse_ok(&format!("#a = #test.expr<{src}>;"));
    expr_node(&p)
}

fn expr_node(p: &Parsed) -> String {
    let dialect = p.nodes(K::AttrDialect)[0];
    let inner = p
        .cst
        .children_of(dialect)
        .iter()
        .find_map(|c| match c {
            CstChild::Node(n) => Some(n),
            CstChild::Token(_) => None,
        })
        .expect("an expression inside the dialect literal");
    p.shape_of(inner)
}

#[track_caller]
fn assert_expr(src: &str, expected: &str) {
    assert_eq!(shape(src), expected, "{src}");
}

mod precedence {
    use super::*;

    #[test]
    fn atoms() {
        assert_expr("1", "(Literal 1)");
        assert_expr("x", "(Name x)");
    }

    #[test]
    fn higher_level_binds_tighter() {
        assert_expr(
            "1 + 2 * 3",
            "(InfixOp (Literal 1) + (InfixOp (Literal 2) * (Literal 3)))",
        );
        assert_expr(
            "1 * 2 + 3",
            "(InfixOp (InfixOp (Literal 1) * (Literal 2)) + (Literal 3))",
        );
    }

    #[test]
    fn equal_levels_associate_left() {
        assert_expr(
            "1 - 2 - 3",
            "(InfixOp (InfixOp (Literal 1) - (Literal 2)) - (Literal 3))",
        );
        assert_expr(
            "a * b / c",
            "(InfixOp (InfixOp (Name a) * (Name b)) / (Name c))",
        );
    }

    #[test]
    fn right_associative_operator() {
        assert_expr(
            "2 ^ 3 ^ 4",
            "(InfixOp (Literal 2) ^ (InfixOp (Literal 3) ^ (Literal 4)))",
        );
    }

    #[test]
    fn three_levels_mixed() {
        // ^ (4) over * (2) over + (1)
        assert_expr(
            "1 + 2 ^ 3 * 4",
            "(InfixOp (Literal 1) + (InfixOp (InfixOp (Literal 2) ^ (Literal 3)) * (Literal 4)))",
        );
    }

    #[test]
    fn parentheses_override_precedence() {
        assert_expr(
            "(1 + 2) * 3",
            "(InfixOp (Paren ( (InfixOp (Literal 1) + (Literal 2)) )) * (Literal 3))",
        );
        assert_expr("((x))", "(Paren ( (Paren ( (Name x) )) ))");
    }
}

mod prefix {
    use super::*;

    #[test]
    fn binds_tighter_than_lower_levels() {
        // prefix `-` is level 3: tighter than `*` (2) ...
        assert_expr("-a * b", "(InfixOp (PrefixOp - (Name a)) * (Name b))");
        assert_expr("-a + b", "(InfixOp (PrefixOp - (Name a)) + (Name b))");
    }

    #[test]
    fn looser_than_higher_levels() {
        // ... but looser than `^` (4)
        assert_expr("-a ^ b", "(PrefixOp - (InfixOp (Name a) ^ (Name b)))");
    }

    #[test]
    fn repeats() {
        assert_expr("- - a", "(PrefixOp - (PrefixOp - (Name a)))");
    }

    #[test]
    fn operand_of_an_infix_rhs() {
        assert_expr("a * -b", "(InfixOp (Name a) * (PrefixOp - (Name b)))");
        assert_expr("a - -b", "(InfixOp (Name a) - (PrefixOp - (Name b)))");
    }
}

mod postfix {
    use super::*;

    #[test]
    fn simple() {
        assert_expr("a!", "(PostfixOp (Name a) !)");
    }

    #[test]
    fn binds_tighter_than_everything_else() {
        assert_expr("a * b!", "(InfixOp (Name a) * (PostfixOp (Name b) !))");
        assert_expr("-a!", "(PrefixOp - (PostfixOp (Name a) !))");
        assert_expr("a ^ b!", "(InfixOp (Name a) ^ (PostfixOp (Name b) !))");
    }

    #[test]
    fn chains() {
        assert_expr("a!!", "(PostfixOp (PostfixOp (Name a) !) !)");
    }

    #[test]
    fn postfix_with_a_tail_parsed_by_the_grammar() {
        assert_expr("a[1]", "(PostfixOp (Name a) [ (Literal 1) ])");
        assert_expr(
            "a[1][2]",
            "(PostfixOp (PostfixOp (Name a) [ (Literal 1) ]) [ (Literal 2) ])",
        );
        // the index is a full expression
        assert_expr(
            "a[1 + 2]!",
            "(PostfixOp (PostfixOp (Name a) [ (InfixOp (Literal 1) + (Literal 2)) ]) !)",
        );
    }

    #[test]
    fn applies_to_a_parenthesised_expression() {
        assert_expr(
            "(a + b)!",
            "(PostfixOp (Paren ( (InfixOp (Name a) + (Name b)) )) !)",
        );
    }
}

mod stops {
    use super::*;

    #[test]
    fn expression_ends_at_a_stop_token() {
        let p = parse_ok("#a = #test.exprs<a + b, c * d>;");
        assert_eq!(p.count(K::InfixOp), 2);
        assert_eq!(p.count(K::Error), 0);
    }

    #[test]
    fn missing_operand_before_a_stop_does_not_eat_it() {
        let p = parse("#a = #test.exprs<a +, c>;\n#b = 1;");
        assert_eq!(p.error_count(), 1, "{}", p.diagnostics);
        assert_eq!(p.count(K::AttrAlias), 2);
        // `c` still parsed as the second element: the `,` was not swallowed
        // names: alias `a`, `test.exprs`, atoms `a` and `c`, and alias `b`
        assert_eq!(p.count(K::Name), 5);
        super::super::assert_lossless(&p);
    }

    #[test]
    fn missing_operand_at_the_closing_stop() {
        let p = parse("#a = #test.expr<1 + >;\n#b = 1;");
        assert_eq!(p.error_count(), 1, "{}", p.diagnostics);
        assert_eq!(p.count(K::AttrAlias), 2);
        super::super::assert_lossless(&p);
    }
}

mod errors {
    use super::*;

    #[test]
    fn missing_operand_is_one_error_node() {
        let p = parse("#a = #test.expr<1 + ? >;");
        assert_eq!(p.error_count(), 1, "{}", p.diagnostics);
        assert_eq!(p.count(K::Error), 1);
        super::super::assert_lossless(&p);
    }

    #[test]
    fn empty_expression() {
        let p = parse("#a = #test.expr<>;\n#b = 1;");
        assert_eq!(p.error_count(), 1, "{}", p.diagnostics);
        assert_eq!(p.count(K::AttrAlias), 2);
    }

    #[test]
    fn unclosed_index_and_paren() {
        for src in [
            "#a = #test.expr<a[1>;",
            "#a = #test.expr<(1 + 2>;",
            "#a = #test.expr<a[>;",
        ] {
            // the lexer repairs unbalanced brackets (E038), so the parser may see a balanced
            // stream; either way something is reported
            let p = parse(src);
            assert!(p.has_error || !p.diagnostics.is_empty(), "{src}");
            super::super::assert_lossless(&p);
        }
    }

    #[test]
    fn junk_everywhere_terminates() {
        for src in [
            "#a = #test.expr<",
            "#a = #test.expr<)))>;",
            "#a = #test.expr<^ ^ ^>;",
            "#a = #test.expr<! ! !>;",
            "#a = #test.expr<[[[>;",
            "#a = #test.expr<1 2 3>;",
            "#a = #test.exprs<,,,>;",
            "#a = #test.exprs<1 +, + 2, *>;",
        ] {
            let p = parse(src);
            super::super::assert_lossless(&p);
        }
    }
}

mod limits {
    use super::*;

    #[test]
    fn nesting_limit_applies_to_parentheses_prefix_and_right_associativity() {
        for depth in [200, 5_000, 50_000] {
            for src in [
                format!("{}1{}", "(".repeat(depth), ")".repeat(depth)),
                format!("{}1", "- ".repeat(depth)),
                format!("1{}", " ^ 1".repeat(depth)),
            ] {
                let p = parse(&format!("#a = #test.expr<{src}>;"));
                assert!(p.has_error, "depth {depth} should be rejected");
                super::super::assert_lossless(&p);
            }
        }
    }

    #[test]
    fn within_the_limit_is_fine() {
        assert!(
            parse(&format!(
                "#a = #test.expr<{}1{}>;",
                "(".repeat(100),
                ")".repeat(100)
            ))
            .is_clean()
        );
        assert!(parse(&format!("#a = #test.expr<{}1>;", "- ".repeat(100))).is_clean());
    }

    #[test]
    fn long_left_associative_chains_are_a_loop() {
        // would overflow the stack if each `+` recursed
        let src = format!("1{}", " + 1".repeat(3_000));
        let p = parse(&format!("#a = #test.expr<{src}>;"));
        assert!(p.is_clean(), "{}", p.diagnostics);
        assert_eq!(p.count(K::InfixOp), 3_000);
    }

    #[test]
    fn operator_levels_are_validated_at_construction() {
        use crate::parser::cst::expr::{Infix, MAX_PREC};
        let ok = Infix::left(MAX_PREC, 1);
        assert_eq!((ok.l_bp, ok.r_bp), (MAX_PREC * 2, MAX_PREC * 2 + 1));
        let r = Infix::right(3, 2);
        assert_eq!((r.l_bp, r.r_bp, r.tokens), (7, 6, 2));
        assert!(std::panic::catch_unwind(|| Infix::left(0, 1)).is_err());
        assert!(std::panic::catch_unwind(|| Infix::left(MAX_PREC + 1, 1)).is_err());
    }
}
