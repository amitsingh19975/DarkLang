//! Affine dialect store: hash-consing, simplification, validation, printing, evaluation.

use std::sync::Arc;

use crate::parser::{
    dialects::affine::{
        AffineBinOp, AffineDialect, AffineError, AffineExpr, AffineExprId, AffineStore,
    },
    ir::context::Context,
};

fn store() -> AffineStore {
    AffineStore::default()
}

fn show(s: &AffineStore, e: AffineExprId) -> String {
    s.display_expr(e).to_string()
}

mod interning {
    use super::*;

    #[test]
    fn equal_expressions_share_an_id() {
        let s = store();
        let a = s.add(s.dim(0), s.symbol(0)).unwrap();
        let b = s.add(s.dim(0), s.symbol(0)).unwrap();
        assert_eq!(a, b);
        assert_ne!(a, s.add(s.dim(1), s.symbol(0)).unwrap());
    }

    #[test]
    fn leaves_are_interned() {
        let s = store();
        assert_eq!(s.dim(3), s.dim(3));
        assert_eq!(s.symbol(1), s.symbol(1));
        assert_eq!(s.constant(-7), s.constant(-7));
        assert_ne!(s.dim(0), s.symbol(0));
    }

    #[test]
    fn maps_and_sets_are_interned() {
        let s = store();
        let r = s.add(s.dim(0), s.symbol(0)).unwrap();
        let m1 = s.make_map(1, 1, [r]).unwrap();
        let m2 = s.make_map(1, 1, [r]).unwrap();
        assert_eq!(m1, m2);
        assert_ne!(m1, s.make_map(1, 2, [r]).unwrap());

        let c = s.sub(s.dim(0), s.constant(5)).unwrap();
        assert_eq!(
            s.make_set(1, 0, [(c, false)]).unwrap(),
            s.make_set(1, 0, [(c, false)]).unwrap()
        );
        assert_ne!(
            s.make_set(1, 0, [(c, false)]).unwrap(),
            s.make_set(1, 0, [(c, true)]).unwrap()
        );
    }

    #[test]
    fn identity_map() {
        let s = store();
        let m = s.identity_map(3);
        assert_eq!(
            s.display_map(m).to_string(),
            "affine.map<(d0, d1, d2) -> (d0, d1, d2)>"
        );
        assert_eq!(m, s.identity_map(3));
    }

    #[test]
    fn available_through_the_context_and_dialect_init() {
        let ctx = Context::new();
        ctx.register_dialect(Arc::new(AffineDialect));
        let a = ctx.extension::<AffineStore>();
        let b = ctx.extension::<AffineStore>();
        assert!(Arc::ptr_eq(&a, &b), "one store per context");
        let id = a.dim(0);
        assert_eq!(b.dim(0), id);
    }
}

mod simplification {
    use super::*;

    #[test]
    fn constants_fold() {
        let s = store();
        let (two, three) = (s.constant(2), s.constant(3));
        assert_eq!(s.add(two, three).unwrap(), s.constant(5));
        assert_eq!(s.mul(two, three).unwrap(), s.constant(6));
        assert_eq!(s.sub(two, three).unwrap(), s.constant(-1));
        assert_eq!(s.floordiv(s.constant(-7), two).unwrap(), s.constant(-4));
        assert_eq!(s.ceildiv(s.constant(-7), two).unwrap(), s.constant(-3));
        assert_eq!(s.rem(s.constant(-7), three).unwrap(), s.constant(2));
    }

    #[test]
    fn identities() {
        let s = store();
        let x = s.dim(0);
        assert_eq!(s.add(x, s.constant(0)).unwrap(), x);
        assert_eq!(s.add(s.constant(0), x).unwrap(), x);
        assert_eq!(s.mul(x, s.constant(1)).unwrap(), x);
        assert_eq!(s.mul(s.constant(1), x).unwrap(), x);
        assert_eq!(s.mul(x, s.constant(0)).unwrap(), s.constant(0));
        assert_eq!(s.floordiv(x, s.constant(1)).unwrap(), x);
        assert_eq!(s.ceildiv(x, s.constant(1)).unwrap(), x);
        assert_eq!(s.rem(x, s.constant(1)).unwrap(), s.constant(0));
    }

    #[test]
    fn constant_moves_to_the_right() {
        let s = store();
        let x = s.dim(0);
        assert_eq!(
            s.add(s.constant(4), x).unwrap(),
            s.add(x, s.constant(4)).unwrap()
        );
        assert_eq!(
            s.mul(s.constant(4), x).unwrap(),
            s.mul(x, s.constant(4)).unwrap()
        );
    }

    #[test]
    fn constants_reassociate() {
        let s = store();
        let x = s.dim(0);
        let a = s
            .add(s.add(x, s.constant(1)).unwrap(), s.constant(2))
            .unwrap();
        assert_eq!(a, s.add(x, s.constant(3)).unwrap());

        let m = s
            .mul(s.mul(x, s.constant(2)).unwrap(), s.constant(3))
            .unwrap();
        assert_eq!(m, s.mul(x, s.constant(6)).unwrap());

        // (x + 1) + y -> (x + y) + 1, and x + (y + 1) too
        let (x, y) = (s.dim(0), s.dim(1));
        let l = s.add(s.add(x, s.constant(1)).unwrap(), y).unwrap();
        let r = s.add(x, s.add(y, s.constant(1)).unwrap()).unwrap();
        assert_eq!(l, r);
        assert_eq!(show(&s, l), "d0 + d1 + 1");
    }

    #[test]
    fn x_plus_x_is_two_x() {
        let s = store();
        let x = s.dim(0);
        assert_eq!(s.add(x, x).unwrap(), s.mul(x, s.constant(2)).unwrap());
    }

    #[test]
    fn division_by_a_divisor_of_the_multiplier() {
        let s = store();
        let x = s.dim(0);
        let six_x = s.mul(x, s.constant(6)).unwrap();
        assert_eq!(
            s.floordiv(six_x, s.constant(3)).unwrap(),
            s.mul(x, s.constant(2)).unwrap()
        );
        assert_eq!(
            s.ceildiv(six_x, s.constant(3)).unwrap(),
            s.mul(x, s.constant(2)).unwrap()
        );
        assert_eq!(s.rem(six_x, s.constant(3)).unwrap(), s.constant(0));
        // 4 does not divide 6: left alone
        assert!(matches!(
            s.expr(s.floordiv(six_x, s.constant(4)).unwrap()),
            AffineExpr::Binary {
                op: AffineBinOp::FloorDiv,
                ..
            }
        ));
    }

    #[test]
    fn division_chains_merge() {
        let s = store();
        let x = s.dim(0);
        let chained = s
            .floordiv(s.floordiv(x, s.constant(2)).unwrap(), s.constant(3))
            .unwrap();
        assert_eq!(chained, s.floordiv(x, s.constant(6)).unwrap());
        let chained = s
            .ceildiv(s.ceildiv(x, s.constant(2)).unwrap(), s.constant(3))
            .unwrap();
        assert_eq!(chained, s.ceildiv(x, s.constant(6)).unwrap());
    }

    #[test]
    fn nested_mod_with_divisible_modulus() {
        let s = store();
        let x = s.dim(0);
        let inner = s.rem(x, s.constant(8)).unwrap();
        assert_eq!(
            s.rem(inner, s.constant(4)).unwrap(),
            s.rem(x, s.constant(4)).unwrap()
        );
        // 8 is not a multiple of 3: kept
        let kept = s.rem(inner, s.constant(3)).unwrap();
        assert_eq!(show(&s, kept), "d0 mod 8 mod 3");
    }

    #[test]
    fn symbolic_divisors_are_kept() {
        let s = store();
        let e = s.floordiv(s.dim(0), s.symbol(0)).unwrap();
        assert_eq!(show(&s, e), "d0 floordiv s0");
    }
}

mod errors {
    use super::*;

    #[test]
    fn product_of_dimensions_is_not_affine() {
        let s = store();
        assert_eq!(s.mul(s.dim(0), s.dim(1)), Err(AffineError::NonAffineMul));
        let sum = s.add(s.dim(0), s.constant(1)).unwrap();
        assert_eq!(s.mul(sum, s.dim(1)), Err(AffineError::NonAffineMul));
    }

    #[test]
    fn symbol_times_dimension_is_fine() {
        let s = store();
        let e = s.mul(s.symbol(0), s.dim(0)).unwrap();
        assert_eq!(show(&s, e), "d0 * s0", "symbolic side goes on the right");
    }

    #[test]
    fn dimensional_divisor() {
        let s = store();
        for f in [
            AffineStore::floordiv,
            AffineStore::ceildiv,
            AffineStore::rem,
        ] {
            assert_eq!(
                f(&s, s.dim(0), s.dim(1)),
                Err(AffineError::NonAffineDivisor)
            );
        }
    }

    #[test]
    fn non_positive_constant_divisor() {
        let s = store();
        for d in [0, -1, -8] {
            for f in [
                AffineStore::floordiv,
                AffineStore::ceildiv,
                AffineStore::rem,
            ] {
                assert_eq!(
                    f(&s, s.dim(0), s.constant(d)),
                    Err(AffineError::NonPositiveDivisor(d))
                );
            }
        }
    }

    #[test]
    fn folding_overflow_is_reported() {
        let s = store();
        let big = s.constant(i64::MAX);
        assert_eq!(s.add(big, s.constant(1)), Err(AffineError::Overflow));
        assert_eq!(s.mul(big, s.constant(2)), Err(AffineError::Overflow));
    }

    #[test]
    fn map_and_set_arity_is_checked() {
        let s = store();
        let d1 = s.dim(1);
        assert_eq!(
            s.make_map(1, 0, [d1]),
            Err(AffineError::OutOfRange {
                kind: "dimension",
                pos: 1,
                arity: 1
            })
        );
        assert_eq!(
            s.make_map(1, 1, [s.symbol(1)]),
            Err(AffineError::OutOfRange {
                kind: "symbol",
                pos: 1,
                arity: 1
            })
        );
        assert_eq!(
            s.make_set(0, 0, [(s.dim(0), false)]),
            Err(AffineError::OutOfRange {
                kind: "dimension",
                pos: 0,
                arity: 0
            })
        );
        assert!(
            s.make_map(2, 1, [s.add(s.dim(1), s.symbol(0)).unwrap()])
                .is_ok()
        );
    }

    #[test]
    fn set_needs_one_flag_per_constraint() {
        let s = store();
        let c = s.dim(0);
        assert_eq!(
            s.make_set_parts(1, 0, &[c, c], &[true]),
            Err(AffineError::ConstraintFlagMismatch {
                constraints: 2,
                flags: 1
            })
        );
        assert!(s.make_set_parts(1, 0, &[c], &[true]).is_ok());
    }

    #[test]
    fn errors_have_readable_messages() {
        assert!(AffineError::NonAffineMul.to_string().contains("not affine"));
        assert!(
            AffineError::NonPositiveDivisor(-2)
                .to_string()
                .contains("-2")
        );
    }
}

mod printing {
    use super::*;

    #[test]
    fn leaves() {
        let s = store();
        assert_eq!(show(&s, s.dim(2)), "d2");
        assert_eq!(show(&s, s.symbol(0)), "s0");
        assert_eq!(show(&s, s.constant(-4)), "-4");
    }

    #[test]
    fn sums_and_differences() {
        let s = store();
        let (d0, d1, s0) = (s.dim(0), s.dim(1), s.symbol(0));
        assert_eq!(show(&s, s.add(d0, s0).unwrap()), "d0 + s0");
        assert_eq!(show(&s, s.sub(d0, s0).unwrap()), "d0 - s0");
        assert_eq!(show(&s, s.sub(d0, s.constant(3)).unwrap()), "d0 - 3");
        assert_eq!(show(&s, s.add(d0, s.constant(3)).unwrap()), "d0 + 3");
        let two_s0 = s.mul(s0, s.constant(2)).unwrap();
        assert_eq!(show(&s, s.sub(d0, two_s0).unwrap()), "d0 - s0 * 2");
        assert_eq!(
            show(&s, s.add(s.add(d0, d1).unwrap(), s0).unwrap()),
            "d0 + d1 + s0"
        );
    }

    #[test]
    fn precedence_and_parentheses() {
        let s = store();
        let (d0, d1, s0) = (s.dim(0), s.dim(1), s.symbol(0));
        let sum = s.add(d0, d1).unwrap();
        assert_eq!(
            show(&s, s.mul(sum, s.constant(2)).unwrap()),
            "(d0 + d1) * 2"
        );
        assert_eq!(
            show(&s, s.floordiv(sum, s.constant(2)).unwrap()),
            "(d0 + d1) floordiv 2"
        );
        // product on the right of a sum needs no parentheses, a sum on the right does
        let prod = s.mul(d1, s.constant(4)).unwrap();
        assert_eq!(show(&s, s.add(d0, prod).unwrap()), "d0 + d1 * 4");
        assert_eq!(
            show(&s, s.add(d0, s.add(d1, s0).unwrap()).unwrap()),
            "d0 + (d1 + s0)"
        );
        // right operand of a strong operator that is itself binary keeps its parentheses
        let sym_prod = s.mul(s0, s.constant(2)).unwrap();
        assert_eq!(
            show(&s, s.floordiv(d0, sym_prod).unwrap()),
            "d0 floordiv (s0 * 2)"
        );
    }

    #[test]
    fn division_keywords() {
        let s = store();
        let d0 = s.dim(0);
        assert_eq!(
            show(&s, s.floordiv(d0, s.constant(4)).unwrap()),
            "d0 floordiv 4"
        );
        assert_eq!(
            show(&s, s.ceildiv(d0, s.constant(4)).unwrap()),
            "d0 ceildiv 4"
        );
        assert_eq!(show(&s, s.rem(d0, s.constant(4)).unwrap()), "d0 mod 4");
    }

    #[test]
    fn negation() {
        let s = store();
        let d0 = s.dim(0);
        assert_eq!(show(&s, s.neg(d0).unwrap()), "d0 * -1");
        assert_eq!(show(&s, s.sub(s.dim(1), d0).unwrap()), "d1 - d0");
        let sum = s.add(d0, s.symbol(0)).unwrap();
        assert_eq!(show(&s, s.sub(s.dim(1), sum).unwrap()), "d1 - (d0 + s0)");
    }

    #[test]
    fn maps() {
        let s = store();
        let r0 = s.add(s.dim(0), s.symbol(0)).unwrap();
        let r1 = s.floordiv(s.dim(1), s.constant(4)).unwrap();
        let m = s.make_map(2, 1, [r0, r1]).unwrap();
        assert_eq!(
            s.display_map(m).to_string(),
            "affine.map<(d0, d1)[s0] -> (d0 + s0, d1 floordiv 4)>"
        );
    }

    #[test]
    fn map_without_symbols_or_results() {
        let s = store();
        assert_eq!(
            s.display_map(s.make_map(0, 0, []).unwrap()).to_string(),
            "affine.map<() -> ()>"
        );
        let c = s.constant(7);
        assert_eq!(
            s.display_map(s.make_map(1, 0, [c]).unwrap()).to_string(),
            "affine.map<(d0) -> (7)>"
        );
    }

    #[test]
    fn sets() {
        let s = store();
        let ge = s.sub(s.dim(0), s.constant(5)).unwrap();
        let eq = s.symbol(0);
        let set = s.make_set(1, 1, [(ge, false), (eq, true)]).unwrap();
        assert_eq!(
            s.display_set(set).to_string(),
            "affine.set<(d0)[s0] : (d0 - 5 >= 0, s0 == 0)>"
        );
    }
}

mod evaluation {
    use super::*;

    #[test]
    fn floor_ceil_and_mod_semantics() {
        let s = store();
        let d0 = s.dim(0);
        let f = s.floordiv(d0, s.constant(3)).unwrap();
        let c = s.ceildiv(d0, s.constant(3)).unwrap();
        let m = s.rem(d0, s.constant(3)).unwrap();
        for (x, floor, ceil, rem) in [
            (7, 2, 3, 1),
            (-7, -3, -2, 2),
            (6, 2, 2, 0),
            (-6, -2, -2, 0),
            (0, 0, 0, 0),
        ] {
            assert_eq!(s.eval(f, &[x], &[]), Some(floor), "floordiv {x}");
            assert_eq!(s.eval(c, &[x], &[]), Some(ceil), "ceildiv {x}");
            assert_eq!(s.eval(m, &[x], &[]), Some(rem), "mod {x}");
        }
    }

    #[test]
    fn division_by_a_zero_symbol_is_none() {
        let s = store();
        let e = s.floordiv(s.dim(0), s.symbol(0)).unwrap();
        assert_eq!(s.eval(e, &[5], &[0]), None);
        assert_eq!(s.eval(e, &[5], &[2]), Some(2));
    }

    #[test]
    fn missing_values_are_none() {
        let s = store();
        assert_eq!(s.eval(s.dim(1), &[1], &[]), None);
        assert_eq!(s.eval(s.symbol(0), &[], &[]), None);
    }

    #[test]
    fn map_and_set() {
        let s = store();
        let r0 = s.add(s.dim(0), s.symbol(0)).unwrap();
        let r1 = s.mul(s.dim(1), s.constant(2)).unwrap();
        let m = s.make_map(2, 1, [r0, r1]).unwrap();
        assert_eq!(s.eval_map(m, &[3, 4], &[10]), Some(vec![13, 8]));

        let ge = s.sub(s.dim(0), s.constant(5)).unwrap();
        let set = s.make_set(1, 0, [(ge, false)]).unwrap();
        assert_eq!(s.set_contains(set, &[5], &[]), Some(true));
        assert_eq!(s.set_contains(set, &[4], &[]), Some(false));
    }
}

/// Random expression trees: the simplifying builders must never change the value.
mod property {
    use super::*;

    #[derive(Clone, Debug)]
    enum Ast {
        C(i64),
        D(u32),
        S(u32),
        Add(Box<Ast>, Box<Ast>),
        Mul(Box<Ast>, Box<Ast>),
        Floor(Box<Ast>, Box<Ast>),
        Ceil(Box<Ast>, Box<Ast>),
        Mod(Box<Ast>, Box<Ast>),
    }

    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }
        fn below(&mut self, n: u64) -> u64 {
            self.next() % n
        }
    }

    /// Symbolic-or-constant expression (legal as a multiplier or divisor).
    fn gen_sym(r: &mut Rng, depth: u32, positive: bool) -> Ast {
        match r.below(if depth == 0 { 2 } else { 3 }) {
            0 => Ast::C(if positive {
                1 + r.below(6) as i64
            } else {
                r.below(11) as i64 - 5
            }),
            1 => Ast::S(r.below(2) as u32),
            _ => Ast::Add(
                Box::new(gen_sym(r, depth - 1, positive)),
                Box::new(gen_sym(r, depth - 1, positive)),
            ),
        }
    }

    fn gen_expr(r: &mut Rng, depth: u32) -> Ast {
        if depth == 0 {
            return match r.below(3) {
                0 => Ast::C(r.below(11) as i64 - 5),
                1 => Ast::D(r.below(3) as u32),
                _ => Ast::S(r.below(2) as u32),
            };
        }
        let lhs = Box::new(gen_expr(r, depth - 1));
        match r.below(6) {
            0 | 1 => Ast::Add(lhs, Box::new(gen_expr(r, depth - 1))),
            2 => Ast::Mul(lhs, Box::new(gen_sym(r, 1, false))),
            3 => Ast::Floor(lhs, Box::new(gen_sym(r, 1, true))),
            4 => Ast::Ceil(lhs, Box::new(gen_sym(r, 1, true))),
            _ => Ast::Mod(lhs, Box::new(gen_sym(r, 1, true))),
        }
    }

    /// Reference semantics, written independently of the store.
    fn naive(a: &Ast, d: &[i64], s: &[i64]) -> Option<i64> {
        Some(match a {
            Ast::C(v) => *v,
            Ast::D(p) => d[*p as usize],
            Ast::S(p) => s[*p as usize],
            Ast::Add(x, y) => naive(x, d, s)?.checked_add(naive(y, d, s)?)?,
            Ast::Mul(x, y) => naive(x, d, s)?.checked_mul(naive(y, d, s)?)?,
            Ast::Floor(x, y) => {
                let (n, m) = (naive(x, d, s)?, naive(y, d, s)?);
                if m == 0 {
                    return None;
                }
                (n as f64 / m as f64).floor() as i64
            }
            Ast::Ceil(x, y) => {
                let (n, m) = (naive(x, d, s)?, naive(y, d, s)?);
                if m == 0 {
                    return None;
                }
                (n as f64 / m as f64).ceil() as i64
            }
            Ast::Mod(x, y) => {
                let (n, m) = (naive(x, d, s)?, naive(y, d, s)?);
                if m == 0 {
                    return None;
                }
                n - m * (n as f64 / m as f64).floor() as i64
            }
        })
    }

    fn build(st: &AffineStore, a: &Ast) -> Result<AffineExprId, AffineError> {
        match a {
            Ast::C(v) => Ok(st.constant(*v)),
            Ast::D(p) => Ok(st.dim(*p)),
            Ast::S(p) => Ok(st.symbol(*p)),
            Ast::Add(x, y) => st.add(build(st, x)?, build(st, y)?),
            Ast::Mul(x, y) => st.mul(build(st, x)?, build(st, y)?),
            Ast::Floor(x, y) => st.floordiv(build(st, x)?, build(st, y)?),
            Ast::Ceil(x, y) => st.ceildiv(build(st, x)?, build(st, y)?),
            Ast::Mod(x, y) => st.rem(build(st, x)?, build(st, y)?),
        }
    }

    #[test]
    fn simplified_expressions_evaluate_like_the_reference() {
        let st = store();
        let mut rng = Rng(0x9E3779B97F4A7C15);
        let points: Vec<([i64; 3], [i64; 2])> = (0..24)
            .map(|_| {
                let mut v = || rng.below(41) as i64 - 20;
                ([v(), v(), v()], [v(), v()])
            })
            .collect();

        let (mut built, mut skipped) = (0, 0);
        for _ in 0..4000 {
            let ast = gen_expr(&mut rng, 3);
            let Ok(id) = build(&st, &ast) else {
                skipped += 1;
                continue;
            };
            built += 1;
            for (d, s) in &points {
                // the divisor may be a symbol that is zero or negative here; the store
                // only promises equal results where the reference is defined
                if let Some(expected) = naive(&ast, d, s) {
                    assert_eq!(
                        st.eval(id, d, s),
                        Some(expected),
                        "{ast:?} => {} at d={d:?} s={s:?}",
                        show(&st, id)
                    );
                }
            }
        }
        assert!(
            built > 2000,
            "generator too restrictive: built {built}, skipped {skipped}"
        );
    }

    #[test]
    fn building_twice_gives_the_same_id() {
        let st = store();
        let mut rng = Rng(42);
        for _ in 0..500 {
            let ast = gen_expr(&mut rng, 3);
            if let Ok(a) = build(&st, &ast) {
                assert_eq!(a, build(&st, &ast).unwrap(), "{ast:?}");
            }
        }
    }
}

// MARK: Parser

use super::{Parsed, parse, parse_ok};
use crate::parser::{
    cst::{NodeId, node::NodeKind as K},
    dialects::affine::{AffineAttr, ElabError, ElabErrorKind, elaborate_attr},
};

/// The `AttrValue` node that holds an `affine.*<…>` literal.
fn affine_attr(p: &Parsed) -> NodeId {
    p.nodes(K::AttrValue)
        .into_iter()
        .find(|&n| p.child_kinds(n).contains(&K::AttrDialect))
        .expect("an affine attribute value")
}

/// Parse `#a = <src>;`, elaborate, and print canonically.
fn canon(src: &str) -> Result<String, ElabError> {
    let p = parse_ok(&format!("#a = #{src};"));
    let store = store();
    Ok(
        match elaborate_attr(&p.cst, &p.buf, &store, affine_attr(&p))? {
            AffineAttr::Map(m) => store.display_map(m).to_string(),
            AffineAttr::Set(s) => store.display_set(s).to_string(),
        },
    )
}

#[track_caller]
fn err_kind(src: &str) -> ElabErrorKind {
    canon(src).expect_err(src).kind
}

mod cst_shape {
    use super::*;

    #[test]
    fn map_shape() {
        super::super::assert_shape(
            "#a = #affine.map<(d0) -> (d0 + 1)>;",
            "(Module (AttrAlias # (Name a) = (AliasValue (AttrValue # (Name affine . map) \
             (AttrDialect < (ExprList ( (Name d0) )) -> \
             (ExprList ( (InfixOp (Name d0) + (Literal 1)) )) >))) ;))",
        );
    }

    #[test]
    fn set_shape_uses_two_eq_tokens_for_equality() {
        super::super::assert_shape(
            "#a = #affine.set<(d0) : (d0 == 0)>;",
            "(Module (AttrAlias # (Name a) = (AliasValue (AttrValue # (Name affine . set) \
             (AttrDialect < (ExprList ( (Name d0) )) : \
             (ExprList ( (InfixOp (Name d0) = = (Literal 0)) )) >))) ;))",
        );
    }

    #[test]
    fn symbols_are_a_second_list() {
        let p = parse_ok("#a = #affine.map<(d0, d1)[s0, s1] -> (d0)>;");
        assert_eq!(p.count(K::ExprList), 3);
        assert_eq!(p.count(K::Name), 1 + 1 + 2 + 2 + 1); // alias, `affine.map`, dims, symbols, d0
    }

    #[test]
    fn precedence_is_encoded_in_the_tree() {
        let p = parse_ok("#a = #affine.map<(d0, d1) -> (d0 + d1 * 2)>;");
        // `+` is the outer node, `*` nests under its right operand
        let infix = p.nodes(K::InfixOp);
        assert_eq!(infix.len(), 2);
        assert_eq!(p.text(infix[0]), "d0 + d1 * 2");
        assert_eq!(p.text(infix[1]), "d1 * 2");
    }

    #[test]
    fn operators_are_left_associative() {
        let p = parse_ok("#a = #affine.map<(d0) -> (d0 - 1 - 2)>;");
        let infix = p.nodes(K::InfixOp);
        assert_eq!(p.text(infix[0]), "d0 - 1 - 2");
        assert_eq!(p.text(infix[1]), "d0 - 1");
    }

    #[test]
    fn unary_minus_and_parentheses() {
        let p = parse_ok("#a = #affine.map<(d0) -> (-(d0 + 1))>;");
        assert_eq!(p.count(K::PrefixOp), 1);
        assert_eq!(p.count(K::Paren), 1);
    }

    #[test]
    fn usable_as_alias_dict_value_and_list_element() {
        let p = parse_ok(
            "#m = #affine.map<(d0) -> (d0)>;\n\
             #d = { layout = #affine.map<(d0, d1) -> (d1, d0)>, dom = #affine.set<(d0) : (d0 >= 0)> };\n\
             #l = [#affine.map<() -> ()>, #m];",
        );
        assert_eq!(p.count(K::AttrDialect), 4);
        assert_eq!(p.count(K::AttrRef), 1);
    }

    #[test]
    fn plain_dialect_names_still_parse_generically() {
        // not `affine.map` / `affine.set`: the dialect declines
        let p = parse_ok("#a = #affine.other<1, 2>;");
        assert_eq!(p.count(K::AttrDialect), 1);
        assert_eq!(p.count(K::Literal), 2);
    }
}

mod elaboration {
    use super::*;

    #[track_caller]
    fn same(src: &str) {
        assert_eq!(canon(src).as_deref(), Ok(src), "{src}");
    }

    #[track_caller]
    fn becomes(src: &str, expected: &str) {
        assert_eq!(canon(src).as_deref(), Ok(expected), "{src}");
    }

    #[test]
    fn canonical_maps_print_as_written() {
        same("affine.map<(d0)[s0] -> (d0 + s0)>");
        same("affine.map<(d0, d1) -> (d0, d1)>");
        same("affine.map<(d0, d1, d2) -> (d2, d0, d1)>");
        same("affine.map<(d0, d1)[s0] -> (d0 + s0, d1 floordiv 2)>");
        same("affine.map<(d0) -> (d0 floordiv 4, d0 mod 4, d0 ceildiv 8)>");
        same("affine.map<(d0, d1)[s0, s1] -> ((d0 + d1) * 2, d0 - s0, d1 - (s0 + s1))>");
        same("affine.map<(d0)[s0] -> (d0 * s0, d0 floordiv s0)>");
        same("affine.map<(d0) -> (d0 floordiv 4 mod 2)>");
        same("affine.map<(d0) -> (7)>");
        same("affine.map<() -> ()>");
        same("affine.map<()[s0] -> (s0)>");
    }

    #[test]
    fn canonical_sets_print_as_written() {
        same("affine.set<(d0) : (d0 >= 0)>");
        same("affine.set<(d0)[s0] : (d0 - 5 >= 0, s0 == 0)>");
        same("affine.set<(d0, d1)[s0] : (d0 - 5 >= 0, s0 - d1 - 1 >= 0, d0 - d1 == 0)>");
        same("affine.set<(d0) : ()>");
    }

    #[test]
    fn names_are_renumbered_by_position() {
        becomes(
            "affine.map<(i, j)[n] -> (i + n, j floordiv 2)>",
            "affine.map<(d0, d1)[s0] -> (d0 + s0, d1 floordiv 2)>",
        );
        becomes(
            "affine.map<(row, col)[stride] -> (row * stride + col)>",
            "affine.map<(d0, d1)[s0] -> (d0 * s0 + d1)>",
        );
    }

    #[test]
    fn expressions_simplify() {
        becomes(
            "affine.map<(d0) -> (d0 * 1 + 0)>",
            "affine.map<(d0) -> (d0)>",
        );
        becomes(
            "affine.map<(d0) -> (d0 + 1 + 2)>",
            "affine.map<(d0) -> (d0 + 3)>",
        );
        becomes(
            "affine.map<(d0) -> (d0 - 1 - 2)>",
            "affine.map<(d0) -> (d0 - 3)>",
        );
        becomes("affine.map<(d0) -> ((d0))>", "affine.map<(d0) -> (d0)>");
        becomes(
            "affine.map<(d0) -> (2 + 3 * 4)>",
            "affine.map<(d0) -> (14)>",
        );
        becomes(
            "affine.map<(d0) -> (d0 * 6 floordiv 3)>",
            "affine.map<(d0) -> (d0 * 2)>",
        );
        becomes("affine.map<(d0) -> (-d0)>", "affine.map<(d0) -> (d0 * -1)>");
        becomes(
            "affine.map<(d0, d1) -> (d1 - d0)>",
            "affine.map<(d0, d1) -> (d1 - d0)>",
        );
    }

    #[test]
    fn precedence_and_associativity() {
        becomes(
            "affine.map<(d0, d1) -> (d0 + d1 * 2)>",
            "affine.map<(d0, d1) -> (d0 + d1 * 2)>",
        );
        becomes(
            "affine.map<(d0, d1) -> ((d0 + d1) * 2)>",
            "affine.map<(d0, d1) -> ((d0 + d1) * 2)>",
        );
        becomes(
            "affine.map<(d0) -> (d0 + 8 floordiv 4)>",
            "affine.map<(d0) -> (d0 + 2)>",
        );
        // `a floordiv b * c` is `(a floordiv b) * c`, not `a floordiv (b * c)`
        becomes(
            "affine.map<(d0) -> (d0 floordiv 2 * 3)>",
            "affine.map<(d0) -> (d0 floordiv 2 * 3)>",
        );
    }

    #[test]
    fn constraint_forms_normalise_to_zero_comparisons() {
        becomes(
            "affine.set<(d0) : (d0 >= 5)>",
            "affine.set<(d0) : (d0 - 5 >= 0)>",
        );
        becomes(
            "affine.set<(d0, d1) : (d0 <= d1)>",
            "affine.set<(d0, d1) : (d1 - d0 >= 0)>",
        );
        becomes(
            "affine.set<(d0) : (d0 == 3)>",
            "affine.set<(d0) : (d0 - 3 == 0)>",
        );
        becomes(
            "affine.set<(d0) : (5 >= d0)>",
            "affine.set<(d0) : (d0 * -1 + 5 >= 0)>",
        );
    }

    #[test]
    fn printing_then_parsing_gives_the_same_ids() {
        for src in [
            "affine.map<(i, j)[n] -> (i * n + j, (i + j) floordiv 2 mod n)>",
            "affine.map<(d0) -> (-d0 + 7, d0 ceildiv 3)>",
            "affine.set<(a, b)[c] : (a - b >= 0, c - a - 1 >= 0, a + b == 4)>",
        ] {
            let s = store();
            let first = parse_ok(&format!("#a = #{src};"));
            let a = elaborate_attr(&first.cst, &first.buf, &s, affine_attr(&first)).unwrap();
            let printed = match a {
                AffineAttr::Map(m) => s.display_map(m).to_string(),
                AffineAttr::Set(x) => s.display_set(x).to_string(),
            };
            let second = parse_ok(&format!("#a = #{printed};"));
            let b = elaborate_attr(&second.cst, &second.buf, &s, affine_attr(&second)).unwrap();
            assert_eq!(a, b, "{src} -> {printed}");
        }
    }

    #[test]
    fn spellings_of_one_map_intern_to_one_id() {
        let s = store();
        let ids: Vec<_> = [
            "affine.map<(d0)[s0] -> (d0 + s0)>",
            "affine.map<(x)[y] -> (x + y)>",
            "affine.map<(d0)[s0] -> ((d0 + s0))>",
            "affine.map<(d0)[s0] -> (d0 + s0 + 0)>",
        ]
        .iter()
        .map(|src| {
            let p = parse_ok(&format!("#a = #{src};"));
            elaborate_attr(&p.cst, &p.buf, &s, affine_attr(&p)).unwrap()
        })
        .collect();
        assert!(ids.windows(2).all(|w| w[0] == w[1]), "{ids:?}");
    }

    #[test]
    fn evaluates_after_elaboration() {
        let s = store();
        let p = parse_ok("#a = #affine.map<(i, j)[n] -> (i * n + j, j floordiv 2)>;");
        let AffineAttr::Map(m) = elaborate_attr(&p.cst, &p.buf, &s, affine_attr(&p)).unwrap()
        else {
            panic!("a map")
        };
        assert_eq!(s.eval_map(m, &[3, 5], &[10]), Some(vec![35, 2]));
    }

    #[test]
    fn set_membership_after_elaboration() {
        let s = store();
        let p = parse_ok("#a = #affine.set<(i)[n] : (i >= 0, n - i - 1 >= 0)>;");
        let AffineAttr::Set(set) = elaborate_attr(&p.cst, &p.buf, &s, affine_attr(&p)).unwrap()
        else {
            panic!("a set")
        };
        assert_eq!(s.set_contains(set, &[0], &[4]), Some(true));
        assert_eq!(s.set_contains(set, &[3], &[4]), Some(true));
        assert_eq!(s.set_contains(set, &[4], &[4]), Some(false));
        assert_eq!(s.set_contains(set, &[-1], &[4]), Some(false));
    }
}

mod elaboration_errors {
    use super::*;

    #[test]
    fn unknown_name() {
        assert_eq!(
            err_kind("affine.map<(d0) -> (x)>"),
            ElabErrorKind::UnknownName("x".into())
        );
        // a symbol used where only dimensions are declared
        assert_eq!(
            err_kind("affine.map<(d0) -> (s0)>"),
            ElabErrorKind::UnknownName("s0".into())
        );
    }

    #[test]
    fn duplicate_names() {
        assert_eq!(
            err_kind("affine.map<(d0, d0) -> (d0)>"),
            ElabErrorKind::DuplicateName("d0".into())
        );
        assert_eq!(
            err_kind("affine.map<(a)[a] -> (a)>"),
            ElabErrorKind::DuplicateName("a".into())
        );
    }

    #[test]
    fn non_affine_input() {
        assert_eq!(
            err_kind("affine.map<(d0, d1) -> (d0 * d1)>"),
            ElabErrorKind::Affine(AffineError::NonAffineMul)
        );
        assert_eq!(
            err_kind("affine.map<(d0, d1) -> (d0 floordiv d1)>"),
            ElabErrorKind::Affine(AffineError::NonAffineDivisor)
        );
        assert_eq!(
            err_kind("affine.map<(d0) -> (d0 floordiv 0)>"),
            ElabErrorKind::Affine(AffineError::NonPositiveDivisor(0))
        );
        assert_eq!(
            err_kind("affine.map<(d0) -> (d0 mod -2)>"),
            ElabErrorKind::Affine(AffineError::NonPositiveDivisor(-2))
        );
    }

    #[test]
    fn integer_out_of_range() {
        assert_eq!(
            err_kind("affine.map<() -> (99999999999999999999)>"),
            ElabErrorKind::BadNumber("99999999999999999999".into())
        );
    }

    #[test]
    fn errors_point_at_the_construct() {
        let e = canon("affine.map<(d0) -> (zz)>").unwrap_err();
        let p = parse_ok("#a = #affine.map<(d0) -> (zz)>;");
        assert_eq!(p.buf.get_token_text(e.at), "zz");
        assert!(e.to_string().contains("`zz`"));
    }

    #[test]
    fn syntax_errors_are_malformed_not_panics() {
        let p = parse("#a = #affine.map<(d0) -> (d0 + )>;");
        assert!(p.has_error);
        let s = store();
        let r = elaborate_attr(&p.cst, &p.buf, &s, affine_attr(&p));
        assert!(
            matches!(
                r,
                Err(ElabError {
                    kind: ElabErrorKind::Malformed,
                    ..
                })
            ),
            "{r:?}"
        );
    }
}

mod syntax_errors {
    use super::*;

    #[track_caller]
    fn one_error(src: &str) -> Parsed {
        let p = parse(src);
        assert_eq!(p.error_count(), 1, "{src}\n{}", p.diagnostics);
        super::super::assert_lossless(&p);
        p
    }

    #[test]
    fn missing_arrow() {
        let p = one_error("#a = #affine.map<(d0) (d0)>;\n#b = 1;");
        assert_eq!(p.count(K::AttrAlias), 2);
    }

    #[test]
    fn missing_colon_in_set() {
        one_error("#a = #affine.set<(d0) (d0 >= 0)>;\n#b = 1;");
    }

    #[test]
    fn missing_close_paren_in_results() {
        // the lexer reports the unbalanced `(` (E038) and the parser may add its own error;
        // either way the tree is complete and the next item still parses
        let p = parse("#a = #affine.map<(d0) -> (d0 + 1>;\n#b = 1;");
        assert!(p.diagnostics.contains("E038"), "{}", p.diagnostics);
        super::super::assert_lossless(&p);
        assert_eq!(p.count(K::AttrAlias), 2);
    }

    #[test]
    fn dangling_operator() {
        let p = one_error("#a = #affine.map<(d0) -> (d0 + )>;\n#b = 1;");
        assert_eq!(p.count(K::AttrAlias), 2);
    }

    #[test]
    fn junk_in_the_signature() {
        one_error("#a = #affine.map<(d0, 5) -> (d0)>;\n#b = 1;");
    }

    #[test]
    fn missing_comparison_in_a_constraint() {
        one_error("#a = #affine.set<(d0) : (d0 0)>;\n#b = 1;");
    }

    #[test]
    fn single_equals_is_not_equality() {
        let p = parse("#a = #affine.set<(d0) : (d0 = 0)>;");
        assert!(p.has_error);
    }

    #[test]
    fn missing_angle_brackets() {
        let p = parse("#a = affine.map;\n#b = 1;");
        assert!(p.has_error);
        assert_eq!(p.count(K::AttrAlias), 2);
    }

    #[test]
    fn keyword_in_operand_position() {
        let p = parse("#a = #affine.map<(d0) -> (floordiv 2)>;");
        assert!(p.has_error);
        super::super::assert_lossless(&p);
    }

    #[test]
    fn errors_carry_the_affine_syntax_help() {
        let p = parse("#a = #affine.map<(d0) -> (d0 + )>;");
        assert!(p.diagnostics.contains("affine.map"), "{}", p.diagnostics);
        assert!(p.diagnostics.contains("floordiv"), "{}", p.diagnostics);
        let p = parse("#a = #affine.set<(d0) : (d0 0)>;");
        assert!(p.diagnostics.contains("affine.set"), "{}", p.diagnostics);
    }

    #[test]
    fn deeply_nested_input_does_not_overflow_the_stack() {
        for depth in [600, 5_000, 50_000] {
            let src = format!(
                "#a = #affine.map<(d0) -> ({}d0{})>;",
                "(".repeat(depth),
                ")".repeat(depth)
            );
            let p = parse(&src);
            assert!(p.has_error, "depth {depth} should be rejected");
            super::super::assert_lossless(&p);

            let src = format!("#a = #affine.map<(d0) -> ({}d0)>;", "- ".repeat(depth));
            let p = parse(&src);
            assert!(p.has_error, "prefix depth {depth} should be rejected");
            super::super::assert_lossless(&p);
        }
    }

    #[test]
    fn nesting_within_the_limit_is_fine() {
        let src = format!(
            "#a = #affine.map<(d0) -> ({}d0{})>;",
            "(".repeat(100),
            ")".repeat(100)
        );
        assert!(parse(&src).is_clean());
    }
}
