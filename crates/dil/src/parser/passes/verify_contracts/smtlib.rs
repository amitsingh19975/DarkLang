//! Reads the SMT-LIB the verifier writes into the terms of the compiler's solver (`smt_solver`) and asks it. The overflow
//! predicates the solver has no term for are written out on wider numbers.

use ahash::AHashMap;

use crate::parser::dialects::tables::smt_solver::{BvBin, Node, Sort, Store, Verdict, T};

/// Whether [`answer`] needs no search for `query`.
#[cfg(test)]
pub(super) fn from_facts(query: &str) -> bool {
    let mut reader = Reader::default();
    expressions(query).is_ok_and(|all| all.iter().all(|c| reader.command(c).is_ok())) && super::facts::contradiction(&reader.store, &reader.assertions)
}

/// What the solver answers to `query`, with the values `get-value` asks for, by name, where it is satisfiable; `Err` is what
/// in the query could not be read.
pub(super) fn answer(query: &str) -> Result<(Verdict, Vec<(String, u128)>), String> {
    let mut reader = Reader::default();
    for command in expressions(query)? {
        reader.command(&command)?;
    }
    let terms: Vec<T> = reader.wanted.iter().map(|(_, t)| *t).collect();
    // what the ranges show cannot hold needs no search
    if super::facts::contradiction(&reader.store, &reader.assertions) {
        return Ok((Verdict::Unsat, Vec::new()));
    }
    let (verdict, values) = reader.store.solve(&reader.assertions, &terms);
    let model = reader.wanted.iter().zip(values).filter_map(|((name, _), value)| Some((name.to_string(), value?))).collect();
    Ok((verdict, model))
}

enum Sexp<'a> {
    Atom(&'a str),
    List(Vec<Sexp<'a>>),
}

fn expressions(text: &str) -> Result<Vec<Sexp<'_>>, String> {
    let mut open: Vec<Vec<Sexp<'_>>> = vec![Vec::new()];
    let mut rest = text;
    while let Some(c) = rest.chars().next() {
        let mut taken = c.len_utf8();
        match c {
            '(' => open.push(Vec::new()),
            ')' => {
                let done = open.pop().ok_or("a `)` too many")?;
                open.last_mut().ok_or("a `)` too many")?.push(Sexp::List(done));
            }
            ';' => taken = rest.find('\n').unwrap_or(rest.len()),
            c if c.is_whitespace() => {}
            _ => {
                taken = rest.find(|c: char| c.is_whitespace() || c == '(' || c == ')').unwrap_or(rest.len());
                open.last_mut().ok_or("a `)` too many")?.push(Sexp::Atom(&rest[..taken]));
            }
        }
        rest = &rest[taken..];
    }
    match open.pop() {
        Some(all) if open.is_empty() => Ok(all),
        _ => Err("a `(` is not closed".to_owned()),
    }
}

/// A term, and its width if it is a bit-vector (0: a Bool).
#[derive(Clone, Copy)]
struct Term(T, u32);

#[derive(Default)]
struct Reader<'a> {
    store: Store,
    names: AHashMap<&'a str, Term>,
    assertions: Vec<T>,
    /// The names `get-value` asks about.
    wanted: Vec<(&'a str, T)>,
}

impl<'a> Reader<'a> {
    fn command(&mut self, command: &Sexp<'a>) -> Result<(), String> {
        let Sexp::List(items) = command else { return Err("a bare word".to_owned()) };
        match items.as_slice() {
            [Sexp::Atom("set-option" | "check-sat"), ..] => {}
            [Sexp::Atom("get-value"), Sexp::List(names)] => {
                for name in names {
                    let Sexp::Atom(name) = name else { return Err("a value of more than a name".to_owned()) };
                    let t = self.names.get(name).ok_or_else(|| format!("the name `{name}`"))?;
                    self.wanted.push((name, t.0));
                }
            }
            [Sexp::Atom("declare-const"), Sexp::Atom(name), sort] => {
                let (sort, width) = match sort {
                    Sexp::Atom("Bool") => (Sort::Bool, 0),
                    Sexp::List(of) => match of.as_slice() {
                        [Sexp::Atom("_"), Sexp::Atom("BitVec"), Sexp::Atom(width)] => {
                            let width = number(width)?;
                            (Sort::Bv(width), width)
                        }
                        _ => return Err("a sort that is not a bit-vector".to_owned()),
                    },
                    Sexp::Atom(other) => return Err(format!("the sort `{other}`")),
                };
                let t = self.store.var(sort);
                self.names.insert(name, Term(t, width));
            }
            [Sexp::Atom("define-fun"), Sexp::Atom(name), Sexp::List(of), _, body] if of.is_empty() => {
                let t = self.term(body)?;
                self.names.insert(name, t);
            }
            [Sexp::Atom("assert"), body] => {
                let t = self.term(body)?;
                self.assertions.push(t.0);
            }
            [Sexp::Atom(other), ..] => return Err(format!("the command `{other}`")),
            _ => return Err("an empty command".to_owned()),
        }
        Ok(())
    }

    fn term(&mut self, of: &Sexp<'a>) -> Result<Term, String> {
        match of {
            Sexp::Atom("true") => Ok(self.bool(Node::BoolC(true))),
            Sexp::Atom("false") => Ok(self.bool(Node::BoolC(false))),
            Sexp::Atom(literal) if literal.starts_with('#') => {
                let (digits, radix, bits) = match literal.split_at(2) {
                    ("#x", digits) => (digits, 16, 4),
                    ("#b", digits) => (digits, 2, 1),
                    _ => return Err(format!("the literal `{literal}`")),
                };
                let value = u128::from_str_radix(digits, radix).map_err(|e| e.to_string())?;
                Ok(self.constant(digits.len() as u32 * bits, value))
            }
            Sexp::Atom(name) => self.names.get(name).copied().ok_or_else(|| format!("the name `{name}`")),
            Sexp::List(items) => match items.as_slice() {
                // `(_ bv5 32)`
                [Sexp::Atom("_"), Sexp::Atom(value), Sexp::Atom(width)] if value.starts_with("bv") => {
                    let value = value[2..].parse::<u128>().map_err(|e| format!("the number `{value}`: {e}"))?;
                    Ok(self.constant(number(width)?, value))
                }
                // `((_ extract 7 0) x)`
                [Sexp::List(indexed), body] => {
                    let x = self.term(body)?;
                    match indexed.as_slice() {
                        [Sexp::Atom("_"), Sexp::Atom("extract"), Sexp::Atom(hi), Sexp::Atom(lo)] => {
                            let (hi, lo) = (number(hi)?, number(lo)?);
                            Ok(self.extract(x, hi, lo))
                        }
                        [Sexp::Atom("_"), Sexp::Atom("zero_extend"), Sexp::Atom(by)] => Ok(self.zero_extend(x, number(by)?)),
                        [Sexp::Atom("_"), Sexp::Atom("sign_extend"), Sexp::Atom(by)] => Ok(self.sign_extend(x, number(by)?)),
                        _ => Err("an indexed operation".to_owned()),
                    }
                }
                [Sexp::Atom(op), args @ ..] => {
                    let args = args.iter().map(|a| self.term(a)).collect::<Result<Vec<_>, _>>()?;
                    self.apply(op, &args)
                }
                _ => Err("an application of no name".to_owned()),
            },
        }
    }

    fn apply(&mut self, op: &str, args: &[Term]) -> Result<Term, String> {
        let all: Vec<T> = args.iter().map(|a| a.0).collect();
        let binary = [
            ("bvadd", BvBin::Add),
            ("bvmul", BvBin::Mul),
            ("bvand", BvBin::And),
            ("bvor", BvBin::Or),
            ("bvxor", BvBin::Xor),
            ("bvshl", BvBin::Shl),
            ("bvlshr", BvBin::Lshr),
            ("bvashr", BvBin::Ashr),
            ("bvudiv", BvBin::Udiv),
            ("bvurem", BvBin::Urem),
            ("bvsdiv", BvBin::Sdiv),
            ("bvsrem", BvBin::Srem),
            ("bvsmod", BvBin::Smod),
        ];
        // (numbered as `Node::BvCmp` numbers them)
        let compare = ["bvslt", "bvsle", "bvsgt", "bvsge", "bvult", "bvule", "bvugt", "bvuge"];
        if let (Some(&(_, kind)), [a, rest @ ..]) = (binary.iter().find(|(name, _)| *name == op), args) {
            return Ok(rest.iter().fold(*a, |a, b| self.binary(kind, a, *b)));
        }
        if let (Some(kind), [a, b]) = (compare.iter().position(|name| *name == op), args) {
            return Ok(self.bool(Node::BvCmp(kind as u8, a.0, b.0)));
        }
        Ok(match (op, args) {
            ("not", [a]) => self.not(*a),
            ("and", _) => self.bool(Node::And(all)),
            ("or", _) => self.bool(Node::Or(all)),
            ("xor", _) => self.bool(Node::Xor(all)),
            ("=>", [a, b]) => self.bool(Node::Implies(a.0, b.0)),
            ("=", _) => self.bool(Node::Eq(all)),
            ("distinct", _) => self.bool(Node::Distinct(all)),
            ("ite", [c, a, b]) => Term(self.store.add(Node::Ite(c.0, a.0, b.0)), a.1),
            ("bvnot", [a]) => Term(self.store.add(Node::BvNot(a.0)), a.1),
            ("bvneg", [a]) => self.negate(*a),
            ("bvsub", [a, b]) => {
                let negated = self.negate(*b);
                self.binary(BvBin::Add, *a, negated)
            }
            ("concat", [a, b]) => Term(self.store.add(Node::Bv(BvBin::Concat, a.0, b.0)), a.1 + b.1),
            ("bvuaddo" | "bvsaddo" | "bvusubo" | "bvssubo" | "bvumulo" | "bvsmulo", [a, b]) => self.overflows(op, *a, *b),
            ("bvnego", [a]) => {
                let least = self.least(a.1);
                self.bool(Node::Eq(vec![a.0, least.0]))
            }
            ("bvsdivo", [a, b]) => {
                let (least, zero) = (self.least(a.1), self.constant(a.1, 0));
                let minus_one = Term(self.store.add(Node::BvNot(zero.0)), a.1);
                let first = self.bool(Node::Eq(vec![a.0, least.0]));
                let second = self.bool(Node::Eq(vec![b.0, minus_one.0]));
                self.bool(Node::And(vec![first.0, second.0]))
            }
            _ => return Err(format!("the operation `{op}` of {}", args.len())),
        })
    }

    /// The result on numbers wide enough to hold it differs from the result brought back to the width.
    fn overflows(&mut self, op: &str, a: Term, b: Term) -> Term {
        let width = a.1;
        let signed = op.as_bytes()[2] == b's';
        // (an unsigned subtraction overflows when it goes below zero)
        if op == "bvusubo" {
            return self.bool(Node::BvCmp(4, a.0, b.0));
        }
        let by = if op.ends_with("mulo") { width } else { 1 };
        let extend = |reader: &mut Self, x: Term| if signed { reader.sign_extend(x, by) } else { reader.zero_extend(x, by) };
        let (x, y) = (extend(self, a), extend(self, b));
        let exact = match op {
            "bvuaddo" | "bvsaddo" => self.binary(BvBin::Add, x, y),
            "bvssubo" => {
                let negated = self.negate(y);
                self.binary(BvBin::Add, x, negated)
            }
            _ => self.binary(BvBin::Mul, x, y),
        };
        let low = self.extract(exact, width - 1, 0);
        let back = extend(self, low);
        let same = self.bool(Node::Eq(vec![exact.0, back.0]));
        self.not(same)
    }

    fn bool(&mut self, node: Node) -> Term {
        Term(self.store.add(node), 0)
    }

    fn constant(&mut self, width: u32, value: u128) -> Term {
        Term(self.store.add(Node::BvC(width, value)), width)
    }

    /// The most negative number of `width` bits.
    fn least(&mut self, width: u32) -> Term {
        let (top, rest) = (self.constant(1, 1), self.constant(width - 1, 0));
        Term(self.store.add(Node::Bv(BvBin::Concat, top.0, rest.0)), width)
    }

    fn not(&mut self, a: Term) -> Term {
        self.bool(Node::Not(a.0))
    }

    fn negate(&mut self, a: Term) -> Term {
        Term(self.store.add(Node::BvNeg(a.0)), a.1)
    }

    fn binary(&mut self, kind: BvBin, a: Term, b: Term) -> Term {
        Term(self.store.add(Node::Bv(kind, a.0, b.0)), a.1)
    }

    fn extract(&mut self, x: Term, hi: u32, lo: u32) -> Term {
        // (the solver names the lowest bit and how many)
        let width = hi - lo + 1;
        Term(self.store.add(Node::Extract(x.0, lo, width)), width)
    }

    fn zero_extend(&mut self, x: Term, by: u32) -> Term {
        if by == 0 {
            return x;
        }
        let zero = self.constant(by, 0);
        Term(self.store.add(Node::Bv(BvBin::Concat, zero.0, x.0)), x.1 + by)
    }

    fn sign_extend(&mut self, x: Term, by: u32) -> Term {
        if by == 0 {
            return x;
        }
        let sign = self.extract(x, x.1 - 1, x.1 - 1);
        let copies = self.store.add(Node::Repeat(sign.0, by));
        Term(self.store.add(Node::Bv(BvBin::Concat, copies, x.0)), x.1 + by)
    }
}

fn number(text: &str) -> Result<u32, String> {
    text.parse().map_err(|_| format!("the number `{text}`"))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The overflow predicates on bounded unknowns: what the ranges refute, the search refutes.
    #[test]
    fn overflow_questions_answered_from_ranges_are_right() {
        let mut decided = 0;
        for op in ["bvuaddo", "bvsaddo", "bvusubo", "bvssubo", "bvumulo", "bvsmulo"] {
            for x in [0u32, 1, 3, 7, 8, 15] {
                for y in [0u32, 1, 2, 7, 15] {
                    for extra in ["true", "(bvule y x)", "(bvsle x y)"] {
                        let query = format!(
                            "(declare-const x (_ BitVec 4))\n(declare-const y (_ BitVec 4))\n(assert (bvule x (_ bv{x} 4)))\n\
                             (assert (bvule y (_ bv{y} 4)))\n(assert {extra})\n(assert ({op} x y))"
                        );
                        let mut reader = Reader::default();
                        for command in expressions(&query).unwrap() {
                            reader.command(&command).unwrap();
                        }
                        if crate::parser::passes::verify_contracts::facts::contradiction(&reader.store, &reader.assertions) {
                            decided += 1;
                            assert_eq!(reader.store.check(&reader.assertions), Verdict::Unsat, "{query}");
                        }
                    }
                }
            }
        }
        assert!(decided > 50, "only {decided} decided");
    }

    /// What the ranges do not reason about (`=>`, a sign extension, a number of more than 128 bits) is not thereby false.
    #[test]
    fn a_term_the_ranges_do_not_know_is_not_refuted() {
        let declare: String = ["x", "y"].iter().map(|n| format!("(declare-const {n} (_ BitVec 65))\n")).collect();
        for goal in [
            "(=> true (bvult x y))",
            "(not (=> true (bvult x y)))",
            "(and true (=> true (bvult x y)))",
            "(not (= ((_ sign_extend 3) x) ((_ sign_extend 3) y)))",
            "(bvumulo x y)",
            "(bvult (bvsub ((_ sign_extend 1) x) ((_ sign_extend 1) y)) (concat #b0 x))",
        ] {
            let query = format!("{declare}(assert {goal})");
            assert_eq!(answer(&query).map(|(v, _)| v), Ok(Verdict::Sat), "{goal}");
        }
    }

    /// Goals on 64 bits that a search over the circuits alone runs out of budget on (found by `fuzz.rs`).
    #[test]
    fn goals_about_wide_arithmetic_are_proved() {
        let declare: String = ["a", "b", "c"].iter().map(|n| format!("(declare-const {n} (_ BitVec 64))\n")).collect();
        let nonzero = "(distinct b (_ bv0 64))";
        for (given, goal) in [
            ("true", "(= (bvmul a b) (bvmul b a))"),
            ("true", "(= (bvmul (bvmul a b) c) (bvmul a (bvmul b c)))"),
            ("true", "(= (bvmul a (bvadd b c)) (bvadd (bvmul a b) (bvmul a c)))"),
            ("true", "(= (bvmul a (_ bv8 64)) (bvshl a (_ bv3 64)))"),
            ("true", "(= (bvadd (bvmul (bvudiv a b) b) (bvurem a b)) a)"),
            ("true", "(= (bvadd (bvmul (bvsdiv a b) b) (bvsrem a b)) a)"),
            (nonzero, "(bvule (bvmul (bvudiv a b) b) a)"),
            ("(bvugt b (_ bv1 64))", "(=> (distinct a (_ bv0 64)) (bvult (bvudiv a b) a))"),
            ("(and (not (bvumulo a b)) (distinct b (_ bv0 64)))", "(= (bvudiv (bvmul a b) b) a)"),
            ("(and (not (bvumulo a b)) (distinct b (_ bv0 64)))", "(bvuge (bvmul a b) a)"),
            ("(and (distinct c (_ bv0 64)) (bvule a b))", "(bvule (bvudiv a c) (bvudiv b c))"),
        ] {
            let query = format!("{declare}(assert {given})\n(assert (not {goal}))");
            assert_eq!(answer(&query).map(|(v, _)| v), Ok(Verdict::Unsat), "{given} => {goal}");
        }
    }

    #[test]
    fn a_model_satisfies_what_was_asked() {
        let query = "(declare-const x (_ BitVec 8))\n(declare-const y (_ BitVec 8))\n(declare-const unused (_ BitVec 8))\n\
                     (assert (= (bvmul x #x03) #x2d))\n(assert (bvult y x))\n(assert (bvugt y #x0d))\n(get-value (x y unused))";
        let (verdict, model) = answer(query).unwrap();
        assert_eq!((verdict, model), (Verdict::Sat, vec![("x".to_owned(), 15), ("y".to_owned(), 14), ("unused".to_owned(), 0)]));
    }

    /// Division and remainder by every power of two, which only move bits.
    #[test]
    fn a_quotient_by_a_power_of_two_is_the_quotient() {
        for by in [1u32, 2, 4, 8, 128] {
            for a in [0u32, 1, 7, 8, 9, 127, 128, 255] {
                for (op, result) in [("bvudiv", a / by), ("bvurem", a % by)] {
                    let query = format!("(declare-const x (_ BitVec 8))\n(assert (= x (_ bv{a} 8)))\n(assert (distinct ({op} x (_ bv{by} 8)) (_ bv{result} 8)))");
                    assert_eq!(answer(&query).map(|(v, _)| v), Ok(Verdict::Unsat), "{op} {a} {by}");
                }
            }
        }
    }

    /// Every overflow predicate, on every pair of 4-bit numbers.
    #[test]
    fn overflow_predicates_say_what_the_numbers_do() {
        let signed = |n: u32| if n < 8 { n as i32 } else { n as i32 - 16 };
        for a in 0..16u32 {
            for b in 0..16u32 {
                let (x, y) = (signed(a), signed(b));
                let out = |n: i32| !(-8..8).contains(&n);
                let cases = [
                    ("bvuaddo", a + b > 15),
                    ("bvusubo", a < b),
                    ("bvumulo", a * b > 15),
                    ("bvsaddo", out(x + y)),
                    ("bvssubo", out(x - y)),
                    ("bvsmulo", out(x * y)),
                    ("bvsdivo", x == -8 && y == -1),
                ];
                for (op, is) in cases {
                    let query = format!("(assert ({op} (_ bv{a} 4) (_ bv{b} 4)))");
                    let wanted = if is { Verdict::Sat } else { Verdict::Unsat };
                    assert_eq!(answer(&query).map(|(v, _)| v), Ok(wanted), "{op} {a} {b}");
                }
            }
        }
    }
}
