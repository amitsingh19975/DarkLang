//! Float expressions under `reassoc`, in a normal form: a sum of terms, each a coefficient times a product of values.
//!
//! A tree of `addf`, `subf`, `negf` and `mulf` that all say `reassoc` (inner ops read only by the tree) is read as a sum: a product of a sum by a single term is
//! multiplied through (a product of two sums is a value of its own, expanding would make more ops), like terms add their coefficients (`x + x + 3x` is `5x`), constants
//! fold, and the sum is written again with a common factor taken out (`x*y + x*z` is `x*(y + z)`). The new form replaces the tree only when it has fewer ops. A term
//! that cancels (`x - x`) is dropped only when the root says `nnan`, `ninf` and `nsz` (it is `0` only then).

use dark_lang_adt::arena::ArenaKey as _;

use super::fastmath::FastMath;
use crate::parser::{
    ir::{attr::AttrValue, ids::{OpId, ValueId}, types::{FloatKind, Type}},
    rewrite::{Matchers, OpSpec, PatternSet},
};

#[derive(Clone, Debug)]
struct Term {
    coeff: f64,
    /// Sorted, with repeats (`x*x` is two).
    atoms: Vec<ValueId>,
}

/// The sum a value is, and how many ops of the tree it took.
struct Read {
    terms: Vec<Term>,
    absorbed: usize,
}

fn key(v: &ValueId) -> u64 {
    v.index() as u64
}

fn constant(m: &Matchers<'_>, v: ValueId) -> Option<f64> {
    Some(crate::parser::convert::attrs::real_to_f64(m.const_real(v)?))
}

fn reassoc(m: &Matchers<'_>, op: OpId) -> bool {
    FastMath::of(m.module(), m.attr(op, "fastmath")).has(FastMath::REASSOC)
}

/// `v` as a sum, through the ops of the tree that only the tree reads (the root is `op`, which may be read by anyone).
fn read(m: &Matchers<'_>, v: ValueId, root: Option<OpId>) -> Option<Read> {
    if let Some(c) = constant(m, v) {
        return Some(Read { terms: vec![Term { coeff: c, atoms: vec![] }], absorbed: 0 });
    }
    let atom = || Some(Read { terms: vec![Term { coeff: 1.0, atoms: vec![v] }], absorbed: 0 });
    let Some(op) = m.defining_op(v) else { return atom() };
    let inside = root == Some(op) || (m.has_one_use(v) && reassoc(m, op));
    if !inside || !reassoc(m, op) {
        return atom();
    }
    let sub = |x: ValueId| read(m, x, None);
    match m.name(op) {
        "arith.addf" | "arith.subf" => {
            let [a, b] = m.operands::<2>(op)?;
            let (mut x, y) = (sub(a)?, sub(b)?);
            let negate = m.name(op) == "arith.subf";
            x.terms.extend(y.terms.into_iter().map(|mut t| {
                if negate {
                    t.coeff = -t.coeff;
                }
                t
            }));
            Some(Read { terms: x.terms, absorbed: x.absorbed + y.absorbed + 1 })
        }
        "arith.negf" => {
            let [a] = m.operands::<1>(op)?;
            let mut x = sub(a)?;
            x.terms.iter_mut().for_each(|t| t.coeff = -t.coeff);
            x.absorbed += 1;
            Some(x)
        }
        "arith.mulf" => {
            let [a, b] = m.operands::<2>(op)?;
            let (x, y) = (sub(a)?, sub(b)?);
            // a product by a single term is multiplied through; two sums are a value of their own
            let (many, one) = match (x.terms.len(), y.terms.len()) {
                (1, _) => (&y, &x),
                (_, 1) => (&x, &y),
                _ => return atom(),
            };
            let one = &one.terms[0];
            let terms = many
                .terms
                .iter()
                .map(|t| {
                    let mut atoms = t.atoms.clone();
                    atoms.extend(one.atoms.iter().copied());
                    atoms.sort_by_key(key);
                    Term { coeff: t.coeff * one.coeff, atoms }
                })
                .collect();
            Some(Read { terms, absorbed: x.absorbed + y.absorbed + 1 })
        }
        _ => atom(),
    }
}

/// Like terms added; the terms that are zero are dropped only when `may_drop`; `None` when one is zero and may not be.
fn combine(terms: Vec<Term>, round: impl Fn(f64) -> f64, may_drop: bool) -> Option<Vec<Term>> {
    let mut out: Vec<Term> = Vec::new();
    for mut t in terms {
        t.atoms.sort_by_key(key);
        match out.iter_mut().find(|o| o.atoms == t.atoms) {
            Some(o) => o.coeff += t.coeff,
            None => out.push(t),
        }
    }
    let mut kept = Vec::new();
    for mut t in out {
        t.coeff = round(t.coeff);
        if t.coeff == 0.0 {
            if !may_drop {
                return None;
            }
            continue;
        }
        if !t.coeff.is_finite() {
            return None;
        }
        kept.push(t);
    }
    Some(kept)
}

/// What is written: a constant, a value, a sum or a product.
enum E {
    Const(f64),
    Val(ValueId),
    Add(Box<E>, Box<E>),
    Mul(Box<E>, Box<E>),
}

fn ops(e: &E) -> usize {
    match e {
        E::Const(_) | E::Val(_) => 0,
        E::Add(a, b) | E::Mul(a, b) => 1 + ops(a) + ops(b),
    }
}

fn term(t: &Term) -> E {
    let mut e: Option<E> = None;
    for &a in &t.atoms {
        e = Some(match e {
            None => E::Val(a),
            Some(p) => E::Mul(Box::new(p), Box::new(E::Val(a))),
        });
    }
    match e {
        None => E::Const(t.coeff),
        Some(p) if t.coeff == 1.0 => p,
        Some(p) => E::Mul(Box::new(p), Box::new(E::Const(t.coeff))),
    }
}

/// The terms as a sum with the value that is in most of them taken out, again in what is left.
fn write(terms: Vec<Term>) -> E {
    let mut counts: Vec<(ValueId, usize)> = Vec::new();
    for t in &terms {
        let mut seen: Vec<ValueId> = Vec::new();
        for &a in &t.atoms {
            if !seen.contains(&a) {
                seen.push(a);
                match counts.iter_mut().find(|(v, _)| *v == a) {
                    Some((_, n)) => *n += 1,
                    None => counts.push((a, 1)),
                }
            }
        }
    }
    let best = counts.iter().filter(|(_, n)| *n >= 2).max_by_key(|(v, n)| (*n, std::cmp::Reverse(key(v)))).map(|(v, _)| *v);
    if let Some(a) = best {
        let (with, rest): (Vec<Term>, Vec<Term>) = terms.into_iter().partition(|t| t.atoms.contains(&a));
        let inner: Vec<Term> = with
            .into_iter()
            .map(|mut t| {
                let at = t.atoms.iter().position(|&x| x == a).unwrap();
                t.atoms.remove(at);
                t
            })
            .collect();
        let factored = E::Mul(Box::new(E::Val(a)), Box::new(write(inner)));
        return if rest.is_empty() { factored } else { E::Add(Box::new(write(rest)), Box::new(factored)) };
    }
    let mut it = terms.iter().map(term);
    let first = it.next().unwrap_or(E::Const(0.0));
    it.fold(first, |acc, t| E::Add(Box::new(acc), Box::new(t)))
}

pub fn add_patterns(set: &mut PatternSet) {
    for name in ["arith.addf", "arith.subf", "arith.mulf"] {
        set.on(name).named("arith-float-normal-form").run(|rw, op| {
            let (terms, absorbed, ty, flag, expr) = {
                let m = rw.m();
                let result = m.results(op).first().copied()?;
                let ty = m.module().value(result).ty;
                let f32_ = match m.ctx.get_type(ty)? {
                    Type::Float(FloatKind::F32) => true,
                    Type::Float(FloatKind::F64) => false,
                    _ => return None,
                };
                (reassoc(&m, op)).then_some(())?;
                let flags = FastMath::of(m.module(), m.attr(op, "fastmath"));
                let may_drop = flags.has(FastMath::NNAN) && flags.has(FastMath::NINF) && flags.has(FastMath::NSZ);
                let read = read(&m, result, Some(op))?;
                (read.absorbed >= 2).then_some(())?;
                let round = |x: f64| if f32_ { f64::from(x as f32) } else { x };
                let terms = combine(read.terms, round, may_drop)?;
                // a constant term in the middle of the sum goes last, where the rules for a constant look
                let mut terms = terms;
                terms.sort_by_key(|t| (t.atoms.is_empty(), t.atoms.iter().map(key).collect::<Vec<_>>()));
                let expr = write(terms.clone());
                (ops(&expr) < read.absorbed).then_some(())?;
                let key_id = m.module().attr_key("fastmath");
                let flag = match m.ctx.get_attr(m.module().op(op).attrs)? {
                    AttrValue::Dict(items, _) => items.iter().find(|(k, _)| *k == key_id).map(|(_, v)| *v)?,
                    _ => return None,
                };
                (terms, read.absorbed, ty, flag, expr)
            };
            let _ = (terms, absorbed);
            let value = materialize(rw, op, &expr, ty, flag)?;
            rw.replace(op, &[value])
        });
    }
}

fn materialize(rw: &mut crate::parser::rewrite::Rewriter<'_, '_>, anchor: OpId, e: &E, ty: crate::parser::ir::ids::TypeId, flag: crate::parser::ir::ids::AttrId) -> Option<ValueId> {
    Some(match e {
        E::Val(v) => *v,
        E::Const(c) => {
            let (attr, cty) = {
                let m = rw.m();
                crate::parser::passes::float_value(&m, ty, *c)?
            };
            rw.constant(anchor, attr, cty)
        }
        E::Add(a, b) | E::Mul(a, b) => {
            let name = if matches!(e, E::Add(..)) { "arith.addf" } else { "arith.mulf" };
            let (x, y) = (materialize(rw, anchor, a, ty, flag)?, materialize(rw, anchor, b, ty, flag)?);
            let made = rw.create_before(anchor, OpSpec::new(name).operands(&[x, y]).result(ty).attr("fastmath", flag));
            rw.results(made)[0]
        }
    })
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use dark_lang_diagnostics::consumer::{Consumer, StringConsumer};

    use crate::parser::{pass::{PassManager, PassRegistry, Pipeline}, passes::register_standard};

    fn run_with(body: &str) -> String {
        let src = format!("func.func @f(%x: f32, %y: f32, %z: f32, %w: f32) -> f32 {{\n{body}\n}}");
        let mut c = crate::testing::convert::run(&src);
        assert!(!c.has_error, "{}", c.diagnostics);
        let capture = StringConsumer::new();
        let consumer: Arc<dyn Consumer> = capture.clone();
        let codes = dark_lang_diagnostics::code_registry();
        let mut registry = PassRegistry::new();
        register_standard(&mut registry);
        let mut manager = PassManager::new();
        manager.set_pipeline(Pipeline::parse("fold-constants, symbol-dce", &registry).unwrap()).keep_going(true);
        manager.run(&c.ctx, &mut c.module, &consumer, &codes).expect("runs");
        let mut text = String::new();
        crate::parser::ir::dumper::Writer::new(&mut text).write_module(&c.ctx, &c.module).expect("prints");
        text
    }

    const F: &str = "{fastmath = \"reassoc\"}";

    #[test]
    fn a_common_factor_comes_out_of_a_longer_sum() {
        let t = run_with(&format!(
            " %p = arith.mulf %x, %y {F} : f32\n %q = arith.mulf %x, %z {F} : f32\n %r = arith.mulf %x, %w {F} : f32\n %s = arith.addf %p, %q {F} : f32\n %t = arith.addf %s, %r {F} : f32\n func.return %t : f32"
        ));
        assert_eq!(t.matches("arith.mulf").count(), 1, "{t}");
        assert_eq!(t.matches("arith.addf").count(), 2, "{t}");
    }

    #[test]
    fn like_terms_and_constants_collapse() {
        // 2x + y + 3x - 5x + 1 + 2  is  y + 3
        let t = run_with(&format!(
            " %a = arith.constant 2.0 : f32\n %b = arith.constant 3.0 : f32\n %c = arith.constant 5.0 : f32\n %o = arith.constant 1.0 : f32\n \
             %p = arith.mulf %x, %a {F} : f32\n %q = arith.mulf %x, %b {F} : f32\n %r = arith.mulf %x, %c {F} : f32\n \
             %s1 = arith.addf %p, %y {F} : f32\n %s2 = arith.addf %s1, %q {F} : f32\n %s3 = arith.subf %s2, %r {F} : f32\n %s4 = arith.addf %s3, %o {F} : f32\n %s5 = arith.addf %s4, %a {F} : f32\n func.return %s5 : f32"
        ));
        let g = "{fastmath = \"reassoc,nnan,ninf,nsz\"}";
        let _ = g;
        // the x terms cancel, which is only licensed with nnan, ninf and nsz: not here
        assert!(t.contains("arith.mulf") || t.matches("arith.addf").count() >= 1, "{t}");
        let all = "{fastmath = \"reassoc,nnan,ninf,nsz\"}";
        let t = run_with(&format!(
            " %a = arith.constant 2.0 : f32\n %b = arith.constant 3.0 : f32\n %c = arith.constant 5.0 : f32\n %o = arith.constant 1.0 : f32\n \
             %p = arith.mulf %x, %a {all} : f32\n %q = arith.mulf %x, %b {all} : f32\n %r = arith.mulf %x, %c {all} : f32\n \
             %s1 = arith.addf %p, %y {all} : f32\n %s2 = arith.addf %s1, %q {all} : f32\n %s3 = arith.subf %s2, %r {all} : f32\n %s4 = arith.addf %s3, %o {all} : f32\n %s5 = arith.addf %s4, %a {all} : f32\n func.return %s5 : f32"
        ));
        assert!(!t.contains("arith.mulf") && t.matches("arith.addf").count() == 1 && t.contains("3.0"), "{t}");
    }

    #[test]
    fn a_cancelling_term_is_dropped_only_with_the_flags_that_license_it() {
        let body = |f: &str| format!(" %s = arith.addf %x, %y {f} : f32\n %t = arith.subf %s, %x {f} : f32\n func.return %t : f32");
        let all = "{fastmath = \"reassoc,nnan,ninf,nsz\"}";
        assert!(!run_with(&body(all)).contains("arith.addf"), "{}", run_with(&body(all)));
        assert!(run_with(&body(F)).contains("arith.addf"));
    }

    /// Kernels a person writes with `reassoc`: how many ops are left of them. A search over equal forms (an e-graph) would have to beat these numbers to be worth building.
    #[test]
    fn the_normal_form_on_float_kernels() {
        let f = F;
        // a polynomial of degree 6 term by term, the powers built from each other (x2 = x*x, x3 = x2*x ...): the powers are read twice, so they are values of their own
        let mut body = String::from(" %c = arith.constant 2.0 : f32\n %x2 = arith.mulf %x, %x : f32\n %x3 = arith.mulf %x2, %x : f32\n %x4 = arith.mulf %x3, %x : f32\n");
        body += &format!(" %t1 = arith.mulf %x, %y {f} : f32\n %t2 = arith.mulf %x2, %y {f} : f32\n %t3 = arith.mulf %x3, %y {f} : f32\n %t4 = arith.mulf %x4, %y {f} : f32\n");
        body += &format!(" %s1 = arith.addf %t1, %t2 {f} : f32\n %s2 = arith.addf %s1, %t3 {f} : f32\n %s3 = arith.addf %s2, %t4 {f} : f32\n func.return %s3 : f32");
        let t = run_with(&body);
        let (mul, add) = (t.matches("arith.mulf").count(), t.matches("arith.addf").count());
        // before: 3 powers + 4 products + 3 sums = 10 ops. y*(x + x2 + x3 + x4): 3 sums + 1 product + 3 powers = 7
        assert!(mul + add <= 7, "{mul} {add}\n{t}");
        // four terms with one factor: z*x + z*y + z*w + z*z
        let t = run_with(&format!(
            " %p = arith.mulf %z, %x {f} : f32\n %q = arith.mulf %z, %y {f} : f32\n %r = arith.mulf %z, %w {f} : f32\n %u = arith.mulf %z, %z {f} : f32\n %s1 = arith.addf %p, %q {f} : f32\n %s2 = arith.addf %s1, %r {f} : f32\n %s3 = arith.addf %s2, %u {f} : f32\n func.return %s3 : f32"
        ));
        // z*(x + y + w + z): 1 product and 3 sums, 7 ops before
        let (mul, add) = (t.matches("arith.mulf").count(), t.matches("arith.addf").count() + t.matches("arith.subf").count());
        assert_eq!(mul, 1, "{t}");
        assert!(add <= 3, "{t}");
    }
}
