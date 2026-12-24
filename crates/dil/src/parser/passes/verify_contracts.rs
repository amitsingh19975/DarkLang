//! `verify-contracts`: proves that a function marked `verified` cannot fail a check and meets its `post`, given its `pre`
//! (`doc/verification.md`, phase 1: straight-line code and branches).
//!
//! A function is run on symbolic values. Its blocks are taken in an order where each follows what leads to it (a loop has none, and
//! is refused), every block under the condition that control reaches it. A `cf.assert`, a `contract.ensures`, an `llvm.unreachable`
//! or a claim the optimizer would take on trust (`overflowFlags`, `llvm.intr.assume`) is an **obligation**: the solver is asked
//! whether it can be false where it is reached, and is then told it holds. The function's own `contract.requires` is only told; a
//! followed callee's is an obligation. Calls to the library's
//! inlined functions (the operators) are followed into their bodies; any other call, and any op not listed here, is refused, so
//! nothing is passed over.
//!
//! The solver is Z3, run as a process and spoken to in SMT-LIB (`DARK_Z3` names it, else `z3` on the path), with a resource limit,
//! not a time limit, so that an answer does not depend on the machine. Only `unsat` is a proof.
//!
//! The module has to be lowered with every check in it: a check that was left out is not proved.

use std::io::Write as _;
use std::process::{Command, Stdio};

use ahash::{AHashMap, AHashSet};

use dark_lang_diagnostics::errors::diganostic_error::{CannotVerify, ContradictoryPre, SolverFailed, Unproved};
use dark_lang_diagnostics::errors::Diag;

use crate::parser::{
    analysis::SymbolTableInfo,
    ir::{
        attr::AttrValue,
        context::Context,
        ids::{BlockId, OpId, RegionId, ValueId},
        module::Module,
        types::Type,
        walk::ops_under,
    },
    pass::{Effect, Pass, PassCx, PassFailure, PassLoc, PassResult},
    report as rep,
};

/// Z3's own count of the work a query may take.
const RESOURCE_LIMIT: u64 = 50_000_000;
/// How deep calls are followed.
const CALL_DEPTH: u32 = 32;

#[derive(Clone, Default)]
pub struct VerifyContractsPass {
    /// The symbols of the functions to prove; `None`: the ones with a `verified` attribute.
    pub functions: Option<Vec<String>>,
}

impl Pass for VerifyContractsPass {
    fn name(&self) -> &'static str {
        "verify-contracts"
    }

    fn effect(&self) -> Effect {
        Effect::ReadOnly
    }

    fn run(&mut self, cx: &mut PassCx<'_>, target: OpId) -> PassResult {
        let symbols = cx.analysis::<SymbolTableInfo>(target)?;
        let (module, ctx) = (cx.module(), cx.ctx());
        let chosen: Vec<OpId> = ops_under(module, target)
            .into_iter()
            .filter(|&op| module.get_string(module.op(op).name) == "func.func")
            .filter(|&op| match &self.functions {
                Some(names) => names.iter().any(|n| *n == module.get_ident(module.op(op).sym_name)),
                None => attr(module, ctx, op, "verified").is_some(),
            })
            .collect();
        let mut found = Vec::new();
        for function in chosen {
            let mut run = Run::new(module, ctx, &symbols);
            let outcome = run.function(function);
            found.extend(run.found);
            if let Err((at, diag)) = outcome {
                found.push((at, diag));
            }
        }
        let failed = !found.is_empty();
        for (at, diag) in found {
            cx.diagnostics().report(&rep::Report { kind: rep::Kind::Raw(diag), primary: PassLoc::Op(at), labels: Vec::new() });
        }
        if failed { Err(PassFailure) } else { Ok(()) }
    }
}

fn attr<'a>(module: &'a Module, ctx: &'a Context, op: OpId, key: &str) -> Option<&'a AttrValue> {
    let AttrValue::Dict(entries, _) = ctx.get_attr(module.op(op).attrs)? else { return None };
    let (_, id) = entries.iter().find(|(k, _)| module.get_string(*k) == key)?;
    ctx.get_attr(*id)
}

/// A symbolic value. Terms are SMT-LIB text: a literal or the name of a definition.
#[derive(Clone, PartialEq)]
enum Term {
    Bool(String),
    Bits(String, u32),
    /// What a `llvm.intr.*.with.overflow` gives.
    Pair(Box<Term>, Box<Term>),
    /// The stack slot a `memref.alloca` made.
    Slot(ValueId),
    /// A value of a type nothing here computes with (a float, a string): no operation on it is accepted.
    Opaque,
}

type Failure = (OpId, Diag);

/// A way into a block, or out of a region: the condition it is taken under, the values handed over, and the slots as they are then.
struct Edge {
    reach: String,
    values: Vec<Term>,
    memory: AHashMap<ValueId, Term>,
}

struct Run<'a> {
    module: &'a Module,
    ctx: &'a Context,
    symbols: &'a SymbolTableInfo,
    /// Declarations, definitions and what has been shown or assumed so far.
    script: String,
    names: u32,
    env: AHashMap<ValueId, Term>,
    /// The verified function's parameters: their names in the source and in the script.
    params: Vec<(String, Term)>,
    found: Vec<Failure>,
    depth: u32,
    /// Where a failure is reported: the op of the verified function that is being run (a check inside an operator is at its use).
    at: OpId,
}

impl<'a> Run<'a> {
    fn new(module: &'a Module, ctx: &'a Context, symbols: &'a SymbolTableInfo) -> Self {
        Run { module, ctx, symbols, script: String::new(), names: 0, env: AHashMap::new(), params: Vec::new(), found: Vec::new(), depth: 0, at: OpId::default() }
    }

    fn op_name(&self, op: OpId) -> &'a str {
        self.module.get_string(self.module.op(op).name)
    }

    fn unsupported(&self, why: &str) -> Failure {
        (self.at, CannotVerify::diag(why))
    }

    fn width(&self, value: ValueId) -> Option<u32> {
        match self.ctx.get_type(self.module.value(value).ty.base())? {
            Type::Integer(w) => Some(*w),
            Type::Index { .. } => Some(self.module.target.pointer_width()),
            _ => None,
        }
    }

    fn define(&mut self, sort: &str, term: String) -> String {
        self.names += 1;
        let name = format!("v{}", self.names);
        self.script.push_str(&format!("(define-fun {name} () {sort} {term})\n"));
        name
    }

    fn bool(&mut self, term: String) -> Term {
        Term::Bool(self.define("Bool", term))
    }

    fn bits(&mut self, term: String, width: u32) -> Term {
        Term::Bits(self.define(&format!("(_ BitVec {width})"), term), width)
    }

    /// An arbitrary value of `value`'s type.
    fn arbitrary(&mut self, value: ValueId) -> Term {
        let sort = match self.width(value) {
            Some(1) => "Bool".to_owned(),
            Some(w) => format!("(_ BitVec {w})"),
            None => return Term::Opaque,
        };
        self.names += 1;
        let name = format!("v{}", self.names);
        self.script.push_str(&format!("(declare-const {name} {sort})\n"));
        match self.width(value) {
            Some(1) => Term::Bool(name),
            Some(w) => Term::Bits(name, w),
            None => Term::Opaque,
        }
    }

    fn constant(&mut self, value: ValueId, n: i128) -> Term {
        match self.width(value) {
            Some(1) => Term::Bool((n != 0).to_string()),
            Some(w) if w <= 128 => {
                let low = if w == 128 { n as u128 } else { (n as u128) & ((1u128 << w) - 1) };
                Term::Bits(format!("(_ bv{low} {w})"), w)
            }
            _ => Term::Opaque,
        }
    }

    /// Asks whether `condition` (a term that is true where something goes wrong) can hold; the solver's answer and model.
    fn solve(&self, condition: &str) -> Result<(String, String), Failure> {
        let names: Vec<&str> = self
            .params
            .iter()
            .filter_map(|(_, t)| match t {
                Term::Bool(n) | Term::Bits(n, _) => Some(n.as_str()),
                _ => None,
            })
            .collect();
        let mut query = format!("(set-option :rlimit {RESOURCE_LIMIT})\n{}(assert {condition})\n(check-sat)\n", self.script);
        if !names.is_empty() {
            query.push_str(&format!("(get-value ({}))\n", names.join(" ")));
        }
        let solver = std::env::var_os("DARK_Z3").unwrap_or_else(|| "z3".into());
        let failed = |why: String| (self.at, SolverFailed::diag(&why));
        let mut child = Command::new(&solver)
            .args(["-in", "-smt2"])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .map_err(|e| failed(format!("`{}` did not start: {e}", solver.to_string_lossy())))?;
        if let Some(mut input) = child.stdin.take() {
            input.write_all(query.as_bytes()).map_err(|e| failed(e.to_string()))?;
        }
        let out = child.wait_with_output().map_err(|e| failed(e.to_string()))?;
        let text = String::from_utf8_lossy(&out.stdout);
        let (verdict, model) = text.split_once('\n').unwrap_or((&text, ""));
        // (an error before the verdict is a script this pass got wrong: never a proof)
        match verdict.trim() {
            v @ ("sat" | "unsat" | "unknown") => Ok((v.to_owned(), model.to_owned())),
            other => Err(failed(format!("it answered `{other}`"))),
        }
    }

    /// The parameters' values in a model, as `a = 1, b = 2`.
    fn counterexample(&self, model: &str) -> String {
        let flat = model.split_whitespace().collect::<Vec<_>>().join(" ");
        let mut out = Vec::new();
        for (name, term) in &self.params {
            let (term, width) = match term {
                Term::Bool(n) => (n, 1),
                Term::Bits(n, w) => (n, *w),
                _ => continue,
            };
            let Some(rest) = flat.split(&format!("({term} ")).nth(1) else { continue };
            let Some(raw) = rest.split(')').next() else { continue };
            let number = if let Some(hex) = raw.strip_prefix("#x") {
                u128::from_str_radix(hex, 16).ok()
            } else {
                raw.strip_prefix("#b").and_then(|bin| u128::from_str_radix(bin, 2).ok())
            };
            out.push(match number {
                // (the IR does not say whether an integer is signed)
                Some(n) if width < 128 && n >> (width - 1) != 0 => format!("{name} = {} ({n} unsigned)", n as i128 - (1i128 << width)),
                Some(n) => format!("{name} = {n}"),
                None => format!("{name} = {raw}"),
            });
        }
        if out.is_empty() { "there is a path where it is false".to_owned() } else { format!("false when {}", out.join(", ")) }
    }

    /// `holds` has to be true wherever `reach` is; it is taken as true from here on.
    fn prove(&mut self, reach: &str, holds: &str, what: &str) -> Result<(), Failure> {
        let (verdict, model) = self.solve(&format!("(and {reach} (not {holds}))"))?;
        match verdict.as_str() {
            "unsat" => {}
            "sat" => {
                // small numbers read better, where there are any
                let small: Vec<String> = self
                    .params
                    .iter()
                    .filter_map(|(_, t)| match t {
                        Term::Bits(n, w) if (9..128).contains(w) => Some(format!("(bvsle (_ bv{} {w}) {n}) (bvsle {n} (_ bv100 {w}))", (1u128 << w) - 100)),
                        _ => None,
                    })
                    .collect();
                let near = self.solve(&format!("(and {reach} (not {holds}) {})", small.join(" ")))?;
                let model = if near.0 == "sat" { near.1 } else { model };
                let why = self.counterexample(&model);
                self.found.push((self.at, Unproved::diag(what, &why)));
            }
            _ => self.found.push((self.at, Unproved::diag(what, "the solver could not decide it within its limit"))),
        }
        self.assume(reach, holds);
        Ok(())
    }

    fn assume(&mut self, reach: &str, holds: &str) {
        self.script.push_str(&format!("(assert (=> {reach} {holds}))\n"));
    }

    fn function(&mut self, function: OpId) -> Result<(), Failure> {
        self.at = function;
        if attr(self.module, self.ctx, function, "generics").is_some() || attr(self.module, self.ctx, function, "sym_generics").is_some() {
            return Err(self.unsupported("a generic function"));
        }
        let Some(&region) = self.module.op(function).regions.first() else {
            return Err(self.unsupported("a function with no body"));
        };
        let Some(&entry) = self.module.region(region).blocks.first() else {
            return Err(self.unsupported("a function with no body"));
        };
        let mut args = Vec::new();
        for &param in &self.module.block(entry).args {
            let term = self.arbitrary(param);
            let name = self.module.get_ident(self.module.value(param).name);
            self.params.push((name.to_string(), term.clone()));
            args.push(term);
        }
        self.region(region, args, "true".to_owned(), AHashMap::new(), true)?;
        Ok(())
    }

    /// The blocks of `region`, each after every block that leads to it.
    fn order(&self, region: RegionId) -> Result<Vec<BlockId>, Failure> {
        let Some(&entry) = self.module.region(region).blocks.first() else { return Ok(Vec::new()) };
        let mut order = Vec::new();
        let mut open = AHashSet::new();
        let mut done = AHashSet::new();
        // (block, whether its successors have been visited)
        let mut stack = vec![(entry, false)];
        while let Some((block, leaving)) = stack.pop() {
            if leaving {
                open.remove(&block);
                if done.insert(block) {
                    order.push(block);
                }
                continue;
            }
            if done.contains(&block) {
                continue;
            }
            if !open.insert(block) {
                return Err(self.unsupported("a loop"));
            }
            stack.push((block, true));
            for op in self.module.block_ops(block) {
                for successor in &self.module.op(op).successors {
                    if open.contains(&successor.block) {
                        return Err(self.unsupported("a loop"));
                    }
                    stack.push((successor.block, false));
                }
            }
        }
        order.reverse();
        Ok(order)
    }

    /// Runs `region` from `reach` with `args`, and returns the ways out of it. `outer`: it is the verified function's own body, so its
    /// ops are where a failure is reported.
    fn region(
        &mut self,
        region: RegionId,
        args: Vec<Term>,
        reach: String,
        memory: AHashMap<ValueId, Term>,
        outer: bool,
    ) -> Result<Vec<Edge>, Failure> {
        let order = self.order(region)?;
        let mut incoming: AHashMap<BlockId, Vec<Edge>> = AHashMap::new();
        if let Some(&entry) = order.first() {
            incoming.insert(entry, vec![Edge { reach, values: args, memory }]);
        }
        let mut exits = Vec::new();
        for block in order {
            let Some(edges) = incoming.remove(&block) else { continue };
            let (reach, values, mut memory) = self.join(edges);
            for (&param, value) in self.module.block(block).args.iter().zip(values) {
                self.env.insert(param, value);
            }
            let ops: Vec<OpId> = self.module.block_ops(block).collect();
            for op in ops {
                if outer {
                    self.at = op;
                }
                let data = self.module.op(op);
                let operands: Vec<Term> = data.operands.iter().map(|u| self.env.get(&u.value).cloned().unwrap_or(Term::Opaque)).collect();
                match self.op_name(op) {
                    "cf.br" | "cf.cond_br" => {
                        let conditions = match (self.op_name(op), operands.first()) {
                            ("cf.br", _) => vec![reach.clone()],
                            (_, Some(Term::Bool(c))) => vec![
                                self.define("Bool", format!("(and {reach} {c})")),
                                self.define("Bool", format!("(and {reach} (not {c}))")),
                            ],
                            _ => return Err(self.unsupported("a branch on a value it does not follow")),
                        };
                        for (successor, condition) in data.successors.iter().zip(conditions) {
                            let values = successor.args.iter().map(|u| self.env.get(&u.value).cloned().unwrap_or(Term::Opaque)).collect();
                            incoming.entry(successor.block).or_default().push(Edge { reach: condition, values, memory: memory.clone() });
                        }
                    }
                    "func.return" | "scf.yield" => exits.push(Edge { reach: reach.clone(), values: operands, memory: memory.clone() }),
                    _ => self.op(op, &operands, &reach, &mut memory)?,
                }
            }
        }
        Ok(exits)
    }

    /// One value for each place the edges hand one to, chosen by the edge that is taken.
    fn join(&mut self, mut edges: Vec<Edge>) -> (String, Vec<Term>, AHashMap<ValueId, Term>) {
        let Some(mut joined) = edges.pop() else { return ("false".to_owned(), Vec::new(), AHashMap::new()) };
        for edge in edges {
            let mut values = Vec::with_capacity(joined.values.len());
            for (a, b) in edge.values.into_iter().zip(joined.values) {
                values.push(self.choose(&edge.reach, a, b));
            }
            joined.values = values;
            let mut memory = AHashMap::new();
            for (slot, b) in joined.memory {
                if let Some(a) = edge.memory.get(&slot) {
                    let value = self.choose(&edge.reach, a.clone(), b);
                    memory.insert(slot, value);
                }
            }
            joined.memory = memory;
            joined.reach = self.define("Bool", format!("(or {} {})", edge.reach, joined.reach));
        }
        (joined.reach, joined.values, joined.memory)
    }

    fn choose(&mut self, when: &str, a: Term, b: Term) -> Term {
        if a == b {
            return a;
        }
        match (a, b) {
            (Term::Bool(a), Term::Bool(b)) => self.bool(format!("(ite {when} {a} {b})")),
            (Term::Bits(a, w), Term::Bits(b, v)) if w == v => self.bits(format!("(ite {when} {a} {b})"), w),
            _ => Term::Opaque,
        }
    }

    fn op(&mut self, op: OpId, operands: &[Term], reach: &str, memory: &mut AHashMap<ValueId, Term>) -> Result<(), Failure> {
        let data = self.module.op(op);
        let name = self.op_name(op);
        let results: Vec<ValueId> = data.results.iter().map(|&(r, _)| r).collect();
        let out = match (name, operands) {
            ("arith.constant", _) => {
                let result = results[0];
                let value = attr(self.module, self.ctx, op, "value");
                Some(match value.and_then(|v| self.integer(v)) {
                    Some(n) => self.constant(result, n),
                    None => self.arbitrary(result),
                })
            }
            ("arith.cmpi", [Term::Bits(a, _), Term::Bits(b, _)]) => {
                let predicate = self.text(op, "predicate").unwrap_or_default();
                let term = match predicate.as_str() {
                    "eq" => format!("(= {a} {b})"),
                    "ne" => format!("(distinct {a} {b})"),
                    p @ ("slt" | "sle" | "sgt" | "sge" | "ult" | "ule" | "ugt" | "uge") => format!("(bv{p} {a} {b})"),
                    _ => return Err(self.unsupported("a comparison it does not know")),
                };
                Some(self.bool(term))
            }
            ("arith.select", [Term::Bool(c), a, b]) => Some(self.choose(c, a.clone(), b.clone())),
            (_, [Term::Bits(a, w), Term::Bits(b, _)]) if binary(name).is_some() => {
                let (a, b, w) = (a.clone(), b.clone(), *w);
                self.unsafe_claims(op, name, &a, &b, w, reach)?;
                let Some(operator) = binary(name) else { return Err(self.unsupported(name)) };
                Some(self.bits(format!("({operator} {a} {b})"), w))
            }
            ("arith.andi" | "arith.ori" | "arith.xori", [Term::Bool(a), Term::Bool(b)]) => {
                let operator = match name {
                    "arith.andi" => "and",
                    "arith.ori" => "or",
                    _ => "xor",
                };
                Some(self.bool(format!("({operator} {a} {b})")))
            }
            ("arith.extsi" | "arith.extui" | "arith.trunci" | "arith.index_cast" | "arith.index_castui" | "gen.cast", [value]) => {
                let signed = match name {
                    "arith.extsi" | "arith.index_cast" => true,
                    "gen.cast" => attr(self.module, self.ctx, op, "unsigned").is_none(),
                    _ => false,
                };
                Some(self.cast(value.clone(), results[0], signed)?)
            }
            (
                "llvm.intr.sadd.with.overflow" | "llvm.intr.uadd.with.overflow" | "llvm.intr.ssub.with.overflow"
                | "llvm.intr.usub.with.overflow" | "llvm.intr.smul.with.overflow" | "llvm.intr.umul.with.overflow",
                [Term::Bits(a, w), Term::Bits(b, _)],
            ) => {
                let (a, b, w) = (a.clone(), b.clone(), *w);
                let signed = if name.starts_with("llvm.intr.s") { 's' } else { 'u' };
                let kind = if name.contains("add") {
                    "add"
                } else if name.contains("sub") {
                    "sub"
                } else {
                    "mul"
                };
                let value = self.bits(format!("(bv{kind} {a} {b})"), w);
                let overflow = self.bool(format!("(bv{signed}{kind}o {a} {b})"));
                Some(Term::Pair(Box::new(value), Box::new(overflow)))
            }
            ("llvm.extractvalue", [Term::Pair(value, overflow)]) => {
                let at = match attr(self.module, self.ctx, op, "position") {
                    Some(AttrValue::List(at, _) | AttrValue::DenseArray { values: at, .. }) => at.first().and_then(|v| self.integer(v)),
                    _ => None,
                };
                match at {
                    Some(0) => Some((**value).clone()),
                    Some(1) => Some((**overflow).clone()),
                    _ => return Err(self.unsupported("this `llvm.extractvalue`")),
                }
            }
            ("memref.alloca", _) if operands.is_empty() => Some(Term::Slot(results[0])),
            ("memref.load", [Term::Slot(slot)]) => Some(match memory.get(slot) {
                Some(value) => value.clone(),
                None => self.arbitrary(results[0]),
            }),
            ("memref.store", [value, Term::Slot(slot)]) => {
                memory.insert(*slot, value.clone());
                None
            }
            ("cf.assert", [Term::Bool(c), ..]) => {
                let c = c.clone();
                let what = self.check_name(op);
                self.prove(reach, &c, &what)?;
                None
            }
            ("llvm.intr.assume", [Term::Bool(c)]) => {
                let c = c.clone();
                self.prove(reach, &c, "what is assumed here")?;
                None
            }
            ("contract.ensures", [Term::Bool(c), ..]) => {
                let c = c.clone();
                self.prove(reach, &c, "the `post`")?;
                None
            }
            // what a followed callee asks of its caller is this function's to prove
            ("contract.requires", [Term::Bool(c), ..]) if self.depth > 0 => {
                let c = c.clone();
                self.prove(reach, &c, "the callee's `pre`")?;
                None
            }
            ("contract.requires", [Term::Bool(c), ..]) => {
                let c = c.clone();
                self.assume(reach, &c);
                // a `pre` that can never hold would prove anything
                if self.solve(reach)?.0 == "unsat" {
                    return Err((self.at, ContradictoryPre::diag()));
                }
                None
            }
            ("llvm.unreachable", _) => {
                self.prove(reach, "false", "that this is never reached")?;
                None
            }
            ("scf.execute_region", _) => {
                let region = data.regions[0];
                let exits = self.region(region, Vec::new(), reach.to_owned(), memory.clone(), false)?;
                self.leave(exits, &results, memory);
                return Ok(());
            }
            ("func.call", _) => {
                let callee = match attr(self.module, self.ctx, op, "callee") {
                    Some(AttrValue::SymbolRef(path, _)) => self.symbols.resolve_from(self.module, op, path),
                    _ => None,
                };
                // the operators and conversions of the library are inlined; anything else is a call, whose contract is phase 2
                let followed = callee.filter(|&f| {
                    ["alwaysinline", "inlinehint"].iter().any(|k| attr(self.module, self.ctx, f, k).is_some()) && self.depth < CALL_DEPTH
                });
                let Some(&region) = followed.and_then(|f| self.module.op(f).regions.first()) else {
                    return Err(self.unsupported("a call to another function"));
                };
                self.depth += 1;
                let exits = self.region(region, operands.to_vec(), reach.to_owned(), memory.clone(), false)?;
                self.depth -= 1;
                self.leave(exits, &results, memory);
                return Ok(());
            }
            _ => return Err(self.unsupported(&format!("`{name}`"))),
        };
        if let (Some(out), Some(&result)) = (out, results.first()) {
            self.env.insert(result, out);
        }
        Ok(())
    }

    /// Takes what a region or a callee gave back as the results of `op`.
    fn leave(&mut self, exits: Vec<Edge>, results: &[ValueId], memory: &mut AHashMap<ValueId, Term>) {
        if exits.is_empty() {
            return;
        }
        let (_, values, after) = self.join(exits);
        for (&result, value) in results.iter().zip(values) {
            self.env.insert(result, value);
        }
        *memory = after;
    }

    fn cast(&mut self, value: Term, result: ValueId, signed: bool) -> Result<Term, Failure> {
        let Some(to) = self.width(result) else { return Err(self.unsupported("a conversion to or from a type that is not an integer")) };
        let (term, from) = match value {
            Term::Bool(b) => (format!("(ite {b} #b1 #b0)"), 1),
            Term::Bits(t, w) => (t, w),
            _ => return Err(self.unsupported("a conversion to or from a type that is not an integer")),
        };
        if to == 1 {
            return Ok(self.bool(format!("(= ((_ extract 0 0) {term}) #b1)")));
        }
        let term = if to > from {
            let extend = if signed { "sign_extend" } else { "zero_extend" };
            format!("((_ {extend} {}) {term})", to - from)
        } else if to < from {
            format!("((_ extract {} 0) {term})", to - 1)
        } else {
            term
        };
        Ok(self.bits(term, to))
    }

    /// What has to be true for an arithmetic op to be defined, and to be what its flags claim.
    fn unsafe_claims(&mut self, op: OpId, name: &str, a: &str, b: &str, w: u32, reach: &str) -> Result<(), Failure> {
        let zero = format!("(_ bv0 {w})");
        if matches!(name, "arith.divsi" | "arith.divui" | "arith.remsi" | "arith.remui") {
            self.prove(reach, &format!("(distinct {b} {zero})"), "that the divisor is not zero")?;
        }
        if matches!(name, "arith.divsi" | "arith.remsi") {
            self.prove(reach, &format!("(not (bvsdivo {a} {b}))"), "that the division does not overflow")?;
        }
        if matches!(name, "arith.shli" | "arith.shrsi" | "arith.shrui") {
            self.prove(reach, &format!("(bvult {b} (_ bv{w} {w}))"), "that the shift is shorter than the value")?;
        }
        let flags = self.text(op, "overflowFlags").unwrap_or_default();
        let kind = match name {
            "arith.addi" => "add",
            "arith.subi" => "sub",
            "arith.muli" => "mul",
            _ if flags.is_empty() => return Ok(()),
            _ => return Err(self.unsupported("overflow flags on this op")),
        };
        for (flag, signed) in [("nsw", 's'), ("nuw", 'u')] {
            if flags.contains(flag) {
                self.prove(reach, &format!("(not (bv{signed}{kind}o {a} {b}))"), "that there is no overflow")?;
            }
        }
        if attr(self.module, self.ctx, op, "exact").is_some() || attr(self.module, self.ctx, op, "isExact").is_some() {
            return Err(self.unsupported("an `exact` flag"));
        }
        Ok(())
    }

    fn integer(&self, value: &AttrValue) -> Option<i128> {
        match value {
            AttrValue::Bool(b, _) => Some(i128::from(*b)),
            AttrValue::Int(id, _) => self.module.get_int(*id).and_then(|n| i128::try_from(n).ok()),
            AttrValue::Typed { value, .. } => self.integer(self.ctx.get_attr(*value)?),
            _ => None,
        }
    }

    /// An attribute that is written as a word, a string or a list of them.
    fn text(&self, op: OpId, key: &str) -> Option<String> {
        fn of(module: &Module, value: &AttrValue) -> String {
            match value {
                AttrValue::Str(s, _) => module.get_string(*s).to_owned(),
                AttrValue::Id(s, _) => module.get_ident(*s).to_string(),
                AttrValue::List(items, _) => items.iter().map(|v| of(module, v)).collect::<Vec<_>>().join(""),
                _ => String::new(),
            }
        }
        attr(self.module, self.ctx, op, key).map(|v| of(self.module, v))
    }

    /// What a failed `cf.assert` checks, from the start of its message.
    fn check_name(&self, op: OpId) -> String {
        let message = self.text(op, "msg").unwrap_or_default();
        let head = message.split(['{', ':', '(']).next().unwrap_or_default().trim();
        match head {
            "" | "assertion failed" => "this assertion".to_owned(),
            head => format!("there is no {head}"),
        }
    }
}

fn binary(name: &str) -> Option<&'static str> {
    Some(match name {
        "arith.addi" => "bvadd",
        "arith.subi" => "bvsub",
        "arith.muli" => "bvmul",
        "arith.divsi" => "bvsdiv",
        "arith.divui" => "bvudiv",
        "arith.remsi" => "bvsrem",
        "arith.remui" => "bvurem",
        "arith.andi" => "bvand",
        "arith.ori" => "bvor",
        "arith.xori" => "bvxor",
        "arith.shli" => "bvshl",
        "arith.shrsi" => "bvashr",
        "arith.shrui" => "bvlshr",
        _ => return None,
    })
}
