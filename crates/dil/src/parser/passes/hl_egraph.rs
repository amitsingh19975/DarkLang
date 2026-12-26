//! Stage 1 High-Level E-Graph Pass (`hl-egraph`): algebraic equality saturation, `@fact` lattice
//! propagation, multi-pattern joins, ownership-aware (`Unique`) linear rules, and DAG-aware
//! `@cost` extraction over high-level DIL calls and ops (runs BEFORE `inline`).
//!
//! Reads module-level `"rewrite.fact"` and `"rewrite.rule"` metadata ops plus optional
//! `cost = {alloc, work, cycles}` attributes on `func.func`, saturates eligible blocks per
//! function (indexed by LHS head symbols so functions without matching calls exit in O(1)),
//! and materializes the lowest-DAG-cost equivalent SSA subgraph back into DIL.

use ahash::{AHashMap, AHashSet};
use dark_lang_adt::dom_tree::KeyedDomTree;
use dark_lang_common::index::Index as _;
use smallvec::SmallVec;

use super::purity::{callee_name, pure_functions};
use crate::parser::{
    ir::{
        attr::AttrValue,
        context::Context,
        ids::{BlockId, OpId, RegionId, TypeId, ValueId},
        loc::TokenSpanIndex,
        module::Module,
        flags::OpFlags,
        types::Type,
    },
    pass::{Editor, Effect, Pass, PassCx, PassResult},
};

const MAX_NODES: usize = 4096;
const MAX_ROUNDS: usize = 12;
const INITIAL_MATCH_LIMIT: usize = 256;

// ============================================================================
// Cost Model: lexicographic `(allocs, work_class, cycles)`
// ============================================================================

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct Cost {
    allocs: u32,
    work: u32,
    cycles: u32,
}

impl Cost {
    const ZERO: Cost = Cost { allocs: 0, work: 0, cycles: 0 };
    const INF: Cost = Cost { allocs: u32::MAX, work: u32::MAX, cycles: u32::MAX };

    fn add(self, other: Cost) -> Cost {
        if self == Self::INF || other == Self::INF {
            return Self::INF;
        }
        Cost {
            allocs: self.allocs.saturating_add(other.allocs),
            work: self.work.saturating_add(other.work),
            cycles: self.cycles.saturating_add(other.cycles),
        }
    }
}

const WORK_CONST: u32 = 0;
const WORK_LOG_N: u32 = 10;
const WORK_LINEAR: u32 = 100;
const WORK_N_LOG_N: u32 = 200;
const WORK_QUAD: u32 = 1000;

fn work_rank(s: &str) -> u32 {
    match s {
        "const" | "o1" | "1" => WORK_CONST,
        "logN" | "logn" | "log" => WORK_LOG_N,
        "linear" | "n" => WORK_LINEAR,
        "nLogN" | "nlogn" | "nlogN" => WORK_N_LOG_N,
        "quad" | "n2" => WORK_QUAD,
        _ => WORK_CONST,
    }
}

// ============================================================================
// Lattice `@fact` values
// ============================================================================

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum FactJoin {
    BoolOr,
    BoolAnd,
    OptAgree,
    IntervalIntersect,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum FactVal {
    Bool(bool),
    OptInt(Option<i64>),
    Conflict,
    Interval(i64, i64),
}

impl FactJoin {
    fn bottom(self) -> FactVal {
        match self {
            FactJoin::BoolOr => FactVal::Bool(false),
            FactJoin::BoolAnd => FactVal::Bool(true),
            FactJoin::OptAgree => FactVal::OptInt(None),
            FactJoin::IntervalIntersect => FactVal::Interval(i64::MIN, i64::MAX),
        }
    }

    fn merge(self, a: FactVal, b: FactVal) -> FactVal {
        match (self, a, b) {
            (FactJoin::BoolOr, FactVal::Bool(x), FactVal::Bool(y)) => FactVal::Bool(x || y),
            (FactJoin::BoolAnd, FactVal::Bool(x), FactVal::Bool(y)) => FactVal::Bool(x && y),
            (FactJoin::OptAgree, FactVal::Conflict, _) | (FactJoin::OptAgree, _, FactVal::Conflict) => {
                FactVal::Conflict
            }
            (FactJoin::OptAgree, FactVal::OptInt(None), x)
            | (FactJoin::OptAgree, x, FactVal::OptInt(None)) => x,
            (FactJoin::OptAgree, FactVal::OptInt(Some(x)), FactVal::OptInt(Some(y))) => {
                if x == y { FactVal::OptInt(Some(x)) } else { FactVal::Conflict }
            }
            (FactJoin::IntervalIntersect, FactVal::Interval(l1, h1), FactVal::Interval(l2, h2)) => {
                FactVal::Interval(l1.max(l2), h1.min(h2))
            }
            _ => a,
        }
    }
}

// ============================================================================
// Pattern / Guard S-expression AST
// ============================================================================

#[derive(Clone, Debug)]
enum Pat {
    Var(String),
    Int(i128),
    Bool(bool),
    Call { callee: String, args: Vec<Pat> },
    StructExtract { src: Box<Pat>, field: String },
    Op { name: String, args: Vec<Pat> },
}

impl Pat {
    fn head_symbols(&self, out: &mut Vec<String>) {
        match self {
            Pat::Call { callee, args } => {
                out.push(callee.clone());
                for a in args {
                    a.head_symbols(out);
                }
            }
            Pat::StructExtract { src, .. } => src.head_symbols(out),
            Pat::Op { name, args } => {
                out.push(name.clone());
                for a in args {
                    a.head_symbols(out);
                }
            }
            Pat::Var(_) | Pat::Int(_) | Pat::Bool(_) => {}
        }
    }
}

#[derive(Clone, Debug)]
enum Guard {
    True,
    Fact { name: String, arg: Pat },
    Pure(String),
    Unique(String),
    Const(String),
    And(Box<Guard>, Box<Guard>),
    Or(Box<Guard>, Box<Guard>),
    Not(Box<Guard>),
    Cmp { op: CmpOp, lhs: GuardVal, rhs: GuardVal },
}

#[derive(Clone, Copy, Debug)]
enum CmpOp {
    Eq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge,
}

#[derive(Clone, Debug)]
enum GuardVal {
    Int(i64),
    RangeLo(String),
    RangeHi(String),
    ConstOf(String),
    FactOpt(String, String),
}

impl Guard {
    fn unique_vars(&self, out: &mut SmallVec<[String; 2]>) {
        match self {
            Guard::Unique(v) => {
                if !out.contains(v) {
                    out.push(v.clone());
                }
            }
            Guard::And(a, b) | Guard::Or(a, b) => {
                a.unique_vars(out);
                b.unique_vars(out);
            }
            Guard::Not(a) => a.unique_vars(out),
            _ => {}
        }
    }
}

#[derive(Clone, Debug)]
struct RewriteRule {
    _name: String,
    lhs: Vec<Pat>,
    rhs: Vec<Pat>,
    guard: Guard,
    bidir: bool,
}

#[derive(Clone, Debug)]
enum FactRhs {
    Bool(bool),
    Int(i64),
    CopyFact { fact: String, var: String },
}

#[derive(Clone, Debug)]
struct FactRule {
    fact: String,
    lhs: Pat,
    rhs: FactRhs,
}

// ============================================================================
// Tiny S-expr Parser for Patterns & Guards
// ============================================================================

struct SExpr<'a> {
    src: &'a str,
    pos: usize,
}

impl<'a> SExpr<'a> {
    fn new(src: &'a str) -> Self {
        Self { src, pos: 0 }
    }

    fn skip_ws(&mut self) {
        while self.pos < self.src.len() {
            let b = self.src.as_bytes()[self.pos];
            if b.is_ascii_whitespace() {
                self.pos += 1;
            } else {
                break;
            }
        }
    }

    fn peek(&mut self) -> Option<u8> {
        self.skip_ws();
        self.src.as_bytes().get(self.pos).copied()
    }

    fn eat(&mut self, ch: u8) -> bool {
        if self.peek() == Some(ch) {
            self.pos += 1;
            true
        } else {
            false
        }
    }

    fn atom(&mut self) -> Option<String> {
        self.skip_ws();
        if self.pos >= self.src.len() {
            return None;
        }
        let start = self.pos;
        let bytes = self.src.as_bytes();
        // Support `@"quoted$name"` or `"quoted"`
        if bytes[self.pos] == b'@' && self.pos + 1 < bytes.len() && bytes[self.pos + 1] == b'"' {
            self.pos += 2;
            let mut s = String::from("@");
            while self.pos < bytes.len() && bytes[self.pos] != b'"' {
                s.push(bytes[self.pos] as char);
                self.pos += 1;
            }
            if self.pos < bytes.len() {
                self.pos += 1;
            }
            return Some(s);
        }
        if bytes[self.pos] == b'"' {
            self.pos += 1;
            let mut s = String::new();
            while self.pos < bytes.len() && bytes[self.pos] != b'"' {
                s.push(bytes[self.pos] as char);
                self.pos += 1;
            }
            if self.pos < bytes.len() {
                self.pos += 1;
            }
            return Some(s);
        }
        while self.pos < bytes.len() {
            let b = bytes[self.pos];
            if b.is_ascii_whitespace() || b == b'(' || b == b')' {
                break;
            }
            self.pos += 1;
        }
        (self.pos > start).then(|| self.src[start..self.pos].to_owned())
    }

    fn parse_pat(&mut self) -> Option<Pat> {
        if self.eat(b'(') {
            let head = self.atom()?;
            if head == "struct.extract" {
                let src = self.parse_pat()?;
                let field = self.atom()?;
                if !self.eat(b')') {
                    return None;
                }
                return Some(Pat::StructExtract { src: Box::new(src), field });
            }
            let mut args = Vec::new();
            while self.peek() != Some(b')') {
                args.push(self.parse_pat()?);
            }
            self.eat(b')');
            if let Some(callee) = head.strip_prefix('@') {
                Some(Pat::Call { callee: callee.to_owned(), args })
            } else {
                Some(Pat::Op { name: head, args })
            }
        } else {
            let tok = self.atom()?;
            if let Some(var) = tok.strip_prefix('?') {
                Some(Pat::Var(var.to_owned()))
            } else if tok == "true" {
                Some(Pat::Bool(true))
            } else if tok == "false" {
                Some(Pat::Bool(false))
            } else if let Ok(n) = tok.parse::<i128>() {
                Some(Pat::Int(n))
            } else if let Some(callee) = tok.strip_prefix('@') {
                Some(Pat::Call { callee: callee.to_owned(), args: Vec::new() })
            } else {
                None
            }
        }
    }

    fn parse_guard_val(&mut self) -> Option<GuardVal> {
        if self.eat(b'(') {
            let head = self.atom()?;
            let arg = self.atom()?;
            let var = arg.strip_prefix('?').unwrap_or(&arg).to_owned();
            if !self.eat(b')') {
                return None;
            }
            match head.as_str() {
                "Range.lo" => Some(GuardVal::RangeLo(var)),
                "Range.hi" => Some(GuardVal::RangeHi(var)),
                "Const" => Some(GuardVal::ConstOf(var)),
                fact => Some(GuardVal::FactOpt(fact.to_owned(), var)),
            }
        } else {
            let tok = self.atom()?;
            if let Ok(n) = tok.parse::<i64>() {
                Some(GuardVal::Int(n))
            } else if let Some(v) = tok.strip_prefix('?') {
                Some(GuardVal::ConstOf(v.to_owned()))
            } else {
                None
            }
        }
    }

    fn parse_guard(&mut self) -> Option<Guard> {
        if self.eat(b'(') {
            let head = self.atom()?;
            let g = match head.as_str() {
                "and" => {
                    let a = self.parse_guard()?;
                    let b = self.parse_guard()?;
                    Guard::And(Box::new(a), Box::new(b))
                }
                "or" => {
                    let a = self.parse_guard()?;
                    let b = self.parse_guard()?;
                    Guard::Or(Box::new(a), Box::new(b))
                }
                "not" => Guard::Not(Box::new(self.parse_guard()?)),
                "Pure" => {
                    let a = self.atom()?;
                    Guard::Pure(a.strip_prefix('?').unwrap_or(&a).to_owned())
                }
                "Unique" => {
                    let a = self.atom()?;
                    Guard::Unique(a.strip_prefix('?').unwrap_or(&a).to_owned())
                }
                "Const" => {
                    let a = self.atom()?;
                    Guard::Const(a.strip_prefix('?').unwrap_or(&a).to_owned())
                }
                "==" | "!=" | "<" | "<=" | ">" | ">=" => {
                    let op = match head.as_str() {
                        "==" => CmpOp::Eq,
                        "!=" => CmpOp::Ne,
                        "<" => CmpOp::Lt,
                        "<=" => CmpOp::Le,
                        ">" => CmpOp::Gt,
                        _ => CmpOp::Ge,
                    };
                    let lhs = self.parse_guard_val()?;
                    let rhs = self.parse_guard_val()?;
                    Guard::Cmp { op, lhs, rhs }
                }
                fact => {
                    let arg = self.parse_pat()?;
                    Guard::Fact { name: fact.to_owned(), arg }
                }
            };
            if !self.eat(b')') {
                return None;
            }
            Some(g)
        } else {
            let tok = self.atom()?;
            (tok == "true").then_some(Guard::True)
        }
    }

    fn parse_fact_rhs(&mut self) -> Option<FactRhs> {
        if self.eat(b'(') {
            let fact = self.atom()?;
            let arg = self.atom()?;
            let var = arg.strip_prefix('?').unwrap_or(&arg).to_owned();
            if !self.eat(b')') {
                return None;
            }
            Some(FactRhs::CopyFact { fact, var })
        } else {
            let tok = self.atom()?;
            if tok == "true" {
                Some(FactRhs::Bool(true))
            } else if tok == "false" {
                Some(FactRhs::Bool(false))
            } else if let Ok(n) = tok.parse::<i64>() {
                Some(FactRhs::Int(n))
            } else {
                None
            }
        }
    }
}

// ============================================================================
// High-Level E-Graph
// ============================================================================

type Id = u32;

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
enum ENode {
    Leaf(ValueId),
    ConstInt(i128, TypeId),
    ConstBool(bool),
    Call { callee: String, args: SmallVec<[Id; 4]> },
    StructExtract { src: Id, field: String },
    Op { name: String, args: SmallVec<[Id; 4]> },
}

impl ENode {
    fn canonical(&self, uf: &[Id]) -> ENode {
        let find = |mut x: Id| -> Id {
            while uf[x as usize] != x {
                x = uf[x as usize];
            }
            x
        };
        match self {
            ENode::Leaf(v) => ENode::Leaf(*v),
            ENode::ConstInt(n, t) => ENode::ConstInt(*n, *t),
            ENode::ConstBool(b) => ENode::ConstBool(*b),
            ENode::Call { callee, args } => ENode::Call {
                callee: callee.clone(),
                args: args.iter().map(|&a| find(a)).collect(),
            },
            ENode::StructExtract { src, field } => ENode::StructExtract {
                src: find(*src),
                field: field.clone(),
            },
            ENode::Op { name, args } => ENode::Op {
                name: name.clone(),
                args: args.iter().map(|&a| find(a)).collect(),
            },
        }
    }

    fn children(&self) -> SmallVec<[Id; 4]> {
        match self {
            ENode::Leaf(_) | ENode::ConstInt(..) | ENode::ConstBool(_) => SmallVec::new(),
            ENode::Call { args, .. } | ENode::Op { args, .. } => args.clone(),
            ENode::StructExtract { src, .. } => SmallVec::from_slice(&[*src]),
        }
    }
}

#[derive(Clone, Debug)]
struct NodeMeta {
    /// If non-empty, this e-node may only be extracted when each listed e-class's original SSA
    /// value has a single linear use (`Unique(x)` soundness!).
    requires_unique: SmallVec<[Id; 2]>,
    /// Original DIL op if this node came directly from the input block.
    orig_op: Option<OpId>,
}

struct EClass {
    nodes: Vec<(ENode, NodeMeta)>,
    ty: TypeId,
    /// Original SSA value from the block (so unchanged e-classes reuse it directly).
    orig_val: Option<ValueId>,
    facts: AHashMap<String, FactVal>,
    range: Option<(i64, i64)>,
}

struct HlEGraph {
    uf: Vec<Id>,
    classes: Vec<EClass>,
    hashcons: AHashMap<ENode, Id>,
    pending: Vec<Id>,
    fact_joins: AHashMap<String, FactJoin>,
    node_count: usize,
}

impl HlEGraph {
    fn new(fact_joins: AHashMap<String, FactJoin>) -> Self {
        Self {
            uf: Vec::new(),
            classes: Vec::new(),
            hashcons: AHashMap::new(),
            pending: Vec::new(),
            fact_joins,
            node_count: 0,
        }
    }

    fn find(&self, mut x: Id) -> Id {
        while self.uf[x as usize] != x {
            x = self.uf[x as usize];
        }
        x
    }

    fn find_mut(&mut self, x: Id) -> Id {
        let root = self.find(x);
        let mut cur = x;
        while self.uf[cur as usize] != root {
            let next = self.uf[cur as usize];
            self.uf[cur as usize] = root;
            cur = next;
        }
        root
    }

    fn add(&mut self, node: ENode, ty: TypeId, meta: NodeMeta, orig_val: Option<ValueId>) -> Id {
        let canon = node.canonical(&self.uf);
        if let Some(&id) = self.hashcons.get(&canon) {
            let root = self.find_mut(id);
            let cls = &mut self.classes[root as usize];
            if cls.orig_val.is_none() {
                cls.orig_val = orig_val;
            }
            // If an unconditional version of the node is added, clear `requires_unique` on existing match.
            if meta.requires_unique.is_empty() {
                for (n, m) in &mut cls.nodes {
                    if *n == canon && !m.requires_unique.is_empty() {
                        m.requires_unique.clear();
                    }
                }
            }
            return root;
        }
        let id = self.uf.len() as Id;
        self.uf.push(id);
        let range = match &canon {
            ENode::ConstInt(n, _) => i64::try_from(*n).ok().map(|v| (v, v)),
            _ => None,
        };
        self.classes.push(EClass {
            nodes: vec![(canon.clone(), meta)],
            ty,
            orig_val,
            facts: AHashMap::new(),
            range,
        });
        self.hashcons.insert(canon, id);
        self.node_count += 1;
        id
    }

    fn union(&mut self, a: Id, b: Id) -> bool {
        let ra = self.find_mut(a);
        let rb = self.find_mut(b);
        if ra == rb {
            return false;
        }
        // Keep the lower id as root.
        let (root, child) = if ra < rb { (ra, rb) } else { (rb, ra) };
        self.uf[child as usize] = root;
        let child_nodes = std::mem::take(&mut self.classes[child as usize].nodes);
        let child_orig = self.classes[child as usize].orig_val;
        let child_range = self.classes[child as usize].range;
        let child_facts = std::mem::take(&mut self.classes[child as usize].facts);
        let rc = &mut self.classes[root as usize];
        if rc.orig_val.is_none() {
            rc.orig_val = child_orig;
        }
        rc.range = match (rc.range, child_range) {
            (Some((l1, h1)), Some((l2, h2))) => Some((l1.max(l2), h1.min(h2))),
            (Some(r), None) | (None, Some(r)) => Some(r),
            (None, None) => None,
        };
        for (k, v) in child_facts {
            let join = self.fact_joins.get(&k).copied().unwrap_or(FactJoin::BoolOr);
            let merged = match rc.facts.get(&k).copied() {
                Some(prev) => join.merge(prev, v),
                None => v,
            };
            rc.facts.insert(k, merged);
        }
        for (n, m) in child_nodes {
            if let Some((_, em)) = rc.nodes.iter_mut().find(|(en, _)| *en == n) {
                if m.requires_unique.is_empty() {
                    em.requires_unique.clear();
                }
                if em.orig_op.is_none() {
                    em.orig_op = m.orig_op;
                }
            } else {
                rc.nodes.push((n, m));
            }
        }
        self.pending.push(root);
        true
    }

    fn set_fact(&mut self, id: Id, fact: &str, val: FactVal) -> bool {
        let root = self.find_mut(id);
        let join = self.fact_joins.get(fact).copied().unwrap_or(FactJoin::BoolOr);
        let cls = &mut self.classes[root as usize];
        let prev = cls.facts.get(fact).copied().unwrap_or_else(|| join.bottom());
        let next = join.merge(prev, val);
        if next != prev {
            cls.facts.insert(fact.to_owned(), next);
            true
        } else {
            false
        }
    }

    fn get_fact(&self, id: Id, fact: &str) -> FactVal {
        let root = self.find(id);
        let join = self.fact_joins.get(fact).copied().unwrap_or(FactJoin::BoolOr);
        self.classes[root as usize]
            .facts
            .get(fact)
            .copied()
            .unwrap_or_else(|| join.bottom())
    }

    fn rebuild(&mut self) {
        while !self.pending.is_empty() {
            self.pending.clear();
            let mut new_hashcons: AHashMap<ENode, Id> = AHashMap::with_capacity(self.hashcons.len());
            let mut to_union: Vec<(Id, Id)> = Vec::new();
            for id in 0..self.classes.len() as Id {
                if self.find(id) != id {
                    continue;
                }
                let mut dedup: Vec<(ENode, NodeMeta)> = Vec::with_capacity(self.classes[id as usize].nodes.len());
                for (node, meta) in std::mem::take(&mut self.classes[id as usize].nodes) {
                    let canon = node.canonical(&self.uf);
                    let mut cmeta = meta;
                    for u in &mut cmeta.requires_unique {
                        *u = self.find(*u);
                    }
                    if let Some(&existing) = new_hashcons.get(&canon) {
                        let er = self.find(existing);
                        if er != id {
                            to_union.push((er, id));
                        }
                    } else {
                        new_hashcons.insert(canon.clone(), id);
                    }
                    if let Some((_, em)) = dedup.iter_mut().find(|(en, _)| *en == canon) {
                        if cmeta.requires_unique.is_empty() {
                            em.requires_unique.clear();
                        }
                        if em.orig_op.is_none() {
                            em.orig_op = cmeta.orig_op;
                        }
                    } else {
                        dedup.push((canon, cmeta));
                    }
                }
                self.classes[id as usize].nodes = dedup;
            }
            self.hashcons = new_hashcons;
            for (a, b) in to_union {
                self.union(a, b);
            }
        }
    }

    fn const_int(&self, id: Id) -> Option<i64> {
        let r = self.find(id);
        for (n, _) in &self.classes[r as usize].nodes {
            if let ENode::ConstInt(v, _) = n {
                return i64::try_from(*v).ok();
            }
        }
        None
    }
}

// ============================================================================
// E-Matching, Guard Evaluation, & RHS Instantiation
// ============================================================================

type Subst = AHashMap<String, Id>;

fn ematch_pat(g: &HlEGraph, pat: &Pat, class: Id, env: &Subst, out: &mut Vec<Subst>) {
    let r = g.find(class);
    match pat {
        Pat::Var(v) => {
            if let Some(&bound) = env.get(v) {
                if g.find(bound) == r {
                    out.push(env.clone());
                }
            } else {
                let mut next = env.clone();
                next.insert(v.clone(), r);
                out.push(next);
            }
        }
        Pat::Int(n) => {
            if g.classes[r as usize].nodes.iter().any(|(en, _)| matches!(en, ENode::ConstInt(k, _) if k == n)) {
                out.push(env.clone());
            }
        }
        Pat::Bool(b) => {
            if g.classes[r as usize].nodes.iter().any(|(en, _)| matches!(en, ENode::ConstBool(k) if k == b)) {
                out.push(env.clone());
            }
        }
        Pat::Call { callee, args } => {
            for (node, _) in &g.classes[r as usize].nodes {
                if let ENode::Call { callee: c, args: cargs } = node
                    && c == callee
                    && cargs.len() == args.len()
                {
                    let mut envs = vec![env.clone()];
                    for (sub_pat, &arg_id) in args.iter().zip(cargs.iter()) {
                        let mut next_envs = Vec::new();
                        for e in &envs {
                            ematch_pat(g, sub_pat, arg_id, e, &mut next_envs);
                        }
                        envs = next_envs;
                        if envs.is_empty() {
                            break;
                        }
                    }
                    out.extend(envs);
                }
            }
        }
        Pat::StructExtract { src, field } => {
            for (node, _) in &g.classes[r as usize].nodes {
                if let ENode::StructExtract { src: s, field: f } = node
                    && f == field
                {
                    ematch_pat(g, src, *s, env, out);
                }
            }
        }
        Pat::Op { name, args } => {
            for (node, _) in &g.classes[r as usize].nodes {
                if let ENode::Op { name: n, args: nargs } = node
                    && n == name
                    && nargs.len() == args.len()
                {
                    let mut envs = vec![env.clone()];
                    for (sub_pat, &arg_id) in args.iter().zip(nargs.iter()) {
                        let mut next_envs = Vec::new();
                        for e in &envs {
                            ematch_pat(g, sub_pat, arg_id, e, &mut next_envs);
                        }
                        envs = next_envs;
                        if envs.is_empty() {
                            break;
                        }
                    }
                    out.extend(envs);
                }
            }
        }
    }
}

fn ematch_all(g: &HlEGraph, pat: &Pat) -> Vec<(Id, Subst)> {
    let mut results = Vec::new();
    let empty = Subst::new();
    for id in 0..g.classes.len() as Id {
        if g.find(id) != id {
            continue;
        }
        let mut envs = Vec::new();
        ematch_pat(g, pat, id, &empty, &mut envs);
        for e in envs {
            results.push((id, e));
        }
    }
    results
}

fn ematch_multi(g: &HlEGraph, pats: &[Pat]) -> Vec<(SmallVec<[Id; 2]>, Subst)> {
    let Some((first, rest)) = pats.split_first() else {
        return Vec::new();
    };
    let mut acc: Vec<(SmallVec<[Id; 2]>, Subst)> = ematch_all(g, first)
        .into_iter()
        .map(|(id, env)| {
            let mut ids = SmallVec::new();
            ids.push(id);
            (ids, env)
        })
        .collect();
    for p in rest {
        let mut next = Vec::new();
        for (ids, env) in &acc {
            for id in 0..g.classes.len() as Id {
                if g.find(id) != id {
                    continue;
                }
                let mut envs = Vec::new();
                ematch_pat(g, p, id, env, &mut envs);
                for e in envs {
                    let mut new_ids = ids.clone();
                    new_ids.push(id);
                    next.push((new_ids, e));
                }
            }
        }
        acc = next;
        if acc.is_empty() {
            break;
        }
    }
    acc
}

fn eval_guard_val(g: &HlEGraph, gv: &GuardVal, env: &Subst) -> Option<i64> {
    match gv {
        GuardVal::Int(n) => Some(*n),
        GuardVal::RangeLo(v) => g.classes[g.find(*env.get(v)?) as usize].range.map(|(lo, _)| lo),
        GuardVal::RangeHi(v) => g.classes[g.find(*env.get(v)?) as usize].range.map(|(_, hi)| hi),
        GuardVal::ConstOf(v) => g.const_int(*env.get(v)?),
        GuardVal::FactOpt(fact, v) => match g.get_fact(*env.get(v)?, fact) {
            FactVal::OptInt(Some(n)) => Some(n),
            _ => None,
        },
    }
}

fn eval_guard(
    g: &HlEGraph,
    guard: &Guard,
    env: &Subst,
    pure_fns: &AHashSet<String>,
    fn_sigs: &AHashMap<String, FnInfo>,
) -> bool {
    match guard {
        Guard::True => true,
        Guard::And(a, b) => eval_guard(g, a, env, pure_fns, fn_sigs) && eval_guard(g, b, env, pure_fns, fn_sigs),
        Guard::Or(a, b) => eval_guard(g, a, env, pure_fns, fn_sigs) || eval_guard(g, b, env, pure_fns, fn_sigs),
        Guard::Not(a) => !eval_guard(g, a, env, pure_fns, fn_sigs),
        Guard::Pure(v) => {
            // A closure/function value or pure expression is pure if all callees inside its class are pure
            // (or it is an opaque leaf/constant).
            let Some(&id) = env.get(v) else { return false };
            let r = g.find(id);
            g.classes[r as usize].nodes.iter().any(|(n, _)| match n {
                ENode::Leaf(_) | ENode::ConstInt(..) | ENode::ConstBool(_) | ENode::StructExtract { .. } => true,
                ENode::Call { callee, .. } => pure_fns.contains(callee),
                ENode::Op { .. } => true,
            })
        }
        Guard::Unique(v) => {
            // Checked strictly during DAG extraction (requires_unique), so allow saturation here
            // as long as the variable is bound!
            env.contains_key(v)
        }
        Guard::Const(v) => env.get(v).is_some_and(|&id| g.const_int(id).is_some()),
        Guard::Fact { name, arg } => {
            let id = match arg {
                Pat::Var(v) => match env.get(v) {
                    Some(&id) => id,
                    None => return false,
                },
                _ => return false,
            };
            match g.get_fact(id, name) {
                FactVal::Bool(b) => b,
                FactVal::OptInt(Some(_)) => true,
                FactVal::OptInt(None) | FactVal::Conflict => false,
                FactVal::Interval(lo, hi) => lo <= hi,
            }
        }
        Guard::Cmp { op, lhs, rhs } => {
            let (Some(a), Some(b)) = (eval_guard_val(g, lhs, env), eval_guard_val(g, rhs, env)) else {
                return false;
            };
            match op {
                CmpOp::Eq => a == b,
                CmpOp::Ne => a != b,
                CmpOp::Lt => a < b,
                CmpOp::Le => a <= b,
                CmpOp::Gt => a > b,
                CmpOp::Ge => a >= b,
            }
        }
    }
}

fn instantiate_pat(
    g: &mut HlEGraph,
    ctx: &Context,
    pat: &Pat,
    env: &Subst,
    expected_ty: Option<TypeId>,
    fn_sigs: &AHashMap<String, FnInfo>,
    unique_ids: &SmallVec<[Id; 2]>,
) -> Option<Id> {
    if g.node_count >= MAX_NODES {
        return None;
    }
    match pat {
        Pat::Var(v) => env.get(v).map(|&id| g.find(id)),
        Pat::Int(n) => {
            let ty = expected_ty?;
            Some(g.add(
                ENode::ConstInt(*n, ty),
                ty,
                NodeMeta { requires_unique: SmallVec::new(), orig_op: None },
                None,
            ))
        }
        Pat::Bool(b) => {
            let ty = expected_ty.unwrap_or_else(|| ctx.intern_type(Type::Integer(1)));
            Some(g.add(
                ENode::ConstBool(*b),
                ty,
                NodeMeta { requires_unique: SmallVec::new(), orig_op: None },
                None,
            ))
        }
        Pat::Call { callee, args } => {
            let sig = fn_sigs.get(callee)?;
            let logical_inputs = if sig.has_context && !sig.inputs.is_empty() {
                &sig.inputs[..sig.inputs.len() - 1]
            } else {
                &sig.inputs[..]
            };
            if logical_inputs.len() != args.len() || sig.output.is_none() {
                return None;
            }
            let out_ty = sig.output?;
            let mut arg_ids = SmallVec::with_capacity(args.len());
            for (a, &ity) in args.iter().zip(logical_inputs.iter()) {
                arg_ids.push(instantiate_pat(g, ctx, a, env, Some(ity), fn_sigs, unique_ids)?);
            }
            Some(g.add(
                ENode::Call { callee: callee.clone(), args: arg_ids },
                out_ty,
                NodeMeta { requires_unique: unique_ids.clone(), orig_op: None },
                None,
            ))
        }
        Pat::StructExtract { src, field } => {
            let src_id = instantiate_pat(g, ctx, src, env, None, fn_sigs, unique_ids)?;
            let src_ty = g.classes[g.find(src_id) as usize].ty;
            let field_ty = expected_ty.or_else(|| {
                let idx: Option<usize> = field.parse().ok();
                match ctx.get_type(src_ty.base()) {
                    Some(Type::Struct { fields, .. }) => {
                        idx.and_then(|i| fields.get(i).map(|f| f.ty))
                    }
                    _ => None,
                }
            })?;
            Some(g.add(
                ENode::StructExtract { src: src_id, field: field.clone() },
                field_ty,
                NodeMeta { requires_unique: unique_ids.clone(), orig_op: None },
                None,
            ))
        }
        Pat::Op { name, args } => {
            let mut arg_ids = SmallVec::with_capacity(args.len());
            for a in args {
                arg_ids.push(instantiate_pat(g, ctx, a, env, expected_ty, fn_sigs, unique_ids)?);
            }
            let ty = expected_ty.or_else(|| arg_ids.first().map(|&id| g.classes[g.find(id) as usize].ty))?;
            Some(g.add(
                ENode::Op { name: name.clone(), args: arg_ids },
                ty,
                NodeMeta { requires_unique: unique_ids.clone(), orig_op: None },
                None,
            ))
        }
    }
}

// ============================================================================
// Module Metadata Collection (`func.func` signatures/costs, `rewrite.fact`, `rewrite.rule`)
// ============================================================================

#[derive(Clone, Debug)]
struct FnInfo {
    inputs: Vec<TypeId>,
    output: Option<TypeId>,
    cost: Cost,
    ret_range: Option<(i64, i64)>,
    has_context: bool,
}

fn parse_explicit_cost(ctx: &Context, module: &Module, op: OpId) -> Option<Cost> {
    let AttrValue::Dict(items, _) = ctx.get_attr(module.op(op).attrs)? else {
        return None;
    };
    let key = module.attr_key("cost");
    let (_, cv) = items.iter().find(|(k, _)| *k == key)?;
    let AttrValue::Dict(citems, _) = ctx.get_attr(*cv)? else {
        return None;
    };
    let get_u32 = |attr: &AttrValue| -> Option<u32> {
        match attr {
            AttrValue::Int(id, _) => module.get_int(*id).and_then(|x| u32::try_from(x).ok()),
            AttrValue::Typed { value, .. } => match ctx.get_attr(*value)? {
                AttrValue::Int(id, _) => module.get_int(*id).and_then(|x| u32::try_from(x).ok()),
                _ => None,
            },
            _ => None,
        }
    };
    let mut cost = Cost { allocs: 0, work: 0, cycles: 10 };
    for &(k, v) in citems {
        let kname = module.get_string(k);
        let Some(av) = ctx.get_attr(v) else { continue };
        match (kname, av) {
            ("alloc" | "allocs", attr) => {
                if let Some(n) = get_u32(attr) {
                    cost.allocs = n;
                }
            }
            ("cycles", attr) => {
                if let Some(n) = get_u32(attr) {
                    cost.cycles = n;
                }
            }
            ("work", AttrValue::Str(s, _)) => {
                cost.work = work_rank(module.get_string(*s));
            }
            ("work", attr) => {
                if let Some(n) = get_u32(attr) {
                    cost.work = n;
                }
            }
            _ => {}
        }
    }
    Some(cost)
}

fn is_allocator_symbol(sym: &str) -> bool {
    let base = sym.split('$').next().unwrap_or(sym);
    matches!(
        base,
        "malloc" | "calloc" | "realloc" | "dark_alloc" | "alloc" | "allocBytes" | "alloc_bytes"
    )
}

fn is_halving_op(op_name: &str) -> bool {
    matches!(op_name, "arith.divsi" | "arith.divui" | "arith.shrsi" | "arith.shrui")
}

fn op_local_cycles(op_name: &str) -> u32 {
    match op_name {
        "arith.constant" | "func.return" | "scf.yield" | "affine.yield" | "cf.br" | "ub.poison"
        | "builtin.unrealized_conversion_cast" => 0,
        "arith.muli" | "arith.addf" | "arith.subf" | "arith.mulf" | "arith.cmpf"
        | "llvm.intr.sadd.with.overflow" | "llvm.intr.ssub.with.overflow"
        | "llvm.intr.smul.with.overflow" | "llvm.intr.uadd.with.overflow"
        | "llvm.intr.usub.with.overflow" | "llvm.intr.umul.with.overflow" => 3,
        "memref.load" | "memref.store" | "llvm.load" | "llvm.store" | "llvm.alloca"
        | "memref.alloca" => 4,
        "arith.divsi" | "arith.divui" | "arith.remsi" | "arith.remui" | "arith.divf"
        | "arith.remf" => 12,
        "memref.alloc" | "tensor.empty" | "bufferization.alloc_tensor" => 40,
        s if s.starts_with("math.") => 12,
        "func.call" | "func.call_indirect" | "dyn.call" => 0, // accounted via callee propagation
        _ => 1,
    }
}

struct LocalFnSummary {
    has_body: bool,
    local_allocs: u32,
    local_cycles: u32,
    local_work: u32,
    has_halving_op: bool,
    /// `(callee_name, loop_depth_at_call, in_cfg_loop)`
    calls: Vec<(String, u32)>,
}

fn region_contains_halving(module: &Module, reg: crate::parser::ir::ids::RegionId) -> bool {
    for &blk in &module.region(reg).blocks {
        for op in module.block_ops(blk) {
            let oname = module.get_string(module.op(op).name);
            if is_halving_op(oname) {
                return true;
            }
            for &sub in &module.op(op).regions {
                if region_contains_halving(module, sub) {
                    return true;
                }
            }
        }
    }
    false
}

fn summarize_func_body(ctx: &Context, module: &Module, func_op: OpId) -> LocalFnSummary {
    let mut sum = LocalFnSummary {
        has_body: false,
        local_allocs: 0,
        local_cycles: 4, // base call/return overhead
        local_work: WORK_CONST,
        has_halving_op: false,
        calls: Vec::new(),
    };
    let Some(&entry_reg) = module.op(func_op).regions.first() else {
        return sum;
    };
    let blocks = &module.region(entry_reg).blocks;
    if blocks.is_empty() {
        return sum;
    }
    sum.has_body = true;

    // Detect unstructured CFG backedges in the top-level region (`cf.br` / `cf.cond_br` to earlier block).
    let block_idx: AHashMap<BlockId, usize> =
        blocks.iter().enumerate().map(|(i, &b)| (b, i)).collect();
    let mut cfg_loop_blocks = vec![false; blocks.len()];
    let mut cfg_loops: Vec<(usize, usize)> = Vec::new();
    for (bi, &blk) in blocks.iter().enumerate() {
        for op in module.block_ops(blk) {
            for succ in &module.op(op).successors {
                if let Some(&ti) = block_idx.get(&succ.block)
                    && ti <= bi
                {
                    cfg_loops.push((ti, bi));
                    for slot in &mut cfg_loop_blocks[ti..=bi] {
                        *slot = true;
                    }
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn walk_region(
        ctx: &Context,
        module: &Module,
        reg: crate::parser::ir::ids::RegionId,
        depth: u32,
        top_cfg_loops: Option<&[bool]>,
        sum: &mut LocalFnSummary,
    ) {
        for (bi, &blk) in module.region(reg).blocks.iter().enumerate() {
            let eff_depth = depth + u32::from(top_cfg_loops.is_some_and(|v| v[bi]));
            let weight: u32 = match eff_depth {
                0 => 1,
                1 => 8,
                _ => 64,
            };
            for op in module.block_ops(blk) {
                let oname = module.get_string(module.op(op).name);
                if is_halving_op(oname) {
                    sum.has_halving_op = true;
                }
                if matches!(oname, "memref.alloc" | "tensor.empty" | "bufferization.alloc_tensor") {
                    sum.local_allocs = sum.local_allocs.saturating_add(if eff_depth > 0 { 10 } else { 1 });
                }
                sum.local_cycles = sum
                    .local_cycles
                    .saturating_add(op_local_cycles(oname).saturating_mul(weight))
                    .min(100_000);
                if oname == "func.call"
                    && let Some(cal) = callee_name(module, ctx, op)
                {
                    sum.calls.push((module.get_ident(cal).to_owned(), eff_depth));
                }
                match oname {
                    "scf.for" | "affine.for" => {
                        let nd = eff_depth + 1;
                        let w = if nd >= 2 { WORK_QUAD } else { WORK_LINEAR };
                        sum.local_work = sum.local_work.max(w);
                        for &sub in &module.op(op).regions {
                            walk_region(ctx, module, sub, nd, None, sum);
                        }
                    }
                    "scf.while" => {
                        let nd = eff_depth + 1;
                        let halving = module.op(op).regions.iter().any(|&r| region_contains_halving(module, r));
                        let w = match (nd, halving) {
                            (1, true) => WORK_LOG_N,
                            (1, false) => WORK_LINEAR,
                            (_, true) => WORK_N_LOG_N,
                            (_, false) => WORK_QUAD,
                        };
                        sum.local_work = sum.local_work.max(w);
                        for &sub in &module.op(op).regions {
                            walk_region(ctx, module, sub, nd, None, sum);
                        }
                    }
                    _ => {
                        for &sub in &module.op(op).regions {
                            walk_region(ctx, module, sub, eff_depth, None, sum);
                        }
                    }
                }
            }
        }
    }

    walk_region(ctx, module, entry_reg, 0, Some(&cfg_loop_blocks), &mut sum);

    // If there are unstructured CFG loops (e.g. Dark `while` lowered to `cf.cond_br`),
    // classify each as logarithmic (`WORK_LOG_N`) if its body performs a direct halving op,
    // or linear (`WORK_LINEAR`) otherwise. (Callee-based halving is refined during fixpoint below.)
    if !cfg_loops.is_empty() {
        let mut any_halving_in_cfg = false;
        for &(ti, bi) in &cfg_loops {
            for &blk in &blocks[ti..=bi] {
                for op in module.block_ops(blk) {
                    if is_halving_op(module.get_string(module.op(op).name))
                        || module.op(op).regions.iter().any(|&r| region_contains_halving(module, r))
                    {
                        any_halving_in_cfg = true;
                    }
                }
            }
        }
        let cfg_work = if any_halving_in_cfg { WORK_LOG_N } else { WORK_LINEAR };
        sum.local_work = sum.local_work.max(cfg_work);
    }

    sum
}

/// Lazily infers `(allocs, work, cycles)` ONLY for rewrite-referenced functions (and their
/// unannotated transitive callees) that have NO explicit `@cost(...)` attribute.
/// Functions with an explicit `@cost(...)` are never walked, avoiding compile-time analysis cost.
fn infer_missing_costs(
    ctx: &Context,
    module: &Module,
    fn_ops: &AHashMap<String, OpId>,
    explicit: &AHashMap<String, Cost>,
    roots: &AHashSet<String>,
) -> AHashMap<String, Cost> {
    // Worklist: start only from rewrite-referenced functions lacking an explicit `@cost(...)`.
    let mut summaries: AHashMap<String, LocalFnSummary> = AHashMap::new();
    let mut queue: Vec<String> = roots
        .iter()
        .filter(|n| !explicit.contains_key(*n) && fn_ops.contains_key(*n))
        .cloned()
        .collect();
    if queue.is_empty() {
        return AHashMap::new();
    }
    while let Some(name) = queue.pop() {
        if summaries.contains_key(&name) || explicit.contains_key(&name) {
            continue;
        }
        let Some(&op) = fn_ops.get(&name) else { continue };
        let sum = summarize_func_body(ctx, module, op);
        for (callee, _) in &sum.calls {
            if !summaries.contains_key(callee)
                && !explicit.contains_key(callee)
                && fn_ops.contains_key(callee)
            {
                queue.push(callee.clone());
            }
        }
        summaries.insert(name, sum);
    }

    // Propagate `has_halving_op` 1 hop (covers Dark `/` and `>>` operator wrapper functions called in `while` loops).
    let mut fn_has_halving: AHashMap<String, bool> = summaries
        .iter()
        .map(|(n, s)| (n.clone(), s.has_halving_op))
        .collect();
    for _ in 0..3 {
        let mut changed = false;
        for (name, sum) in &summaries {
            if fn_has_halving.get(name).copied().unwrap_or(false) {
                continue;
            }
            if sum.local_work == WORK_CONST
                && sum.calls.iter().any(|(c, _)| fn_has_halving.get(c).copied().unwrap_or(false))
            {
                fn_has_halving.insert(name.clone(), true);
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }

    // Refine loop work when a `while` / CFG loop calls a halving helper (e.g. Dark `mid := (lo + hi) / 2`).
    let mut base_work: AHashMap<String, u32> = AHashMap::new();
    for (name, sum) in &summaries {
        let mut w = sum.local_work;
        if w == WORK_LINEAR {
            let calls_halving_in_loop = sum
                .calls
                .iter()
                .any(|(c, d)| *d > 0 && fn_has_halving.get(c).copied().unwrap_or(false));
            if calls_halving_in_loop {
                w = WORK_LOG_N;
            }
        }
        base_work.insert(name.clone(), w);
    }

    // Initialize inferred cost table only for unannotated functions.
    let mut costs: AHashMap<String, Cost> = AHashMap::new();
    for (name, sum) in &summaries {
        let inf = if !sum.has_body {
            if is_allocator_symbol(name) {
                Cost { allocs: 1, work: WORK_CONST, cycles: 40 }
            } else {
                Cost { allocs: 0, work: WORK_CONST, cycles: 10 }
            }
        } else {
            Cost {
                allocs: sum.local_allocs,
                work: base_work.get(name).copied().unwrap_or(WORK_CONST),
                cycles: sum.local_cycles,
            }
        };
        costs.insert(name.clone(), inf);
    }

    // Interprocedural bounded fixpoint over unannotated functions (explicit callee costs used directly).
    for _ in 0..8 {
        let mut changed = false;
        let prev = costs.clone();
        for (name, sum) in &summaries {
            if !sum.has_body {
                continue;
            }
            let mut allocs = sum.local_allocs;
            let mut work = base_work.get(name).copied().unwrap_or(WORK_CONST);
            let mut cycles = sum.local_cycles;
            for (callee, call_depth) in &sum.calls {
                let weight: u32 = match *call_depth {
                    0 => 1,
                    1 => 8,
                    _ => 64,
                };
                if callee == name {
                    let rec_w = if sum.has_halving_op { WORK_LOG_N } else { WORK_LINEAR };
                    work = work.max(rec_w);
                    cycles = cycles.saturating_add(16).min(100_000);
                    continue;
                }
                let cc = explicit
                    .get(callee)
                    .copied()
                    .or_else(|| prev.get(callee).copied())
                    .unwrap_or_else(|| {
                        if is_allocator_symbol(callee) {
                            Cost { allocs: 1, work: WORK_CONST, cycles: 40 }
                        } else {
                            Cost { allocs: 0, work: WORK_CONST, cycles: 10 }
                        }
                    });
                let alloc_mult = if *call_depth > 0 { 10 } else { 1 };
                allocs = allocs.saturating_add(cc.allocs.saturating_mul(alloc_mult)).min(10_000);
                let combined_w = if *call_depth == 0 {
                    cc.work
                } else if cc.work >= WORK_LINEAR {
                    WORK_QUAD
                } else if cc.work >= WORK_LOG_N {
                    WORK_N_LOG_N
                } else {
                    work
                };
                work = work.max(combined_w);
                cycles = cycles
                    .saturating_add(cc.cycles.saturating_add(2).saturating_mul(weight))
                    .min(100_000);
            }
            let merged = Cost { allocs, work, cycles };
            if costs.get(name).copied() != Some(merged) {
                costs.insert(name.clone(), merged);
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }

    costs
}

fn dict_str<'a>(ctx: &Context, module: &'a Module, op: OpId, key: &str) -> Option<&'a str> {
    let AttrValue::Dict(items, _) = ctx.get_attr(module.op(op).attrs)? else {
        return None;
    };
    let k = module.attr_key(key);
    let (_, v) = items.iter().find(|(ik, _)| *ik == k)?;
    match ctx.get_attr(*v)? {
        AttrValue::Str(s, _) => Some(module.get_string(*s)),
        _ => None,
    }
}

fn dict_str_list(ctx: &Context, module: &Module, op: OpId, key: &str) -> Option<Vec<String>> {
    let AttrValue::Dict(items, _) = ctx.get_attr(module.op(op).attrs)? else {
        return None;
    };
    let k = module.attr_key(key);
    let (_, v) = items.iter().find(|(ik, _)| *ik == k)?;
    match ctx.get_attr(*v)? {
        AttrValue::Str(s, _) => Some(vec![module.get_string(*s).to_owned()]),
        AttrValue::List(list, _) => {
            let mut out = Vec::with_capacity(list.len());
            for item in list {
                if let AttrValue::Str(s, _) = item {
                    out.push(module.get_string(*s).to_owned());
                } else {
                    return None;
                }
            }
            Some(out)
        }
        _ => None,
    }
}

struct ModuleRules {
    facts: AHashMap<String, FactJoin>,
    fact_rules: Vec<FactRule>,
    rules: Vec<RewriteRule>,
    head_symbols: AHashSet<String>,
    fn_sigs: AHashMap<String, FnInfo>,
    pure_fns: AHashSet<String>,
}

fn collect_module_rules(ctx: &Context, module: &Module, root: OpId) -> ModuleRules {
    let mut facts = AHashMap::new();
    let mut fact_rules = Vec::new();
    let mut rules = Vec::new();
    let mut head_symbols = AHashSet::new();
    let mut fn_sigs = AHashMap::new();
    let mut fn_ops: AHashMap<String, OpId> = AHashMap::new();
    let mut explicit_costs: AHashMap<String, Cost> = AHashMap::new();
    let mut rule_symbols: AHashSet<String> = AHashSet::new();

    let pure_ids = pure_functions(module, ctx, root);
    let pure_fns: AHashSet<String> = pure_ids
        .iter()
        .map(|&id| module.get_ident(id).to_owned())
        .collect();

    let Some(&region) = module.op(root).regions.first() else {
        return ModuleRules { facts, fact_rules, rules, head_symbols, fn_sigs, pure_fns };
    };
    let Some(&block) = module.region(region).blocks.first() else {
        return ModuleRules { facts, fact_rules, rules, head_symbols, fn_sigs, pure_fns };
    };

    for op in module.block_ops(block) {
        let name = module.get_string(module.op(op).name);
        match name {
            "func.func" => {
                let sym = module.op(op).sym_name;
                if !sym.is_valid() {
                    continue;
                }
                let fname = module.get_ident(sym).to_owned();
                let exp = parse_explicit_cost(ctx, module, op);
                fn_ops.insert(fname.clone(), op);
                if let Some(c) = exp {
                    explicit_costs.insert(fname.clone(), c);
                }
                if let Some(AttrValue::Dict(items, _)) = ctx.get_attr(module.op(op).attrs) {
                    let ft_key = module.attr_key("function_type");
                    if let Some((_, ftv)) = items.iter().find(|(k, _)| *k == ft_key)
                        && let Some(AttrValue::Type(tid, _)) = ctx.get_attr(*ftv)
                        && let Some(Type::Func(sig)) = ctx.get_type(tid.base())
                    {
                        let ret_range = func_return_range(ctx, module, op);
                        let ctx_key = module.attr_key("context_param");
                        let has_context = items.iter().any(|(k, _)| *k == ctx_key);
                        fn_sigs.insert(
                            fname,
                            FnInfo {
                                inputs: sig.inputs.to_vec(),
                                output: sig.outputs.first().copied(),
                                cost: exp.unwrap_or(Cost { allocs: 0, work: 0, cycles: 10 }),
                                ret_range,
                                has_context,
                            },
                        );
                    }
                }
            }
            "rewrite.fact" => {
                if let Some(fname) = dict_str(ctx, module, op, "name") {
                    let join = match dict_str(ctx, module, op, "join").unwrap_or("or") {
                        "and" => FactJoin::BoolAnd,
                        "agree" => FactJoin::OptAgree,
                        "intersect" => FactJoin::IntervalIntersect,
                        _ => FactJoin::BoolOr,
                    };
                    facts.insert(fname.to_owned(), join);
                }
            }
            "rewrite.rule" => {
                if let Some(fact_name) = dict_str(ctx, module, op, "fact") {
                    if let (Some(lhs_s), Some(val_s)) = (
                        dict_str(ctx, module, op, "lhs"),
                        dict_str(ctx, module, op, "value"),
                    ) && let (Some(lhs), Some(rhs)) = (
                        SExpr::new(lhs_s).parse_pat(),
                        SExpr::new(val_s).parse_fact_rhs(),
                    ) {
                        let mut hs = Vec::new();
                        lhs.head_symbols(&mut hs);
                        for s in hs {
                            head_symbols.insert(s);
                        }
                        fact_rules.push(FactRule {
                            fact: fact_name.to_owned(),
                            lhs,
                            rhs,
                        });
                    }
                    continue;
                }
                let Some(lhs_strs) = dict_str_list(ctx, module, op, "lhs") else { continue };
                let Some(rhs_strs) = dict_str_list(ctx, module, op, "rhs") else { continue };
                if lhs_strs.is_empty() || lhs_strs.len() != rhs_strs.len() {
                    continue;
                }
                let lhs: Option<Vec<Pat>> = lhs_strs.iter().map(|s| SExpr::new(s).parse_pat()).collect();
                let rhs: Option<Vec<Pat>> = rhs_strs.iter().map(|s| SExpr::new(s).parse_pat()).collect();
                let (Some(lhs), Some(rhs)) = (lhs, rhs) else { continue };
                let guard = dict_str(ctx, module, op, "guard")
                    .and_then(|s| SExpr::new(s).parse_guard())
                    .unwrap_or(Guard::True);
                let bidir = dict_str(ctx, module, op, "dir") == Some("<->");
                let rname = dict_str(ctx, module, op, "name").unwrap_or("rule").to_owned();
                for p in &lhs {
                    let mut hs = Vec::new();
                    p.head_symbols(&mut hs);
                    for s in hs {
                        rule_symbols.insert(s.clone());
                        head_symbols.insert(s);
                    }
                }
                for p in &rhs {
                    let mut hs = Vec::new();
                    p.head_symbols(&mut hs);
                    for s in hs {
                        rule_symbols.insert(s.clone());
                        if bidir {
                            head_symbols.insert(s);
                        }
                    }
                }
                rules.push(RewriteRule { _name: rname, lhs, rhs, guard, bidir });
            }
            _ => {}
        }
    }

    if !rules.is_empty() {
        let inferred = infer_missing_costs(ctx, module, &fn_ops, &explicit_costs, &rule_symbols);
        for (name, c) in inferred {
            if let Some(info) = fn_sigs.get_mut(&name) {
                info.cost = c;
            }
        }
    }

    ModuleRules { facts, fact_rules, rules, head_symbols, fn_sigs, pure_fns }
}

// ============================================================================
// DAG-Aware Cost Extraction + Linearity Enforcement
// ============================================================================

fn node_local_cost(node: &ENode, fn_sigs: &AHashMap<String, FnInfo>) -> Cost {
    match node {
        ENode::Leaf(_) | ENode::ConstInt(..) | ENode::ConstBool(_) => Cost::ZERO,
        ENode::StructExtract { .. } => Cost { allocs: 0, work: 0, cycles: 1 },
        ENode::Call { callee, .. } => fn_sigs
            .get(callee)
            .map(|f| f.cost)
            .unwrap_or(Cost { allocs: 0, work: 0, cycles: 10 }),
        ENode::Op { .. } => Cost { allocs: 0, work: 0, cycles: 1 },
    }
}

/// Computes exact DAG cost over `roots` for a choice table `choices[class] = node_index`,
/// counting every shared e-class / e-node ONCE. Also returns `None` if a cycle or `Unique`
/// violation is present.
fn eval_dag_cost(
    g: &HlEGraph,
    roots: &[Id],
    choices: &[usize],
    fn_sigs: &AHashMap<String, FnInfo>,
    external_uses: &AHashMap<ValueId, usize>,
) -> Option<Cost> {
    let mut visited: AHashSet<Id> = AHashSet::new();
    let mut visiting: AHashSet<Id> = AHashSet::new();
    let mut total = Cost::ZERO;
    let mut unique_claims: Vec<Id> = Vec::new();
    let mut class_refs: AHashMap<Id, usize> = AHashMap::new();

    fn walk(
        g: &HlEGraph,
        id: Id,
        choices: &[usize],
        fn_sigs: &AHashMap<String, FnInfo>,
        visited: &mut AHashSet<Id>,
        visiting: &mut AHashSet<Id>,
        total: &mut Cost,
        unique_claims: &mut Vec<Id>,
        class_refs: &mut AHashMap<Id, usize>,
    ) -> bool {
        let r = g.find(id);
        *class_refs.entry(r).or_insert(0) += 1;
        if visited.contains(&r) {
            return true;
        }
        if !visiting.insert(r) {
            return false; // cycle
        }
        let idx = choices[r as usize];
        let (node, meta) = &g.classes[r as usize].nodes[idx];
        for &u in &meta.requires_unique {
            unique_claims.push(g.find(u));
        }
        *total = total.add(node_local_cost(node, fn_sigs));
        for child in node.children() {
            if !walk(g, child, choices, fn_sigs, visited, visiting, total, unique_claims, class_refs) {
                return false;
            }
        }
        visiting.remove(&r);
        visited.insert(r);
        true
    }

    for &root in roots {
        if !walk(g, root, choices, fn_sigs, &mut visited, &mut visiting, &mut total, &mut unique_claims, &mut class_refs) {
            return None;
        }
    }
    // Linearity check for `Unique(x)`: each claimed class may only be referenced ONCE in the
    // extracted DAG and have 0 uses outside the extracted roots!
    for u in unique_claims {
        let dag_refs = class_refs.get(&u).copied().unwrap_or(0);
        let ext_refs = g.classes[u as usize]
            .orig_val
            .and_then(|v| external_uses.get(&v).copied())
            .unwrap_or(0);
        if dag_refs > 1 || ext_refs > 0 {
            return None;
        }
    }
    Some(total)
}

fn extract_dag(
    g: &HlEGraph,
    roots: &[Id],
    fn_sigs: &AHashMap<String, FnInfo>,
    external_uses: &AHashMap<ValueId, usize>,
) -> Vec<usize> {
    let n = g.classes.len();
    let mut costs = vec![Cost::INF; n];
    let mut choices = vec![0usize; n];

    // Phase 1: bottom-up tree-cost fixed point (fast baseline, avoiding `Unique` nodes if invalid).
    for _ in 0..(n + 2).min(64) {
        let mut changed = false;
        for id in 0..n as Id {
            if g.find(id) != id {
                continue;
            }
            let cls = &g.classes[id as usize];
            for (ni, (node, meta)) in cls.nodes.iter().enumerate() {
                let mut c = node_local_cost(node, fn_sigs);
                let mut ok = true;
                for &u in &meta.requires_unique {
                    let ur = g.find(u);
                    let ext = g.classes[ur as usize]
                        .orig_val
                        .and_then(|v| external_uses.get(&v).copied())
                        .unwrap_or(0);
                    if ext > 0 {
                        ok = false;
                        break;
                    }
                }
                if !ok {
                    continue;
                }
                for child in node.children() {
                    let cr = g.find(child);
                    if costs[cr as usize] == Cost::INF {
                        ok = false;
                        break;
                    }
                    c = c.add(costs[cr as usize]);
                }
                if ok && c < costs[id as usize] {
                    costs[id as usize] = c;
                    choices[id as usize] = ni;
                    changed = true;
                }
            }
        }
        if !changed {
            break;
        }
    }

    // Validate baseline linearity; if violated, drop `requires_unique` choices.
    if eval_dag_cost(g, roots, &choices, fn_sigs, external_uses).is_none() {
        for id in 0..n as Id {
            if g.find(id) != id {
                continue;
            }
            let cls = &g.classes[id as usize];
            if !cls.nodes[choices[id as usize]].1.requires_unique.is_empty()
                && let Some(safe) = cls.nodes.iter().position(|(_, m)| m.requires_unique.is_empty())
            {
                choices[id as usize] = safe;
            }
        }
    }

    // Phase 2: DAG-aware shared-node refinement!
    // Try candidate alternative choices (including pairs of roots that share a common sub-e-class
    // like `(struct.extract (@sincos x) 0)` and `(struct.extract (@sincos x) 1)`), accepting any
    // move that strictly lowers exact total DAG cost!
    let mut best_cost = eval_dag_cost(g, roots, &choices, fn_sigs, external_uses).unwrap_or(Cost::INF);

    // 2a. Single-class greedy refinement
    for _ in 0..4 {
        let mut improved = false;
        for id in 0..n as Id {
            if g.find(id) != id || g.classes[id as usize].nodes.len() <= 1 {
                continue;
            }
            let cur = choices[id as usize];
            for alt in 0..g.classes[id as usize].nodes.len() {
                if alt == cur {
                    continue;
                }
                choices[id as usize] = alt;
                if let Some(c) = eval_dag_cost(g, roots, &choices, fn_sigs, external_uses)
                    && c < best_cost
                {
                    best_cost = c;
                    improved = true;
                    break;
                }
                choices[id as usize] = cur;
            }
        }
        if !improved {
            break;
        }
    }

    // 2b. Joint-pair refinement for multi-pattern joins sharing a common child e-class (e.g. `sincos`, `divmod`).
    let mut child_to_users: AHashMap<Id, Vec<(Id, usize)>> = AHashMap::new();
    for id in 0..n as Id {
        if g.find(id) != id {
            continue;
        }
        for (ni, (node, _)) in g.classes[id as usize].nodes.iter().enumerate() {
            for ch in node.children() {
                child_to_users.entry(g.find(ch)).or_default().push((id, ni));
            }
        }
    }
    for users in child_to_users.values() {
        if users.len() < 2 {
            continue;
        }
        let mut trial = choices.clone();
        let mut touched = false;
        for &(uid, ni) in users {
            if trial[uid as usize] != ni {
                trial[uid as usize] = ni;
                touched = true;
            }
        }
        if touched
            && let Some(c) = eval_dag_cost(g, roots, &trial, fn_sigs, external_uses)
            && c < best_cost
        {
            best_cost = c;
            choices = trial;
        }
    }

    choices
}

// ============================================================================
// Block Optimization Driver
// ============================================================================

fn seed_facts_into_graph(
    g: &mut HlEGraph,
    val_to_id: &AHashMap<ValueId, Id>,
    seeded: &[(ValueId, String, FactVal)],
    seeded_ranges: &AHashMap<ValueId, (i64, i64)>,
) {
    for (v, fact, val) in seeded {
        if let Some(&id) = val_to_id.get(v) {
            g.set_fact(id, fact, *val);
        }
    }
    for (v, &(lo, hi)) in seeded_ranges {
        if let Some(&id) = val_to_id.get(v) {
            let r = g.find(id);
            g.classes[r as usize].range = Some(match g.classes[r as usize].range {
                Some((a, b)) if a.max(lo) <= b.min(hi) => (a.max(lo), b.min(hi)),
                _ => (lo, hi),
            });
        }
    }
}

/// Builds a dominator tree for `reg` rooted at its entry block.
fn region_dom_tree(module: &Module, reg: RegionId) -> Option<KeyedDomTree<BlockId>> {
    let &entry = module.region(reg).blocks.first()?;
    Some(KeyedDomTree::build(entry, |b, out| {
        let tail = module.block(b).tail;
        if tail.is_valid() {
            for s in &module.op(tail).successors {
                out.push(s.block);
            }
        }
    }))
}

/// Computes the strict dominator ancestor chain of `block` in top-down order (outermost
/// dominating block first, immediate dominator last), along with whether `block` lies
/// inside any enclosing structured or CFG loop (used to prevent unsound `Unique(x)` claims
/// on loop-invariant values defined outside the loop).
///
/// Each entry `(anc_blk, stop_before)` means ops in `anc_blk` (up to, but excluding,
/// `stop_before` when `Some`) strictly dominate `block`.
fn dominator_ancestors(module: &Module, block: BlockId) -> (Vec<(BlockId, Option<OpId>)>, bool) {
    let mut rev_chain: Vec<(BlockId, Option<OpId>)> = Vec::new();
    let mut in_loop = false;
    let mut cur_blk = block;

    while cur_blk.is_valid() {
        let reg = module.block(cur_blk).parent;
        if !reg.is_valid() {
            break;
        }
        if let Some(dom) = region_dom_tree(module, reg) {
            if !in_loop {
                for (_, to) in dom.back_edges() {
                    if dom.dominates(to, cur_blk) {
                        in_loop = true;
                        break;
                    }
                }
            }
            let mut walk = cur_blk;
            while let Some(idom) = dom.idom(walk) {
                rev_chain.push((idom, None));
                walk = idom;
            }
        }
        let owner = module.region(reg).parent;
        if !owner.is_valid() || module.op(owner).flags.contains(OpFlags::ISOLATED_FROM_ABOVE) {
            break;
        }
        let oname = module.get_string(module.op(owner).name);
        if matches!(oname, "scf.for" | "scf.while" | "affine.for" | "affine.parallel" | "scf.forall") {
            in_loop = true;
        }
        let parent_blk = module.op(owner).parent;
        if !parent_blk.is_valid() {
            break;
        }
        rev_chain.push((parent_blk, Some(owner)));
        cur_blk = parent_blk;
    }

    rev_chain.reverse();
    (rev_chain, in_loop)
}

/// Ingests one op into `g`. When `as_ancestor` is true, only pure/read-only ops are ingested and
/// the resulting e-class is unified with `ENode::Leaf(res_v)` (`Cost::ZERO`) so dominated blocks
/// reuse the already-computed dominating value for free while inheriting its algebraic structure
/// and `@fact` lattice properties.
#[allow(clippy::too_many_arguments)]
fn ingest_op_into_egraph(
    ctx: &Context,
    m: &Module,
    op: OpId,
    mr: &ModuleRules,
    func_arg_ranges: &AHashMap<ValueId, (i64, i64)>,
    slot_to_val: &AHashMap<ValueId, (ValueId, OpId)>,
    block_ctx: &mut Option<ValueId>,
    as_ancestor: bool,
    g: &mut HlEGraph,
    val_to_id: &mut AHashMap<ValueId, Id>,
    op_in_block: &mut AHashSet<OpId>,
) {
    let d = m.op(op);
    if d.results.len() != 1 || !d.regions.is_empty() {
        return;
    }
    let res_v = d.results[0].0;
    let res_ty = m.value(res_v).ty;
    let oname = m.get_string(d.name);

    let get_or_leaf = |g: &mut HlEGraph, val_to_id: &mut AHashMap<ValueId, Id>, v: ValueId| -> Id {
        if let Some(&id) = val_to_id.get(&v) {
            return g.find_mut(id);
        }
        let ty = m.value(v).ty;
        let id = g.add(
            ENode::Leaf(v),
            ty,
            NodeMeta { requires_unique: SmallVec::new(), orig_op: None },
            Some(v),
        );
        if let Some(&r) = func_arg_ranges.get(&v) {
            g.classes[id as usize].range = Some(r);
        } else if let crate::parser::ir::value::ValueDef::OpResult { op: def_op } = m.value(v).def
            && m.get_string(m.op(def_op).name) == "func.call"
            && let Some(cal_id) = callee_name(m, ctx, def_op)
            && let Some(fi) = mr.fn_sigs.get(m.get_ident(cal_id))
            && let Some(r) = fi.ret_range
        {
            g.classes[id as usize].range = Some(r);
        }
        val_to_id.insert(v, id);
        id
    };

    if oname == "arith.assume_range" && d.operands.len() == 1 {
        let src_id = get_or_leaf(g, val_to_id, d.operands[0].value);
        let leaf_id = g.add(
            ENode::Leaf(res_v),
            res_ty,
            NodeMeta { requires_unique: SmallVec::new(), orig_op: None },
            Some(res_v),
        );
        g.union(src_id, leaf_id);
        let root = g.find(src_id);
        if let Some((lo, hi)) = assume_range_bounds(ctx, m, op) {
            let cur = g.classes[root as usize].range;
            let merged = match cur {
                Some((a, b)) => (a.max(lo), b.min(hi)),
                None => (lo, hi),
            };
            if merged.0 <= merged.1 {
                g.classes[root as usize].range = Some(merged);
            }
        }
        val_to_id.insert(res_v, root);
        return;
    }

    let enode = match oname {
        "func.call" => {
            // Skip generic calls carrying explicit `bindings` (`@f<T>(...)`) so calls with
            // different type arguments are never conflated into one `ENode::Call`.
            if let Some(AttrValue::Dict(items, _)) = ctx.get_attr(d.attrs) {
                let bk = m.attr_key("bindings");
                if items.iter().any(|(k, _)| *k == bk) {
                    return;
                }
            }
            let Some(cal_id) = callee_name(m, ctx, op) else { return };
            let callee = m.get_ident(cal_id).to_owned();
            if as_ancestor {
                if !mr.pure_fns.contains(&callee) {
                    return;
                }
            } else if !mr.pure_fns.contains(&callee) && !mr.head_symbols.contains(&callee) {
                return;
            }
            let has_ctx = mr.fn_sigs.get(&callee).is_some_and(|fi| fi.has_context);
            let op_args = if has_ctx && !d.operands.is_empty() {
                if !as_ancestor && block_ctx.is_none() {
                    *block_ctx = Some(d.operands[d.operands.len() - 1].value);
                }
                &d.operands[..d.operands.len() - 1]
            } else {
                &d.operands[..]
            };
            let args: SmallVec<[Id; 4]> = op_args
                .iter()
                .map(|u| {
                    if !as_ancestor
                        && let Some(&(stored_v, _)) = slot_to_val.get(&u.value)
                        && let Some(&sid) = val_to_id.get(&stored_v)
                    {
                        g.find_mut(sid)
                    } else {
                        get_or_leaf(g, val_to_id, u.value)
                    }
                })
                .collect();
            ENode::Call { callee, args }
        }
        "arith.constant" => {
            if let Some(AttrValue::Dict(items, _)) = ctx.get_attr(d.attrs) {
                let vk = m.attr_key("value");
                let val_attr = items.iter().find(|(k, _)| *k == vk).and_then(|(_, v)| ctx.get_attr(*v));
                match val_attr {
                    Some(AttrValue::Bool(b, _)) => ENode::ConstBool(*b),
                    Some(AttrValue::Int(id, _)) => {
                        let Some(n) = m.get_int(*id) else { return };
                        ENode::ConstInt(n, res_ty)
                    }
                    Some(AttrValue::Typed { value, .. }) => match ctx.get_attr(*value) {
                        Some(AttrValue::Int(id, _)) => {
                            let Some(n) = m.get_int(*id) else { return };
                            ENode::ConstInt(n, res_ty)
                        }
                        Some(AttrValue::Bool(b, _)) => ENode::ConstBool(*b),
                        _ => return,
                    },
                    _ => return,
                }
            } else {
                return;
            }
        }
        "struct.extract" if d.operands.len() == 1 => {
            let Some(field) = dict_str(ctx, m, op, "field") else { return };
            let src = get_or_leaf(g, val_to_id, d.operands[0].value);
            ENode::StructExtract { src, field: field.to_owned() }
        }
        "arith.addi" | "arith.subi" | "arith.muli" | "arith.divui" | "arith.remui"
        | "arith.andi" | "arith.ori" | "arith.xori" => {
            let args: SmallVec<[Id; 4]> = d
                .operands
                .iter()
                .map(|u| get_or_leaf(g, val_to_id, u.value))
                .collect();
            ENode::Op { name: oname.to_owned(), args }
        }
        _ => return,
    };

    let id = g.add(
        enode,
        res_ty,
        NodeMeta { requires_unique: SmallVec::new(), orig_op: Some(op) },
        Some(res_v),
    );
    if as_ancestor {
        let leaf_id = g.add(
            ENode::Leaf(res_v),
            res_ty,
            NodeMeta { requires_unique: SmallVec::new(), orig_op: None },
            Some(res_v),
        );
        g.union(id, leaf_id);
    }
    let root = g.find(id);
    if oname == "func.call"
        && let Some(cal_id) = callee_name(m, ctx, op)
        && let Some(fi) = mr.fn_sigs.get(m.get_ident(cal_id))
        && let Some(rng) = fi.ret_range
    {
        g.classes[root as usize].range = Some(rng);
    }
    val_to_id.insert(res_v, root);
    if !as_ancestor {
        op_in_block.insert(op);
    }
}

fn assume_range_bounds(ctx: &Context, module: &Module, op: OpId) -> Option<(i64, i64)> {
    let AttrValue::Dict(items, _) = ctx.get_attr(module.op(op).attrs)? else {
        return None;
    };
    let get_i64 = |key: &str| -> Option<i64> {
        let k = module.attr_key(key);
        let (_, av) = items.iter().find(|(ik, _)| *ik == k)?;
        match ctx.get_attr(*av)? {
            AttrValue::Int(id, _) => module.get_int(*id).and_then(|n| i64::try_from(n).ok()),
            AttrValue::Typed { value, .. } => match ctx.get_attr(*value)? {
                AttrValue::Int(id, _) => module.get_int(*id).and_then(|n| i64::try_from(n).ok()),
                _ => None,
            },
            _ => None,
        }
    };
    let lo = get_i64("lo")?;
    let hi = get_i64("hi")?;
    (lo <= hi).then_some((lo, hi))
}

/// Whether `op` calls a destructor.
fn is_drop_call(ctx: &Context, m: &Module, op: OpId) -> bool {
    m.get_string(m.op(op).name) == "func.call"
        && callee_name(m, ctx, op).is_some_and(|callee| {
            let name = m.get_ident(callee);
            name.starts_with("drop$") || name.starts_with("drop_glue$")
        })
}

fn optimize_block(
    ed: &mut Editor<'_>,
    ctx: &Context,
    block: BlockId,
    mr: &ModuleRules,
    func_arg_ranges: &AHashMap<ValueId, (i64, i64)>,
    func_seeded_facts: &[(ValueId, String, FactVal)],
) -> u64 {
    let ops: Vec<OpId> = ed.module().block_ops(block).collect();
    // Fast O(1) head-symbol pre-check for this block.
    let mut has_relevant = false;
    for &op in &ops {
        let oname = ed.module().get_string(ed.module().op(op).name);
        if oname == "func.call" {
            if let Some(cal) = callee_name(ed.module(), ctx, op)
                && mr.head_symbols.contains(ed.module().get_ident(cal))
            {
                has_relevant = true;
                break;
            }
        } else if mr.head_symbols.contains(oname) {
            has_relevant = true;
            break;
        }
    }
    if !has_relevant {
        return 0;
    }

    // Build dominator-scoped e-graph: ingest pure ops from strictly dominating blocks first
    // (as read-only zero-cost `Leaf` + structured `ENode` context), then this block's own ops.
    let (ancestors, in_loop) = dominator_ancestors(ed.module(), block);
    let mut g = HlEGraph::new(mr.facts.clone());
    let mut val_to_id: AHashMap<ValueId, Id> = AHashMap::new();
    let mut op_in_graph: AHashSet<OpId> = AHashSet::new();
    let mut block_ctx: Option<ValueId> = None;

    // Track single-store local `llvm.alloca` spill slots (`llvm.store %val, %slot`) in this block
    // so large-struct call pipelines (`intoIter -> map -> fromIter`) connect through their spill slots.
    let mut slot_to_val: AHashMap<ValueId, (ValueId, OpId)> = AHashMap::new();
    let mut store_ops: AHashSet<OpId> = AHashSet::new();
    {
        let m = ed.module();
        let mut store_counts: AHashMap<ValueId, usize> = AHashMap::new();
        for &op in &ops {
            let d = m.op(op);
            if m.get_string(d.name) == "llvm.store" && d.operands.len() == 2 {
                let slot = d.operands[1].value;
                *store_counts.entry(slot).or_insert(0) += 1;
            }
        }
        for &op in &ops {
            let d = m.op(op);
            if m.get_string(d.name) == "llvm.store" && d.operands.len() == 2 {
                let val = d.operands[0].value;
                let slot = d.operands[1].value;
                if store_counts.get(&slot) == Some(&1)
                    && let crate::parser::ir::value::ValueDef::OpResult { op: def_op } = m.value(slot).def
                    && m.op(def_op).parent == block
                    && m.get_string(m.op(def_op).name) == "llvm.alloca"
                {
                    slot_to_val.insert(slot, (val, op));
                    store_ops.insert(op);
                }
            }
        }
    }
    let empty_slots: AHashMap<ValueId, (ValueId, OpId)> = AHashMap::new();

    {
        let m = ed.module();
        for &(anc_blk, stop_before) in &ancestors {
            for op in m.block_ops(anc_blk) {
                if Some(op) == stop_before {
                    break;
                }
                if g.node_count >= MAX_NODES / 2 {
                    break;
                }
                ingest_op_into_egraph(
                    ctx,
                    m,
                    op,
                    mr,
                    func_arg_ranges,
                    &empty_slots,
                    &mut block_ctx,
                    true,
                    &mut g,
                    &mut val_to_id,
                    &mut op_in_graph,
                );
            }
        }
        for &op in &ops {
            ingest_op_into_egraph(
                ctx,
                m,
                op,
                mr,
                func_arg_ranges,
                &slot_to_val,
                &mut block_ctx,
                false,
                &mut g,
                &mut val_to_id,
                &mut op_in_graph,
            );
        }
    }
    g.rebuild();

    // A slot is looked through only while everything reading it is in the graph: where something else reads it, the
    // store is a use of the value like any other. A drop reads it too, but goes with the value if the value goes.
    let mut fed_slots: Vec<ValueId> = Vec::new();
    {
        let m = ed.module();
        let uses = ed.uses();
        for (&slot, &(_, store_op)) in &slot_to_val {
            let mut opaque = false;
            let mut fed = false;
            for u in uses.uses_of(slot) {
                if u.op == store_op || is_drop_call(ctx, m, u.op) {
                    continue;
                }
                if op_in_graph.contains(&u.op) {
                    fed = true;
                } else {
                    opaque = true;
                }
            }
            if opaque {
                store_ops.remove(&store_op);
            } else if fed {
                fed_slots.push(slot);
            }
        }
    }

    // Identify root operands (uses of e-graph values by non-graph ops in this block or outside this block)
    // and count external uses for `Unique(x)` soundness!
    let mut root_uses: Vec<(OpId, usize, ValueId, Id)> = Vec::new();
    let mut root_ids: Vec<Id> = Vec::new();
    let mut external_uses: AHashMap<ValueId, usize> = AHashMap::new();
    {
        let m = ed.module();
        let uses = ed.uses();
        for (&v, &id) in &val_to_id {
            // If `block` executes inside a loop and `v` was defined outside `block`, mark `v`
            // as externally referenced so `Unique(v)` is never falsely granted across iterations.
            if in_loop {
                let def_in_block = match m.value(v).def {
                    crate::parser::ir::value::ValueDef::OpResult { op } => m.op(op).parent == block,
                    crate::parser::ir::value::ValueDef::BlockArg { block: b, .. } => b == block,
                    _ => false,
                };
                if !def_in_block {
                    *external_uses.entry(v).or_insert(0) += 1;
                }
            }
            for u in uses.uses_of(v) {
                if !op_in_graph.contains(&u.op) && !store_ops.contains(&u.op) {
                    if m.op(u.op).parent == block
                        && let crate::parser::pass::UseSlot::Operand(idx) = u.slot
                    {
                        root_uses.push((u.op, idx as usize, v, g.find(id)));
                        root_ids.push(g.find(id));
                    } else {
                        *external_uses.entry(v).or_insert(0) += 1;
                    }
                }
            }
        }
    }
    if root_uses.is_empty() {
        return 0;
    }

    // Seed proven facts from function attributes (`{noalias}`, `spec_facts`), dominating
    // `cf.cond_br` true/false guards along the entire dominator chain, and `arith.assume_range`.
    let (branch_facts, branch_ranges) =
        collect_branch_seeded_facts(ctx, ed.module(), block, &ancestors, &mr.facts);
    seed_facts_into_graph(&mut g, &val_to_id, func_seeded_facts, &AHashMap::new());
    seed_facts_into_graph(&mut g, &val_to_id, &branch_facts, &branch_ranges);

    // Saturation loop with per-rule exponential backoff + `@fact` lattice propagation!
    let mut match_limits = vec![INITIAL_MATCH_LIMIT; mr.rules.len()];
    let mut ban_until = vec![0usize; mr.rules.len()];

    for round in 0..MAX_ROUNDS {
        if g.node_count >= MAX_NODES {
            break;
        }
        let mut changed = false;

        // Step A: Propagate `@fact` rules to fixpoint.
        for _ in 0..8 {
            let mut fact_changed = false;
            for fr in &mr.fact_rules {
                for (id, env) in ematch_all(&g, &fr.lhs) {
                    let val = match &fr.rhs {
                        FactRhs::Bool(b) => FactVal::Bool(*b),
                        FactRhs::Int(n) => FactVal::OptInt(Some(*n)),
                        FactRhs::CopyFact { fact, var } => {
                            let Some(&src_id) = env.get(var) else { continue };
                            g.get_fact(src_id, fact)
                        }
                    };
                    if g.set_fact(id, &fr.fact, val) {
                        fact_changed = true;
                        changed = true;
                    }
                }
            }
            if !fact_changed {
                break;
            }
        }

        // Step B: Collect rewrite rule applications (read-only snapshot per round).
        let mut pending_applies: Vec<(SmallVec<[Id; 2]>, Vec<Pat>, Subst, SmallVec<[Id; 2]>)> = Vec::new();
        for (ri, rule) in mr.rules.iter().enumerate() {
            if round < ban_until[ri] {
                continue;
            }
            let mut uvars = SmallVec::<[String; 2]>::new();
            rule.guard.unique_vars(&mut uvars);

            let mut applied_here = 0usize;
            for (lhs_ids, env) in ematch_multi(&g, &rule.lhs) {
                if applied_here >= match_limits[ri] {
                    ban_until[ri] = round + 2;
                    match_limits[ri] = (match_limits[ri] / 2).max(16);
                    break;
                }
                if !eval_guard(&g, &rule.guard, &env, &mr.pure_fns, &mr.fn_sigs) {
                    continue;
                }
                let unique_ids: SmallVec<[Id; 2]> = uvars
                    .iter()
                    .filter_map(|v| env.get(v).map(|&id| g.find(id)))
                    .collect();
                pending_applies.push((lhs_ids, rule.rhs.clone(), env, unique_ids));
                applied_here += 1;
            }
            if rule.bidir && rule.lhs.len() == 1 && rule.rhs.len() == 1 && uvars.is_empty() {
                for (rhs_ids, env) in ematch_multi(&g, &rule.rhs) {
                    if applied_here >= match_limits[ri] {
                        ban_until[ri] = round + 2;
                        match_limits[ri] = (match_limits[ri] / 2).max(16);
                        break;
                    }
                    if !eval_guard(&g, &rule.guard, &env, &mr.pure_fns, &mr.fn_sigs) {
                        continue;
                    }
                    pending_applies.push((rhs_ids, rule.lhs.clone(), env, SmallVec::new()));
                    applied_here += 1;
                }
            }
        }

        // Step C: Apply collected rewrites and rebuild.
        for (lhs_ids, rhs_pats, env, unique_ids) in pending_applies {
            for (&lhs_id, rhs_pat) in lhs_ids.iter().zip(rhs_pats.iter()) {
                let expected = g.classes[g.find(lhs_id) as usize].ty;
                if let Some(rhs_id) =
                    instantiate_pat(&mut g, ctx, rhs_pat, &env, Some(expected), &mr.fn_sigs, &unique_ids)
                {
                    if g.union(lhs_id, rhs_id) {
                        changed = true;
                    }
                }
            }
        }
        g.rebuild();
        if !changed {
            break;
        }
    }

    // Re-canonicalize root ids after saturation.
    for (_, _, _, id) in &mut root_uses {
        *id = g.find(*id);
    }
    for id in &mut root_ids {
        *id = g.find(*id);
    }

    // Extract globally lowest-cost DAG.
    let choices = extract_dag(&g, &root_ids, &mr.fn_sigs, &external_uses);

    // Check if anything actually changed vs original ops!
    let mut any_changed = false;
    {
        let mut seen: AHashSet<(Id, Option<ValueId>)> = AHashSet::new();
        fn check_diff(
            module: &Module,
            g: &HlEGraph,
            id: Id,
            expected: Option<ValueId>,
            choices: &[usize],
            seen: &mut AHashSet<(Id, Option<ValueId>)>,
        ) -> bool {
            let r = g.find(id);
            if !seen.insert((r, expected)) {
                return false;
            }
            let (node, meta) = &g.classes[r as usize].nodes[choices[r as usize]];
            if let ENode::Leaf(v) = node {
                return expected.is_some_and(|ev| ev != *v);
            }
            let Some(orig_op) = meta.orig_op else {
                return true;
            };
            if expected.is_some_and(|ev| module.op(orig_op).results.first().map(|r| r.0) != Some(ev)) {
                return true;
            }
            let ops_operands = &module.op(orig_op).operands;
            for (i, ch) in node.children().into_iter().enumerate() {
                let child_expected = ops_operands.get(i).map(|u| u.value);
                if check_diff(module, g, ch, child_expected, choices, seen) {
                    return true;
                }
            }
            false
        }
        for &(_, _, orig_v, r) in &root_uses {
            if check_diff(ed.module(), &g, r, Some(orig_v), &choices, &mut seen) {
                any_changed = true;
                break;
            }
        }
    }
    if !any_changed {
        return 0;
    }

    // Map each original op in this block to its block index so newly synthesized ops can be placed
    // immediately after the latest in-block op they depend on (preserving SSA dominance across
    // interleaved non-egraph ops and shared DAG subexpressions).
    let op_pos: AHashMap<OpId, usize> = ops.iter().enumerate().map(|(i, &op)| (op, i)).collect();

    // Materialize extracted DAG into DIL (caching `Id -> (ValueId, Option<usize>)` so shared nodes
    // emit ONCE at the earliest dominating anchor!).
    let mut emitted: AHashMap<Id, (ValueId, Option<usize>)> = AHashMap::new();
    #[allow(clippy::too_many_arguments)]
    fn emit_class(
        ed: &mut Editor<'_>,
        ctx: &Context,
        g: &HlEGraph,
        id: Id,
        choices: &[usize],
        ops: &[OpId],
        op_pos: &AHashMap<OpId, usize>,
        mr: &ModuleRules,
        slot_to_val: &AHashMap<ValueId, (ValueId, OpId)>,
        block_ctx: Option<ValueId>,
        emitted: &mut AHashMap<Id, (ValueId, Option<usize>)>,
    ) -> Option<(ValueId, Option<usize>)> {
        let r = g.find(id);
        if let Some(&res) = emitted.get(&r) {
            return Some(res);
        }
        let anchor_for = |dep: Option<usize>| -> OpId {
            match dep {
                None => ops[0],
                Some(i) => ops[(i + 1).min(ops.len() - 1)],
            }
        };
        let merge_dep = |a: Option<usize>, b: Option<usize>| -> Option<usize> {
            match (a, b) {
                (Some(x), Some(y)) => Some(x.max(y)),
                (Some(x), None) | (None, Some(x)) => Some(x),
                (None, None) => None,
            }
        };
        let (node, meta) = &g.classes[r as usize].nodes[choices[r as usize]];
        if let ENode::Leaf(v) = node {
            let mut dep = match ed.module().value(*v).def {
                crate::parser::ir::value::ValueDef::OpResult { op } => op_pos.get(&op).copied(),
                _ => None,
            };
            if let Some(&(_, store_op)) = slot_to_val.get(v) {
                dep = merge_dep(dep, op_pos.get(&store_op).copied());
            }
            emitted.insert(r, (*v, dep));
            return Some((*v, dep));
        }
        let ty = g.classes[r as usize].ty;
        let (val, dep) = match node {
            ENode::Leaf(v) => (*v, None),
            ENode::ConstInt(n, cty) => {
                if let Some(orig) = meta.orig_op {
                    let v = ed.module().op(orig).results[0].0;
                    let dep = op_pos.get(&orig).copied();
                    emitted.insert(r, (v, dep));
                    return Some((v, dep));
                }
                let nid = ed.module().intern_int(*n);
                let inner = ctx.intern_attr(AttrValue::Int(nid, TokenSpanIndex::INVALID));
                let typed = ctx.intern_attr(AttrValue::Typed {
                    value: inner,
                    ty: *cty,
                    span: TokenSpanIndex::INVALID,
                });
                let op = ed.create_op_before(ctx, anchor_for(None), "arith.constant", &[], &[*cty], &[("value", typed)]);
                (ed.module().op(op).results[0].0, None)
            }
            ENode::ConstBool(b) => {
                if let Some(orig) = meta.orig_op {
                    let v = ed.module().op(orig).results[0].0;
                    let dep = op_pos.get(&orig).copied();
                    emitted.insert(r, (v, dep));
                    return Some((v, dep));
                }
                let attr = ctx.intern_attr(AttrValue::Bool(*b, TokenSpanIndex::INVALID));
                let op = ed.create_op_before(ctx, anchor_for(None), "arith.constant", &[], &[ty], &[("value", attr)]);
                (ed.module().op(op).results[0].0, None)
            }
            ENode::Call { callee, args } => {
                let mut arg_vals = SmallVec::<[ValueId; 4]>::with_capacity(args.len() + 1);
                let mut dep = None;
                for &a in args {
                    let (av, ad) = emit_class(ed, ctx, g, a, choices, ops, op_pos, mr, slot_to_val, block_ctx, emitted)?;
                    arg_vals.push(av);
                    dep = merge_dep(dep, ad);
                }
                if mr.fn_sigs.get(callee).is_some_and(|fi| fi.has_context)
                    && let Some(cv) = block_ctx
                {
                    arg_vals.push(cv);
                    if let crate::parser::ir::value::ValueDef::OpResult { op: cop } = ed.module().value(cv).def {
                        dep = merge_dep(dep, op_pos.get(&cop).copied());
                    }
                    if let Some(&(_, store_op)) = slot_to_val.get(&cv) {
                        dep = merge_dep(dep, op_pos.get(&store_op).copied());
                    }
                }
                if let Some(orig) = meta.orig_op {
                    let same_args = ed.module().op(orig).operands.len() == arg_vals.len()
                        && ed.module().op(orig).operands.iter().zip(arg_vals.iter()).all(|(u, &v)| u.value == v);
                    if same_args {
                        let v = ed.module().op(orig).results[0].0;
                        let od = op_pos.get(&orig).copied();
                        emitted.insert(r, (v, od));
                        return Some((v, od));
                    }
                }
                let sym = ed.module().intern_ident(callee);
                let cal_attr = ctx.intern_attr(AttrValue::SymbolRef(SmallVec::from_elem(sym, 1), TokenSpanIndex::INVALID));
                let op = ed.create_op_before(ctx, anchor_for(dep), "func.call", &arg_vals, &[ty], &[("callee", cal_attr)]);
                (ed.module().op(op).results[0].0, dep)
            }
            ENode::StructExtract { src, field } => {
                let (sv, dep) = emit_class(ed, ctx, g, *src, choices, ops, op_pos, mr, slot_to_val, block_ctx, emitted)?;
                if let Some(orig) = meta.orig_op
                    && ed.module().op(orig).operands.first().is_some_and(|u| u.value == sv)
                {
                    let v = ed.module().op(orig).results[0].0;
                    let od = op_pos.get(&orig).copied();
                    emitted.insert(r, (v, od));
                    return Some((v, od));
                }
                let fid = ed.module().intern_string(field);
                let fattr = ctx.intern_attr(AttrValue::Str(fid, TokenSpanIndex::INVALID));
                let op = ed.create_op_before(ctx, anchor_for(dep), "struct.extract", &[sv], &[ty], &[("field", fattr)]);
                (ed.module().op(op).results[0].0, dep)
            }
            ENode::Op { name, args } => {
                let mut arg_vals = SmallVec::<[ValueId; 4]>::with_capacity(args.len());
                let mut dep = None;
                for &a in args {
                    let (av, ad) = emit_class(ed, ctx, g, a, choices, ops, op_pos, mr, slot_to_val, block_ctx, emitted)?;
                    arg_vals.push(av);
                    dep = merge_dep(dep, ad);
                }
                if let Some(orig) = meta.orig_op {
                    let same_args = ed.module().op(orig).operands.len() == arg_vals.len()
                        && ed.module().op(orig).operands.iter().zip(arg_vals.iter()).all(|(u, &v)| u.value == v);
                    if same_args {
                        let v = ed.module().op(orig).results[0].0;
                        let od = op_pos.get(&orig).copied();
                        emitted.insert(r, (v, od));
                        return Some((v, od));
                    }
                }
                let op = ed.create_op_before(ctx, anchor_for(dep), name, &arg_vals, &[ty], &[]);
                (ed.module().op(op).results[0].0, dep)
            }
        };
        emitted.insert(r, (val, dep));
        Some((val, dep))
    }

    let mut rewrites = 0u64;
    for &(user_op, operand_idx, old_val, root_id) in &root_uses {
        if let Some((new_val, _)) = emit_class(ed, ctx, &g, root_id, &choices, &ops, &op_pos, mr, &slot_to_val, block_ctx, &mut emitted)
            && new_val != old_val
        {
            ed.set_operand(user_op, operand_idx, new_val);
            rewrites += 1;
        }
    }

    // Clean up now-dead original graph ops and their intermediate spill stores in reverse order.
    if rewrites > 0 {
        for &op in ops.iter().rev() {
            if !ed.module().ops.contains(op) {
                continue;
            }
            if store_ops.contains(&op) {
                let slot = ed.module().op(op).operands[1].value;
                let stored = ed.module().op(op).operands[0].value;
                let others: SmallVec<[OpId; 2]> =
                    ed.uses().uses_of(slot).iter().map(|u| u.op).filter(|&u| u != op).collect();
                // Erase spill store if no non-store use of `slot` remains. Where all that remains drops a value whose
                // consumers were rewritten away, the value is never made, so its drop goes too.
                let gone = fed_slots.contains(&slot)
                    && ed.uses().uses_of(stored).iter().all(|u| u.op == op)
                    && others.iter().all(|&u| is_drop_call(ctx, ed.module(), u));
                if others.is_empty() || gone {
                    for drop in others {
                        ed.erase_op(drop);
                    }
                    ed.erase_op(op);
                }
                continue;
            }
            if !op_in_graph.contains(&op) {
                continue;
            }
            let res_v = ed.module().op(op).results[0].0;
            if !ed.uses().has_uses(res_v) {
                ed.erase_op(op);
            }
        }
    }

    rewrites
}

/// Extracts a known inclusive `[lo, hi]` range on a function's return value from `res_attrs`,
/// or from a trivial single-return identity wrapper (`func.return %arg_i`) whose parameter carries a range.
fn func_return_range(ctx: &Context, module: &Module, func: OpId) -> Option<(i64, i64)> {
    let lo_k = module.attr_key("lo");
    let hi_k = module.attr_key("hi");
    let range_k = module.attr_key("range");
    let get_i64_val = |v: &AttrValue| -> Option<i64> {
        match v {
            AttrValue::Int(id, _) => module.get_int(*id).and_then(|n| i64::try_from(n).ok()),
            AttrValue::Typed { value, .. } => match ctx.get_attr(*value)? {
                AttrValue::Int(id, _) => module.get_int(*id).and_then(|n| i64::try_from(n).ok()),
                _ => None,
            },
            _ => None,
        }
    };
    let get_i64 = |v: crate::parser::ir::ids::AttrId| -> Option<i64> { get_i64_val(ctx.get_attr(v)?) };
    if let Some(AttrValue::Dict(items, _)) = ctx.get_attr(module.op(func).attrs) {
        let rk = module.attr_key("res_attrs");
        if let Some((_, rv)) = items.iter().find(|(k, _)| *k == rk)
            && let Some(AttrValue::List(entries, _)) = ctx.get_attr(*rv)
            && let Some(AttrValue::Dict(ditems, _)) = entries.first()
        {
            if let (Some((_, lv)), Some((_, hv))) = (
                ditems.iter().find(|(k, _)| *k == lo_k),
                ditems.iter().find(|(k, _)| *k == hi_k),
            ) && let (Some(lo), Some(hi)) = (get_i64(*lv), get_i64(*hv))
                && lo <= hi
            {
                return Some((lo, hi));
            }
            if let Some((_, rv2)) = ditems.iter().find(|(k, _)| *k == range_k)
                && let Some(AttrValue::List(bounds, _)) = ctx.get_attr(*rv2)
                && bounds.len() == 2
                && let (Some(lo), Some(hi_excl)) = (get_i64_val(&bounds[0]), get_i64_val(&bounds[1]))
            {
                let hi = hi_excl.saturating_sub(1);
                if lo <= hi {
                    return Some((lo, hi));
                }
            }
        }
    }
    // Check for trivial identity return: single block with single `func.return %arg_i`.
    let reg = *module.op(func).regions.first()?;
    if module.region(reg).blocks.len() != 1 {
        return None;
    }
    let entry = module.region(reg).blocks[0];
    let ops: Vec<OpId> = module.block_ops(entry).collect();
    if ops.len() != 1 || module.get_string(module.op(ops[0]).name) != "func.return" {
        return None;
    }
    let ret_val = module.op(ops[0]).operands.first()?.value;
    let arg_ranges = collect_func_arg_ranges(ctx, module, func);
    arg_ranges.get(&ret_val).copied()
}

fn collect_func_arg_ranges(ctx: &Context, module: &Module, func: OpId) -> AHashMap<ValueId, (i64, i64)> {
    let mut out = AHashMap::new();
    let Some(&reg) = module.op(func).regions.first() else { return out };
    let Some(&entry) = module.region(reg).blocks.first() else { return out };
    let Some(AttrValue::Dict(items, _)) = ctx.get_attr(module.op(func).attrs) else { return out };
    let ak = module.attr_key("arg_attrs");
    let Some((_, av)) = items.iter().find(|(k, _)| *k == ak) else { return out };
    let Some(AttrValue::List(entries, _)) = ctx.get_attr(*av) else { return out };
    let lo_k = module.attr_key("lo");
    let hi_k = module.attr_key("hi");
    let range_k = module.attr_key("range");
    let get_i64_val = |v: &AttrValue| -> Option<i64> {
        match v {
            AttrValue::Int(id, _) => module.get_int(*id).and_then(|n| i64::try_from(n).ok()),
            AttrValue::Typed { value, .. } => match ctx.get_attr(*value)? {
                AttrValue::Int(id, _) => module.get_int(*id).and_then(|n| i64::try_from(n).ok()),
                _ => None,
            },
            _ => None,
        }
    };
    let get_i64 = |v: crate::parser::ir::ids::AttrId| -> Option<i64> {
        get_i64_val(ctx.get_attr(v)?)
    };
    for (&arg_v, entry) in module.block(entry).args.iter().zip(entries.iter()) {
        if let AttrValue::Dict(ditems, _) = entry {
            if let (Some((_, lv)), Some((_, hv))) = (
                ditems.iter().find(|(k, _)| *k == lo_k),
                ditems.iter().find(|(k, _)| *k == hi_k),
            ) && let (Some(lo), Some(hi)) = (get_i64(*lv), get_i64(*hv))
                && lo <= hi
            {
                out.insert(arg_v, (lo, hi));
            } else if let Some((_, rv)) = ditems.iter().find(|(k, _)| *k == range_k)
                && let Some(AttrValue::List(bounds, _)) = ctx.get_attr(*rv)
                && bounds.len() == 2
                && let (Some(lo), Some(hi_excl)) = (get_i64_val(&bounds[0]), get_i64_val(&bounds[1]))
            {
                let hi = hi_excl.saturating_sub(1);
                if lo <= hi {
                    out.insert(arg_v, (lo, hi));
                }
            }
        }
    }
    out
}

/// Extracts a constant integer from an `arith.constant` op.
fn const_i64_of_val(ctx: &Context, module: &Module, v: ValueId) -> Option<i64> {
    let crate::parser::ir::value::ValueDef::OpResult { op } = module.value(v).def else {
        return None;
    };
    if module.get_string(module.op(op).name) != "arith.constant" {
        return None;
    }
    let AttrValue::Dict(items, _) = ctx.get_attr(module.op(op).attrs)? else {
        return None;
    };
    let vk = module.attr_key("value");
    let (_, attr_id) = items.iter().find(|(k, _)| *k == vk)?;
    match ctx.get_attr(*attr_id)? {
        AttrValue::Int(id, _) => module.get_int(*id).and_then(|n| i64::try_from(n).ok()),
        AttrValue::Typed { value, .. } => match ctx.get_attr(*value)? {
            AttrValue::Int(id, _) => module.get_int(*id).and_then(|n| i64::try_from(n).ok()),
            _ => None,
        },
        _ => None,
    }
}

/// Unwraps pointer-to-integer / memref-to-pointer extraction ops to recover the underlying
/// memref or pointer SSA value for `NoAlias` fact seeding.
fn underlying_buffer_val(module: &Module, mut v: ValueId) -> ValueId {
    for _ in 0..4 {
        let crate::parser::ir::value::ValueDef::OpResult { op } = module.value(v).def else {
            break;
        };
        let name = module.get_string(module.op(op).name);
        if matches!(
            name,
            "llvm.ptrtoint"
                | "memref.extract_aligned_pointer_as_index"
                | "arith.index_cast"
                | "arith.index_castui"
                | "arith.addi"
                | "llvm.getelementptr"
        ) && let Some(first) = module.op(op).operands.first()
        {
            v = first.value;
        } else {
            break;
        }
    }
    v
}

/// Matches a guard predicate function name (e.g. `isContiguous`, `is_sorted`, `noAlias`) against
/// declared `rewrite.fact` names case-insensitively.
fn match_fact_pred<'a>(callee: &str, declared: &'a AHashMap<String, FactJoin>) -> Option<&'a str> {
    let base = callee.rsplit("::").next().unwrap_or(callee);
    let stripped = base
        .strip_prefix("is_")
        .or_else(|| base.strip_prefix("is"))
        .unwrap_or(base);
    for name in declared.keys() {
        if name.eq_ignore_ascii_case(base) || name.eq_ignore_ascii_case(stripped) {
            return Some(name.as_str());
        }
    }
    None
}

/// Walks the entire dominator chain of `block` (`ancestors` + `block`) to collect:
/// - unique-predecessor `cf.cond_br` true AND false guard conditions along every dominating edge,
/// - `arith.assume_range` intervals on values in dominating blocks and `block`,
/// and extracts proven `@fact`s and exact value ranges from them.
fn collect_branch_seeded_facts(
    ctx: &Context,
    module: &Module,
    block: BlockId,
    ancestors: &[(BlockId, Option<OpId>)],
    declared_facts: &AHashMap<String, FactJoin>,
) -> (Vec<(ValueId, String, FactVal)>, AHashMap<ValueId, (i64, i64)>) {
    let mut facts: Vec<(ValueId, String, FactVal)> = Vec::new();
    let mut ranges: AHashMap<ValueId, (i64, i64)> = AHashMap::new();

    let intersect_range = |ranges: &mut AHashMap<ValueId, (i64, i64)>, v: ValueId, lo: i64, hi: i64| {
        if lo > hi {
            return;
        }
        ranges
            .entry(v)
            .and_modify(|(a, b)| {
                let nl = (*a).max(lo);
                let nh = (*b).min(hi);
                if nl <= nh {
                    *a = nl;
                    *b = nh;
                }
            })
            .or_insert((lo, hi));
    };

    // 1. Collect `cf.cond_br` conditions whose ONLY edge into any block along the dominator chain
    //    is the true branch (`is_true = true`) or false branch (`is_true = false`), plus
    //    `arith.assume_range` facts in dominating blocks.
    let mut conds: Vec<(ValueId, bool)> = Vec::new();
    let chain_iter = ancestors.iter().copied().chain(std::iter::once((block, None)));
    for (cur_blk, stop_before) in chain_iter {
        let reg = module.block(cur_blk).parent;
        if reg.is_valid() {
            let mut pred_count = 0usize;
            let mut edge_cond: Option<(ValueId, bool)> = None;
            for &b in &module.region(reg).blocks {
                if let Some(term) = module.block_ops(b).last() {
                    let td = module.op(term);
                    let is_cond_br = module.get_string(td.name) == "cf.cond_br" && td.successors.len() == 2;
                    for (si, succ) in td.successors.iter().enumerate() {
                        if succ.block == cur_blk {
                            pred_count += 1;
                            if is_cond_br && td.successors[0].block != td.successors[1].block {
                                if let Some(u) = td.operands.first() {
                                    edge_cond = Some((u.value, si == 0));
                                }
                            }
                        }
                    }
                }
            }
            if pred_count == 1
                && let Some(ec) = edge_cond
            {
                conds.push(ec);
            }
        }
        // Scan `arith.assume_range` in this dominating block (up to `stop_before`).
        for op in module.block_ops(cur_blk) {
            if Some(op) == stop_before {
                break;
            }
            let d = module.op(op);
            if module.get_string(d.name) == "arith.assume_range"
                && d.operands.len() == 1
                && d.results.len() == 1
                && let Some((lo, hi)) = assume_range_bounds(ctx, module, op)
            {
                intersect_range(&mut ranges, d.operands[0].value, lo, hi);
                intersect_range(&mut ranges, d.results[0].0, lo, hi);
            }
        }
    }

    // 2. Flatten true `arith.andi` and false `arith.ori` conjunct trees into individual proven atoms.
    let mut work = conds;
    let mut atoms: Vec<(ValueId, bool)> = Vec::new();
    let mut visited: AHashSet<(ValueId, bool)> = AHashSet::new();
    while let Some((v, is_true)) = work.pop() {
        if !visited.insert((v, is_true)) {
            continue;
        }
        if let crate::parser::ir::value::ValueDef::OpResult { op } = module.value(v).def {
            let oname = module.get_string(module.op(op).name);
            if is_true && oname == "arith.andi" && module.op(op).operands.len() == 2 {
                work.push((module.op(op).operands[0].value, true));
                work.push((module.op(op).operands[1].value, true));
                continue;
            }
            if !is_true && oname == "arith.ori" && module.op(op).operands.len() == 2 {
                work.push((module.op(op).operands[0].value, false));
                work.push((module.op(op).operands[1].value, false));
                continue;
            }
        }
        atoms.push((v, is_true));
    }

    let push_bool = |facts: &mut Vec<(ValueId, String, FactVal)>, v: ValueId, fname: &str| {
        if declared_facts.contains_key(fname) {
            facts.push((v, fname.to_owned(), FactVal::Bool(true)));
        }
    };
    let push_opt_int =
        |facts: &mut Vec<(ValueId, String, FactVal)>, v: ValueId, fname: &str, k: i64| {
            if declared_facts.contains_key(fname) {
                facts.push((v, fname.to_owned(), FactVal::OptInt(Some(k))));
            }
        };

    for (atom, is_true) in atoms {
        let crate::parser::ir::value::ValueDef::OpResult { op } = module.value(atom).def else {
            continue;
        };
        let d = module.op(op);
        let oname = module.get_string(d.name);
        match oname {
            "func.call" if is_true => {
                if let Some(cal_id) = callee_name(module, ctx, op) {
                    let cal = module.get_ident(cal_id);
                    if let Some(fname) = match_fact_pred(cal, declared_facts) {
                        for u in &d.operands {
                            facts.push((u.value, fname.to_owned(), FactVal::Bool(true)));
                        }
                    }
                }
            }
            "arith.cmpi" if d.operands.len() == 2 => {
                let raw_pred = dict_str(ctx, module, op, "predicate").unwrap_or("");
                let pred = if is_true {
                    raw_pred
                } else {
                    match raw_pred {
                        "eq" => "ne",
                        "ne" => "eq",
                        "slt" => "sge",
                        "sle" => "sgt",
                        "sgt" => "sle",
                        "sge" => "slt",
                        "ult" => "uge",
                        "ule" => "ugt",
                        "ugt" => "ule",
                        "uge" => "ult",
                        _ => "",
                    }
                };
                let lhs = d.operands[0].value;
                let rhs = d.operands[1].value;
                if pred == "eq" {
                    let pair = if let Some(k) = const_i64_of_val(ctx, module, rhs) {
                        Some((lhs, k))
                    } else if let Some(k) = const_i64_of_val(ctx, module, lhs) {
                        Some((rhs, k))
                    } else {
                        None
                    };
                    if let Some((var, k)) = pair {
                        intersect_range(&mut ranges, var, k, k);
                        if let crate::parser::ir::value::ValueDef::OpResult { op: def_op } =
                            module.value(var).def
                        {
                            let def_name = module.get_string(module.op(def_op).name);
                            if def_name == "struct.extract"
                                && let Some(src) = module.op(def_op).operands.first()
                                && let Some(field) = dict_str(ctx, module, def_op, "field")
                            {
                                match field {
                                    "stride" if k == 1 => {
                                        push_bool(&mut facts, src.value, "Contiguous");
                                        push_bool(&mut facts, src.value, "UnitStride");
                                    }
                                    "len" => push_opt_int(&mut facts, src.value, "ExactLen", k),
                                    "tag" => {
                                        push_opt_int(&mut facts, src.value, "HotVariant", k);
                                        if k == 1 {
                                            push_bool(&mut facts, src.value, "IsSome");
                                        }
                                    }
                                    _ => {}
                                }
                            } else if def_name == "llvm.load"
                                && let Some(ptr_u) = module.op(def_op).operands.first()
                            {
                                // Recognize `llvm.load` from an `!llvm.ptr` struct alloca field
                                // (e.g. Dark large structs passed by `!llvm.ptr` with a `"stride"`
                                // / `"len"` / `"tag"` field).
                                let (base_ptr, byte_off) = match module.value(ptr_u.value).def {
                                    crate::parser::ir::value::ValueDef::OpResult { op: gep_op }
                                        if module.get_string(module.op(gep_op).name)
                                            == "llvm.getelementptr" =>
                                    {
                                        let base = module
                                            .op(gep_op)
                                            .operands
                                            .first()
                                            .map(|u| u.value)
                                            .unwrap_or(ptr_u.value);
                                        let off = if let Some(AttrValue::Dict(items, _)) =
                                            ctx.get_attr(module.op(gep_op).attrs)
                                            && let Some((_, av)) = items
                                                .iter()
                                                .find(|(kk, _)| *kk == module.attr_key("rawConstantIndices"))
                                            && let Some(
                                                AttrValue::DenseArray { values, .. }
                                                | AttrValue::List(values, _),
                                            ) = ctx.get_attr(*av)
                                            && let Some(AttrValue::Int(iid, _)) = values.first()
                                        {
                                            module.get_int(*iid).and_then(|n| u64::try_from(n).ok())
                                        } else if let Some(idx_u) =
                                            module.op(gep_op).operands.get(1)
                                        {
                                            const_i64_of_val(ctx, module, idx_u.value)
                                                .and_then(|n| u64::try_from(n).ok())
                                        } else {
                                            None
                                        };
                                        (base, off)
                                    }
                                    _ => (ptr_u.value, Some(0)),
                                };
                                if let Some(off) = byte_off
                                    && let crate::parser::ir::value::ValueDef::OpResult { op: aop } =
                                        module.value(base_ptr).def
                                    && module.get_string(module.op(aop).name) == "llvm.alloca"
                                    && let Some(AttrValue::Dict(items, _)) =
                                        ctx.get_attr(module.op(aop).attrs)
                                    && let Some((_, av)) = items
                                        .iter()
                                        .find(|(kk, _)| *kk == module.attr_key("elem_type"))
                                    && let Some(AttrValue::Type(sty, _)) = ctx.get_attr(*av)
                                    && let Some(Type::Struct { fields, .. }) =
                                        ctx.get_type(sty.base())
                                    && let Some(offsets) = crate::parser::ir::layout::field_offsets(
                                        module,
                                        ctx,
                                        *sty,
                                    )
                                {
                                    for (fi, f) in fields.iter().enumerate() {
                                        if offsets.get(fi) == Some(&off) && f.name.is_valid() {
                                            match module.get_string(f.name) {
                                                "stride" if k == 1 => {
                                                    push_bool(&mut facts, base_ptr, "Contiguous");
                                                    push_bool(&mut facts, base_ptr, "UnitStride");
                                                }
                                                "len" => {
                                                    push_opt_int(&mut facts, base_ptr, "ExactLen", k)
                                                }
                                                "tag" => {
                                                    push_opt_int(&mut facts, base_ptr, "HotVariant", k);
                                                    if k == 1 {
                                                        push_bool(&mut facts, base_ptr, "IsSome");
                                                    }
                                                }
                                                _ => {}
                                            }
                                        }
                                    }
                                }
                            } else if def_name == "memref.dim"
                                && let Some(src) = module.op(def_op).operands.first()
                            {
                                push_opt_int(&mut facts, src.value, "ExactLen", k);
                            } else if def_name == "func.call"
                                && let Some(cal_id) = callee_name(module, ctx, def_op)
                                && let Some(src) = module.op(def_op).operands.first()
                            {
                                let cal = module.get_ident(cal_id);
                                let short = cal.rsplit("::").next().unwrap_or(cal);
                                match short {
                                    "stride" if k == 1 => {
                                        push_bool(&mut facts, src.value, "Contiguous");
                                        push_bool(&mut facts, src.value, "UnitStride");
                                    }
                                    "len" => push_opt_int(&mut facts, src.value, "ExactLen", k),
                                    "tag" => {
                                        push_opt_int(&mut facts, src.value, "HotVariant", k);
                                        if k == 1 {
                                            push_bool(&mut facts, src.value, "IsSome");
                                        }
                                    }
                                    _ => {}
                                }
                            }
                        }
                    }
                } else if pred == "ne" {
                    // Pointer / buffer distinctness check (`%p1 != %p2`).
                    let a = underlying_buffer_val(module, lhs);
                    let b = underlying_buffer_val(module, rhs);
                    if a != b {
                        push_bool(&mut facts, a, "NoAlias");
                        push_bool(&mut facts, b, "NoAlias");
                    }
                } else if let Some(k) = const_i64_of_val(ctx, module, rhs) {
                    match pred {
                        "slt" if k > i64::MIN => intersect_range(&mut ranges, lhs, i64::MIN, k - 1),
                        "sle" => intersect_range(&mut ranges, lhs, i64::MIN, k),
                        "sgt" if k < i64::MAX => intersect_range(&mut ranges, lhs, k + 1, i64::MAX),
                        "sge" => intersect_range(&mut ranges, lhs, k, i64::MAX),
                        "ult" if k > 0 => intersect_range(&mut ranges, lhs, 0, k - 1),
                        "ule" if k >= 0 => intersect_range(&mut ranges, lhs, 0, k),
                        "ugt" if k >= 0 && k < i64::MAX => intersect_range(&mut ranges, lhs, k + 1, i64::MAX),
                        "uge" if k >= 0 => intersect_range(&mut ranges, lhs, k, i64::MAX),
                        _ => {}
                    }
                } else if let Some(k) = const_i64_of_val(ctx, module, lhs) {
                    match pred {
                        "slt" if k < i64::MAX => intersect_range(&mut ranges, rhs, k + 1, i64::MAX),
                        "sle" => intersect_range(&mut ranges, rhs, k, i64::MAX),
                        "sgt" if k > i64::MIN => intersect_range(&mut ranges, rhs, i64::MIN, k - 1),
                        "sge" => intersect_range(&mut ranges, rhs, i64::MIN, k),
                        "ult" if k >= 0 && k < i64::MAX => intersect_range(&mut ranges, rhs, k + 1, i64::MAX),
                        "ule" if k >= 0 => intersect_range(&mut ranges, rhs, k, i64::MAX),
                        "ugt" if k > 0 => intersect_range(&mut ranges, rhs, 0, k - 1),
                        "uge" if k >= 0 => intersect_range(&mut ranges, rhs, 0, k),
                        _ => {}
                    }
                }
            }
            "arith.ori" if is_true && d.operands.len() == 2 => {
                // Non-overlap range check: `(end_a <= base_b) || (end_b <= base_a)`.
                let mut bases: SmallVec<[ValueId; 4]> = SmallVec::new();
                for u in &d.operands {
                    if let crate::parser::ir::value::ValueDef::OpResult { op: cmp_op } =
                        module.value(u.value).def
                        && module.get_string(module.op(cmp_op).name) == "arith.cmpi"
                        && module.op(cmp_op).operands.len() == 2
                    {
                        let p = dict_str(ctx, module, cmp_op, "predicate").unwrap_or("");
                        if matches!(p, "ule" | "sle" | "ult" | "slt" | "uge" | "sge" | "ugt" | "sgt") {
                            let b0 = underlying_buffer_val(module, module.op(cmp_op).operands[0].value);
                            let b1 = underlying_buffer_val(module, module.op(cmp_op).operands[1].value);
                            if !bases.contains(&b0) {
                                bases.push(b0);
                            }
                            if !bases.contains(&b1) {
                                bases.push(b1);
                            }
                        }
                    }
                }
                if bases.len() == 2 {
                    push_bool(&mut facts, bases[0], "NoAlias");
                    push_bool(&mut facts, bases[1], "NoAlias");
                }
            }
            _ => {}
        }
    }
    (facts, ranges)
}

/// Seeds facts on function entry parameters from `arg_attrs` (`{noalias}`) and optional
/// `spec_facts = ["Contiguous:0", "NoAlias:1", "ExactLen:0=64", "HotVariant:0=1"]` attributes.
fn collect_func_seeded_facts(
    ctx: &Context,
    module: &Module,
    func: OpId,
    declared_facts: &AHashMap<String, FactJoin>,
) -> Vec<(ValueId, String, FactVal)> {
    let mut out = Vec::new();
    let Some(&reg) = module.op(func).regions.first() else { return out };
    let Some(&entry) = module.region(reg).blocks.first() else { return out };
    let args = &module.block(entry).args;
    let Some(AttrValue::Dict(items, _)) = ctx.get_attr(module.op(func).attrs) else {
        return out;
    };

    // 1. `{noalias}` (or ownership modes whose sound hints include `noalias`) in `arg_attrs` → `NoAlias` fact.
    let ak = module.attr_key("arg_attrs");
    if let Some((_, av)) = items.iter().find(|(k, _)| *k == ak)
        && let Some(AttrValue::List(entries, _)) = ctx.get_attr(*av)
        && declared_facts.contains_key("NoAlias")
    {
        let na_k = module.attr_key("noalias");
        let llvm_na_k = module.attr_key("llvm.noalias");
        let ownership_hints = super::ownership::function_hints(module, ctx, &super::ownership::callees(module), func);
        for (i, (&arg_v, entry_attr)) in args.iter().zip(entries.iter()).enumerate() {
            let explicit_noalias = matches!(
                entry_attr,
                AttrValue::Dict(ditems, _) if ditems.iter().any(|(k, _)| *k == na_k || *k == llvm_na_k)
            );
            let mode_noalias = ownership_hints
                .params
                .get(i)
                .is_some_and(|hs| hs.contains(&"noalias"));
            if explicit_noalias || mode_noalias {
                out.push((arg_v, "NoAlias".to_owned(), FactVal::Bool(true)));
            }
        }
    }

    // 2. Explicit `spec_facts` strings from JIT speculation or `speculate-guards`.
    if let Some(spec_list) = dict_str_list(ctx, module, func, "spec_facts") {
        for spec in spec_list {
            // Format: `FactName:argIdx` (bool true) or `FactName:argIdx=intVal` (OptInt).
            let Some((fname, rest)) = spec.split_once(':') else { continue };
            if !declared_facts.contains_key(fname) {
                continue;
            }
            if let Some((idx_s, val_s)) = rest.split_once('=') {
                if let (Ok(idx), Ok(val)) = (idx_s.parse::<usize>(), val_s.parse::<i64>())
                    && let Some(&arg_v) = args.get(idx)
                {
                    out.push((arg_v, fname.to_owned(), FactVal::OptInt(Some(val))));
                }
            } else if let Ok(idx) = rest.parse::<usize>()
                && let Some(&arg_v) = args.get(idx)
            {
                out.push((arg_v, fname.to_owned(), FactVal::Bool(true)));
            }
        }
    }
    out
}

/// Attaches `{noalias}` to `arg_attrs` on `func_name` for each parameter index in `noalias_params`,
/// and optionally runs Stage 1 `hl-egraph` on `func_name` with additional JIT-speculated parameter
/// facts `(param_idx, fact_name, opt_int_val)` injected before saturation. Used by the MLIR
/// tiering JIT when building `f$spec` so runtime-proven invariants (`Contiguous`, `NoAlias`,
/// `ExactLen`, `HotVariant`) directly unlock `rewrite` rules and LLVM `noalias` hints.
pub fn run_on_function_with_facts(
    ctx: &std::sync::Arc<Context>,
    module: &mut Module,
    func_name: &str,
    noalias_params: &[usize],
    extra_facts: &[(usize, String, Option<i64>)],
) -> u64 {
    let target = module.root;
    let Some(&reg) = module.op(target).regions.first() else { return 0 };
    let Some(&blk) = module.region(reg).blocks.first() else { return 0 };
    let Some(func) = module.block_ops(blk).find(|&o| {
        let d = module.op(o);
        module.get_string(d.name) == "func.func"
            && !d.regions.is_empty()
            && d.sym_name.is_valid()
            && module.get_ident(d.sym_name) == func_name
    }) else {
        return 0;
    };

    if !noalias_params.is_empty() {
        let n_args = module
            .op(func)
            .regions
            .first()
            .and_then(|&r| module.region(r).blocks.first())
            .map(|&b| module.block(b).args.len())
            .unwrap_or(0);
        let na_k = module.attr_key("noalias");
        let unit = ctx.intern_attr(AttrValue::Unit(TokenSpanIndex::INVALID));
        let mut entries: Vec<AttrValue> = if let Some(AttrValue::Dict(items, _)) =
            ctx.get_attr(module.op(func).attrs)
            && let Some((_, av)) = items.iter().find(|(k, _)| *k == module.attr_key("arg_attrs"))
            && let Some(AttrValue::List(list, _)) = ctx.get_attr(*av)
        {
            list.clone()
        } else {
            (0..n_args)
                .map(|_| AttrValue::Dict(Vec::new(), TokenSpanIndex::INVALID))
                .collect()
        };
        if entries.len() < n_args {
            entries.resize(n_args, AttrValue::Dict(Vec::new(), TokenSpanIndex::INVALID));
        }
        for &p in noalias_params {
            if let Some(AttrValue::Dict(items, _)) = entries.get_mut(p)
                && !items.iter().any(|(k, _)| *k == na_k)
            {
                items.push((na_k, unit));
            }
        }
        let list_attr = ctx.intern_attr(AttrValue::List(entries, TokenSpanIndex::INVALID));
        let mut log = crate::parser::pass::MutationLog::default();
        let mut uses = crate::parser::pass::UseIndex::build(module, target);
        let mut ed = Editor::new(module, &mut log, &mut uses);
        ed.set_attr(ctx, func, "arg_attrs", list_attr);
    }

    let mr = collect_module_rules(ctx, module, target);
    if mr.rules.is_empty() {
        return 0;
    }
    let arg_ranges = collect_func_arg_ranges(ctx, module, func);
    let mut seeded = collect_func_seeded_facts(ctx, module, func, &mr.facts);
    if let Some(&freg) = module.op(func).regions.first()
        && let Some(&entry) = module.region(freg).blocks.first()
    {
        let args = &module.block(entry).args;
        for (idx, fname, val) in extra_facts {
            if mr.facts.contains_key(fname)
                && let Some(&arg_v) = args.get(*idx)
            {
                let fv = match val {
                    Some(k) => FactVal::OptInt(Some(*k)),
                    None => FactVal::Bool(true),
                };
                seeded.push((arg_v, fname.clone(), fv));
            }
        }
    }
    let mut blocks = Vec::new();
    collect_blocks_under(module, func, &mut blocks);
    let mut log = crate::parser::pass::MutationLog::default();
    let mut uses = crate::parser::pass::UseIndex::build(module, target);
    let mut ed = Editor::new(module, &mut log, &mut uses);
    let mut total = 0u64;
    for b in blocks {
        total += optimize_block(&mut ed, ctx, b, &mr, &arg_ranges, &seeded);
    }
    total
}

/// Returns `true` when `func_name` in `module` contains loops or `dyn.*` dispatch sites that can
/// benefit from re-running `devirtualize`, `niche-simd`, and `shaped-schedule` after JIT speculation.
pub fn func_has_spec_opportunity(module: &Module, func_name: &str) -> bool {
    let Some(fop) = module.block_ops(module.module_block()).find(|&o| {
        let d = module.op(o);
        d.sym_name.is_valid()
            && module.get_ident(d.sym_name) == func_name
            && d.regions.iter().any(|&r| !module.region(r).blocks.is_empty())
    }) else {
        return false;
    };
    crate::parser::ir::walk::ops_under(module, fop)
        .into_iter()
        .any(|o| {
            matches!(
                module.get_string(module.op(o).name),
                "scf.for" | "affine.for" | "dyn.call" | "dyn.slot_word"
            )
        })
}

/// Runs `devirtualize`, `niche-simd`, and `shaped-schedule` on a JIT-speculated module clone
/// after speculated `{noalias}` and `@fact` invariants have been attached.
pub fn run_speculated_opt_passes(ctx: &std::sync::Arc<Context>, module: &mut Module) {
    use dark_lang_diagnostics::consumer::StringConsumer;
    use crate::parser::{
        pass::{PassManager, PassRegistry, Pipeline},
        passes::register_standard,
    };
    let mut reg = PassRegistry::new();
    register_standard(&mut reg);
    if let Ok(pipeline) = Pipeline::parse("devirtualize, niche-simd, shaped-schedule", &reg) {
        let mut pm = PassManager::new();
        pm.set_pipeline(pipeline);
        let sink: std::sync::Arc<dyn dark_lang_diagnostics::consumer::Consumer> =
            StringConsumer::new();
        let codes = dark_lang_diagnostics::code_registry();
        let _ = pm.run(ctx, module, &sink, &codes);
    }
}

fn collect_blocks_under(module: &Module, op: OpId, out: &mut Vec<BlockId>) {
    for &reg in &module.op(op).regions {
        let ordered: Vec<BlockId> = if let Some(dom) = region_dom_tree(module, reg) {
            let mut seen: AHashSet<BlockId> = AHashSet::new();
            let mut v: Vec<BlockId> = dom.preorder().collect();
            for &b in &v {
                seen.insert(b);
            }
            for &b in &module.region(reg).blocks {
                if seen.insert(b) {
                    v.push(b);
                }
            }
            v
        } else {
            module.region(reg).blocks.to_vec()
        };
        for blk in ordered {
            out.push(blk);
            for child in module.block_ops(blk) {
                if !module.op(child).regions.is_empty() {
                    collect_blocks_under(module, child, out);
                }
            }
        }
    }
}

// ============================================================================
// Pass Definition
// ============================================================================

#[derive(Clone, Copy, Default)]
pub struct HlEGraphPass;

impl Pass for HlEGraphPass {
    fn name(&self) -> &'static str {
        "hl-egraph"
    }

    fn effect(&self) -> Effect {
        Effect::Mutates
    }

    fn fork(&self) -> Option<Box<dyn Pass>> {
        Some(Box::new(*self))
    }

    fn run(&mut self, cx: &mut PassCx<'_>, target: OpId) -> PassResult {
        let ctx = cx.ctx_shared();
        let mr = collect_module_rules(ctx, cx.module(), target);
        if mr.rules.is_empty() {
            return Ok(());
        }

        let funcs: Vec<(
            OpId,
            AHashMap<ValueId, (i64, i64)>,
            Vec<(ValueId, String, FactVal)>,
            Vec<BlockId>,
        )> = {
            let m = cx.module();
            let Some(&reg) = m.op(target).regions.first() else { return Ok(()) };
            let Some(&blk) = m.region(reg).blocks.first() else { return Ok(()) };
            m.block_ops(blk)
                .filter(|&o| m.get_string(m.op(o).name) == "func.func" && !m.op(o).regions.is_empty())
                .map(|f| {
                    let arg_ranges = collect_func_arg_ranges(ctx, m, f);
                    let seeded = collect_func_seeded_facts(ctx, m, f, &mr.facts);
                    let mut blocks = Vec::new();
                    collect_blocks_under(m, f, &mut blocks);
                    (f, arg_ranges, seeded, blocks)
                })
                .collect()
        };

        let mut ed = cx.edit()?;
        let mut total_rewrites = 0u64;
        for (f, arg_ranges, seeded, blocks) in funcs {
            for blk in blocks {
                total_rewrites += optimize_block(&mut ed, ctx, blk, &mr, &arg_ranges, &seeded);
            }
            // Strip any temporary `spec_facts` attr so downstream MLIR lowering never sees it.
            if ed.module().ops.contains(f) {
                ed.remove_attr(ctx, f, "spec_facts");
            }
        }
        drop(ed);
        cx.stat("hl_rewrites", total_rewrites);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;
    use dark_lang_diagnostics::consumer::{Consumer, StringConsumer};
    use crate::{
        parser::{
            ir::dumper::Writer,
            pass::{PassManager, PassRegistry, Pipeline},
            passes::register_standard,
        },
        testing::convert::run,
    };

    fn run_hl(src: &str) -> String {
        let mut c = run(src);
        assert!(!c.has_error, "source failed to convert:\n{}", c.diagnostics);
        let capture = StringConsumer::new();
        let consumer: Arc<dyn Consumer> = capture.clone();
        let codes = dark_lang_diagnostics::code_registry();
        let mut reg = PassRegistry::new();
        register_standard(&mut reg);
        let pipe = Pipeline::parse("hl-egraph, verify-structure, verify-types", &reg).unwrap();
        let mut pm = PassManager::new();
        pm.set_pipeline(pipe);
        pm.run(&c.ctx, &mut c.module, &consumer, &codes)
            .unwrap_or_else(|_| panic!("hl-egraph failed:\n{}", capture.take()));
        let mut out = String::new();
        Writer::new(&mut out).write_module(&c.ctx, &c.module).unwrap();
        out
    }

    #[test]
    fn hl_egraph_bidirectional_commutation_and_involution() {
        // `rev(map(rev(xs), f))` -> via `rev(map(xs, f)) <-> map(rev(xs), f)` + `rev(rev(xs)) -> xs`
        // automatically simplifies to `map(xs, f)` without a 3-op rule!
        let src = r#"
"rewrite.rule"() {name = "rev_inv", lhs = "(@rev (@rev ?xs))", rhs = "?xs"} : () -> ()
"rewrite.rule"() {name = "rev_map", dir = "<->", lhs = "(@rev (@map ?xs ?f))", rhs = "(@map (@rev ?xs) ?f)", guard = "(Pure ?f)"} : () -> ()
func.func @rev(%xs: i64) -> i64 attributes {pure} { func.return %xs : i64 }
func.func @map(%xs: i64, %f: i64) -> i64 attributes {pure} { func.return %xs : i64 }
func.func @main(%xs: i64, %f: i64) -> i64 {
  %a = func.call @rev(%xs) : (i64) -> i64
  %b = func.call @map(%a, %f) : (i64, i64) -> i64
  %c = func.call @rev(%b) : (i64) -> i64
  func.return %c : i64
}
"#;
        let out = run_hl(src);
        let main = &out[out.find("func.func @main").unwrap()..];
        assert!(main.contains("func.call @map(%xs, %f)"), "expected rev(map(rev(xs), f)) -> map(xs, f):\n{main}");
        assert!(!main.contains("func.call @rev"), "expected both rev calls eliminated:\n{main}");
    }

    #[test]
    fn hl_egraph_sorted_fact_lattice_upgrades_contains_to_binary_search() {
        // `contains(filter(sort(xs), p), k)` -> propagates `Sorted` through `filter`,
        // then upgrades `contains` (work = linear) -> `binary_search` (work = logN)!
        let src = r#"
"rewrite.fact"() {name = "Sorted", join = "or"} : () -> ()
"rewrite.rule"() {fact = "Sorted", lhs = "(@sort ?xs)", value = "true"} : () -> ()
"rewrite.rule"() {fact = "Sorted", lhs = "(@filter ?xs ?p)", value = "(Sorted ?xs)"} : () -> ()
"rewrite.rule"() {name = "sorted_sort", lhs = "(@sort ?xs)", rhs = "?xs", guard = "(Sorted ?xs)"} : () -> ()
"rewrite.rule"() {name = "sorted_contains", lhs = "(@contains ?xs ?k)", rhs = "(@binary_search ?xs ?k)", guard = "(Sorted ?xs)"} : () -> ()
func.func @sort(%xs: i64) -> i64 attributes {pure, cost = {work = "nlogn"}} { func.return %xs : i64 }
func.func @filter(%xs: i64, %p: i64) -> i64 attributes {pure, cost = {work = "linear"}} { func.return %xs : i64 }
func.func @contains(%xs: i64, %k: i64) -> i1 attributes {pure, cost = {work = "linear"}} { %t = arith.constant true
  func.return %t : i1 }
func.func @binary_search(%xs: i64, %k: i64) -> i1 attributes {pure, cost = {work = "logN"}} { %t = arith.constant true
  func.return %t : i1 }
func.func @main(%xs: i64, %p: i64, %k: i64) -> i1 {
  %s = func.call @sort(%xs) : (i64) -> i64
  %f = func.call @filter(%s, %p) : (i64, i64) -> i64
  %s2 = func.call @sort(%f) : (i64) -> i64
  %r = func.call @contains(%s2, %k) : (i64, i64) -> i1
  func.return %r : i1
}
"#;
        let out = run_hl(src);
        let main = &out[out.find("func.func @main").unwrap()..];
        assert!(main.contains("func.call @binary_search("), "expected contains -> binary_search:\n{main}");
        assert!(!main.contains("func.call @contains"), "contains should be replaced:\n{main}");
        assert_eq!(main.matches("func.call @sort(").count(), 1, "redundant second sort must be eliminated:\n{main}");
    }

    #[test]
    fn hl_egraph_unique_buffer_donation_respects_linearity() {
        // When `xs` has 1 use: `collect(map(xs, f))` -> `map_in_place(xs, f)` (alloc 1 -> 0).
        // When `xs` has 2 uses (also returned/used elsewhere): MUST keep `collect`!
        let src = r#"
"rewrite.rule"() {name = "vec_reuse", lhs = "(@collect (@map ?xs ?f))", rhs = "(@map_in_place ?xs ?f)", guard = "(Unique ?xs)"} : () -> ()
func.func @map(%xs: i64, %f: i64) -> i64 attributes {pure, cost = {alloc = 0, cycles = 5}} { func.return %xs : i64 }
func.func @collect(%xs: i64) -> i64 attributes {pure, cost = {alloc = 1, work = "linear", cycles = 20}} { func.return %xs : i64 }
func.func @map_in_place(%xs: i64, %f: i64) -> i64 attributes {pure, cost = {alloc = 0, work = "linear", cycles = 15}} { func.return %xs : i64 }
func.func @single_use(%xs: i64, %f: i64) -> i64 {
  %m = func.call @map(%xs, %f) : (i64, i64) -> i64
  %c = func.call @collect(%m) : (i64) -> i64
  func.return %c : i64
}
func.func @shared_use(%xs: i64, %f: i64) -> i64 {
  %m = func.call @map(%xs, %f) : (i64, i64) -> i64
  %c = func.call @collect(%m) : (i64) -> i64
  %s = arith.addi %c, %xs : i64
  func.return %s : i64
}
"#;
        let out = run_hl(src);
        let single_start = out.find("func.func @single_use").unwrap();
        let shared_start = out.find("func.func @shared_use").unwrap();
        let single = &out[single_start..shared_start];
        let shared = &out[shared_start..];
        assert!(single.contains("func.call @map_in_place(%xs, %f)"), "single_use must donate buffer:\n{single}");
        assert!(!single.contains("func.call @collect"), "{single}");
        assert!(shared.contains("func.call @collect("), "shared_use must NOT mutate shared xs:\n{shared}");
        assert!(!shared.contains("func.call @map_in_place"), "{shared}");
    }

    #[test]
    fn hl_egraph_multi_pattern_join_fuses_sin_and_cos_to_shared_sincos() {
        // `sin(x)` (14 cycles) + `cos(x)` (14 cycles) = 28 cycles ->
        // single shared `sincos(x)` (18 cycles) + two `struct.extract`s (1 + 1) = 20 cycles!
        let src = r#"
"rewrite.rule"() {
  name = "sincos_join",
  lhs = ["(@sin ?x)", "(@cos ?x)"],
  rhs = ["(struct.extract (@sincos ?x) 0)", "(struct.extract (@sincos ?x) 1)"]
} : () -> ()
func.func @sin(%x: f64) -> f64 attributes {pure, cost = {cycles = 14}} { func.return %x : f64 }
func.func @cos(%x: f64) -> f64 attributes {pure, cost = {cycles = 14}} { func.return %x : f64 }
func.func @sincos(%x: f64) -> struct<0: f64, 1: f64> attributes {pure, cost = {cycles = 18}} {
  %p = struct.make %x, %x : struct<0: f64, 1: f64>
  func.return %p : struct<0: f64, 1: f64>
}
func.func @main(%x: f64) -> f64 {
  %s = func.call @sin(%x) : (f64) -> f64
  %c = func.call @cos(%x) : (f64) -> f64
  %r = arith.addf %s, %c : f64
  func.return %r : f64
}
"#;
        let out = run_hl(src);
        let main = &out[out.find("func.func @main").unwrap()..];
        assert_eq!(main.matches("func.call @sincos(%x)").count(), 1, "expected single shared sincos call:\n{main}");
        assert!(!main.contains("func.call @sin(") && !main.contains("func.call @cos("), "{main}");
    }

    #[test]
    fn hl_egraph_range_guard_elides_abs_and_executes_on_vm() {
        use crate::vm::{Value, Vm};
        let src = r#"
"rewrite.rule"() {name = "abs_nonneg", lhs = "(@my_abs ?x)", rhs = "?x", guard = "(>= (Range.lo ?x) 0)"} : () -> ()
func.func @my_abs(%x: i64) -> i64 attributes {pure} {
  %z = arith.constant 0 : i64
  %neg = arith.subi %z, %x : i64
  %lt = arith.cmpi slt, %x, %z : i64
  %r = arith.select %lt, %neg, %x : i64
  func.return %r : i64
}
func.func @nonneg(%x: i64 {lo = 0, hi = 100}) -> i64 {
  %a = func.call @my_abs(%x) : (i64) -> i64
  func.return %a : i64
}
func.func @any(%x: i64) -> i64 {
  %a = func.call @my_abs(%x) : (i64) -> i64
  func.return %a : i64
}
"#;
        let out = run_hl(src);
        let nonneg_s = out.find("func.func @nonneg").unwrap();
        let any_s = out.find("func.func @any").unwrap();
        let nonneg = &out[nonneg_s..any_s];
        let any = &out[any_s..];
        assert!(!nonneg.contains("func.call @my_abs"), "nonneg must elide my_abs:\n{nonneg}");
        assert!(any.contains("func.call @my_abs"), "unbounded must keep my_abs:\n{any}");
        let vm = Vm::new();
        vm.add_source(&out).unwrap();
        assert_eq!(vm.call("nonneg", &[Value::Int(42)]).unwrap(), Value::Int(42));
        assert_eq!(vm.call("any", &[Value::Int(-7)]).unwrap(), Value::Int(7));
    }

    #[test]
    fn hl_egraph_infers_alloc_work_and_cycles_without_explicit_cost_attrs() {
        // ZERO `cost = {...}` attributes anywhere in this module!
        // 1. `linear_search` (scf.for -> work=linear) vs `bin_search` (scf.while with shrui -> work=logN)
        // 2. `alloc_copy` (memref.alloc -> allocs=1) vs `in_place` (0 allocs)
        // 3. `part_a` + `part_b` (two calls + duplicated math) vs shared `both_parts` (1 call + shared mul)
        let src = r#"
"rewrite.fact"() {name = "Sorted", join = "or"} : () -> ()
"rewrite.rule"() {fact = "Sorted", lhs = "(@sort ?xs)", value = "true"} : () -> ()
"rewrite.rule"() {name = "upgrade_search", lhs = "(@linear_search ?xs ?k)", rhs = "(@bin_search ?xs ?k)", guard = "(Sorted ?xs)"} : () -> ()
"rewrite.rule"() {name = "donate_buf", lhs = "(@alloc_copy ?xs)", rhs = "(@in_place ?xs)", guard = "(Unique ?xs)"} : () -> ()
"rewrite.rule"() {
  name = "fuse_parts",
  lhs = ["(@part_a ?x)", "(@part_b ?x)"],
  rhs = ["(struct.extract (@both_parts ?x) 0)", "(struct.extract (@both_parts ?x) 1)"]
} : () -> ()

func.func @sort(%xs: i64) -> i64 {
  func.return %xs : i64
}
func.func @linear_search(%xs: i64, %k: i64) -> i64 {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c8 = arith.constant 8 : index
  %r = scf.for %i = %c0 to %c8 step %c1 iter_args(%acc = %xs) -> (i64) {
    %n = arith.addi %acc, %k : i64
    scf.yield %n : i64
  }
  func.return %r : i64
}
func.func @bin_search(%xs: i64, %k: i64) -> i64 {
  %c0 = arith.constant 0 : i64
  %c1 = arith.constant 1 : i64
  %r = scf.while (%n = %xs) : (i64) -> (i64) {
    %cond = arith.cmpi sgt, %n, %c0 : i64
    scf.condition(%cond) %n : i64
  } do {
  ^bb0(%cur: i64):
    %half = arith.shrui %cur, %c1 : i64
    %next = arith.addi %half, %k : i64
    scf.yield %next : i64
  }
  func.return %r : i64
}
func.func @alloc_copy(%xs: i64) -> i64 {
  %buf = memref.alloc() : memref<4xi64>
  memref.dealloc %buf : memref<4xi64>
  func.return %xs : i64
}
func.func @in_place(%xs: i64) -> i64 {
  %c1 = arith.constant 1 : i64
  %r = arith.addi %xs, %c1 : i64
  func.return %r : i64
}
func.func @part_a(%x: i64) -> i64 {
  %sq = arith.muli %x, %x : i64
  %c1 = arith.constant 1 : i64
  %r = arith.addi %sq, %c1 : i64
  func.return %r : i64
}
func.func @part_b(%x: i64) -> i64 {
  %sq = arith.muli %x, %x : i64
  %c2 = arith.constant 2 : i64
  %r = arith.addi %sq, %c2 : i64
  func.return %r : i64
}
func.func @both_parts(%x: i64) -> struct<0: i64, 1: i64> {
  %sq = arith.muli %x, %x : i64
  %c1 = arith.constant 1 : i64
  %c2 = arith.constant 2 : i64
  %a = arith.addi %sq, %c1 : i64
  %b = arith.addi %sq, %c2 : i64
  %p = struct.make %a, %b : struct<0: i64, 1: i64>
  func.return %p : struct<0: i64, 1: i64>
}
func.func @main(%xs: i64, %u: i64, %k: i64) -> i64 {
  %s = func.call @sort(%xs) : (i64) -> i64
  %found = func.call @linear_search(%s, %k) : (i64, i64) -> i64
  %donated = func.call @alloc_copy(%u) : (i64) -> i64
  %pa = func.call @part_a(%k) : (i64) -> i64
  %pb = func.call @part_b(%k) : (i64) -> i64
  %ab = arith.addi %pa, %pb : i64
  %t = arith.addi %found, %donated : i64
  %res = arith.addi %t, %ab : i64
  func.return %res : i64
}
"#;
        let out = run_hl(src);
        let main = &out[out.find("func.func @main").unwrap()..];
        assert!(main.contains("func.call @bin_search"), "expected inferred logN < linear upgrade:\n{main}");
        assert!(!main.contains("func.call @linear_search"), "{main}");
        assert!(main.contains("func.call @in_place"), "expected inferred alloc=0 < alloc=1 donation:\n{main}");
        assert!(!main.contains("func.call @alloc_copy"), "{main}");
        assert_eq!(main.matches("func.call @both_parts").count(), 1, "expected inferred cycles DAG fusion:\n{main}");
        assert!(!main.contains("func.call @part_a") && !main.contains("func.call @part_b"), "{main}");
    }

    #[test]
    fn hl_egraph_dominator_scoped_fact_and_algebraic_fusion_across_blocks() {
        let src = r#"
"rewrite.fact"() {name = "Sorted", join = "or"} : () -> ()
"rewrite.rule"() {fact = "Sorted", lhs = "(@sort ?xs)", value = "true"} : () -> ()
"rewrite.rule"() {name = "sorted_contains", lhs = "(@contains ?xs ?k)", rhs = "(@binary_search ?xs ?k)", guard = "(Sorted ?xs)"} : () -> ()
"rewrite.rule"() {name = "rev_inv", lhs = "(@rev (@rev ?xs))", rhs = "?xs"} : () -> ()
func.func @sort(%xs: i64) -> i64 attributes {pure, cost = {work = "nlogn"}} { func.return %xs : i64 }
func.func @rev(%xs: i64) -> i64 attributes {pure, cost = {work = "linear"}} { func.return %xs : i64 }
func.func @contains(%xs: i64, %k: i64) -> i64 attributes {pure, cost = {work = "linear"}} { func.return %k : i64 }
func.func @binary_search(%xs: i64, %k: i64) -> i64 attributes {pure, cost = {work = "logN"}} { func.return %k : i64 }

func.func @cross_block(%xs: i64, %k: i64, %flag: i1) -> i64 {
  %s = func.call @sort(%xs) : (i64) -> i64
  %r = func.call @rev(%xs) : (i64) -> i64
  cf.cond_br %flag, ^then, ^else
^then:
  %dup_s = func.call @sort(%xs) : (i64) -> i64
  %found = func.call @contains(%dup_s, %k) : (i64, i64) -> i64
  func.return %found : i64
^else:
  %orig = func.call @rev(%r) : (i64) -> i64
  func.return %orig : i64
}
"#;
        let out = run_hl(src);
        let f = &out[out.find("func.func @cross_block").unwrap()..];
        let then_s = f.find("^then:").unwrap();
        let else_s = f.find("^else:").unwrap();
        let then_part = &f[then_s..else_s];
        let else_part = &f[else_s..];

        assert!(then_part.contains("func.call @binary_search("), "Sorted fact from entry must flow into ^then:\n{f}");
        assert!(!then_part.contains("func.call @contains"), "contains must upgrade to binary_search:\n{f}");
        assert!(!then_part.contains("func.call @sort"), "duplicate sort in ^then must be GVN-eliminated:\n{f}");
        assert!(!else_part.contains("func.call @rev"), "rev(rev(%xs)) across entry->^else must fold to %xs:\n{f}");
        assert!(else_part.contains("func.return %xs"), "^else must return %xs directly:\n{f}");
    }

    #[test]
    fn hl_egraph_dominator_chain_branch_facts_and_assume_range() {
        let src = r#"
"rewrite.fact"() {name = "Sorted", join = "or"} : () -> ()
"rewrite.rule"() {name = "sorted_contains", lhs = "(@contains ?xs ?k)", rhs = "(@binary_search ?xs ?k)", guard = "(Sorted ?xs)"} : () -> ()
"rewrite.rule"() {name = "small_fast", lhs = "(@slow ?x)", rhs = "(@fast ?x)", guard = "(and (>= (Range.lo ?x) 0) (<= (Range.hi ?x) 10))"} : () -> ()
func.func @is_sorted(%xs: i64) -> i1 attributes {pure} { %t = arith.constant true
  func.return %t : i1 }
func.func @contains(%xs: i64, %k: i64) -> i64 attributes {pure, cost = {work = "linear"}} { func.return %k : i64 }
func.func @binary_search(%xs: i64, %k: i64) -> i64 attributes {pure, cost = {work = "logN"}} { func.return %k : i64 }
func.func @slow(%x: i64) -> i64 attributes {pure, cost = {cycles = 100}} { func.return %x : i64 }
func.func @fast(%x: i64) -> i64 attributes {pure, cost = {cycles = 2}} { func.return %x : i64 }

func.func @deep(%xs: i64, %k: i64, %n: i64) -> i64 {
  %ok = func.call @is_sorted(%xs) : (i64) -> i1
  %n_bounded = arith.assume_range %n {lo = 0 : i64, hi = 8 : i64} : i64
  cf.cond_br %ok, ^mid, ^bail
^mid:
  cf.br ^leaf
^leaf:
  %a = func.call @contains(%xs, %k) : (i64, i64) -> i64
  %b = func.call @slow(%n_bounded) : (i64) -> i64
  %s = arith.addi %a, %b : i64
  func.return %s : i64
^bail:
  func.return %k : i64
}
"#;
        let out = run_hl(src);
        let f = &out[out.find("func.func @deep").unwrap()..];
        let leaf_s = f.find("^leaf:").unwrap();
        let bail_s = f.find("^bail:").unwrap();
        let leaf = &f[leaf_s..bail_s];
        assert!(leaf.contains("func.call @binary_search"), "multi-hop dominator branch fact must reach ^leaf:\n{f}");
        assert!(leaf.contains("func.call @fast"), "dominating assume_range must reach ^leaf:\n{f}");
        assert!(!leaf.contains("func.call @slow") && !leaf.contains("func.call @contains"), "{f}");
    }

    #[test]
    fn hl_egraph_unique_respects_loop_boundary() {
        let src = r#"
"rewrite.rule"() {name = "vec_reuse", lhs = "(@collect (@map ?xs ?f))", rhs = "(@map_in_place ?xs ?f)", guard = "(Unique ?xs)"} : () -> ()
func.func @map(%xs: i64, %f: i64) -> i64 attributes {pure, cost = {alloc = 0, cycles = 5}} { func.return %xs : i64 }
func.func @collect(%xs: i64) -> i64 attributes {pure, cost = {alloc = 1, work = "linear", cycles = 20}} { func.return %xs : i64 }
func.func @map_in_place(%xs: i64, %f: i64) -> i64 attributes {pure, cost = {alloc = 0, work = "linear", cycles = 15}} { func.return %xs : i64 }

func.func @in_loop(%xs: i64, %f: i64, %n: index) -> i64 {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %init = arith.constant 0 : i64
  %r = scf.for %i = %c0 to %n step %c1 iter_args(%acc = %init) -> (i64) {
    %m = func.call @map(%xs, %f) : (i64, i64) -> i64
    %c = func.call @collect(%m) : (i64) -> i64
    %next = arith.addi %acc, %c : i64
    scf.yield %next : i64
  }
  func.return %r : i64
}
"#;
        let out = run_hl(src);
        let f = &out[out.find("func.func @in_loop").unwrap()..];
        assert!(
            !f.contains("func.call @map_in_place"),
            "must NOT claim Unique(%xs) inside scf.for when %xs is defined outside the loop:\n{f}"
        );
        assert!(f.contains("func.call @collect"), "{f}");
    }
}
