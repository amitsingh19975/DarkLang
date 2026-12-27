//! A global handed by reference to a function that also reaches it by name.
//!
//! A `{borrow}`, `{mut}` or `{out}` parameter is `noalias` to the backend (`strip-ownership`): while the call runs, what it points at is
//! reached through it alone. A caller cannot see into a callee's use of a global, so this follows the calls: a function reaches what it
//! names, what the functions it calls reach, what a call of a function value or through `Dyn` can reach (by signature or trait),
//! and, where it calls one with no body, what every function whose address is taken reaches, but those marked `closure_abi`
//! (they take an environment, so only Dark calls them). A `{borrow}` parameter is only read, so only a write by name breaks
//! its promise.
//!
//! A callee that does reach the global is still accepted where the bytes it reaches by name are provably not the ones it is handed
//! ([`Ranges`]: constant fields and indices, followed through calls). `strip-ownership` then promises nothing of that parameter
//! ([`shared_params`]): the callee does reach the global through another pointer, and a value read whole covers more than is used.

use std::cell::OnceCell;

use ahash::{AHashMap, AHashSet};

use dark_lang_diagnostics::errors::diganostic_error::GlobalAliased;

use crate::parser::{
    analysis::SymbolTableInfo,
    ir::{
        attr::AttrValue,
        context::Context,
        ids::{OpId, TypeId, ValueId},
        layout::{field_offsets, layout_of},
        module::Module,
        types::Type,
        value::ValueDef,
        walk::ops_under,
    },
    pass::PassLoc,
    report as rep,
};

use super::super::region_tree::Targets;
use super::super::threads::Threads;
use super::modes::{Mode, Sig};

/// What one function does with globals, and what it calls.
#[derive(Default)]
struct Facts {
    /// The globals it names, and whether it may write each (a use other than reading through the address).
    globals: AHashMap<OpId, bool>,
    callees: Vec<OpId>,
    /// It calls a C function value, resumes a coroutine, or calls a function whose body is elsewhere.
    unknown: bool,
}

struct Globals<'a> {
    module: &'a Module,
    ctx: &'a Context,
    symbols: &'a SymbolTableInfo,
    facts: AHashMap<OpId, Facts>,
    address_taken: Option<Vec<OpId>>,
    /// What a call of a function value or through `Dyn` reaches, built when first asked.
    threads: &'a OnceCell<Threads<'a>>,
    targets: OnceCell<Targets<'a, 'a>>,
}

impl<'a> Globals<'a> {
    fn new(module: &'a Module, ctx: &'a Context, symbols: &'a SymbolTableInfo, threads: &'a OnceCell<Threads<'a>>) -> Self {
        Self { module, ctx, symbols, facts: AHashMap::new(), address_taken: None, threads, targets: OnceCell::new() }
    }

    /// The functions a call of a function value or through `Dyn` can reach, by its signature or trait; `None`: any of
    /// those whose address is taken (a C function value, a resumed coroutine).
    fn indirect_targets(&self, function: OpId, op: OpId) -> Option<Vec<OpId>> {
        if !matches!(self.name(op), "func.call_indirect" | "dyn.call") {
            return None;
        }
        let threads = self.threads.get_or_init(|| Threads::new(self.module, self.ctx));
        if threads.says(function, "resumes") {
            return None;
        }
        Some(self.targets.get_or_init(|| Targets::new(self.module, self.ctx, threads)).of(op).0)
    }

    fn name(&self, op: OpId) -> &str {
        self.module.get_string(self.module.op(op).name)
    }

    /// A global that can be written: a constant one is what it is, whoever reaches it.
    fn is_global(&self, op: OpId) -> bool {
        matches!(self.name(op), "llvm.mlir.global" | "memref.global")
            && !matches!(self.ctx.get_attr(self.module.op(op).attrs), Some(AttrValue::Dict(entries, _))
                if entries.iter().any(|(k, _)| self.module.get_string(*k) == "constant"))
    }

    /// The symbols the attributes of `op` name, with the key each is under.
    fn references(&self, op: OpId) -> Vec<(bool, OpId)> {
        fn walk(g: &Globals<'_>, op: OpId, value: &AttrValue, callee: bool, out: &mut Vec<(bool, OpId)>) {
            match value {
                AttrValue::SymbolRef(path, _) => {
                    if let Some(target) = g.symbols.resolve_from(g.module, op, path) {
                        out.push((callee, target));
                    }
                }
                AttrValue::List(items, _) => items.iter().for_each(|v| walk(g, op, v, false, out)),
                AttrValue::Dict(entries, _) => {
                    for (_, id) in entries {
                        if let Some(v) = g.ctx.get_attr(*id) {
                            walk(g, op, v, false, out);
                        }
                    }
                }
                _ => {}
            }
        }
        let mut out = Vec::new();
        if let Some(AttrValue::Dict(entries, _)) = self.ctx.get_attr(self.module.op(op).attrs) {
            for (key, id) in entries {
                // (every call that names its function says so here)
                let callee = self.module.get_string(*key) == "callee";
                if let Some(v) = self.ctx.get_attr(*id) {
                    walk(self, op, v, callee, &mut out);
                }
            }
        }
        out
    }

    /// Whether the address `value` is used only to read what is there.
    fn only_read(&self, value: ValueId, users: &AHashMap<ValueId, Vec<OpId>>, seen: &mut AHashSet<ValueId>) -> bool {
        if !seen.insert(value) {
            return true;
        }
        users.get(&value).is_none_or(|ops| {
            ops.iter().all(|&op| match self.name(op) {
                "llvm.load" | "memref.load" => true,
                "llvm.getelementptr" | "memref.subview" | "memref.cast" | "memref.reinterpret_cast" => {
                    self.module.op(op).results.iter().all(|&(r, _)| self.only_read(r, users, seen))
                }
                _ => false,
            })
        })
    }

    fn facts(&mut self, function: OpId) -> &Facts {
        if !self.facts.contains_key(&function) {
            let mut facts = Facts { unknown: self.module.op(function).regions.is_empty(), ..Facts::default() };
            let body = ops_under(self.module, function);
            let mut users: AHashMap<ValueId, Vec<OpId>> = AHashMap::new();
            for &op in &body {
                let data = self.module.op(op);
                for used in data.operands.iter().chain(data.successors.iter().flat_map(|s| s.args.iter())) {
                    users.entry(used.value).or_default().push(op);
                }
            }
            for &op in &body {
                let references = self.references(op);
                let name = self.name(op);
                if matches!(name, "func.call_indirect" | "dyn.call") {
                    match self.indirect_targets(function, op) {
                        Some(targets) => facts.callees.extend(targets),
                        None => facts.unknown = true,
                    }
                } else if name == "llvm.call" && !references.iter().any(|r| r.0) {
                    facts.unknown = true;
                }
                for (callee, target) in references {
                    if callee {
                        facts.callees.push(target);
                    } else if self.is_global(target) {
                        let results = &self.module.op(op).results;
                        let written = !results.iter().all(|&(r, _)| self.only_read(r, &users, &mut AHashSet::new()));
                        *facts.globals.entry(target).or_default() |= written;
                    }
                }
            }
            self.facts.insert(function, facts);
        }
        &self.facts[&function]
    }

    fn address_taken(&mut self, root: OpId) -> &[OpId] {
        if self.address_taken.is_none() {
            let mut taken = AHashSet::new();
            for op in ops_under(self.module, root) {
                for (callee, target) in self.references(op) {
                    if !callee && self.name(target) == "func.func" {
                        taken.insert(target);
                    }
                }
            }
            self.address_taken = Some(taken.into_iter().collect());
        }
        self.address_taken.as_deref().unwrap_or_default()
    }

    fn takes_environment(&self, function: OpId) -> bool {
        matches!(self.ctx.get_attr(self.module.op(function).attrs), Some(AttrValue::Dict(entries, _))
            if entries.iter().any(|(k, _)| self.module.get_string(*k) == "closure_abi"))
    }

    /// Whether a call that can run `targets` (`None`: any function whose address is taken) reaches `global` by name; only
    /// a write counts when `writes_only`.
    fn reaches(&mut self, root: OpId, targets: Option<Vec<OpId>>, global: OpId, writes_only: bool) -> bool {
        let mut seen = AHashSet::new();
        let mut work: Vec<OpId> = Vec::new();
        let mut unknown_done = false;
        match targets {
            Some(targets) => work = targets,
            None => {
                unknown_done = true;
                work.extend_from_slice(self.address_taken(root));
            }
        }
        while let Some(f) = work.pop() {
            if !seen.insert(f) {
                continue;
            }
            let facts = self.facts(f);
            if facts.globals.get(&global).is_some_and(|&written| written || !writes_only) {
                return true;
            }
            work.extend_from_slice(&facts.callees);
            if facts.unknown && !unknown_done {
                unknown_done = true;
                let taken = self.address_taken(root).to_vec();
                work.extend(taken.into_iter().filter(|&f| !self.takes_environment(f)));
            }
        }
        false
    }

    /// The globals `value` may point into.
    fn roots(&mut self, value: ValueId, stored: &AHashMap<ValueId, Vec<ValueId>>, seen: &mut AHashSet<ValueId>, out: &mut Vec<OpId>) {
        if !seen.insert(value) {
            return;
        }
        let ValueDef::OpResult { op } = self.module.value(value).def else { return };
        let operands: Vec<ValueId> = self.module.op(op).operands.iter().map(|u| u.value).collect();
        match self.name(op) {
            "llvm.mlir.addressof" | "memref.get_global" => {
                out.extend(self.references(op).into_iter().map(|r| r.1).filter(|&t| self.is_global(t)));
            }
            // what is read is a pointer into the same global only if it is a pointer: an element of a list it holds, or a local's alias
            "llvm.load" | "memref.load" => {
                let ty = self.ctx.get_type(self.module.value(value).ty.base());
                if matches!(ty, Some(Type::Ptr | Type::Memref { .. })) {
                    if let Some(&address) = operands.first() {
                        for &v in stored.get(&address).into_iter().flatten() {
                            self.roots(v, stored, seen, out);
                        }
                        self.roots(address, stored, seen, out);
                    }
                }
            }
            _ => {
                let mut from = operands;
                // what a region gives back (`scf.if`, `scf.execute_region`)
                for &region in &self.module.op(op).regions {
                    for &block in &self.module.region(region).blocks {
                        let last = self.module.block(block).tail;
                        if last.is_valid() && matches!(self.name(last), "scf.yield" | "cf.yield") {
                            from.extend(self.module.op(last).operands.iter().map(|u| u.value));
                        }
                    }
                }
                for v in from {
                    self.roots(v, stored, seen, out);
                }
            }
        }
    }
}

/// The arguments of the calls in `function` that may point into a global: the call, the callee where it is named, which parameter,
/// the argument, and the globals.
fn global_arguments(g: &mut Globals<'_>, function: OpId) -> Vec<(OpId, Option<OpId>, usize, ValueId, Vec<OpId>)> {
    let module = g.module;
    let body = ops_under(module, function);
    let mut out = Vec::new();
    if !body.iter().any(|&op| matches!(g.name(op), "llvm.mlir.addressof" | "memref.get_global")) {
        return out;
    }
    // what each local slot has had stored in it
    let mut stored: AHashMap<ValueId, Vec<ValueId>> = AHashMap::new();
    for &op in &body {
        if matches!(g.name(op), "llvm.store" | "memref.store")
            && let [value, address, ..] = &module.op(op).operands[..]
        {
            stored.entry(address.value).or_default().push(value.value);
        }
    }
    for &call in &body {
        let named = g.references(call).into_iter().find(|r| r.0).map(|r| r.1);
        let (callee, first) = match (named, g.name(call)) {
            (Some(f), _) => (Some(f), 0),
            // (the function value is the first operand)
            (None, "func.call_indirect" | "llvm.call") => (None, 1),
            (None, "dyn.call") => (None, 0),
            _ => continue,
        };
        for (i, operand) in module.op(call).operands.iter().skip(first).enumerate() {
            let mut globals = Vec::new();
            g.roots(operand.value, &stored, &mut AHashSet::new(), &mut globals);
            if !globals.is_empty() {
                out.push((call, callee, i, operand.value, globals));
            }
        }
    }
    out
}

/// The parameters that are handed a global the function also reaches by name: nothing is to be promised of them.
pub(super) fn shared_params(module: &Module, ctx: &Context, symbols: &SymbolTableInfo, root: OpId) -> AHashSet<(OpId, usize)> {
    let threads = OnceCell::new();
    let mut g = Globals::new(module, ctx, symbols, &threads);
    let mut out = AHashSet::new();
    for function in ops_under(module, root) {
        if g.name(function) != "func.func" {
            continue;
        }
        for (_, callee, i, _, globals) in global_arguments(&mut g, function) {
            if let Some(callee) = callee
                && globals.iter().any(|&global| g.reaches(root, Some(vec![callee]), global, false))
            {
                out.insert((callee, i));
            }
        }
    }
    // a parameter handed on is the same pointer in the next function
    let mut work: Vec<(OpId, usize)> = out.iter().copied().collect();
    while let Some((function, i)) = work.pop() {
        let Some(param) = entry_params(module, function).and_then(|p| p.get(i).copied()) else { continue };
        let body = ops_under(module, function);
        let mut derived: AHashSet<ValueId> = std::iter::once(param).collect();
        for &op in &body {
            let data = module.op(op);
            if !data.operands.iter().any(|u| derived.contains(&u.value)) {
                continue;
            }
            match g.references(op).into_iter().find(|r| r.0) {
                Some((_, callee)) => {
                    for (j, operand) in data.operands.iter().enumerate() {
                        if derived.contains(&operand.value) && out.insert((callee, j)) {
                            work.push((callee, j));
                        }
                    }
                }
                None => {}
            }
            derived.extend(data.results.iter().map(|&(r, _)| r));
        }
    }
    out
}

fn entry_params(module: &Module, function: OpId) -> Option<&[ValueId]> {
    let &region = module.op(function).regions.first()?;
    let &entry = module.region(region).blocks.first()?;
    Some(&module.block(entry).args)
}

/// What is known of a value while following the bytes of one global.
#[derive(Clone, PartialEq)]
enum Abs {
    Unknown,
    Int(u64),
    List(Vec<Abs>),
    /// Into the global followed, `at` bytes from its start (`None`: not known where).
    Global(Option<u64>),
    /// Into the stack slot the `alloca` made.
    Slot(ValueId, Option<u64>),
    /// The global's bytes `from..from + len`, loaded as a value and not yet looked at.
    Bytes(u64, u64),
}

impl Abs {
    fn matters(&self, slots: &AHashMap<ValueId, Abs>) -> bool {
        match self {
            Abs::Global(_) | Abs::Bytes(..) => true,
            Abs::Slot(slot, _) => slots.contains_key(slot),
            Abs::List(items) => items.iter().any(|a| a.matters(slots)),
            _ => false,
        }
    }
}

/// The bytes of one global that a call reaches by name. Each step gives up (`None`) on what it does not follow, so what is returned is
/// all of them.
struct Ranges<'g, 'a> {
    g: &'g mut Globals<'a>,
    root: OpId,
    global: OpId,
    /// `from..to`, and whether it is written.
    reached: Vec<(u64, u64, bool)>,
    /// The value of the global each stack slot holds.
    slots: AHashMap<ValueId, Abs>,
    depth: u32,
}

impl Ranges<'_, '_> {
    fn size(&self, ty: TypeId) -> Option<u64> {
        layout_of(self.g.module, self.g.ctx, ty).map(|l| l.size)
    }

    fn value_type(&self, v: ValueId) -> TypeId {
        self.g.module.value(v).ty.base()
    }

    /// `value` is looked at: if it is a part of the global, those bytes are read.
    fn read(&mut self, value: &Abs) {
        match value {
            Abs::Bytes(from, len) => self.reached.push((*from, from + len, false)),
            Abs::Slot(slot, _) => {
                if let Some(held) = self.slots.get(slot).cloned() {
                    self.read(&held);
                }
            }
            Abs::List(items) => items.iter().for_each(|i| self.read(i)),
            _ => {}
        }
    }

    fn attr(&self, op: OpId, key: &str) -> Option<&AttrValue> {
        let AttrValue::Dict(entries, _) = self.g.ctx.get_attr(self.g.module.op(op).attrs)? else { return None };
        let (_, id) = entries.iter().find(|(k, _)| self.g.module.get_string(*k) == key)?;
        self.g.ctx.get_attr(*id)
    }

    fn integer(&self, value: &AttrValue) -> Option<i64> {
        match value {
            AttrValue::Int(id, _) => self.g.module.get_int(*id).and_then(|n| i64::try_from(n).ok()),
            AttrValue::Typed { value, .. } => self.integer(self.g.ctx.get_attr(*value)?),
            _ => None,
        }
    }

    /// The byte offset of the field `op` names (`struct.extract`, `array.extract`) in a value of type `ty`, and the field's size.
    fn field(&self, op: OpId, ty: TypeId) -> Option<(u64, u64)> {
        let Some(AttrValue::Str(name, _)) = self.attr(op, "field") else { return None };
        match self.g.ctx.get_type(ty)? {
            Type::Array { elem, .. } => {
                let size = self.size(*elem)?;
                Some((self.g.module.get_string(*name).parse::<u64>().ok()? * size, size))
            }
            Type::Struct { fields, .. } => {
                let at = fields.iter().position(|f| f.name == *name)?;
                Some((*field_offsets(self.g.module, self.g.ctx, ty)?.get(at)?, self.size(fields[at].ty)?))
            }
            _ => None,
        }
    }

    /// The offset a `getelementptr` of one index adds, when it is known.
    fn step(&self, op: OpId, index: Option<&Abs>) -> Option<u64> {
        let elem = match self.attr(op, "elem_type")? {
            AttrValue::Type(ty, _) => ty.base(),
            _ => return None,
        };
        let (AttrValue::List(values, _) | AttrValue::DenseArray { values, .. }) = self.attr(op, "rawConstantIndices")? else { return None };
        let [only] = &values[..] else { return None };
        let at = match self.integer(only)? {
            // (the index is an operand)
            k if k == i64::from(i32::MIN) => match index? {
                Abs::Int(k) => *k,
                _ => return None,
            },
            k => u64::try_from(k).ok()?,
        };
        at.checked_mul(self.size(elem)?)
    }

    /// Follows `function` with `args`: notes what it reaches, and returns what it gives back.
    fn run(&mut self, function: OpId, args: &[Abs]) -> Option<Abs> {
        let module = self.g.module;
        let params = entry_params(module, function)?.to_vec();
        if self.depth > 16 || params.len() != args.len() {
            return None;
        }
        let mut env: AHashMap<ValueId, Abs> = params.into_iter().zip(args.iter().cloned()).collect();
        let mut returned: Option<Abs> = None;
        self.depth += 1;
        for op in ops_under(module, function) {
            let data = module.op(op);
            let inputs: Vec<Abs> = data.operands.iter().map(|u| env.get(&u.value).cloned().unwrap_or(Abs::Unknown)).collect();
            // what a branch hands a block is not followed
            for used in data.successors.iter().flat_map(|s| s.args.iter()) {
                if env.get(&used.value).is_some_and(|a| a.matters(&self.slots)) {
                    return None;
                }
            }
            let result = data.results.first().map(|&(r, _)| r);
            let matters = inputs.iter().any(|a| a.matters(&self.slots));
            let out = match self.g.name(op) {
                "arith.constant" => self.attr(op, "value").and_then(|v| self.integer(v)).and_then(|v| u64::try_from(v).ok()).map_or(Abs::Unknown, Abs::Int),
                "arith.index_cast" | "arith.index_castui" | "arith.extui" => inputs.first().cloned().unwrap_or(Abs::Unknown),
                "array.make" => Abs::List(inputs),
                "llvm.alloca" => Abs::Slot(result?, Some(0)),
                "llvm.mlir.addressof" | "memref.get_global" => {
                    if self.g.references(op).iter().any(|&(_, t)| t == self.global) { Abs::Global(Some(0)) } else { Abs::Unknown }
                }
                "llvm.getelementptr" => {
                    let add = self.step(op, inputs.get(1));
                    match inputs.first() {
                        Some(Abs::Global(at)) => Abs::Global(at.and_then(|a| a.checked_add(add?))),
                        Some(Abs::Slot(slot, at)) => Abs::Slot(*slot, at.and_then(|a| a.checked_add(add?))),
                        _ if matters => return None,
                        _ => Abs::Unknown,
                    }
                }
                "llvm.load" => {
                    let ty = self.value_type(result?);
                    let aggregate = matches!(self.g.ctx.get_type(ty), Some(Type::Struct { .. } | Type::Array { .. }));
                    let loaded = match inputs.first()? {
                        Abs::Global(at) => Some(Abs::Bytes((*at)?, self.size(ty)?)),
                        Abs::Slot(slot, at) => match self.slots.get(slot) {
                            Some(Abs::Bytes(from, _)) => Some(Abs::Bytes(from + (*at)?, self.size(ty)?)),
                            Some(_) => return None,
                            None => None,
                        },
                        _ if matters => return None,
                        _ => None,
                    };
                    match loaded {
                        Some(part) if aggregate => part,
                        Some(part) => {
                            self.read(&part);
                            Abs::Unknown
                        }
                        None => Abs::Unknown,
                    }
                }
                "llvm.store" => {
                    let [value, address] = &inputs[..] else { return None };
                    match address {
                        Abs::Global(at) => {
                            self.read(value);
                            let size = self.size(self.value_type(data.operands[0].value))?;
                            self.reached.push(((*at)?, (*at)? + size, true));
                        }
                        // (a value of the global kept in a local, whole)
                        Abs::Slot(slot, Some(0)) if matches!(value, Abs::Bytes(..)) => {
                            self.slots.insert(*slot, value.clone());
                        }
                        Abs::Slot(slot, _) if !self.slots.contains_key(slot) && !value.matters(&self.slots) => {}
                        _ if matters => return None,
                        _ => {}
                    }
                    Abs::Unknown
                }
                "struct.extract" | "array.extract" => {
                    let from = data.operands.first()?.value;
                    match inputs.first()? {
                        Abs::Bytes(at, _) => {
                            let (offset, size) = self.field(op, self.value_type(from))?;
                            let part = Abs::Bytes(at + offset, size);
                            let aggregate = matches!(self.g.ctx.get_type(self.value_type(result?)), Some(Type::Struct { .. } | Type::Array { .. }));
                            if aggregate {
                                part
                            } else {
                                self.read(&part);
                                Abs::Unknown
                            }
                        }
                        Abs::List(items) => match self.attr(op, "field") {
                            Some(AttrValue::Str(s, _)) => {
                                let at: usize = module.get_string(*s).parse().ok()?;
                                items.get(at).cloned().unwrap_or(Abs::Unknown)
                            }
                            _ => return None,
                        },
                        _ if matters => return None,
                        _ => Abs::Unknown,
                    }
                }
                "func.return" => {
                    let value = inputs.first().cloned().unwrap_or(Abs::Unknown);
                    match &returned {
                        Some(other) if *other != value && (value.matters(&self.slots) || other.matters(&self.slots)) => return None,
                        _ => returned = Some(value),
                    }
                    Abs::Unknown
                }
                name => {
                    let named = self.g.references(op).into_iter().find(|r| r.0).map(|r| r.1);
                    match named {
                        Some(callee) => {
                            let reaches = self.g.reaches(self.root, Some(vec![callee]), self.global, false);
                            if module.op(callee).regions.is_empty() {
                                if matters || reaches {
                                    return None;
                                }
                                Abs::Unknown
                            } else if matters || reaches {
                                self.run(callee, &inputs)?
                            } else {
                                Abs::Unknown
                            }
                        }
                        None => {
                            let indirect = matches!(name, "func.call_indirect" | "dyn.call" | "llvm.call");
                            if indirect {
                                let targets = self.g.indirect_targets(function, op);
                                if self.g.reaches(self.root, targets, self.global, false) {
                                    return None;
                                }
                            }
                            // anything else that is handed the global's address may do anything with it
                            if inputs.iter().any(|a| matches!(a, Abs::Global(_) | Abs::Slot(..)) && a.matters(&self.slots)) {
                                return None;
                            }
                            inputs.iter().for_each(|i| self.read(i));
                            Abs::Unknown
                        }
                    }
                }
            };
            if let Some(result) = result {
                env.insert(result, out);
            }
        }
        self.depth -= 1;
        Some(returned.unwrap_or(Abs::Unknown))
    }
}

impl Globals<'_> {
    /// Where in `global` the argument `value` points, following it back to the global's address.
    fn offset(&mut self, root: OpId, global: OpId, value: ValueId) -> Option<u64> {
        let ValueDef::OpResult { op } = self.module.value(value).def else { return None };
        let operands: Vec<ValueId> = self.module.op(op).operands.iter().map(|u| u.value).collect();
        if matches!(self.name(op), "llvm.mlir.addressof" | "memref.get_global") {
            return Some(0);
        }
        let mut ranges = Ranges { g: self, root, global, reached: Vec::new(), slots: AHashMap::new(), depth: 0 };
        let abs: Vec<Abs> = operands.iter().map(|&v| ranges.argument(v)).collect();
        match ranges.g.name(op) {
            "llvm.getelementptr" => {
                let add = ranges.step(op, abs.get(1))?;
                let Abs::Global(Some(at)) = abs.first()? else { return None };
                at.checked_add(add)
            }
            "func.call" => {
                let callee = ranges.g.references(op).into_iter().find(|r| r.0)?.1;
                match ranges.run(callee, &abs)? {
                    Abs::Global(at) => at,
                    _ => None,
                }
            }
            _ => None,
        }
    }

    /// Whether what `callee` reaches of `global` by name stays clear of the argument `value`, of `size` bytes.
    fn clear_of(&mut self, root: OpId, callee: OpId, global: OpId, value: ValueId, size: u64, writes_only: bool) -> bool {
        let Some(from) = self.offset(root, global, value) else { return false };
        let params = entry_params(self.module, callee).map(<[ValueId]>::len);
        let Some(params) = params else { return false };
        let mut ranges = Ranges { g: self, root, global, reached: Vec::new(), slots: AHashMap::new(), depth: 0 };
        // (the parameters are not followed: what is reached through them is what they are for)
        if ranges.run(callee, &vec![Abs::Unknown; params]).is_none() {
            return false;
        }
        ranges.reached.iter().all(|&(lo, hi, written)| (writes_only && !written) || hi <= from || lo >= from + size)
    }
}

impl Ranges<'_, '_> {
    /// What a value of the caller's is, as far as it is made of constants and the global's address.
    fn argument(&mut self, value: ValueId) -> Abs {
        let module = self.g.module;
        let ValueDef::OpResult { op } = module.value(value).def else { return Abs::Unknown };
        match self.g.name(op) {
            "arith.constant" => self.attr(op, "value").and_then(|v| self.integer(v)).and_then(|v| u64::try_from(v).ok()).map_or(Abs::Unknown, Abs::Int),
            "arith.index_cast" | "arith.index_castui" | "arith.extui" => {
                module.op(op).operands.first().map_or(Abs::Unknown, |u| self.argument(u.value))
            }
            "array.make" => Abs::List(module.op(op).operands.iter().map(|u| self.argument(u.value)).collect()),
            _ => {
                let (root, global) = (self.root, self.global);
                if self.g.references(op).iter().any(|&(_, t)| t == global) && self.g.name(op) != "func.call" {
                    return Abs::Global(Some(0));
                }
                match self.g.offset(root, global, value) {
                    Some(at) => Abs::Global(Some(at)),
                    None => Abs::Unknown,
                }
            }
        }
    }
}

/// Reports each call under `functions` that gives a global by reference to a function which reaches the same bytes by name.
pub(super) fn check(
    module: &Module,
    ctx: &Context,
    symbols: &SymbolTableInfo,
    sigs: &AHashMap<OpId, Sig>,
    root: OpId,
    functions: &[OpId],
    found: &mut Vec<rep::Report>,
) {
    let threads = OnceCell::new();
    let mut g = Globals::new(module, ctx, symbols, &threads);
    for &function in functions {
        let mut reported = AHashSet::new();
        for (call, callee, i, argument, globals) in global_arguments(&mut g, function) {
            // a function value's parameters are not known: taken as exclusive
            let mode = match callee {
                Some(f) => sigs.get(&f).and_then(|s| s.params.get(i).copied().flatten()),
                None => Some(Mode::Mut),
            };
            let writes_only = match mode {
                Some(Mode::Borrow) => true,
                Some(Mode::Mut | Mode::Out) => false,
                _ => continue,
            };
            let size = callee.and_then(|f| pointee_size(module, ctx, f, i));
            let clash = globals.iter().copied().find(|&global| {
                let targets = callee.map(|f| vec![f]).or_else(|| g.indirect_targets(function, call));
                g.reaches(root, targets, global, writes_only)
                    && !callee.zip(size).is_some_and(|(f, size)| globals.len() == 1 && g.clear_of(root, f, global, argument, size, writes_only))
            });
            if let Some(global) = clash
                && reported.insert(call)
            {
                // (`static$name$..`: what a front end calls the global `name`)
                let full = module.get_ident(module.op(global).sym_name);
                let name = full.strip_prefix("static$").and_then(|n| n.split('$').next()).unwrap_or(&full);
                found.push(rep::Report {
                    kind: rep::Kind::Raw(GlobalAliased::diag(name)),
                    primary: PassLoc::Op(call),
                    labels: Vec::new(),
                });
            }
        }
    }
}

/// How many bytes parameter `i` of `function` points at, as its `dereferenceable` says.
fn pointee_size(module: &Module, ctx: &Context, function: OpId, i: usize) -> Option<u64> {
    let m = crate::parser::rewrite::Matchers::new(module, ctx);
    let AttrValue::List(params, _) = m.attr(function, "arg_attrs")? else { return None };
    let AttrValue::Dict(entries, _) = params.get(i)? else { return None };
    let (_, id) = entries.iter().find(|(k, _)| module.get_string(*k) == "dereferenceable")?;
    let mut value = ctx.get_attr(*id)?;
    if let AttrValue::Typed { value: inner, .. } = value {
        value = ctx.get_attr(*inner)?;
    }
    let AttrValue::Int(id, _) = value else { return None };
    module.get_int(*id).and_then(|n| u64::try_from(n).ok())
}
