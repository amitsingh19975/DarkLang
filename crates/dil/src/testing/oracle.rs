//! A reference interpreter for the ownership rules.
//!
//! It runs a program on concrete values and watches its memory the way `verify-ownership` promises to
//! have watched it before the program ran: a buffer is allocated, owned by one value at a time, moved by
//! the ops that move it, freed once, and lent as views that live until their last use. Nothing here is
//! a dataflow analysis; it follows one execution at a time and reports what that execution did wrong.
//! The checker is conservative over every path, so it must reject any program for which an execution
//! of this interpreter finds a violation. That is what the fuzz tests in `ownership_fuzz` hold it to.
//!
//! What it interprets is a subset: integers, `memref<?xi32>` buffers, structs of buffers, `memref` slots
//! that hold a buffer, calls (defined or declared, with their modes), `scf.for`, `cf` branches, and the
//! struct ops. A *violation* is one of:
//!
//! * `UseAfterMove`, `UseAfterFree`, `DoubleFree`, `FreeNonOwner`: a value used after it was given away
//!   or freed, a buffer freed twice, or freed through a view or a borrow;
//! * `WriteThroughBorrow`: a write through a view that was lent read only;
//! * `OverwriteOwned`, `EmptyLoad`: a slot's buffer lost by a store, or loaded from a slot with none;
//! * `Leak`: a buffer still allocated when the program ends;
//! * `Conflict`: an access to memory while a view of it that forbids the access is still to be used.
//!
//! Conflicts are judged after the run from the trace: a view lives from the op that made it to the last
//! op that used it, or anything holding it, or anything made from it.

use ahash::{AHashMap, AHashSet};

use crate::parser::{
    ir::{
        attr::AttrValue,
        context::Context,
        ids::{BlockId, OpId, TypeId, ValueId},
        module::Module,
        types::Type,
    },
    rewrite::Matchers,
};

/// What went wrong in one execution.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Violation {
    pub kind: &'static str,
    pub at: usize,
    pub detail: String,
}

#[derive(Clone, Debug)]
struct Buf {
    alloc: usize,
    owner: bool,
    /// For a view: which one.
    view: Option<usize>,
}

#[derive(Clone, Debug)]
enum V {
    Int(i64),
    Buf(Buf),
    Struct(Vec<V>),
    Moved(&'static str),
}

struct View {
    alloc: usize,
    exclusive: bool,
    parent: Option<usize>,
    born: usize,
    /// The cells of the buffer it covers; none is all of them.
    cells: Option<Vec<usize>>,
    /// Made by `memref.subview`: exclusive if it, or what was made from it, is written through.
    inferred: bool,
}

struct Alloc {
    live: bool,
    leaked: bool,
    data: Vec<i64>,
    /// For memory that holds a buffer: what it holds.
    slots: Vec<Option<Box<V>>>,
    is_slot: bool,
}

struct Access {
    t: usize,
    alloc: usize,
    exclusive: bool,
    via: Option<usize>,
    /// Views the access is allowed to meet, as long as they are not used after it: a call that names the
    /// region it works on, and the arguments that hold views of it.
    exempt: Vec<usize>,
    /// The cells it uses; none is all of them.
    cells: Option<Vec<usize>>,
    /// The view this access made, if it made one: it is exclusive if that view turns out to be written.
    derives: Option<usize>,
}

/// Why execution stopped before the end.
enum Stop {
    Violation,
    Done,
}

enum Exit {
    Return(Vec<V>),
    Yield(Vec<V>),
    /// An `scf.condition`: whether to go on, and what it forwards.
    Cond(bool, Vec<V>),
}

struct Machine<'a> {
    module: &'a Module,
    ctx: &'a Context,
    m: Matchers<'a>,
    allocs: Vec<Alloc>,
    views: Vec<View>,
    accesses: Vec<Access>,
    /// `(time, views)`: an operand that holds, or is made from, these views was used.
    /// Each use of a value: when, every view it reaches (the view and what it was made from), and the views it is of
    /// itself (the ones nothing else reached is made from).
    uses: Vec<(usize, Vec<usize>, Vec<usize>)>,
    violations: Vec<Violation>,
    t: usize,
    depth: usize,
    steps: usize,
    /// When set, a branch goes the way this stream says each time it is run, whatever its condition is.
    stream: Option<u64>,
    branches: u64,
    /// Running an op marked `{unchecked}`: it is trusted, so nothing it does is held against it or recorded.
    trust: bool,
    /// An op marked `{unchecked}` has run: what goes wrong after may be what it was trusted with.
    trusted_ran: bool,
    /// A trusted op went wrong and ended the run: nothing after it was watched.
    inconclusive: bool,
}

type Env = AHashMap<ValueId, V>;

impl<'a> Machine<'a> {
    fn new(module: &'a Module, ctx: &'a Context) -> Self {
        Machine {
            module,
            ctx,
            m: Matchers::new(module, ctx),
            allocs: Vec::new(),
            views: Vec::new(),
            accesses: Vec::new(),
            uses: Vec::new(),
            violations: Vec::new(),
            t: 0,
            depth: 0,
            steps: 0,
            stream: None,
            branches: 0,
            trust: false,
            trusted_ran: false,
            inconclusive: false,
        }
    }

    fn fail(&mut self, kind: &'static str, detail: impl Into<String>) -> Stop {
        // a trusted op that goes wrong ends the watching: it said it knew better
        if self.trust {
            self.inconclusive = true;
            return Stop::Done;
        }
        self.violations.push(Violation {
            kind,
            at: self.t,
            detail: detail.into(),
        });
        Stop::Violation
    }

    // ---- what the program says about itself

    fn name(&self, op: OpId) -> &'static str {
        self.module.get_string(self.module.op(op).name)
    }

    /// The modes in the `key` list (`arg_attrs`, `res_attrs`) of a function, one set of names for each entry.
    fn modes(&self, f: OpId, key: &str) -> Vec<Vec<String>> {
        let Some(AttrValue::List(items, _)) = self.m.attr(f, key) else {
            return Vec::new();
        };
        items
            .iter()
            .map(|i| match i {
                AttrValue::Dict(entries, _) => entries
                    .iter()
                    .map(|(k, _)| self.module.get_string(*k).to_owned())
                    .collect(),
                _ => Vec::new(),
            })
            .collect()
    }

    /// What the dictionary of parameter `i` of `f` says under `key` (`region = "a"`, `holds = ["a"]`).
    fn param_names(&self, f: OpId, i: usize, key: &str) -> Vec<String> {
        let Some(AttrValue::List(items, _)) = self.m.attr(f, "arg_attrs") else {
            return Vec::new();
        };
        let Some(AttrValue::Dict(entries, _)) = items.get(i) else {
            return Vec::new();
        };
        self.dict_names(entries, key)
    }

    /// `holds` of parameter `i`: the regions for the whole, and the regions of each field (`holds = {a = ["x"]}`).
    fn holds_of(&self, f: OpId, i: usize) -> (Vec<String>, Vec<(String, Vec<String>)>) {
        let Some(AttrValue::List(items, _)) = self.m.attr(f, "arg_attrs") else {
            return (Vec::new(), Vec::new());
        };
        let Some(AttrValue::Dict(entries, _)) = items.get(i) else {
            return (Vec::new(), Vec::new());
        };
        let name = |a: &AttrValue| match a {
            AttrValue::Str(s, _) => Some(self.module.get_string(*s).to_owned()),
            _ => None,
        };
        let mut whole = Vec::new();
        let mut fields = Vec::new();
        for (k, v) in entries
            .iter()
            .filter(|(k, _)| self.module.get_string(*k) == "holds")
        {
            let _ = k;
            match self.ctx.get_attr(*v) {
                Some(AttrValue::List(items, _)) => whole.extend(items.iter().filter_map(name)),
                Some(single @ AttrValue::Str(..)) => whole.extend(name(single)),
                Some(AttrValue::Dict(map, _)) => {
                    for (field, regions) in map {
                        let names = match self.ctx.get_attr(*regions) {
                            Some(AttrValue::List(items, _)) => {
                                items.iter().filter_map(name).collect()
                            }
                            Some(single @ AttrValue::Str(..)) => name(single).into_iter().collect(),
                            _ => Vec::new(),
                        };
                        fields.push((self.module.get_string(*field).to_owned(), names));
                    }
                }
                _ => {}
            }
        }
        (whole, fields)
    }

    /// The mode of each part of argument `i` of `f` that has a mode of its own: the fields of a struct, or the
    /// value as a whole. `{own = ["a"], borrow = ["b"]}` gives each field its mode; `{borrow}` all of them.
    fn modes_for(&self, f: OpId, i: usize, v: &V) -> Vec<Option<String>> {
        let Some(AttrValue::List(items, _)) = self.m.attr(f, "arg_attrs") else {
            return vec![None; Self::units(v).len()];
        };
        let Some(AttrValue::Dict(entries, _)) = items.get(i) else {
            return vec![None; Self::units(v).len()];
        };
        let mut whole: Option<String> = None;
        let mut fields: Vec<(String, String)> = Vec::new();
        for (k, value) in entries {
            let key = self.module.get_string(*k);
            if !["own", "borrow", "mut", "alias", "out"].contains(&key) {
                continue;
            }
            match self.ctx.get_attr(*value) {
                Some(AttrValue::List(names, _)) => {
                    for n in names {
                        if let AttrValue::Str(s, _) = n {
                            fields.push((self.module.get_string(*s).to_owned(), key.to_owned()));
                        }
                    }
                }
                Some(AttrValue::Str(s, _)) => {
                    fields.push((self.module.get_string(*s).to_owned(), key.to_owned()))
                }
                _ => whole = Some(key.to_owned()),
            }
        }
        match v {
            V::Struct(items) => {
                let names = self
                    .param_type(f, i)
                    .map(|t| self.field_names(t))
                    .unwrap_or_default();
                (0..items.len())
                    .map(|k| {
                        names
                            .get(k)
                            .and_then(|n| fields.iter().find(|(f, _)| f == n))
                            .map(|(_, m)| m.clone())
                            .or_else(|| whole.clone())
                    })
                    .collect()
            }
            _ => vec![whole],
        }
    }

    /// The parts of an argument that have a mode of their own.
    fn units(v: &V) -> Vec<&V> {
        match v {
            V::Struct(items) => items.iter().collect(),
            other => vec![other],
        }
    }

    fn param_type(&self, f: OpId, i: usize) -> Option<TypeId> {
        match self.m.attr(f, "function_type")? {
            AttrValue::Type(t, _) => match self.ctx.get_type(t.base())? {
                Type::Func(sig) => sig.inputs.get(i).copied(),
                _ => None,
            },
            _ => None,
        }
    }

    fn result_names(&self, f: OpId, i: usize, key: &str) -> Vec<String> {
        let Some(AttrValue::List(items, _)) = self.m.attr(f, "res_attrs") else {
            return Vec::new();
        };
        let Some(AttrValue::Dict(entries, _)) = items.get(i) else {
            return Vec::new();
        };
        self.dict_names(entries, key)
    }

    fn dict_names(
        &self,
        entries: &[(
            dark_lang_common::value_store::StringLiteralId,
            crate::parser::ir::ids::AttrId,
        )],
        key: &str,
    ) -> Vec<String> {
        let name = |a: &AttrValue| match a {
            AttrValue::Str(s, _) => Some(self.module.get_string(*s).to_owned()),
            _ => None,
        };
        entries
            .iter()
            .filter(|(k, _)| self.module.get_string(*k) == key)
            .flat_map(|(_, v)| match self.ctx.get_attr(*v) {
                Some(AttrValue::List(items, _)) => {
                    items.iter().filter_map(name).collect::<Vec<_>>()
                }
                Some(single) => name(single).into_iter().collect(),
                None => Vec::new(),
            })
            .collect()
    }

    /// The names a list-valued attribute of `op` holds (`{borrow = ["a"]}`).
    fn listed(&self, op: OpId, key: &str) -> Vec<String> {
        match self.m.attr(op, key) {
            Some(AttrValue::List(items, _)) => items
                .iter()
                .filter_map(|i| match i {
                    AttrValue::Str(s, _) => Some(self.module.get_string(*s).to_owned()),
                    _ => None,
                })
                .collect(),
            Some(AttrValue::Str(s, _)) => vec![self.module.get_string(*s).to_owned()],
            _ => Vec::new(),
        }
    }

    fn flag(&self, op: OpId, key: &str) -> bool {
        self.m.attr(op, key).is_some()
    }

    fn function_named(&self, name: &str) -> Option<OpId> {
        crate::parser::ir::walk::ops_under(self.module, self.module.root)
            .into_iter()
            .find(|&o| {
                self.name(o) == "func.func"
                    && self.module.get_ident(self.module.op(o).sym_name) == name
            })
    }

    fn callee(&self, call: OpId) -> Option<OpId> {
        match self.m.attr(call, "callee")? {
            AttrValue::SymbolRef(path, _) => {
                self.function_named(self.module.get_ident(*path.last()?))
            }
            _ => None,
        }
    }

    fn field_names(&self, ty: TypeId) -> Vec<String> {
        match self.ctx.get_type(ty.base()) {
            Some(Type::Aggregate { fields, .. }) => fields
                .iter()
                .map(|f| self.module.get_string(f.name).to_owned())
                .collect(),
            _ => Vec::new(),
        }
    }

    fn is_buffer(&self, ty: TypeId) -> bool {
        matches!(self.ctx.get_type(ty.base()), Some(Type::Memref { elem, dims, .. })
            if !dims.is_empty() && !matches!(self.ctx.get_type(elem.base()), Some(Type::Memref { .. })))
    }

    /// Memory that holds buffers: one slot, or an array of them.
    fn is_slot(&self, ty: TypeId) -> bool {
        matches!(self.ctx.get_type(ty.base()), Some(Type::Memref { elem, .. })
            if matches!(self.ctx.get_type(elem.base()), Some(Type::Memref { .. })))
    }

    /// How many buffers memory of this type holds.
    fn slot_count(&self, ty: TypeId) -> usize {
        match self.ctx.get_type(ty.base()) {
            Some(Type::Memref { dims, .. }) if !dims.is_empty() => dims
                .iter()
                .map(|d| d.value().unwrap_or(4) as usize)
                .product::<usize>()
                .max(1),
            _ => 1,
        }
    }

    // ---- values

    fn get(&mut self, env: &Env, v: ValueId) -> Result<V, Stop> {
        match env.get(&v) {
            Some(V::Moved(why)) => Err(self.fail("UseAfterMove", format!("a value was {why}"))),
            Some(value) => Ok(value.clone()),
            None => Ok(V::Int(0)),
        }
    }

    /// The views a value holds, and the ones they are views of.
    fn reachable(&self, v: &V, into: &mut AHashSet<usize>) {
        match v {
            V::Buf(b) => {
                let mut at = b.view;
                while let Some(id) = at {
                    if !into.insert(id) {
                        break;
                    }
                    at = self.views[id].parent;
                }
                // memory that holds a view holds it for as long as the memory is used
                if let Some(a) = self.allocs.get(b.alloc) {
                    for inner in a.slots.iter().flatten() {
                        self.reachable(inner, into);
                    }
                }
            }
            V::Struct(items) => items.iter().for_each(|i| self.reachable(i, into)),
            _ => {}
        }
    }

    fn used(&mut self, v: &V) {
        let mut seen = AHashSet::new();
        self.reachable(v, &mut seen);
        if !seen.is_empty() {
            let leaves: Vec<usize> = seen
                .iter()
                .copied()
                .filter(|id| !seen.iter().any(|o| self.views[*o].parent == Some(*id)))
                .collect();
            self.uses.push((self.t, seen.into_iter().collect(), leaves));
        }
    }

    fn make_view(&mut self, b: &Buf, exclusive: bool) -> Buf {
        // lending is a use of the memory: of the kind the loan is
        if !self.trust {
            let cells = self.cells_of(b);
            self.accesses.push(Access {
                t: self.t,
                alloc: b.alloc,
                exclusive,
                via: b.view,
                exempt: Vec::new(),
                cells,
                derives: None,
            });
        }
        self.make_view_quiet(b, exclusive)
    }

    /// The cells a buffer value covers: those of its window, else all.
    fn cells_of(&self, b: &Buf) -> Option<Vec<usize>> {
        b.view.and_then(|v| self.views[v].cells.clone())
    }

    /// The cell of the buffer that index `i` of this value is: through its window, if it is one.
    fn cell_of(&self, b: &Buf, i: i64) -> Option<usize> {
        if i < 0 {
            return None;
        }
        match self.cells_of(b) {
            Some(cells) => cells.get(i as usize).copied(),
            None => Some(i as usize).filter(|x| *x < self.allocs[b.alloc].data.len()),
        }
    }

    /// A view that is not a use of its own: the views a call's parameters are, which the call's own
    /// use of its arguments already stands for.
    fn make_view_quiet(&mut self, b: &Buf, exclusive: bool) -> Buf {
        let id = self.views.len();
        let cells = self.cells_of(b);
        self.views.push(View {
            alloc: b.alloc,
            exclusive,
            parent: b.view,
            born: self.t,
            cells,
            inferred: false,
        });
        Buf {
            alloc: b.alloc,
            owner: false,
            view: Some(id),
        }
    }

    /// Whether a write may go through the view: a lent one says; a window can if what it is a window of can.
    fn can_write(&self, mut view: usize) -> bool {
        loop {
            let v = &self.views[view];
            if !v.inferred {
                return v.exclusive;
            }
            match v.parent {
                Some(p) => view = p,
                None => return true,
            }
        }
    }

    /// A use of the memory of `b`: it has to be allocated, and a write cannot go through a read only view.
    fn touch(&mut self, b: &Buf, exclusive: bool) -> Result<(), Stop> {
        let cells = self.cells_of(b);
        self.touch_cells(b, exclusive, cells)
    }

    /// A use of some cells of the memory of `b`.
    fn touch_cells(
        &mut self,
        b: &Buf,
        exclusive: bool,
        cells: Option<Vec<usize>>,
    ) -> Result<(), Stop> {
        if !self.allocs[b.alloc].live {
            return Err(self.fail("UseAfterFree", format!("alloc {}", b.alloc)));
        }
        if exclusive {
            if let Some(v) = b.view {
                if !self.can_write(v) {
                    return Err(self.fail("WriteThroughBorrow", format!("view {v}")));
                }
            }
        }
        if !self.trust {
            self.accesses.push(Access {
                t: self.t,
                alloc: b.alloc,
                exclusive,
                via: b.view,
                exempt: Vec::new(),
                cells,
                derives: None,
            });
        }
        Ok(())
    }

    /// A use that only needs the memory to be there: what an `{alias}` parameter gets.
    fn touch_alive(&mut self, b: &Buf) -> Result<(), Stop> {
        if !self.allocs[b.alloc].live {
            return Err(self.fail("UseAfterFree", format!("alloc {}", b.alloc)));
        }
        Ok(())
    }

    /// Like `touch`, for a call: the views in `exempt` are the ones the callee knows about.
    fn touch_knowing(&mut self, b: &Buf, exclusive: bool, exempt: Vec<usize>) -> Result<(), Stop> {
        self.touch(b, exclusive)?;
        if !self.trust {
            if let Some(last) = self.accesses.last_mut() {
                last.exempt = exempt;
            }
        }
        Ok(())
    }

    /// An owner given away or put somewhere else is an exclusive use of its memory: no view of it may
    /// be used after.
    fn move_out(&mut self, v: &V) -> Result<(), Stop> {
        let mut bufs = Vec::new();
        Self::buffers(v, &mut bufs);
        for b in bufs.iter().filter(|b| b.owner) {
            self.touch(b, true)?;
        }
        Ok(())
    }

    /// `v` lent for the mode of a parameter: the buffers in it are views, or what they were.
    fn lend(&mut self, v: &V, mode: Option<&str>) -> V {
        match (v, mode) {
            (V::Buf(b), Some("borrow" | "mut")) => {
                V::Buf(self.make_view_quiet(b, mode == Some("mut")))
            }
            (V::Struct(items), _) => V::Struct(items.iter().map(|i| self.lend(i, mode)).collect()),
            (other, _) => other.clone(),
        }
    }

    /// Every buffer in a value, for touching and giving away.
    fn buffers(v: &V, out: &mut Vec<Buf>) {
        match v {
            V::Buf(b) => out.push(b.clone()),
            V::Struct(items) => items.iter().for_each(|i| Self::buffers(i, out)),
            _ => {}
        }
    }

    // ---- running

    fn run_function(&mut self, f: OpId, args: Vec<V>) -> Result<Vec<V>, Stop> {
        let module = self.module;
        let Some(&region) = module.op(f).regions.first() else {
            return self.black_box(f, args);
        };
        self.depth += 1;
        if self.depth > 8 {
            self.depth -= 1;
            return Err(Stop::Done);
        }
        let blocks = module.region(region).blocks.to_vec();
        let mut env = Env::new();
        let out = self.run_blocks(&blocks, args, &mut env);
        self.depth -= 1;
        match out? {
            Exit::Return(values) => Ok(values),
            Exit::Yield(_) | Exit::Cond(..) => Ok(Vec::new()),
        }
    }

    /// A function with no body: it does what its modes say. It takes what it owns and drops it, writes
    /// what it may change and reads what it borrows, and makes the buffers it says it returns.
    fn black_box(&mut self, f: OpId, args: Vec<V>) -> Result<Vec<V>, Stop> {
        for (i, arg) in args.iter().enumerate() {
            let modes = self.modes_for(f, i, arg);
            for (unit, mode) in Self::units(arg).into_iter().zip(modes) {
                let mut bufs = Vec::new();
                Self::buffers(unit, &mut bufs);
                for b in bufs {
                    if mode.as_deref() == Some("own") {
                        if !b.owner {
                            return Err(
                                self.fail("FreeNonOwner", "a view given to an {own} parameter")
                            );
                        }
                        self.allocs[b.alloc].live = false;
                        // a callee that takes memory of buffers drops what is in it
                        let held: Vec<Buf> = self.allocs[b.alloc]
                            .slots
                            .iter()
                            .flatten()
                            .filter_map(|v| {
                                if let V::Buf(inner) = &**v {
                                    Some(inner.clone())
                                } else {
                                    None
                                }
                            })
                            .filter(|inner| inner.owner)
                            .collect();
                        for inner in held {
                            self.allocs[inner.alloc].live = false;
                        }
                    }
                }
            }
        }
        let results = self.modes(f, "res_attrs");
        let outputs = match self.m.attr(f, "function_type") {
            Some(AttrValue::Type(t, _)) => match self.ctx.get_type(t.base()) {
                Some(Type::Func(sig)) => sig.outputs.to_vec(),
                _ => Vec::new(),
            },
            _ => Vec::new(),
        };
        let mut out = Vec::new();
        for (i, ty) in outputs.iter().enumerate() {
            let owns = results.get(i).is_some_and(|m| m.iter().any(|k| k == "own"));
            let holds = self.result_names(f, i, "holds");
            let exclusive = results.get(i).is_some_and(|m| m.iter().any(|k| k == "mut"));
            if self.is_buffer(*ty) && owns {
                let id = self.allocs.len();
                self.allocs.push(Alloc {
                    live: true,
                    leaked: false,
                    data: vec![0; 4],
                    slots: Vec::new(),
                    is_slot: false,
                });
                out.push(V::Buf(Buf {
                    alloc: id,
                    owner: true,
                    view: None,
                }));
            } else if self.is_buffer(*ty) && !holds.is_empty() {
                // a view of the memory the region names
                let home = (0..args.len()).find(|&j| {
                    self.param_names(f, j, "region")
                        .iter()
                        .any(|r| holds.contains(r))
                });
                match home.and_then(|j| {
                    if let V::Buf(b) = &args[j] {
                        Some(b.clone())
                    } else {
                        None
                    }
                }) {
                    Some(b) => out.push(V::Buf(self.make_view(&b, exclusive))),
                    None => out.push(V::Int(0)),
                }
            } else {
                out.push(V::Int(0));
            }
        }
        Ok(out)
    }

    fn run_blocks(
        &mut self,
        blocks: &[BlockId],
        args: Vec<V>,
        env: &mut Env,
    ) -> Result<Exit, Stop> {
        let module = self.module;
        let mut current = blocks[0];
        let mut incoming = args;
        loop {
            for (a, v) in module.block(current).args.iter().zip(incoming.drain(..)) {
                env.insert(*a, v);
            }
            let ops: Vec<OpId> = module.block_ops(current).collect();
            let mut next: Option<(BlockId, Vec<V>)> = None;
            for op in ops {
                self.steps += 1;
                if self.steps > 20_000 {
                    return Err(Stop::Done);
                }
                self.t += 1;
                match self.name(op) {
                    "func.return" => {
                        let mut out = Vec::new();
                        for u in &module.op(op).operands {
                            let v = self.get(env, u.value)?;
                            self.used(&v);
                            self.move_out(&v)?;
                            env.insert(u.value, V::Moved("returned"));
                            out.push(v);
                        }
                        return Ok(Exit::Return(out));
                    }
                    "scf.yield" | "affine.yield" | "target.yield" => {
                        let mut out = Vec::new();
                        for u in &module.op(op).operands {
                            let v = self.get(env, u.value)?;
                            self.used(&v);
                            self.move_out(&v)?;
                            env.insert(u.value, V::Moved("yielded"));
                            out.push(v);
                        }
                        return Ok(Exit::Yield(out));
                    }
                    "scf.condition" => {
                        let ops = &module.op(op).operands;
                        let c = self.get(env, ops[0].value)?;
                        let mut go = !matches!(c, V::Int(0));
                        if let Some(seed) = self.stream {
                            self.branches += 1;
                            let mixed = (seed ^ self.branches.wrapping_mul(0x9E37_79B9_7F4A_7C15))
                                .wrapping_mul(0x2545_F491_4F6C_DD1D);
                            go = (mixed >> 33) & 1 == 1;
                        }
                        let mut out = Vec::new();
                        for u in ops.iter().skip(1) {
                            let v = self.get(env, u.value)?;
                            self.used(&v);
                            self.move_out(&v)?;
                            env.insert(u.value, V::Moved("forwarded"));
                            out.push(v);
                        }
                        return Ok(Exit::Cond(go, out));
                    }
                    "cf.br" => {
                        let s = &module.op(op).successors[0];
                        let mut vals = Vec::new();
                        for a in &s.args {
                            let v = self.get(env, a.value)?;
                            self.used(&v);
                            self.move_out(&v)?;
                            env.insert(a.value, V::Moved("passed on"));
                            vals.push(v);
                        }
                        next = Some((s.block, vals));
                        break;
                    }
                    "cf.cond_br" => {
                        let c = self.get(env, module.op(op).operands[0].value)?;
                        let mut taken = if matches!(c, V::Int(0)) { 1 } else { 0 };
                        if let Some(seed) = self.stream {
                            // a branch run again may go the other way: the way a loop's body can alternate
                            self.branches += 1;
                            let mixed = (seed ^ self.branches.wrapping_mul(0x9E37_79B9_7F4A_7C15))
                                .wrapping_mul(0x2545_F491_4F6C_DD1D);
                            taken = ((mixed >> 33) & 1) as usize;
                        }
                        let s = &module.op(op).successors[taken];
                        let mut vals = Vec::new();
                        for a in &s.args {
                            let v = self.get(env, a.value)?;
                            self.used(&v);
                            self.move_out(&v)?;
                            env.insert(a.value, V::Moved("passed on"));
                            vals.push(v);
                        }
                        next = Some((s.block, vals));
                        break;
                    }
                    _ => {
                        let trusted = self.flag(op, "unchecked");
                        self.trust = trusted;
                        self.trusted_ran |= trusted;
                        let done = self.step(op, env);
                        self.trust = false;
                        done?;
                    }
                }
            }
            match next {
                Some((b, vals)) => {
                    current = b;
                    incoming = vals;
                }
                None => return Ok(Exit::Return(Vec::new())),
            }
        }
    }

    fn int(&mut self, env: &Env, v: ValueId) -> Result<i64, Stop> {
        match self.get(env, v)? {
            V::Int(i) => Ok(i),
            _ => Ok(0),
        }
    }

    fn step(&mut self, op: OpId, env: &mut Env) -> Result<(), Stop> {
        let module = self.module;
        let data = module.op(op);
        let result = data.results.first().map(|(v, _)| *v);
        let operand = |i: usize| data.operands.get(i).map(|u| u.value);
        match self.name(op) {
            "arith.constant" => {
                if let Some(r) = result {
                    let k = self
                        .m
                        .const_int(r)
                        .and_then(|k| i64::try_from(k).ok())
                        .unwrap_or(0);
                    env.insert(r, V::Int(k));
                }
            }
            "arith.addi" | "arith.subi" | "arith.muli" => {
                let (a, b) = (
                    self.int(env, operand(0).unwrap())?,
                    self.int(env, operand(1).unwrap())?,
                );
                let r = match self.name(op) {
                    "arith.addi" => a.wrapping_add(b),
                    "arith.subi" => a.wrapping_sub(b),
                    _ => a.wrapping_mul(b),
                };
                env.insert(result.unwrap(), V::Int(r));
            }
            "memref.alloc" | "memref.alloca" => {
                let r = result.unwrap();
                let ty = module.value(r).ty;
                let n = match operand(0) {
                    Some(v) => self.int(env, v)?,
                    None => match self.ctx.get_type(ty.base()) {
                        Some(Type::Memref { dims, .. }) if !dims.is_empty() => {
                            dims.iter().map(|d| d.value().unwrap_or(4) as i64).product()
                        }
                        _ => 4,
                    },
                };
                let id = self.allocs.len();
                let count = if self.is_slot(ty) {
                    self.slot_count(ty)
                } else {
                    0
                };
                self.allocs.push(Alloc {
                    live: true,
                    leaked: false,
                    data: vec![0; n.clamp(0, 64) as usize],
                    slots: vec![None; count],
                    is_slot: self.is_slot(ty),
                });
                env.insert(
                    r,
                    V::Buf(Buf {
                        alloc: id,
                        owner: true,
                        view: None,
                    }),
                );
            }
            "memref.dealloc" => {
                let v = self.get(env, operand(0).unwrap())?;
                let V::Buf(b) = &v else { return Ok(()) };
                // freeing memory does not read what it holds, so it does not keep the views in it alive
                if !b.owner {
                    return Err(self.fail("FreeNonOwner", format!("alloc {}", b.alloc)));
                }
                if !self.allocs[b.alloc].live {
                    return Err(self.fail("DoubleFree", format!("alloc {}", b.alloc)));
                }
                self.touch(b, true)?;
                self.allocs[b.alloc].live = false;
                env.insert(operand(0).unwrap(), V::Moved("freed"));
            }
            "memref.leak" => {
                let v = self.get(env, operand(0).unwrap())?;
                if let V::Buf(b) = &v {
                    if !b.owner {
                        return Err(self.fail("FreeNonOwner", "leak of a view"));
                    }
                    self.allocs[b.alloc].leaked = true;
                    env.insert(operand(0).unwrap(), V::Moved("leaked"));
                }
            }
            "memref.load" => {
                let container = self.get(env, operand(0).unwrap())?;
                self.used(&container);
                let V::Buf(c) = container else { return Ok(()) };
                if self.allocs[c.alloc].is_slot {
                    self.touch(&c, self.flag(op, "own") || self.flag(op, "mut"))?;
                    let at = match operand(1) {
                        Some(v) => self.int(env, v)?,
                        None => 0,
                    };
                    // out of bounds is not something the rules say anything about: this run ends
                    if at < 0 || at as usize >= self.allocs[c.alloc].slots.len() {
                        return Err(Stop::Done);
                    }
                    let at = at as usize;
                    let held = self.allocs[c.alloc].slots[at].as_deref().cloned();
                    let Some(held) = held else {
                        return Err(self.fail("EmptyLoad", format!("alloc {}", c.alloc)));
                    };
                    let V::Buf(inner) = held else {
                        return Err(self.fail("EmptyLoad", "a slot that holds no buffer"));
                    };
                    let out = if self.flag(op, "own") {
                        if !inner.owner {
                            return Err(
                                self.fail("FreeNonOwner", "a view taken out of a slot as an owner")
                            );
                        }
                        // the buffer leaves the memory: no view of it may be used after
                        self.move_out(&V::Buf(inner.clone()))?;
                        self.allocs[c.alloc].slots[at] = None;
                        inner
                    } else if inner.owner {
                        self.make_view(&inner, self.flag(op, "mut"))
                    } else {
                        inner
                    };
                    env.insert(result.unwrap(), V::Buf(out));
                } else {
                    let i = match operand(1) {
                        Some(v) => self.int(env, v)?,
                        None => 0,
                    };
                    let Some(cell) = self.cell_of(&c, i) else {
                        return Err(Stop::Done);
                    };
                    self.touch_cells(&c, false, Some(vec![cell]))?;
                    let value = self.allocs[c.alloc].data.get(cell).copied().unwrap_or(0);
                    env.insert(result.unwrap(), V::Int(value));
                }
            }
            "memref.store" => {
                let value = self.get(env, operand(0).unwrap())?;
                let container = self.get(env, operand(1).unwrap())?;
                self.used(&value);
                self.used(&container);
                let V::Buf(c) = container else { return Ok(()) };
                if self.allocs[c.alloc].is_slot {
                    self.touch(&c, true)?;
                    let at = match operand(2) {
                        Some(v) => self.int(env, v)?,
                        None => 0,
                    };
                    // out of bounds is not something the rules say anything about: this run ends
                    if at < 0 || at as usize >= self.allocs[c.alloc].slots.len() {
                        return Err(Stop::Done);
                    }
                    let at = at as usize;
                    if let Some(old) = self.allocs[c.alloc].slots[at].as_deref() {
                        if matches!(old, V::Buf(b) if b.owner) {
                            return Err(self.fail("OverwriteOwned", format!("alloc {}", c.alloc)));
                        }
                    }
                    if matches!(&value, V::Buf(b) if b.owner) {
                        self.move_out(&value)?;
                        env.insert(operand(0).unwrap(), V::Moved("stored"));
                    }
                    self.allocs[c.alloc].slots[at] = Some(Box::new(value));
                } else if let V::Int(k) = value {
                    let i = match operand(2) {
                        Some(v) => self.int(env, v)?,
                        None => 0,
                    };
                    let Some(cell) = self.cell_of(&c, i) else {
                        return Err(Stop::Done);
                    };
                    self.touch_cells(&c, true, Some(vec![cell]))?;
                    if let Some(slot) = self.allocs[c.alloc].data.get_mut(cell) {
                        *slot = k;
                    }
                }
            }
            "func.call" => {
                let Some(f) = self.callee(op) else {
                    return Ok(());
                };
                let regions: Vec<Vec<String>> = (0..data.operands.len())
                    .map(|i| self.param_names(f, i, "region"))
                    .collect();
                // every region a parameter holds anything of, and for a struct the regions of each field
                let held_by: Vec<(Vec<String>, Vec<(String, Vec<String>)>)> =
                    (0..data.operands.len())
                        .map(|i| self.holds_of(f, i))
                        .collect();
                let holds: Vec<Vec<String>> = held_by
                    .iter()
                    .map(|(w, fs)| {
                        w.iter()
                            .cloned()
                            .chain(fs.iter().flat_map(|(_, n)| n.iter().cloned()))
                            .collect()
                    })
                    .collect();
                let mut values = Vec::new();
                for u in data.operands.iter() {
                    let v = self.get(env, u.value)?;
                    self.used(&v);
                    values.push(v);
                }
                // what an argument holds views of has to be what the call passes as the regions it names
                for (i, v) in values.iter().enumerate() {
                    if holds[i].is_empty() {
                        continue;
                    }
                    // the memory passed for some regions
                    let given_for = |names: &[String]| -> Vec<usize> {
                        (0..values.len())
                            .filter(|&j| regions[j].iter().any(|r| names.contains(r)))
                            .flat_map(|j| {
                                let mut b = Vec::new();
                                Self::buffers(&values[j], &mut b);
                                b.into_iter().map(|b| b.alloc).collect::<Vec<_>>()
                            })
                            .collect()
                    };
                    // the memory a value has views of, held in it or in the memory it is
                    let viewed = |me: &Self, part: &V| -> Vec<usize> {
                        let mut seen = AHashSet::new();
                        me.reachable(part, &mut seen);
                        seen.into_iter().map(|id| me.views[id].alloc).collect()
                    };
                    let (whole, fields) = &held_by[i];
                    let names_of = |field: &str| {
                        fields
                            .iter()
                            .find(|(f, _)| f == field)
                            .map_or(whole.as_slice(), |(_, n)| n.as_slice())
                    };
                    let parts: Vec<(Vec<String>, &V)> = match (v, self.param_type(f, i)) {
                        (V::Struct(items), Some(ty)) => {
                            let fields = self.field_names(ty);
                            items
                                .iter()
                                .enumerate()
                                .map(|(k, it)| {
                                    (
                                        names_of(fields.get(k).map_or("", String::as_str)).to_vec(),
                                        it,
                                    )
                                })
                                .collect()
                        }
                        _ => vec![(whole.clone(), v)],
                    };
                    for (names, part) in parts {
                        if names.is_empty() {
                            continue;
                        }
                        let given = given_for(&names);
                        if viewed(self, part)
                            .iter()
                            .any(|alloc| !given.contains(alloc))
                        {
                            return Err(self.fail(
                                "RegionMismatch",
                                format!("argument {i} holds views of other memory"),
                            ));
                        }
                    }
                }
                let mut args = Vec::new();
                // (alloc, can change it, argument): what the call reaches, for the check that it is not reached twice
                let mut reached: Vec<(usize, bool, usize)> = Vec::new();
                for (i, u) in data.operands.iter().enumerate() {
                    let v = values[i].clone();
                    let unit_modes = self.modes_for(f, i, &v);
                    // the views the callee knows about: those held by arguments that name the region this one is
                    let mut known: Vec<usize> = Vec::new();
                    for (j, other) in values.iter().enumerate() {
                        if j != i && regions[i].iter().any(|r| holds[j].contains(r)) {
                            let mut seen = AHashSet::new();
                            self.reachable(other, &mut seen);
                            known.extend(seen);
                        }
                    }
                    // each part of the argument is used the way its parameter says
                    let mut handed: Vec<V> = Vec::new();
                    let mut kept: Vec<V> = Vec::new();
                    for (unit, mode) in Self::units(&v).into_iter().zip(&unit_modes) {
                        let mode = mode.as_deref();
                        if let (V::Moved(why), Some(_)) = (unit, mode) {
                            return Err(
                                self.fail("UseAfterMove", format!("a field that was {why}"))
                            );
                        }
                        let mut bufs = Vec::new();
                        Self::buffers(unit, &mut bufs);
                        for b in &bufs {
                            if mode == Some("alias") {
                                self.touch_alive(b)?;
                            } else {
                                self.touch_knowing(
                                    b,
                                    matches!(mode, Some("own" | "mut")),
                                    known.clone(),
                                )?;
                                reached.push((b.alloc, matches!(mode, Some("mut" | "own")), i));
                            }
                        }
                        if mode == Some("own") {
                            handed.push(unit.clone());
                            kept.push(V::Moved("given to a call"));
                        } else {
                            handed.push(self.lend(unit, mode));
                            kept.push(unit.clone());
                        }
                    }
                    match &v {
                        V::Struct(_) => {
                            // a field the callee owns is out of the caller's struct; the rest is still there
                            if unit_modes.iter().any(|m| m.as_deref() == Some("own")) {
                                env.insert(u.value, V::Struct(kept));
                            }
                            args.push(V::Struct(handed));
                        }
                        _ => {
                            if unit_modes
                                .first()
                                .is_some_and(|m| m.as_deref() == Some("own"))
                            {
                                env.insert(u.value, V::Moved("given to a call"));
                            }
                            args.push(handed.into_iter().next().unwrap_or(v));
                        }
                    }
                }
                for i in 0..reached.len() {
                    for j in 0..i {
                        let (a, b) = (reached[i].2, reached[j].2);
                        // a callee that says one holds views of the other knows
                        let declared = regions[a].iter().any(|r| holds[b].contains(r))
                            || regions[b].iter().any(|r| holds[a].contains(r));
                        if reached[i].0 == reached[j].0
                            && (reached[i].1 || reached[j].1)
                            && !declared
                            && a != b
                        {
                            return Err(self.fail(
                                "AliasInCall",
                                format!("alloc {} passed twice", reached[i].0),
                            ));
                        }
                    }
                }
                let returned = self.run_function(f, args)?;
                for ((r, _), v) in data.results.iter().zip(returned) {
                    env.insert(*r, v);
                }
            }
            "struct.make" => {
                let names = self.field_names(module.value(result.unwrap()).ty);
                let (borrow, mutt, own) = (
                    self.listed(op, "borrow"),
                    self.listed(op, "mut"),
                    self.listed(op, "own"),
                );
                let mut items = Vec::new();
                // the buffers put in, and whether the struct would be able to change each: a buffer put in twice
                // with a way to change it among them is two ways in
                let mut put: Vec<(usize, bool)> = Vec::new();
                for (i, u) in data.operands.iter().enumerate() {
                    let v = self.get(env, u.value)?;
                    self.used(&v);
                    let field = names.get(i).cloned().unwrap_or_default();
                    if let V::Buf(b) = &v {
                        let changes =
                            (b.owner && !borrow.contains(&field)) || mutt.contains(&field);
                        if put.iter().any(|(a, c)| *a == b.alloc && (*c || changes)) {
                            return Err(self.fail(
                                "AliasInAggregate",
                                format!("alloc {} put in twice", b.alloc),
                            ));
                        }
                        put.push((b.alloc, changes));
                    }
                    items.push(match v {
                        V::Buf(b) if b.owner && borrow.contains(&field) => {
                            V::Buf(self.make_view(&b, false))
                        }
                        V::Buf(b) if b.owner && mutt.contains(&field) => {
                            V::Buf(self.make_view(&b, true))
                        }
                        V::Buf(b) if !b.owner && own.contains(&field) => {
                            return Err(
                                self.fail("FreeNonOwner", "a view moved into a struct as an owner")
                            );
                        }
                        V::Buf(b) if b.owner => {
                            self.touch(&b, true)?;
                            env.insert(u.value, V::Moved("put in a struct"));
                            V::Buf(b)
                        }
                        other => other,
                    });
                }
                env.insert(result.unwrap(), V::Struct(items));
            }
            "struct.extract" => {
                let s = self.get(env, operand(0).unwrap())?;
                self.used(&s);
                let names = self.field_names(module.value(operand(0).unwrap()).ty);
                let field = match self.m.attr(op, "field") {
                    Some(AttrValue::Str(f, _)) => module.get_string(*f).to_owned(),
                    _ => String::new(),
                };
                let at = names.iter().position(|n| *n == field).unwrap_or(0);
                let V::Struct(mut items) = s else {
                    return Ok(());
                };
                let leaf = items.get(at).cloned().unwrap_or(V::Int(0));
                if let V::Moved(why) = &leaf {
                    return Err(self.fail("UseAfterMove", format!("a field that was {why}")));
                }
                let out = match leaf {
                    V::Buf(b) if self.flag(op, "own") => {
                        if !b.owner {
                            return Err(self
                                .fail("FreeNonOwner", "a view taken out of a struct as an owner"));
                        }
                        self.touch(&b, true)?;
                        items[at] = V::Moved("taken out");
                        env.insert(operand(0).unwrap(), V::Struct(items));
                        V::Buf(b)
                    }
                    V::Buf(b) if b.owner => V::Buf(self.make_view(&b, self.flag(op, "mut"))),
                    other => other,
                };
                env.insert(result.unwrap(), out);
            }
            "struct.unpack" => {
                let s = self.get(env, operand(0).unwrap())?;
                self.used(&s);
                let V::Struct(items) = s else { return Ok(()) };
                let borrowed = self.flag(op, "borrow") || self.flag(op, "mut");
                if let Some(bad) = items
                    .iter()
                    .find_map(|i| if let V::Moved(w) = i { Some(*w) } else { None })
                {
                    return Err(self.fail("UseAfterMove", format!("a field that was {bad}")));
                }
                let mutt = self.flag(op, "mut");
                let mut out = Vec::new();
                for item in &items {
                    out.push(match item {
                        V::Buf(b) if borrowed && b.owner => V::Buf(self.make_view(b, mutt)),
                        other => other.clone(),
                    });
                }
                if !borrowed {
                    for item in &items {
                        self.move_out(item)?;
                    }
                    env.insert(operand(0).unwrap(), V::Moved("unpacked"));
                }
                for ((r, _), v) in data.results.iter().zip(out) {
                    env.insert(*r, v);
                }
            }
            "memref.subview" => {
                let v = self.get(env, operand(0).unwrap())?;
                self.used(&v);
                let V::Buf(b) = v else { return Ok(()) };
                // offsets, sizes and strides: an integer, or the next operand
                let mut dynamic = data.operands.iter().skip(1).map(|u| u.value);
                let mut list = |this: &mut Self, key: &str| -> Result<Vec<i64>, Stop> {
                    let mut out = Vec::new();
                    if let Some(AttrValue::List(items, _)) = this.m.attr(op, key) {
                        for item in items {
                            out.push(match item {
                                AttrValue::Int(id, _) => this
                                    .module
                                    .integer(*id)
                                    .and_then(|n| n.to_i64())
                                    .unwrap_or(0),
                                _ => match dynamic.next() {
                                    Some(v) => this.int(env, v)?,
                                    None => 0,
                                },
                            });
                        }
                    }
                    Ok(out)
                };
                let (o, n, t) = (
                    list(self, "static_offsets")?,
                    list(self, "static_sizes")?,
                    list(self, "static_strides")?,
                );
                let (o, n, t) = (
                    o.first().copied().unwrap_or(0),
                    n.first().copied().unwrap_or(0),
                    t.first().copied().unwrap_or(1),
                );
                // the cells of the buffer that this is a window onto: through the window it is taken from
                let cells: Vec<usize> =
                    (0..n).filter_map(|k| self.cell_of(&b, o + k * t)).collect();
                let id = self.views.len();
                if !self.trust {
                    self.accesses.push(Access {
                        t: self.t,
                        alloc: b.alloc,
                        exclusive: false,
                        via: b.view,
                        exempt: Vec::new(),
                        cells: Some(cells.clone()),
                        derives: Some(id),
                    });
                }
                self.views.push(View {
                    alloc: b.alloc,
                    exclusive: false,
                    parent: b.view,
                    born: self.t,
                    cells: Some(cells),
                    inferred: true,
                });
                env.insert(
                    result.unwrap(),
                    V::Buf(Buf {
                        alloc: b.alloc,
                        owner: false,
                        view: Some(id),
                    }),
                );
            }
            "scf.while" => {
                let mut carried = Vec::new();
                for u in data.operands.iter() {
                    let v = self.get(env, u.value)?;
                    self.used(&v);
                    self.move_out(&v)?;
                    env.insert(u.value, V::Moved("carried into a loop"));
                    carried.push(v);
                }
                let before = module.region(data.regions[0]).blocks.to_vec();
                let after = module.region(data.regions[1]).blocks.to_vec();
                let mut trips = 0;
                let results = loop {
                    match self.run_blocks(&before, std::mem::take(&mut carried), env)? {
                        Exit::Cond(true, forwarded) if trips < 3 => {
                            match self.run_blocks(&after, forwarded, env)? {
                                Exit::Yield(values) => {
                                    carried = values;
                                    trips += 1;
                                }
                                _ => return Err(Stop::Done),
                            }
                        }
                        Exit::Cond(_, forwarded) => break forwarded,
                        _ => return Err(Stop::Done),
                    }
                };
                for ((r, _), v) in data.results.iter().zip(results) {
                    env.insert(*r, v);
                }
            }
            "scf.for" => {
                let (lb, ub, step) = (
                    self.int(env, operand(0).unwrap())?,
                    self.int(env, operand(1).unwrap())?,
                    self.int(env, operand(2).unwrap())?.max(1),
                );
                let mut carried = Vec::new();
                for u in data.operands.iter().skip(3) {
                    let v = self.get(env, u.value)?;
                    self.used(&v);
                    self.move_out(&v)?;
                    env.insert(u.value, V::Moved("carried into a loop"));
                    carried.push(v);
                }
                let blocks = module.region(data.regions[0]).blocks.to_vec();
                let mut i = lb;
                let mut trips = 0;
                while i < ub && trips < 3 {
                    let mut args = vec![V::Int(i)];
                    args.extend(carried.drain(..));
                    match self.run_blocks(&blocks, args, env)? {
                        Exit::Yield(values) => carried = values,
                        Exit::Return(_) | Exit::Cond(..) => return Err(Stop::Done),
                    }
                    i += step;
                    trips += 1;
                }
                for ((r, _), v) in data.results.iter().zip(carried) {
                    env.insert(*r, v);
                }
            }
            _ => {}
        }
        Ok(())
    }

    // ---- after the run

    /// What was found; if a trusted op ran, it is `Excused`: the program said it knew better, and what went
    /// wrong may be what it was trusted with.
    fn excused(mut self) -> Vec<Violation> {
        if self.inconclusive && self.violations.is_empty() {
            self.violations.push(Violation {
                kind: "Excused",
                at: self.t,
                detail: "a trusted op went wrong".to_owned(),
            });
        }
        if self.trusted_ran {
            for v in &mut self.violations {
                v.kind = "Excused";
            }
        }
        self.violations
    }

    fn trace(&self) {
        if std::env::var("ORACLE_TRACE").is_err() {
            return;
        }
        for (i, v) in self.views.iter().enumerate() {
            eprintln!(
                "view {i}: alloc {} excl {} parent {:?} born {}",
                v.alloc, v.exclusive, v.parent, v.born
            );
        }
        for (t, vs, _) in &self.uses {
            eprintln!("use at {t}: views {vs:?}");
        }
        for a in &self.accesses {
            eprintln!(
                "access at {}: alloc {} excl {} via {:?} exempt {:?}",
                a.t, a.alloc, a.exclusive, a.via, a.exempt
            );
        }
    }

    fn conflicts(&mut self) {
        self.trace();
        // the last time anything used each view
        let mut last: AHashMap<usize, usize> = AHashMap::new();
        // and, for each view, the uses of it or of what was made from it: when, and of which views
        let mut by_view: AHashMap<usize, Vec<(usize, Vec<usize>)>> = AHashMap::new();
        for (t, views, leaves) in &self.uses {
            for v in views {
                let e = last.entry(*v).or_insert(0);
                *e = (*e).max(*t);
                by_view.entry(*v).or_default().push((*t, leaves.clone()));
            }
        }
        let ancestors = |views: &Vec<View>, mut at: Option<usize>| {
            let mut set = AHashSet::new();
            while let Some(id) = at {
                set.insert(id);
                at = views[id].parent;
            }
            set
        };
        // a window is exclusive if it, or what was made from it, was written through
        let mut written: AHashSet<usize> = AHashSet::new();
        for a in self.accesses.iter().filter(|a| a.exclusive) {
            written.extend(ancestors(&self.views, a.via));
        }
        let overlap = |x: &Option<Vec<usize>>, y: &Option<Vec<usize>>| match (x, y) {
            (Some(x), Some(y)) => x.iter().any(|c| y.contains(c)),
            _ => true,
        };
        let mut found = Vec::new();
        for (id, view) in self.views.iter().enumerate() {
            if last.get(&id).is_none() {
                continue;
            }
            let view_exclusive = view.exclusive || (view.inferred && written.contains(&id));
            for a in &self.accesses {
                if a.alloc != view.alloc || a.t <= view.born {
                    continue;
                }
                // the view is alive for this access while it, or something made from it, is used later on cells the access
                // reaches: a window inside it does not keep the rest of it alive
                let end = by_view
                    .get(&id)
                    .into_iter()
                    .flatten()
                    .filter(|(_, leaves)| {
                        leaves
                            .iter()
                            .any(|l| overlap(&self.views[*l].cells, &a.cells))
                    })
                    .map(|(t, _)| *t)
                    .max()
                    .unwrap_or(0);
                if a.t > end {
                    continue;
                }
                // a call that knows about the view, and the view is not used after it
                if a.exempt.contains(&id) && end <= a.t {
                    continue;
                }
                // through the view, or what it was made from, is the same party
                if ancestors(&self.views, a.via).contains(&id) {
                    continue;
                }
                if !overlap(&view.cells, &a.cells) {
                    continue;
                }
                let access_exclusive = a.exclusive
                    || a.derives
                        .is_some_and(|d| self.views[d].inferred && written.contains(&d));
                if view_exclusive || access_exclusive {
                    found.push(Violation {
                        kind: "Conflict",
                        at: a.t,
                        detail: format!("view {id} of alloc {} is used until {end}", a.alloc),
                    });
                }
            }
        }
        self.violations.extend(found);
    }

    fn leaks(&mut self) {
        let leaked: Vec<usize> = self
            .allocs
            .iter()
            .enumerate()
            .filter(|(_, a)| a.live && !a.leaked)
            .map(|(i, _)| i)
            .collect();
        for id in leaked {
            self.violations.push(Violation {
                kind: "Leak",
                at: self.t,
                detail: format!("alloc {id} is never freed"),
            });
        }
    }
}

/// Runs `entry` with each combination of its integer arguments (booleans 0 and 1, indices 0 to 2) and
/// returns what the first execution that did anything wrong did wrong; empty if none did.
pub fn explore(module: &Module, ctx: &Context, entry: &str) -> Vec<Violation> {
    let probe = Machine::new(module, ctx);
    let Some(f) = probe.function_named(entry) else {
        return Vec::new();
    };
    let Some(&region) = module.op(f).regions.first() else {
        return Vec::new();
    };
    let params = module.block(module.region(region).blocks[0]).args.to_vec();
    let kinds: Vec<bool> = params
        .iter()
        .map(|p| {
            matches!(
                ctx.get_type(module.value(*p).ty.base()),
                Some(Type::Integer(1))
            )
        })
        .collect();
    // every combination of the booleans, and a few sizes
    let booleans = kinds.iter().filter(|b| **b).count().min(4);
    // small sizes, and the large ones that reach the far cells of a buffer of eight
    let sizes: [i64; 8] = [0, 1, 2, 3, 4, 5, 6, 7];
    for mask in 0..(1usize << booleans) {
        for size in sizes {
            let mut machine = Machine::new(module, ctx);
            let mut taken = 0;
            let args: Vec<V> = kinds
                .iter()
                .map(|is_bool| {
                    if *is_bool {
                        taken += 1;
                        V::Int(((mask >> (taken - 1)) & 1) as i64)
                    } else {
                        V::Int(size)
                    }
                })
                .collect();
            let finished = machine.run_function(f, args);
            if finished.is_ok() {
                machine.leaks();
            }
            machine.conflicts();
            if !machine.violations.is_empty() || machine.inconclusive {
                return machine.excused();
            }
        }
    }
    // branches that go different ways each time they are run
    for seed in 1..=8u64 {
        for size in [1i64, 6] {
            let mut machine = Machine::new(module, ctx);
            machine.stream = Some(seed.wrapping_mul(0xA24B_AED4_963E_E407));
            let args: Vec<V> = kinds
                .iter()
                .map(|is_bool| V::Int(if *is_bool { 1 } else { size }))
                .collect();
            let finished = machine.run_function(f, args);
            if finished.is_ok() {
                machine.leaks();
            }
            machine.conflicts();
            if !machine.violations.is_empty() || machine.inconclusive {
                return machine.excused();
            }
        }
    }
    Vec::new()
}
