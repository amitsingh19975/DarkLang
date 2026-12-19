//! A model of the place tree (`doc/place-tree.md`): one tree, one rule, and a summary inferred per function. It runs the cases of
//! the design on small programs written as data, to see whether the rule holds before the compiler is changed. Straight-line code
//! only; nothing here is used by the compiler.
//!
//! **The rule.** A write to a place needs that no other holder still in use has a loan of it, of a place above it or below it.
//!
//! **The places.** A region has two: `memory`, under which each block it hands out is a place of its own, and `cursor`, the right to
//! hand out the next one. A child region is under its parent's memory and holds its parent's cursor. An allocator handed to a task or
//! thread is a block of it too: writing other blocks does not meet it, ending the memory does.

use std::collections::{BTreeSet, HashMap};

type Name = &'static str;

/// How a region a call starts is ordered against its starter.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum Start {
    /// On the same thread, interleaving where it suspends: only what it keeps across a suspension is held.
    Task,
    /// At the same time: everything it does is held until it is joined.
    Thread,
}

#[derive(Clone, Debug)]
pub(super) enum Op {
    /// A region of its own, ended with the function. `shared`: its cursor is thread-safe.
    Make { name: Name, shared: bool },
    /// A child region of `of`, ended at `Close` or with the function.
    Child { name: Name, of: Name },
    Close(Name),
    /// A block or container taken from the region `from`.
    Alloc { name: Name, from: Name },
    /// A view of an element of `of`.
    View { name: Name, of: Name },
    Read(Name),
    Write(Name),
    /// A push: takes from the region the container was made in, and may move its block.
    Grow(Name),
    Reset(Name),
    /// `into` keeps `from`.
    Keep { into: Name, from: Name },
    Call { f: Name, args: Vec<Name>, result: Option<Name> },
    Spawn { how: Start, handle: Name, f: Name, args: Vec<Name> },
    Join(Name),
    Return(Name),
}

/// What a parameter is: a region (an allocator, `context`'s among them) or a value made in a region of the caller's.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum Param {
    Region(Name),
    Value(Name),
}

#[derive(Clone, Debug)]
pub(super) struct Function {
    pub params: Vec<Param>,
    pub body: Vec<Op>,
}

/// What a call does to its arguments, inferred from the body.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug)]
pub(super) enum Effect {
    /// Takes from region argument `i`.
    Take(usize),
    /// Opens a child of region argument `i` and closes it: the cursor is needed, nothing is held after.
    Divide(usize),
    Reset(usize),
    Grow(usize),
    Write(usize),
    Keep { into: usize, from: usize },
    /// The result borrows argument `i`.
    Borrows(usize),
    /// The result is taken from region argument `i`.
    Made(usize),
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
struct Loan {
    place: usize,
    exclusive: bool,
}

#[derive(Clone, Copy)]
struct Region {
    memory: usize,
    cursor: usize,
    shared: bool,
}

#[derive(Default)]
struct State {
    /// Each place's parent.
    places: Vec<Option<usize>>,
    regions: HashMap<Name, Region>,
    /// What each value holds.
    holds: HashMap<Name, Vec<Loan>>,
    /// The region a value was made in.
    made_in: HashMap<Name, Name>,
    /// The regions this function made, newest last: each ends with it.
    own: Vec<Name>,
    errors: Vec<(usize, String)>,
    effects: BTreeSet<Effect>,
}

impl State {
    fn place(&mut self, parent: Option<usize>) -> usize {
        self.places.push(parent);
        self.places.len() - 1
    }

    fn under(&self, mut place: usize, above: usize) -> bool {
        loop {
            if place == above {
                return true;
            }
            match self.places[place] {
                Some(parent) => place = parent,
                None => return false,
            }
        }
    }

    fn overlaps(&self, a: usize, b: usize) -> bool {
        self.under(a, b) || self.under(b, a)
    }

    fn region(&mut self, name: Name, under: Option<usize>, shared: bool) -> Region {
        let top = self.place(under);
        let region = Region { memory: self.place(Some(top)), cursor: self.place(Some(top)), shared };
        self.regions.insert(name, region);
        region
    }

    /// The one rule: a write to `place` while someone else still in use holds a loan that meets it.
    fn write(&mut self, at: usize, place: usize, by: &[Name], live: &BTreeSet<Name>, what: &str) {
        let met = live.iter().filter(|h| !by.contains(h)).find(|h| {
            self.holds.get(*h).is_some_and(|loans| loans.iter().any(|l| self.overlaps(l.place, place)))
        });
        if let Some(holder) = met {
            self.errors.push((at, format!("{what} while `{holder}` holds it")));
        }
    }

    /// Takes from a region: a write of its cursor, unless the cursor is thread-safe.
    fn take(&mut self, at: usize, name: Name, live: &BTreeSet<Name>, what: &str) -> usize {
        let region = self.regions[name];
        if !region.shared {
            self.write(at, region.cursor, &[name], live, what);
        }
        self.place(Some(region.memory))
    }

    fn end(&mut self, at: usize, name: Name, by: &[Name], live: &BTreeSet<Name>, what: &str) {
        let region = self.regions[name];
        self.write(at, region.memory, by, live, what);
        self.write(at, region.cursor, by, live, what);
    }
}

/// The names `op` uses.
fn used(op: &Op) -> Vec<Name> {
    match op {
        Op::Make { .. } => vec![],
        Op::Child { of, .. } => vec![of],
        Op::Close(n) | Op::Read(n) | Op::Write(n) | Op::Grow(n) | Op::Reset(n) | Op::Join(n) | Op::Return(n) => vec![n],
        Op::Alloc { from, .. } => vec![from],
        Op::View { of, .. } => vec![of],
        Op::Keep { into, from } => vec![into, from],
        Op::Call { args, .. } | Op::Spawn { args, .. } => args.clone(),
    }
}

pub(super) struct Program {
    pub functions: HashMap<Name, Function>,
    /// What each function does to its arguments.
    summaries: HashMap<Name, BTreeSet<Effect>>,
}

impl Program {
    pub(super) fn new(functions: impl IntoIterator<Item = (Name, Function)>) -> Self {
        let functions: HashMap<Name, Function> = functions.into_iter().collect();
        let mut program = Program { functions, summaries: HashMap::new() };
        // round and round until no summary grows: it only ever does, so recursion ends
        loop {
            let mut changed = false;
            let names: Vec<Name> = program.functions.keys().copied().collect();
            for name in names {
                let effects = program.run(name).effects;
                if program.summaries.get(name) != Some(&effects) {
                    program.summaries.insert(name, effects);
                    changed = true;
                }
            }
            if !changed {
                return program;
            }
        }
    }

    /// What is refused in `root` and in what it reaches; a function nothing reaches is not looked at.
    pub(super) fn check(&self, root: Name) -> Vec<String> {
        let mut reached = vec![root];
        let mut found = Vec::new();
        let mut next = 0;
        while next < reached.len() {
            let name = reached[next];
            next += 1;
            found.extend(self.run(name).errors.into_iter().map(|(at, what)| format!("{name}:{at}: {what}")));
            for op in &self.functions[name].body {
                if let Op::Call { f, .. } | Op::Spawn { f, .. } = op
                    && !reached.contains(f)
                {
                    reached.push(f);
                }
            }
        }
        found
    }

    fn run(&self, name: Name) -> State {
        let function = &self.functions[name];
        let mut s = State::default();
        // what the caller lends: a region is its two places; a value is a block of a region of the caller's
        for param in &function.params {
            match *param {
                Param::Region(p) => {
                    s.region(p, None, false);
                }
                Param::Value(p) => {
                    let block = s.place(None);
                    s.holds.insert(p, vec![Loan { place: block, exclusive: false }]);
                }
            }
        }
        let index = |name: Name| {
            function.params.iter().position(|p| matches!(p, Param::Region(n) | Param::Value(n) if *n == name))
        };
        // which parameter a value came from, for the summary
        let mut from: HashMap<Name, BTreeSet<usize>> = HashMap::new();
        let mut made: HashMap<Name, usize> = HashMap::new();
        for (i, p) in function.params.iter().enumerate() {
            if let Param::Value(n) = p {
                from.insert(n, BTreeSet::from([i]));
            }
        }
        let body = &function.body;
        // a holder is in use until its last mention; a parameter the caller owns stays in use
        let live_after = |at: usize| -> BTreeSet<Name> {
            let mut live: BTreeSet<Name> = body[at + 1..].iter().flat_map(used).collect();
            live.extend(function.params.iter().filter_map(|p| match p {
                Param::Value(n) => Some(*n),
                Param::Region(_) => None,
            }));
            live
        };
        for (at, op) in body.iter().enumerate() {
            let live = live_after(at);
            match op {
                Op::Make { name, shared } => {
                    s.region(name, None, *shared);
                    s.own.push(name);
                }
                Op::Child { name, of } => {
                    let parent = s.regions[of];
                    s.write(at, parent.cursor, &[of], &live, "a second child of it is opened");
                    s.region(name, Some(parent.memory), parent.shared);
                    s.holds.insert(name, vec![Loan { place: parent.cursor, exclusive: true }]);
                    s.own.push(name);
                    if let Some(i) = index(of) {
                        s.effects.insert(Effect::Divide(i));
                    }
                }
                Op::Close(name) => {
                    s.end(at, name, &[name], &live, "a region ends");
                    s.holds.remove(name);
                    s.own.retain(|n| n != name);
                }
                Op::Alloc { name, from: region } => {
                    let block = s.take(at, region, &live, "an allocator is taken from");
                    s.holds.insert(name, vec![Loan { place: block, exclusive: false }]);
                    s.made_in.insert(name, region);
                    if let Some(i) = index(region) {
                        s.effects.insert(Effect::Take(i));
                        made.insert(name, i);
                    }
                }
                Op::View { name, of } => {
                    let loans = s.holds.get(of).cloned().unwrap_or_default();
                    s.holds.insert(name, loans);
                    if let Some(f) = from.get(of).cloned() {
                        from.insert(name, f);
                    }
                }
                Op::Read(_) => {}
                Op::Write(name) => {
                    for loan in s.holds.get(name).cloned().unwrap_or_default() {
                        s.write(at, loan.place, &[name], &live, "an element is written");
                    }
                    if let Some(i) = index(name) {
                        s.effects.insert(Effect::Write(i));
                    }
                }
                Op::Grow(name) => {
                    self.grow(&mut s, at, name, &live);
                    if let Some(i) = index(name) {
                        s.effects.insert(Effect::Grow(i));
                    }
                }
                Op::Reset(name) => {
                    s.end(at, name, &[name], &live, "it is reset");
                    if let Some(i) = index(name) {
                        s.effects.insert(Effect::Reset(i));
                    }
                }
                Op::Keep { into, from: kept } => {
                    let more = s.holds.get(kept).cloned().unwrap_or_default();
                    s.holds.entry(into).or_default().extend(more);
                    match (index(into), from.get(kept)) {
                        (Some(i), Some(sources)) => {
                            s.effects.extend(sources.iter().map(|&j| Effect::Keep { into: i, from: j }));
                        }
                        // kept by the caller's value, from a region of this function's
                        (Some(_), None) => {
                            for region in s.own.clone() {
                                s.end(at, region, &[region, kept], &BTreeSet::from([*into]), "its region ends with the function");
                            }
                        }
                        _ => {}
                    }
                }
                Op::Call { f, args, result } => self.apply(&mut s, at, f, args, *result, &live, &index, &mut from, &mut made),
                Op::Spawn { how, handle, f, args } => {
                    let summary = self.summaries.get(f).cloned().unwrap_or_default();
                    let mut held = Vec::new();
                    for (i, arg) in args.iter().enumerate() {
                        let writes = |e: &Effect| matches!(e, Effect::Reset(x) if *x == i);
                        if let Some(region) = s.regions.get(arg).copied() {
                            // being handed an allocator is holding a block of it: nothing may end its memory meanwhile
                            let handle = s.place(Some(region.memory));
                            held.push(Loan { place: handle, exclusive: false });
                            // what it resets it needs to itself; a thread needs the cursor it takes from too
                            if summary.iter().any(writes) {
                                held.push(Loan { place: region.memory, exclusive: true });
                                held.push(Loan { place: region.cursor, exclusive: true });
                            }
                            let takes = summary.iter().any(|e| matches!(e, Effect::Take(x) | Effect::Divide(x) if *x == i));
                            if *how == Start::Thread && takes && !region.shared {
                                held.push(Loan { place: region.cursor, exclusive: true });
                            }
                        } else {
                            held.extend(s.holds.get(arg).cloned().unwrap_or_default());
                        }
                    }
                    for loan in held.iter().filter(|l| l.exclusive) {
                        let others = live.clone();
                        let by: Vec<Name> = args.clone();
                        s.write(at, loan.place, &by, &others, "it is handed to what runs beside this");
                    }
                    // the handle holds it until it is joined
                    s.holds.insert(handle, held);
                }
                Op::Join(handle) => {
                    s.holds.remove(handle);
                }
                Op::Return(name) => {
                    if let Some(f) = from.get(name) {
                        s.effects.extend(f.iter().map(|&i| Effect::Borrows(i)));
                    }
                    if let Some(&i) = made.get(name) {
                        s.effects.insert(Effect::Made(i));
                    }
                    for region in s.own.clone() {
                        s.end(at, region, &[region], &BTreeSet::from([*name]), "its region ends with the function");
                    }
                    s.own.clear();
                }
            }
        }
        // a task or thread nobody joined holds what it was handed past the end of the function
        let end = body.len();
        let running: BTreeSet<Name> = body
            .iter()
            .filter_map(|op| match op {
                Op::Spawn { handle, .. } => Some(*handle),
                _ => None,
            })
            .filter(|h| s.holds.contains_key(h))
            .collect();
        for region in s.own.clone() {
            s.end(end, region, &[region], &running, "its region ends with the function");
        }
        s
    }

    /// A push on `name`: its block may move, and the new one is taken from the region it was made in.
    fn grow(&self, s: &mut State, at: usize, name: Name, live: &BTreeSet<Name>) {
        for loan in s.holds.get(name).cloned().unwrap_or_default() {
            s.write(at, loan.place, &[name], live, "its block may move");
        }
        if let Some(&region) = s.made_in.get(name) {
            let block = s.take(at, region, live, "an allocator is taken from");
            s.holds.entry(name).or_default().push(Loan { place: block, exclusive: false });
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn apply(
        &self,
        s: &mut State,
        at: usize,
        f: Name,
        args: &[Name],
        result: Option<Name>,
        live: &BTreeSet<Name>,
        index: &dyn Fn(Name) -> Option<usize>,
        from: &mut HashMap<Name, BTreeSet<usize>>,
        made: &mut HashMap<Name, usize>,
    ) {
        let mut borrowed = Vec::new();
        for effect in self.summaries.get(f).cloned().unwrap_or_default() {
            match effect {
                Effect::Take(i) => {
                    s.take(at, args[i], live, "an allocator is taken from");
                    s.effects.extend(index(args[i]).map(Effect::Take));
                }
                Effect::Divide(i) => {
                    let region = s.regions[args[i]];
                    s.write(at, region.cursor, &[args[i]], live, "a child of it is opened");
                    s.effects.extend(index(args[i]).map(Effect::Divide));
                }
                Effect::Reset(i) => {
                    s.end(at, args[i], &[args[i]], live, "it is reset");
                    s.effects.extend(index(args[i]).map(Effect::Reset));
                }
                Effect::Grow(i) => {
                    self.grow(s, at, args[i], live);
                    s.effects.extend(index(args[i]).map(Effect::Grow));
                }
                Effect::Write(i) => {
                    for loan in s.holds.get(args[i]).cloned().unwrap_or_default() {
                        s.write(at, loan.place, &[args[i]], live, "an element is written");
                    }
                    s.effects.extend(index(args[i]).map(Effect::Write));
                }
                Effect::Keep { into, from: kept } => {
                    let more = s.holds.get(args[kept]).cloned().unwrap_or_default();
                    s.holds.entry(args[into]).or_default().extend(more);
                }
                Effect::Borrows(i) => borrowed.extend(s.holds.get(args[i]).cloned().unwrap_or_default()),
                Effect::Made(i) => {
                    let region = s.regions[args[i]];
                    let block = s.place(Some(region.memory));
                    borrowed.push(Loan { place: block, exclusive: false });
                    if let Some(result) = result {
                        s.made_in.insert(result, args[i]);
                        made.extend(index(args[i]).map(|p| (result, p)));
                    }
                }
            }
        }
        if let Some(result) = result {
            let sources: BTreeSet<usize> = args.iter().filter_map(|a| from.get(a)).flatten().copied().collect();
            if !sources.is_empty() {
                from.insert(result, sources);
            }
            s.holds.insert(result, borrowed);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{Op::*, *};

    fn main(body: Vec<Op>) -> (Name, Function) {
        ("main", Function { params: vec![], body })
    }

    fn func(name: Name, params: Vec<Param>, body: Vec<Op>) -> (Name, Function) {
        (name, Function { params, body })
    }

    fn check(functions: Vec<(Name, Function)>) -> Vec<String> {
        Program::new(functions).check("main")
    }

    fn refused(case: &str, functions: Vec<(Name, Function)>) {
        assert!(!check(functions).is_empty(), "{case} should be refused");
    }

    fn accepted(case: &str, functions: Vec<(Name, Function)>) {
        let found = check(functions);
        assert!(found.is_empty(), "{case} should be accepted: {found:?}");
    }

    const ARENA: Op = Make { name: "a", shared: false };

    fn made(name: Name, from: Name) -> Op {
        Alloc { name, from }
    }

    fn call(f: Name, args: &[Name], result: Option<Name>) -> Op {
        Call { f, args: args.to_vec(), result }
    }

    fn start(how: Start, f: Name, args: &[Name]) -> Op {
        Op::Spawn { how, handle: "h", f, args: args.to_vec() }
    }

    #[test]
    fn reset_and_escape() {
        refused("read after reset", vec![main(vec![ARENA, made("v", "a"), Reset("a"), Read("v")])]);
        accepted("reset, never used again", vec![main(vec![ARENA, made("v", "a"), Read("v"), Reset("a")])]);
        let make = func("make", vec![], vec![ARENA, made("v", "a"), Return("v")]);
        refused("returned out of a local arena", vec![make, main(vec![call("make", &[], Some("x")), Read("x")])]);
        refused(
            "kept by an outer container",
            vec![main(vec![Make { name: "heap", shared: true }, made("out", "heap"), ARENA, made("v", "a"), Keep { into: "out", from: "v" }, Close("a"), Read("out")])],
        );
        let fill = func("fill", vec![Param::Value("out")], vec![ARENA, made("v", "a"), Keep { into: "out", from: "v" }]);
        refused(
            "kept by an inout argument",
            vec![fill, main(vec![Make { name: "heap", shared: true }, made("x", "heap"), call("fill", &["x"], None), Read("x")])],
        );
    }

    #[test]
    fn children() {
        let base = |rest: Vec<Op>| {
            let mut body = vec![ARENA, made("v", "a"), Child { name: "c", of: "a" }];
            body.extend(rest);
            body
        };
        refused("two children", vec![main(base(vec![Child { name: "d", of: "a" }, made("w", "c"), Read("w"), Close("c")]))]);
        refused("parent reset under a child", vec![main(base(vec![Reset("a"), Close("c")]))]);
        refused("an older container grows", vec![main(base(vec![Grow("v"), Close("c")]))]);
        accepted("an older element is read and written", vec![main(base(vec![Read("v"), Write("v"), Close("c")]))]);
        accepted("the child's own container grows", vec![main(base(vec![made("w", "c"), Grow("w"), Close("c"), Read("v")]))]);
        accepted("grown after the child", vec![main(base(vec![Close("c"), Grow("v"), Read("v")]))]);
        refused("a child's block used after it", vec![main(base(vec![made("w", "c"), Close("c"), Read("w")]))]);
    }

    /// Nothing is marked: what a function does to its arguments is read from its body, through any number of calls and recursion.
    #[test]
    fn summaries_are_inferred() {
        let push = func("push", vec![Param::Value("v")], vec![Grow("v")]);
        let twice = func("twice", vec![Param::Value("v")], vec![call("push", &["v"], None)]);
        let again = func("again", vec![Param::Value("v")], vec![Grow("v"), call("again", &["v"], None)]);
        for f in ["push", "twice", "again"] {
            refused(
                "growth through a helper",
                vec![push.clone(), twice.clone(), again.clone(), main(vec![ARENA, made("v", "a"), Child { name: "c", of: "a" }, call(f, &["v"], None), Close("c")])],
            );
        }
        // a helper that makes its result in the region it is given
        let make = func("make", vec![Param::Region("r")], vec![made("x", "r"), Return("x")]);
        refused("a helper's result after reset", vec![make.clone(), main(vec![ARENA, call("make", &["a"], Some("x")), Reset("a"), Read("x")])]);
        accepted("a helper's result before reset", vec![make, main(vec![ARENA, call("make", &["a"], Some("x")), Read("x"), Reset("a")])]);
        // a view handed through a function
        let first = func("first", vec![Param::Value("v")], vec![View { name: "e", of: "v" }, Return("e")]);
        refused("a view across a push", vec![first, main(vec![ARENA, made("v", "a"), call("first", &["v"], Some("e")), Grow("v"), Read("e")])]);
    }

    #[test]
    fn unreached_functions_are_not_checked() {
        let bad = func("bad", vec![], vec![ARENA, made("v", "a"), Reset("a"), Read("v")]);
        accepted("a bug nothing calls", vec![bad, main(vec![])]);
    }

    #[test]
    fn tasks_and_threads() {
        let reads = func("reads", vec![Param::Region("r")], vec![made("x", "r"), Read("x")]);
        let resets = func("resets", vec![Param::Region("r")], vec![Reset("r")]);
        for how in [Start::Task, Start::Thread] {
            refused("reset while another runs with it", vec![reads.clone(), main(vec![ARENA, start(how, "reads", &["a"]), Reset("a"), Join("h")])]);
            refused("it resets what the starter holds", vec![resets.clone(), main(vec![ARENA, made("v", "a"), start(how, "resets", &["a"]), Join("h"), Read("v")])]);
            accepted("reset after the join", vec![reads.clone(), main(vec![ARENA, start(how, "reads", &["a"]), Join("h"), Reset("a")])]);
        }
        // a thread holds the cursor it takes from; a task on the same thread does not
        accepted("two takers on one thread", vec![reads.clone(), main(vec![ARENA, start(Start::Task, "reads", &["a"]), made("v", "a"), Read("v"), Join("h")])]);
        refused("a thread and its starter take from one arena", vec![reads.clone(), main(vec![ARENA, start(Start::Thread, "reads", &["a"]), made("v", "a"), Read("v"), Join("h")])]);
        accepted(
            "a thread-safe cursor",
            vec![reads, main(vec![Make { name: "a", shared: true }, start(Start::Thread, "reads", &["a"]), made("v", "a"), Read("v"), Join("h")])],
        );
        // never joined: what it was handed cannot end with the function
        let holds = func("holds", vec![Param::Region("r")], vec![made("x", "r")]);
        refused("a local allocator given to a thread nobody joins", vec![holds, main(vec![ARENA, start(Start::Thread, "holds", &["a"])])]);
        // the rule asks who holds it, not who made it: with nothing held, a task may reset what it was handed
        accepted("a task resets an arena nobody else uses", vec![resets.clone(), main(vec![ARENA, start(Start::Task, "resets", &["a"]), Join("h")])]);
        let makes = func("makes", vec![], vec![ARENA, made("v", "a"), Return("v")]);
        refused("scratch handed out of a task", vec![makes, main(vec![call("makes", &[], Some("x")), Read("x")])]);
    }
}
