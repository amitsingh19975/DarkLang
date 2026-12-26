# Front-end architecture: stages, tasks and the worklist (draft)

Status: design only, nothing here is built. Written 2026-11-29. It builds on `frontend-syntax.md` (the language), whose
section 17 (tasks and the scheduler) and section 18 (the parser machine and the post-order tree) are taken as given. This
file is the compiler from source to DIL: every phase (lexing, parsing, declaring, checking, sizing, lowering, loading,
running comptime code, emitting) is a **stage** of a **unit**, done by a **task**, scheduled by one **worklist**. Work
that cannot go on yet is deferred, Jai's way: it saves its place, waits on a key, and resumes there once the key is
resolved.

Goals, in order: **fast** (a cold build of a large program in the time a C compiler takes to parse it; an edit in the
language server answered in milliseconds), **powerful** (any declaration may use any other in any order, compile-time
code runs anywhere, code is generated while the program is checked), **simple to reason about** (one task enum, one
worklist, one way to ask for anything, one graph for waits and errors).

## 1. The idea in one paragraph

Each unit (a file, a declaration, a package) has a **stage** that only goes up within a **generation**; code updated
during the build (by comptime code or the build program) starts a new generation of the units it changes and of what
read them, and their stages run again (7). A **task** produces one unit's next
stage. Anything a task needs is asked for as a **key**, "unit U has reached stage S", through one function, `need`: done
already, it goes on; not started, the task that makes it is created and run right there; otherwise the work is deferred
and the task **parks** on the key. When a stage is reached its key is **resolved**, and the tasks parked on it go back to
the **ready queue**, each exactly once, when the last thing it waits for is there. Checking walks a declaration's nodes
in post-order with a **cursor**, keeping a small list of the nodes it deferred, so saving a stage is saving a cursor and
a list. What is still parked when nothing is ready is the dependency graph, and it is the error report.

## 2. Units and stages

```text
File      Found -> Lexed -> Grammar -> Parsed -> Declared -> Imported
          (Grammar is published partway through the parse, when the file exports syntax)

Entity    Parsed -> Declared -> Header -> Sized -> Body -> Lowered -> Runnable
          (made by its file's Declared step)

Package   Found -> Declared -> Checked -> Lowered -> Emitted
```

**Entities** are the declarations: top-level ones, and every declaration nested in a body that others can reach by name
(a local function, a local type, a closure). A local variable is not an entity: it is a node of its function. A generic
used with types that need their own copy makes an **instance** entity (9).

| Stage | Produced by | Means | Asked for by |
|---|---|---|---|
| File `Lexed` | `LexTask` | tokens and interned identifiers | the parse |
| File `Grammar` | `ParseTask`, partway | the file's exported forms are registered | a syntax import of it |
| File `Parsed` | `ParseTask` | the post-order tree | declaring |
| File `Declared` | `DeclareTask` | an entity per declaration, the scope table filled | a name looked up in it |
| File `Imported` | `DeclareTask`, after waiting on each item import's module at `Declared` | every `use` checked (the module exists, the item exists and is visible) | the build, the checker |
| Entity `Declared` | the file's `Declared` | the name is in scope, its kind known | a pointer to it, an import, an overload set |
| Entity `Header` | `CheckTask` over the signature / fields | a function's signature, a type's fields and their types, a constant's type | a call, a field access, a struct literal, a trait check |
| Entity `Sized` | `SizeTask` | size, alignment, field offsets (DIL's `layout` rules) | a field by value, `sizeOf`, an array of it, a stack slot |
| Entity `Body` | `CheckTask` over the body | every node typed and resolved; no use after move (the check lowers the body to its core for this, `desugar::moved_reads`) | desugaring, a constant's value |
| Entity `Desugared` | `DesugarTask` | the body's core (`desugar::core::Body`): no sugar, calls resolved | lowering, inlining |
| Entity `Lowered` | `LowerTask` | its DIL function or type exists | `Runnable`, emitting |
| Entity `Runnable` | `LoadTask` | it and its callees loaded in the VM | `#run`, a form body, a predicate trait, a metaprogram |
| Package `Checked` | a counter | every reached entity at `Body` | the build program |
| Package `Emitted` | `EmitTask` | its `.dilm` or object written | the build |

A reference asks for the **lowest** stage it needs, which is what makes out-of-order code work: `next: Ptr(B)` needs only
`B: Declared`, so two types can point to each other; `b: B` by value needs `B: Sized`, and a struct that contains itself
by value is a wait cycle, reported as such (8).

## 3. Keys and stage tables

```rust
id!(FileId, EntityId, PackageId, TaskId, NodeId, TypeId);       // u32 newtypes, u32::MAX = none

#[repr(u8)] pub enum FileStage    { Found, Lexed, Grammar, Parsed, Declared }
#[repr(u8)] pub enum EntityStage  { Parsed, Declared, Header, Sized, Body, Lowered, Runnable }
#[repr(u8)] pub enum PackageStage { Found, Declared, Checked, Lowered, Emitted }

/// A unit's generation: 0 until comptime code or an edit updates the unit (7).
pub struct Gen(u32);

/// Every wait in the compiler is one of these: 12 bytes, Copy, hashable. A key names a generation, so resolving a stale
/// generation's key wakes nobody.
pub enum Key {
    File(FileId, FileStage, Gen),
    Entity(EntityId, EntityStage, Gen),
    Package(PackageId, PackageStage, Gen),
    Message(u32),                    // a metaprogram channel
}

/// One byte per unit; Release when a stage is advanced, Acquire when it is read.
pub struct Stages { file: boxcar::Vec<AtomicU8>, entity: boxcar::Vec<AtomicU8>, package: boxcar::Vec<AtomicU8> }

impl Stages {
    pub fn reached(&self, k: Key) -> bool { /* load the unit's byte, compare with the stage */ }
}
```

`boxcar::Vec` grows without moving what is in it, so units (instances, inserted code) can be added while others read,
without a lock: the same crate the value store uses.

## 4. Tasks

One enum, one slab of equal-size slots, dispatched by `match` (no `Box<dyn Task>`, no vtable call):

```rust
pub enum Step {
    Done,
    Wait(SmallVec<[Key; 4]>),        // park until all of these are resolved
    Yield,                           // time slice used: back to the end of the ready queue
    Fail,
}

pub enum AnyTask {
    Lex(LexTask), Parse(ParseTask), Declare(DeclareTask),
    Check(CheckTask),                // Header and Body: one machine over different node ranges
    Size(SizeTask), Lower(LowerTask), Load(LoadTask),
    Run(RunTask),                    // a `#run` or a metaprogram: a VM coroutine
    Emit(EmitTask),
}
```

The saved state of each:

```rust
pub struct LexTask     { file: FileId }                                   // never waits
pub struct ParseTask   { file: FileId, pos: u32, frames: Vec<Frame>, overlay_mark: u32 }   // spills frames only on a pause
pub struct DeclareTask { file: FileId }                                   // one walk over the top-level nodes
pub struct CheckTask   { entity: EntityId, range: NodeRange, target: EntityStage,
                         cursor: NodeId, deferred: SmallVec<[NodeId; 8]> }  // 5
pub struct SizeTask    { entity: EntityId, next_field: u16 }
pub struct LowerTask   { entity: EntityId }                               // never waits: Body asked for everything
pub struct LoadTask    { entity: EntityId, callees: Vec<EntityId>, next: usize }
pub struct RunTask     { entity: EntityId, node: NodeId, coroutine: VmCoroutine }
pub struct EmitTask    { package: PackageId }
```

### Who makes a task: lazily, on the first `need`

A stage's task is made when something first asks for that stage, so an entity nobody reaches is never checked or
lowered. A stage needs the earlier stages of its own unit the same way (`ParseTask` begins with
`need(File(f, Lexed))`, the body `CheckTask` with `need(Entity(e, Header))`), so the whole chain is pulled from one
request.

```rust
pub enum Gate { Ready, Wait(Key) }

impl Cx<'_> {
    pub fn need(&mut self, key: Key) -> Gate {
        if self.s.stages.reached(key) { return Gate::Ready }          // the common case: one load
        let task = *self.sched.producer.entry(key).or_insert_with(|| self.spawn_producer(key));
        if self.inline_ok(task) {                                    // not started, depth < 32, not on this thread's stack
            self.run_inline(task);                                   // work-first: its tables stay hot
            if self.s.stages.reached(key) { return Gate::Ready }
        }
        Gate::Wait(key)
    }

    fn spawn_producer(&mut self, key: Key) -> TaskId {
        match key {
            Key::File(f, FileStage::Lexed, _)                      => self.spawn(AnyTask::Lex(LexTask { file: f })),
            Key::File(f, FileStage::Grammar | FileStage::Parsed, _) => self.spawn(AnyTask::Parse(ParseTask::new(f))),
            Key::File(f, FileStage::Declared, _)                   => self.spawn(AnyTask::Declare(DeclareTask { file: f })),
            Key::Entity(e, EntityStage::Header, _)                 => self.spawn(AnyTask::Check(CheckTask::header(e))),
            Key::Entity(e, EntityStage::Sized, _)                  => self.spawn(AnyTask::Size(SizeTask::new(e))),
            Key::Entity(e, EntityStage::Body, _)                   => self.spawn(AnyTask::Check(CheckTask::body(e))),
            Key::Entity(e, EntityStage::Lowered, _)                => self.spawn(AnyTask::Lower(LowerTask { entity: e })),
            Key::Entity(e, EntityStage::Runnable, _)               => self.spawn(AnyTask::Load(LoadTask::new(e))),
            Key::Package(p, PackageStage::Emitted, _)              => self.spawn(AnyTask::Emit(EmitTask { package: p })),
            _ => unreachable!("made as a side effect of another stage"),
        }
    }

    /// The stage is reached: store it, and resolve its key and every lower stage's key of the same unit.
    pub fn advance(&mut self, key: Key) { /* stages.store(Release); for each newly reached stage: work.resolve(key) */ }
}
```

Running a not-started dependency **inline** means most forward references never pause: the callee's header is
checked right there, and the caller goes on. Pausing is for real contention (another thread has the task) and for
cycles. Inline depth is bounded (32); past it the caller defers instead, so a long chain cannot overflow the Rust stack.

### The build starts with one request

```rust
pub fn build(s: &mut Session, root: PackageId) {
    let mut sched = Scheduler::new();
    sched.spawn(AnyTask::Emit(EmitTask { package: root }));      // asks for the entry file, then what it reaches
    sched.run(s);
}
```

### Where waits come from

```text
a syntax import          ParseTask(A)  needs File(B, Grammar)          a parse waits on another file's parse
a form body that calls   ParseTask(A)  needs Entity(f, Runnable)       a parse waits on f checked, lowered and loaded
a name in another file   CheckTask(x)  needs File(B, Declared)
a call                   CheckTask(x)  needs Entity(f, Header)
a field by value         SizeTask(T)   needs Entity(U, Sized)
`#run g()`               CheckTask(x)  needs Entity(g, Runnable)
code insertion           RunTask       adds nodes: new entities at Parsed, and the waiting CheckTask resumes
```

## 5. The checker: a cursor and deferred nodes

A `CheckTask` owns one node range of one entity: the signature (or field list) for `Header`, the body for `Body`. The
tree is post-order, so the range is contiguous and the declaration node is its last.

```rust
pub enum Visit {
    Done(TypeId),
    Soft,                 // an untyped literal and its kind: the parent finishes it (5.3)
    Wait(Key),            // needs another unit's stage: defer this node on that key
    Blocked,              // a child, or a local it reads, is deferred: defer it, no key of its own
    Error,                // diagnostic recorded, node poisoned
}

impl CheckTask {
    fn resume(&mut self, cx: &mut Cx<'_>) -> Step {
        let mut keys = SmallVec::new();
        for id in std::mem::take(&mut self.deferred) { self.one(cx, id, &mut keys) }   // deferred first, in id order
        while self.cursor <= self.range.last {                                          // then the first walk goes on
            let id = self.cursor; self.cursor.0 += 1;
            self.one(cx, id, &mut keys);
        }
        if self.deferred.is_empty() { cx.advance(Key::Entity(self.entity, self.target, cx.gen(self.entity))); Step::Done }
        else { Step::Wait(keys) }
    }

    fn one(&mut self, cx: &mut Cx<'_>, id: NodeId, keys: &mut SmallVec<[Key; 4]>) {
        match visit(cx, id) {
            Visit::Done(t) => cx.side.done(id, t),
            Visit::Soft    => cx.side.soft(id),
            Visit::Error   => cx.side.poison(id),
            Visit::Wait(k) => { cx.side.defer(id); self.deferred.push(id); push_unique(keys, k) }
            Visit::Blocked => { cx.side.defer(id); self.deferred.push(id) }
        }
    }
}
```

`visit` reads the node, its children's side-table entries (already filled: post-order) and other units through `need`.
It never recurses. A deferred node's parent is `Blocked`, at the cost of one compare, and waits on no key of its own,
because the child's key wakes the task anyway. A resume revisits only the deferred nodes; descendants come before
ancestors in id order, so one sweep settles a whole chain.

### 5.1 Why post-order and side tables make this cheap

- **No recursion state.** Jai flattens each declaration into an array and walks it with an index for the same reason:
  the index is the whole stack. Our tree is already that array, so there is nothing to flatten.
- **No repeated work.** A done node keeps its answer in the side tables, dense vectors by node id:

  ```rust
  pub struct SideTables {          // one per file, sized once at the parse
      state:  Vec<NodeState>,      // Unvisited | Done | Soft | Deferred | Poison      1 B
      ty:     Vec<TypeId>,         // final or soft type                               4 B
      target: Vec<Target>,         // what a name or call resolved to (2-bit tag + index) 4 B
      coerce: Vec<Coerce>,         // the conversion the parent applied                1 B
      konst:  Vec<ConstRef>,       // a folded value, or none                          4 B
  }                                // 14 B per node
  ```
- **No scope stack.** Scopes are decided at parse time: each name-use node stores its scope id, a scope is a list of
  `(name, declaration node)` in source order, and a local resolves to the last declaration in its scope chain with a
  smaller node id. A deferred local declaration makes its uses `Blocked`, an internal wait that needs no key.

### 5.2 Stages inside one entity

A function's header and body are separate tasks over separate ranges, so `Header` is resolved as soon as the signature
is done and callers wake before the body is checked. A type's field walk resolves `Header`; its `SizeTask` resolves
`Sized`. A constant's body walk folds its value and resolves `Body`.

### 5.3 Expected types without a top-down pass

A node that wants the type its parent expects (an untyped literal `1`, an enum literal `.red`, a struct literal
`.{ x = 1 }`, `none`) is **soft**: it gets a soft type (`IntLit`, `EnumLit(name)`, `StructLit`, `NoneLit`). When the
parent is visited it knows the expected type and **finishes the child**: it writes the child's final type and
`coerce[child]`, and checks the fit. This is how Jai and Zig type untyped constants, and it keeps the walk one
bottom-up pass. A soft type nobody finishes takes its default at quiescence (8).

### 5.4 Order inside a body

The body is checked out of order but is still a program in order. Only three things could be seen out of turn, and they
are ordered explicitly:

- **`#run` and comptime calls** run when their node is visited and the callee is `Runnable`. A `#run` run for its effect
  (printing, registering) is ordered by node id: the task keeps an effects cursor and runs effects only up to the first
  deferred node.
- **Code insertion** (`#[...]`, code parameters, `@paste(.code)`) parses the new code into a **detached range**
  appended to the file's tree (new ids at the end), and the splice node points to its root. The walk treats that root as
  the splice node's child. Nothing is renumbered, so side tables never move.
- **Diagnostics** are kept per node and emitted sorted by source position when the entity is done (or at quiescence),
  so the output does not depend on wake order.

## 6. The worklist

Deferred work is pushed into the worklist, but **not back into the ready queue**: a task that cannot go on parks on the
keys it needs, and comes back only when they are resolved. A worklist that pushes blocked work straight back retries it
every round whether or not anything it needs changed, which is close to quadratic on code written in reverse order, and
at the end it cannot tell "waiting" from "stuck". Two structures, and a task moves between them only on a signal:

```rust
enum Where { New, Ready, Running, Parked, Done, Failed }

struct Parked {
    missing: u16,                        // keys not yet resolved
    keys: SmallVec<[Key; 2]>,            // kept for the error report
}

pub struct Worklist {
    ready:   VecDeque<TaskId>,                         // only tasks that can make progress
    waiting: HashMap<Key, SmallVec<[TaskId; 2]>>,      // the live edges: key -> who waits on it
    parked:  HashMap<TaskId, Parked>,
    place:   Vec<Where>,                               // per task
}

impl Worklist {
    /// Park `t` on `keys`. A key already resolved is not counted, so a task whose keys all resolved in the meantime
    /// goes straight back to `ready`: checking and parking are one step, and no wake-up is lost.
    pub fn park(&mut self, t: TaskId, keys: &[Key], resolved: impl Fn(Key) -> bool) {
        let mut p = Parked { missing: 0, keys: SmallVec::new() };
        for &k in keys {
            if resolved(k) || p.keys.contains(&k) { continue }
            self.waiting.entry(k).or_default().push(t);
            p.keys.push(k);
            p.missing += 1;
        }
        if p.missing == 0 { self.push_ready(t) } else { self.place[t.idx()] = Where::Parked; self.parked.insert(t, p); }
    }

    /// `key` is resolved: each task waiting on it has one key fewer missing, and goes to `ready` at zero. Waiters wake
    /// in the order they parked, so runs are reproducible.
    pub fn resolve(&mut self, key: Key) {
        let Some(waiters) = self.waiting.remove(&key) else { return };
        for t in waiters {
            let Some(p) = self.parked.get_mut(&t) else { continue };
            p.missing -= 1;
            if p.missing == 0 { self.parked.remove(&t); self.push_ready(t) }
        }
    }

    fn push_ready(&mut self, t: TaskId) {
        if self.place[t.idx()] != Where::Ready { self.place[t.idx()] = Where::Ready; self.ready.push_back(t) }   // at most once
    }
}
```

The rules:

1. **A task is woken once**, when the last key it waits for is resolved (the `missing` counter), not once per key.
2. **A task is in one place at a time** (`place`), so a key resolved twice, or two keys resolved in one round, cannot
   queue it twice.
3. **The unit of work is a task**, not a node. The nodes a task defers stay in its own list (5). A queue of nodes would
   cost more in queue traffic than the work it schedules; a queue of files would let one slow declaration hold up a file.
4. **The edges are the dependency graph, built only from what blocks.** Most references never make an edge: the stage is
   reached, or its task is run inline. `waiting` holds only the edges of tasks parked now, and an edge is removed when its
   key is resolved, so the graph is usually close to empty.

The run loop:

```rust
impl Scheduler {
    pub fn run(&mut self, s: &mut Session) {
        loop {
            while let Some(t) = self.work.pop() {
                let mut task = self.tasks.take(t);
                match task.resume(&mut Cx { s, sched: self, me: t }) {
                    Step::Done       => self.work.finish(t, true),
                    Step::Fail       => { self.work.finish(t, false); s.poison_target(&task) }
                    Step::Yield      => self.work.add(t),
                    Step::Wait(keys) => self.work.park(t, &keys, |k| s.stages.reached(k)),
                }
                self.tasks.put(t, task);
            }
            if s.quiescent_step(self) { continue }       // 8: defaults, idle messages
            s.report_stuck(&self.work);                   // 8: cycles and unresolved
            break;
        }
    }
}
```

A first version may use a simpler worklist with retry rounds and an epoch counter (a deferred item is retried only when
some stage advanced since it failed). It has the same interface (`park`, `resolve`, the loop), so switching to the keyed
form changes only the inside of `Worklist`. The keyed form is the target: it is the only one with no wasted retries, and
the only one whose leftovers explain themselves.

**Parallel.** `ready` becomes a deque per worker with stealing, `waiting` a concurrent map of small locked lists, and
`missing` an atomic. A task is run by one worker at a time (the `place` byte is claimed with a compare-and-swap).

## 7. Resuming, re-running, and generations

### Resuming

A task may pause and resume any number of times; each resume visits only its deferred nodes, so within one generation
every node is completed once and every stage advances once. What a stage publishes is final **for its generation**:
other tasks read its types, choose overloads against its signature and lower against its layout, and they record which
generation they read.

### Inserted code: no re-run

Code added during the build (`#[...]`, code parameters, `@paste(.code)`, `w.addSource`, a metaprogram adding a
declaration) changes nothing that was published. It is new nodes in a detached range: new entities that start at
`Parsed`, or more nodes for a task that is still walking (the splice node waits on the new range, 5.4). New
declarations can add names, so a lookup that already **failed** is the one thing that can change: misses are not final
until quiescence (9), so nothing that missed has been settled yet.

### Updated code: a new generation, and the stages run again

Comptime code may also **change** a unit that already went through stages: a metaprogram rewrites a function's body,
adds a field to a struct, replaces a declaration; the build program edits a source; a generated file is regenerated.
Then:

1. The changed unit gets a new **generation**: its stage goes back to the first stage the change affects (a body edit to
   `Parsed` of that body, a new field to `Declared` of the type), its side-table range is cleared, and its task for the
   new generation is made lazily, as any task (4).
2. Its dependents are found from the **read log**: every `need` that crossed units recorded `(reader, key, generation
   read)`, so the readers of the old generation are known. A reader is **invalidated** only if what it read changed:
   the new generation's interface hash for that stage is compared with the one it read (a body edit that keeps the
   signature does not touch callers' `Body`, only `Lowered` code that inlined it).
3. Invalidated readers go back to the stage that read it, in the new generation, and the same check spreads to their
   readers (a wave, stopped at every unit whose interface hash comes out the same: early cut-off).
4. Everything else keeps its results. The worklist does not care: an invalidated unit's task is simply made again and
   pushed, and tasks that need it park on its keys as usual.

```rust
pub struct UnitRecord {
    stage: AtomicU8,
    generation: u32,                        // bumped by an update; keys carry it (below)
    interface: [u64; STAGES],               // hash of what each stage published (header, layout, exported forms, ...)
}

/// One cross-unit read, recorded by `need` when it returns Ready (one push, per-worker log merged at the end of a task).
pub struct Read { reader: (UnitId, StageIdx), key: Key, generation: u32, hash: u64 }

pub struct ReadLog {
    by_target: HashMap<UnitId, SmallVec<[ReadId; 4]>>,     // who read this unit: the reverse edges an update walks
    reads: Vec<Read>,
}

fn update(s: &mut Session, sched: &mut Scheduler, unit: UnitId, from: StageIdx) {
    let mut wave = vec![(unit, from)];
    while let Some((u, st)) = wave.pop() {
        if !s.reset(u, st) { continue }                    // already at or below `st` in this generation
        for read in s.log.readers_of(u) {
            if read.key.stage() >= st && s.interface_changed(u, read.key.stage(), read.hash) {
                wave.push((read.reader.0, read.reader.1));
            }
        }
        sched.cancel_or_restart(u);                        // a running task of the old generation is told to stop
    }
}
```

### Side effects of comptime code

A `#run` whose inputs were invalidated runs again in the new generation. Its **value** is recomputed, so anything that
used it is updated by the same wave. Its **effects** (output, files written, messages sent) are not undone: they happen
again. So:

- An effect is recorded with the generation that produced it; a tool that collects output (diagnostics, generated
  files) keeps only the newest generation's, so a re-run replaces, not duplicates.
- Effects outside the compiler (printing, network) may repeat; that is documented, as it is for a build program that runs
  twice.
- Comptime code that reads a unit and then updates it (a reader that invalidates itself) is legal once per generation; a
  chain of updates that does not settle (a metaprogram that keeps changing what it reads) is stopped by a **generation
  limit** per unit (default 16) with an error naming the cycle of updates.

### When the build ends

Quiescence (8) needs no ready task **and no pending update**: an update arriving during the idle phase (a metaprogram's
answer to the idle message) starts a wave, and the loop goes on. A build is done when the worklist is empty, the idle
phase adds nothing, and no update is pending.

### Cost

- The read log is one small push per cross-unit `need` that was satisfied (not per node: reads inside a unit are side-table
  reads). It is kept only while updates are possible: a build with no metaprogram that updates code, and no language
  server, drops it after quiescence, and a build program can turn it off (`w.allowUpdates(false)`) to skip it entirely.
- An update costs the units it reaches, and stops at every interface hash that comes out the same, so a changed body
  usually re-runs only that body and its `Lowered` stage.
- The language server's edits are the same mechanism with the editor as the updater: an edit is an update of a file's
  generation (7 replaces a separate incremental path), and the `.dilm` cache key is the units' interface hashes.

## 8. Quiescence: defaults, idle, errors

When the ready queue is empty and nothing runs:

1. **Defaults.** Soft types nobody finished take their default (`IntLit` to the literal type the stdlib declares). Only
   those nodes are visited; the tasks that had them deferred resume.
2. **Idle.** Metaprograms get the idle message; one may add code (a detached range), which makes tasks ready.
3. **Errors.** What is still parked is the dependency graph (`Worklist::parked` and its keys). A cycle in it is a
   definition cycle (`A` contains `B` contains `A` by value; a constant that depends on itself; a parse waiting on a
   function whose file waits on that parse's grammar). A key nothing will produce is "unresolved" (a name no file
   declares, a stage a failed unit never reached). Each error points at the deferred node that asked, so the message is
   "`b: B` needs the size of `B`, which needs the size of `A`", with both locations.
4. If an update is pending (7), its wave runs and the loop goes on. Otherwise every task left is failed; its unit is
   marked reached with the **poisoned** flag, so whatever waits on it goes on with
   poison and reports nothing new (no cascades).

A failure does not stop other work: a poisoned unit's dependents skip their checks of it, and independent units finish,
so one build reports every independent error.

## 9. Names, overloads and generics

- **Declaring.** A file's `DeclareTask` makes an entity at `Declared` per top-level declaration and puts its name in the
  file's scope table (open addressing by interned identifier). A name looked up in another file waits on
  `File(f, Declared)`, never on a body.
- **Block scopes** (built 2026-11-30): a module's scope is a table (shared, long-lived, read by other files' tasks);
  a body's scopes are a parent chain the parser builds, `Tree::scopes` (`Scope { parent }`, linked by index, not by
  borrow, so a deferred node keeps working). A function, a block, a closure and an entry form open one; a local, a
  parameter, a pattern's binding and a local constant are `Tree::decls` in node order; a name inside a body has its
  scope as its data. A local resolves to the last declaration of its name, in its scope or one around it, with a
  smaller node id (`Tree::local`): post-order makes `x := x + 1` read the earlier `x`.
- **Imports** resolve as names: a `use` adds the target's table to the scope's import list. A miss in every reachable
  table defers on the `Declared` key of the files not declared yet (a lazy `.module` paste may add the name); it becomes
  "unresolved" only at quiescence.
- **Overload sets** are built when first used and cached per (name, scope): each member at `Header`, then ranked. The
  choice goes in `target[id]`. UFCS (`a.f(x)`) tries the members of `a`'s type, then functions in scope, cached by
  (type, name, scope).
- **Traits** are comptime functions (`frontend-syntax.md` 20): a predicate trait needs `Runnable`, a declarative one
  `Header`; answers are memoized by (trait, type, visible extensions).
- **Generics, lowered once when possible.** DIL has generics (`gen` dialect, `generics.md`). A generic whose body uses
  its parameters only through declared trait members and operations the `gen` dialect has is checked once against its
  bounds and lowered once as a generic DIL function; callers emit `func.call @f<i32>` and DIL or MLIR specializes. A
  generic whose body depends on its arguments at compile time (`#if` on `T`, a `#run` with `T`, a predicate trait, a
  value parameter used as a value) gets **instances**: an entity keyed by (generic, argument hash), made on first use and
  deduplicated in a concurrent table. An instance shares the template's node range and has its own side-table segment, so
  it costs its tables, not a tree.

## 10. Lowering to DIL

- `LowerTask` is one more walk over the body range, now with every side table full: a straight loop that emits DIL
  through the builder (`crates/dil/src/builder`) node by node, with a small stack of open blocks for `if`, loops, `defer`
  and `break@l`. It never waits.
- Functions lower independently, so lowering is parallel, and DIL's passes already shard by function. Types lower to DIL
  types once, cached by type id. Layout words come from `@repr(...)` (`struct` writes `reorder`, `@repr(c)` none,
  `@repr(packed)` `packed`; DIL `types.md`), and `@align(N | .cacheline | .falseSharing | .simd | .page | .pointer)`
  on a struct or field raises effective alignment, inserts explicit byte-padding fields into the lowered `Ir::Struct`
  so DIL/VM/MLIR/LLVM agree on offsets and size, and attaches `alignment` to over-aligned stack `llvm.alloca`s and globals.
- `LoadTask` reaches `Runnable` when the entity and its callees are lowered and the VM has loaded them (the lowered DIL
  is added as IR, not text).
- **Built so far** (`crates/frontend/src/lower`, `dark prog.dk --run main`):
  - **Generic DIL lowering (`lower/generic.rs`)**: eligible generic functions and generic struct extension methods (type-parametric functions and `extend Struct($A, ...)` methods without `#if`/`#for`/`#match`/`#run`/`#ir` or per-type drop glue) are lowered **once** as generic DIL `func.func`s with `!gen.t<i: bound>` parameters (`type`, `number`, or `integer` inferred from body ops). Supports generic-to-generic calls (`func.call @g<!gen.t<0>>(...)`), `sizeOf(T)`/`alignOf(T)` → `gen.sizeof`/`gen.alignof`, generic arithmetic/bitwise/comparison operators (`+%`, `-%`, `*%`, `&`, `|`, `^`, `==`, `!=`, `<`, `<=`, `>`, `>=`, and float `+`/`-`/`*`) → `gen.*` ops, generic structs/tuples/arrays, `bindings` on `func.call`, and `FrontendSpecializeHook` on DIL's `Context`. DIL and MLIR optimize the generic body once before specializing (`specialize` for the VM, `specialize-for-mlir` + `gen-specialize` for MLIR/native).
  - **Instance fallback**: generics with comptime branching (`#if`, `#for`, `#run`), `#ir`, ZST erasure, `Drop` types, or large by-pointer ABI arguments seamlessly fall back to one frontend `InstanceOf` per concrete argument set, queued from the roots and checked (`Body`) before lowering.
  - Literals, locals, parameters, calls and operators (`func.call` of the instance or generic), methods, `return`, `unsafe` and `#ir`.
  An `#ir` snippet's IR is parsed with the file (the parser keeps its tree in `Tree::ir`; its errors are the file's), and lowering
  converts it where it is (`Builder::ir_section`: an `scf.execute_region` whose region DIL's converter makes from that tree, with the parameters, its `%x = v` and its `!T = type` named), and every op carries
  `Loc::Source` of the `.dk` tokens (the file's buffer is in the IR context's `SourceRegistry`). A function whose body is only
  an `#ir` snippet is marked `inline` (always inlined). A generic body other than `#ir` waits for instance checking.

### Desugaring (built)

Between checking and lowering, `DesugarTask` makes a function's **core** (`crates/frontend/src/desugar`): a typed arena
per function (`Session::cores`), so lowering never reads the tree's sugar. Locals are numbered; operators and methods are
calls of the checker's choice (arguments in the parameters' order, `$U: type` kept as the written node, folded per
instance); `a += b` is `a = a + b`; an `if`/`else if` chain is nested `If`s; a string literal is a call of `fromString`
with its bytes; `#run`, constants and payload-less variants are `Const`; a member of a compile-time value is `Fold`
(folded per instance). Types stay open in a generic body and lowering makes them concrete per instance. What isn't
desugared yet is kept as the error, reported if lowering reaches the function.

Loops keep what lowering needs:
- **`Counted { var, start, end, step, inclusive }`** for a `for` over a range: `a..b`/`a..=b` written there gives its
  operands as the bounds; a `Range`/`RangeInclusive` value (well-known bindings) is read once by its fields. Other
  iterators go through `next` (not lowered yet: it needs enum payloads). The `len`/`at` protocol for adapters (map, zip,
  enumerate) and IR loop raising (`scf.while` to `scf.for`, affine raising) are later, as a safety net.
- **`While { cond }`** for `while` and `for { }`.
- **`exits`** on each: a `break`/`continue` of it or of a loop around it, or a `return`, leaves it.

Lowering picks the strongest form (`lower/expr.rs`):
- a `Counted` loop that doesn't exit is `affine.for` when both bounds are affine operands (constants; at the function's
  top level any value, a valid symbol; inside an affine loop its counters, valid dimensions), else `scf.for` (bounds cast to
  `index`); `..=` adds one to the end in `index`;
- a `While` that doesn't exit is `scf.while`;
- a loop that exits is `cf` blocks (header, body, latch, exit); a counted one keeps its counter in a slot and tests the end
  before stepping, so `a..=MAX` ends;
- inside an affine loop, an `if` whose condition is affine is `affine.if`: comparisons (`<`, `<=`, `>`, `>=`, `==`, `!=`) of
  integer expressions over the enclosing affine loops' counters and constants (`+`, `-`, `*` by a constant), joined by `&&`
  (one set, its constraints together); `!=` is `==` with the branches swapped. Its values are exact (no trap where the
  type's `+` would overflow). It crosses to MLIR as it is, so the body stays affine;
- any other `if` is `cf` branches to a join block, wrapped in `scf.execute_region` inside a structured loop's single-block
  body.
- `a && b` and `a || b` are `If`s (the right side only when it decides: `lazy = .rhs`), so `&&` of affine comparisons is
  read back as one set.

Locals assigned after their declaration live in rank-0 `memref` slots made at the function's start (no carried values
in any loop form); DIL's `mem2reg` promotes them. `()` has no run-time value anywhere: no parameter, argument or local;
an empty struct where a layout holds it.

### Compile-time arguments (built)

An argument of an attribute or directive that is computed (it holds a call or an operator: `@library(findLib("ssl"))`,
`@export(symbolFor("add"))`, `@import(lib, name = f("x"))`) is declared as an entity of its own, kind `Comptime`, whose node is
the expression. Its `Header` is a function of no parameters; its `Body` is the checker's walk over the expression (the root
settled to its default type); its `Runnable` is a `RunTask`: `lower_in` lowers it (as `comptime$<id>`) with everything it
calls, stopping with the keys it still needs (a body, a header: the task waits on them and lowers again, which makes the same
module), runs it on the session's VM, and keeps the value (`Session::comptime`). What reads the argument (a header) waits on its
`Runnable` through the folder (`Folder::computed`). A failure is E305 at the argument. A literal argument is read as written,
with no entity. Each argument runs once, when something reads it.

- **One VM.** The session's (`CompileVm`): what a run loaded stays, and a later run's module declares it and calls it by name
  (`lower_in(.., into_session_vm = true)` checks `Vm::has_function`). Names are the same in every module: a generic
  instance's number is the session's (`Loaded::instances`), a module's string globals are `str$<module>$<n>`.
- **Values back.** Read by the expression's type while the VM's memory is still the run's: integers (extended by width and
  sign), `bool`, floats, `()`, tuples, arrays (of bytes: `Bytes`), `str` and `Slice(u8)` as bytes, slices of integers and
  floats, structs (transparent ones too, generic instances by substitution), enums without payloads. A pointer, or an enum
  with a payload, is an error (E305).
- **`#run e` in code** (not in a quote) is the same: `DeclareTask` makes a `Comptime` entity for `e` (`Declarer::runs`). The
  enclosing body's walk jumps from `e`'s first node to the `#run` (`Walk::jumps`), so `e`'s nodes belong to its own walk;
  the `#run` waits on the entity's `Runnable` and takes `e`'s type. Lowering writes the value as constants
  (`lower/constant.rs`: integers, `bool`, floats, tuples, structs, payload-less enums, bytes as `Slice(u8)` or `str`); a
  constant read by name is written the same way (`answer :: #run f()`). A local of the function around it is E307.
- **Pure calls are cached.** Pure = the value depends on the arguments alone: no other library's function (`@import`), unless
  it is declared `@pure` (`FnHeader.pure`, lowered with a `pure` attribute), and no mutable global is reached, through
  anything called. Constants (globals marked `constant`, string bytes) may be read. Each
  loaded function's purity is kept (`Loaded::impure`: impure symbols, to a fixed point over calls), so a declared callee
  still counts. A pure call whose arguments fold (`Folder`) is cached by (function, argument types, argument values)
  (`Session::comptime_cache`); `Session::comptime_runs` counts real runs.

## 11. Data layout, speed and caching

- **Struct of arrays.** Units: kind, stage (atomic byte), file, range, name, flags, each its own array. Side tables per
  file are dense vectors by node id, allocated once at the parse (the node count is known), so a walk reads sequential
  memory.
- **Interned ids** (`u32`) for types, identifiers and strings; the interners are lock-free (the DIL value store's design).
- **No allocation on the hot path.** Walks write into preallocated side tables; deferred lists are inline up to 8;
  scratch (overload candidates, coercion search) is a per-worker bump arena reset per task.
- **Tasks are an enum in a slab**, about 96 bytes each; a pause allocates nothing unless more than 8 nodes are deferred
  (or the parser spills frames).
- **Parallel.** Work stealing over tasks. A task writes only its own unit's side-table range, so walks take no locks;
  reads of other units go through `need` (Acquire on the stage byte). Deterministic mode (one thread, FIFO by task id)
  is built first; parallel mode must give byte-identical output, which a test checks on every example.
- **Caching.** Every unit records the interface hashes it read (7's read log). A package's output is a `.dilm` keyed by its source hash and
  its dependencies' interface hashes; on a hit nothing in it is parsed.

### Targets (gates, measured on a 1 MLOC generated corpus and the stdlib)

| What | Target |
|---|---|
| Check (Declared to Body) | at least 1 M lines per second per core, cold |
| Lower to DIL | at least 2 M lines per second per core |
| Park and resume | under 100 ns each, and under 1% of check time on a program written in reverse order |
| Scaling | at least 0.8 per core up to 16 cores, on a program with independent files |
| Edit to diagnostics in the language server | under 10 ms for an edit in a function body |
| Memory | side tables under 32 bytes per node |

A **chaos mode** defers every node at least once (on a fake key resolved at once) and checks the output is identical to
a normal run: it is the test that the resumable machine is correct.

## 12. Files and data types

The crate's files and the data types not already given above. Stages, keys and `Gen` are in 3, the tasks in 4, the
checker in 5, the worklist in 6 and the read log in 7; they are referenced here, not repeated.

### 12.1 Files

```text
crates/frontend/src/
  lib.rs              compile(): phase 1 (build.dk), then phase 2 (the workspaces)
  session.rs          Session, Cx, need()/advance()
  ids.rs              FileId, PackageId, EntityId, NodeId, TypeId, TaskId, TagId, HandleId, ScopeId
  source/
    file.rs           SourceFile, line table, generation
    token.rs          Tokens (struct of arrays)
    lex.rs            LexTask
  syntax/
    tree.rs           Tree (post-order), NodeKind
    parse.rs          ParseTask (resumable frames)
    forms.rs          fn.syntax forms: the grammar table, Signature/Kind matching
    quote.rs          #code { } quotes, Code made by the compiler
  ast/
    side.rs           side tables per tree: type, state, resolution, mode
    ctx.rs            AstCtx
    views.rs          typed views (Call, Member, FnDecl, ...)
  units/
    entity.rs         Entities (struct of arrays), EntityKind, Flavour
    package.rs        Packages
    stages.rs         Stages, Gen, UnitRecord (3, 7)
    readlog.rs        ReadLog, the update wave (7)
  sched/
    task.rs           AnyTask, Step (4)
    worklist.rs       Worklist (6)
    quiesce.rs        defaults, Idle, cycle reports (8)
  names/
    scope.rs          scopes, `use`, @private
    resolve.rs        lookup, did-you-mean
    overload.rs       overload sets, ranking
  types/
    ty.rs             Type, TypeTable (interned)
    flags.rs          TypeFlags, compile-time-only inference and its chain
    header.rs         FnHeader, Param, GenericParam
    generic.rs        Instances, TypeFnMemo, the bake cache
    opaque.rs         `some Tr` results
    traits.rs         satisfaction, dyn, Display/Debug
    layout.rs         SizeTask (DIL's layout rules)
  check/
    visit.rs          CheckTask, Visit (5)
    expr.rs  stmt.rs  pattern.rs
    literal.rs        soft literals, FromBlock, FromInterpolation
    interp.rs         "{x:>8}" placeholders into an InterpPlan
    modes.rs          in/inout/out/move, borrow rules
    moved.rs          use after move, reported from what `desugar/moves.rs` finds on the core
    (desugar/place.rs: the places of the core and what each operand is used for, `place-checking.md`)
    exec.rs           ExecSide: where code runs, the compile-time-only check
  comptime/
    value.rs          CtValue, handles
    bindings.rs       the @compiler binding table, host functions
    run.rs            RunTask (a VM coroutine)
    bake.rs           $$, #known, bake()
  meta/
    tags.rs           TagIndex
    event.rs          EventSpec, MetaStage
    registry.rs       MetaRegistry, dispatch before publish
    change.rs         Change, apply
    select.rs         Select matching
    intercept.rs      the intercept loop
  build/
    workspace.rs      Workspace, Options
    program.rs        phase 1: compile and run build.dk
    cache.rs          .dilm cache keys
  lower/
    to_dil.rs         LowerTask
    types.rs          TypeId to a DIL type
    interp.rs         InterpPlan to writer calls
  diag/
    codes.rs          front-end error codes
    report.rs         chains ("through field X"), notes
  emit.rs             EmitTask
```

### 12.2 Session and context

```rust
pub struct Session {
    files: boxcar::Vec<SourceFile>,
    trees: boxcar::Vec<Tree>,              // files, quotes, inserted code
    sides: boxcar::Vec<Side>,              // one per tree
    entities: Entities,
    packages: Packages,
    types: TypeTable,
    stages: Stages,
    log: ReadLog,
    bindings: Bindings,
    handles: Handles,
    meta: MetaRegistry,
    tags: TagIndex,
    instances: Instances,
    type_fns: TypeFnMemo,
    workspaces: Vec<Workspace>,
    values: Arc<SharedValueStores>,        // identifiers, strings (lock-free)
    dil: dil::Module,
    vm: VmHandle,
    diags: DiagSink,
}

/// What a task sees: the session, its own scratch, and who is reading (so `need` logs the read).
pub struct Cx<'a> {
    s: &'a Session,
    scratch: &'a mut WorkerScratch,        // bump arena, reset per task
    task: TaskId,
    reader: (UnitId, StageIdx),
}

pub enum Need { Ready, Wait(Key) }
impl Cx<'_> {
    pub fn need(&mut self, k: Key) -> Need;     // Ready also logs (reader, key, gen, interface hash)
    pub fn advance(&mut self, k: Key);          // runs the stage's meta functions first (12.10)
}
```

### 12.3 Source and tokens

```rust
pub struct SourceFile {
    package: PackageId,
    path: StrId,
    text: Arc<str>,
    lines: Vec<u32>,
    generation: Gen,
}

pub struct Tokens {                        // struct of arrays, built by LexTask
    kind: Vec<TokenKind>,                  // u8
    start: Vec<u32>,
    len: Vec<u16>,
    value: Vec<u32>,                       // ident / string / number id, by kind
}
```

### 12.4 Tree, side tables, AstCtx

```rust
/// Post-order: a node's children are the subtrees just before it, so a body is a contiguous range and its
/// declaration node is last. The shared CST (`dark_lang_common::cst`, the IR's parser uses it too): a node's children
/// are its tokens and sub-nodes in source order, packed 4 bytes each, so the tree is lossless.
pub struct Tree {
    pub cst: Cst<NodeKind>,                // CstNode { kind, children, token: TokenSpan, data }; NodeKind is u8
    origin: TreeOrigin,                    // File(FileId) | Quote(HandleId) | Inserted { by: EntityId, change: u32 }
}

#[repr(u8)] pub enum NodeState { Unvisited, Soft, Deferred, Done, Poison }

/// Sized once at the parse (the node count is known); a task writes only its own range.
pub struct Side {
    ty: Vec<TypeId>,
    state: Vec<NodeState>,
    res: Vec<Resolution>,
    mode: Vec<ValueMode>,                  // place or value; in/inout/move
    extra: HashMap<NodeId, NodeExtra>,     // rare: coercions, an InterpPlan, the matched form
}

pub enum Resolution {
    None,
    Local(u32),
    Entity(EntityId),
    Field { owner: TypeId, index: u16 },
    Variant { owner: TypeId, index: u16 },
    Overload(OverloadId),
    Builtin(BindingId),
}

pub struct AstCtx<'a> {
    tree: &'a Tree,
    tokens: &'a Tokens,
    side: &'a Side,
    values: &'a SharedValueStores,
    types: &'a TypeTable,
}

/// Typed views: a node id and the context, nothing copied.
pub struct Call<'a>   { cx: &'a AstCtx<'a>, id: NodeId }
pub struct FnDecl<'a> { cx: &'a AstCtx<'a>, id: NodeId }
impl<'a> Call<'a> {
    pub fn callee(&self) -> Expr<'a>;
    pub fn args(&self) -> impl Iterator<Item = Arg<'a>>;
}
```

One tree per origin (a file, a quote, inserted code), so inserted code is a new unit and nothing is parsed again (7).

### 12.5 Entities and headers

```rust
pub struct Entities {                      // struct of arrays; boxcar, so instances are added while others read
    kind: boxcar::Vec<EntityKind>,
    name: boxcar::Vec<IdentId>,
    tree: boxcar::Vec<TreeId>,
    range: boxcar::Vec<NodeRange>,
    scope: boxcar::Vec<ScopeId>,
    flags: boxcar::Vec<EntityFlags>,
    header: boxcar::Vec<OnceLock<HeaderId>>,
}

pub enum EntityKind {
    Function(Flavour),
    Struct, Enum, Union, Trait, Constant, TypeAlias, Form,
    Instance { of: EntityId, args: ArgsId },
}

pub enum Flavour { Plain, Ir, Syntax, Op, Trait }

bitflags! { pub struct EntityFlags: u16 {
    const PUBLIC        = 1 << 0;
    const PRIVATE_FILE  = 1 << 1;
    const COMPTIME      = 1 << 2;         // struct.comptime / enum.comptime / union.comptime
    const COMPILER      = 1 << 3;         // has an @compiler binding
    const GENERIC       = 1 << 4;
    const BAKES         = 1 << 5;         // has a $$ parameter
    const META          = 1 << 6;         // its first parameter type is an event
    const CODE_PARAMS   = 1 << 7;         // runs at each call (assert)
}}

pub struct FnHeader {
    generics: Vec<GenericParam>,
    params: Vec<Param>,
    result: ResultTy,
    error: Option<TypeId>,                // the E of Result(T, E)
    ctx: CtxUse,                          // takes ctx, or @contextless
}

pub struct Param {
    name: IdentId,
    ty: TypeId,
    mode: ParamMode,                      // in, inout, out, move
    kind: ParamKind,
    default: Option<NodeId>,
}

pub enum ParamKind {
    Run,                                  // x
    Const,                                // $x: known at compile time
    Bake,                                 // $$x: baked if known, else run time
    Code,                                 // Code: the argument is quoted
    Pack,                                 // ...xs
}

pub enum ResultTy { Ty(TypeId), Some(OpaqueId) }

pub enum GenericKind {
    Type { bounds: SmallVec<[TraitRef; 2]> },   // $T, $T: Tr
    Value(TypeId),                              // $N: usize
    TypeFn { kind: TypeId },                    // $F: fn(type) -> type
    Generic,                                    // $g: Generic (rank 2, compile time)
}
```

### 12.6 Types

```rust
pub enum Type {
    Int { bits: u16, signed: bool },
    Float(FloatKind),
    Bool, Never, Unit, Str, TypeType,
    Ptr { to: TypeId, mutable: bool },
    Array { elem: TypeId, len: u64 },                   // a fixed array's storage; Slice, Array, Map are library types
    Tuple { elems: ListId, names: Option<ListId> },     // (A, B), or a named tuple (x: A, y: B): the names are fields
    Fn(FnTyId),                                         // a partial (`f(_, 1)`) is a closure of this type
    Nominal { entity: EntityId, args: ArgsId },         // struct, enum, union, opaque; Option(T), Result(T, E) are enums
    Dyn(TraitSetId),
    Some(OpaqueId),
    Any,
    Param(GenericParamId),
    Range { base: TypeId, lo: ConstId, hi: ConstId },
    Ir(dil::TypeId),                                    // IR types written in the language
}

pub struct TypeTable {
    types: boxcar::Vec<Type>,
    dedup: DashMap<Type, TypeId>,
    flags: boxcar::Vec<AtomicU16>,                      // TypeFlags, set at Header
    why: DashMap<TypeId, ComptimeWhy>,                  // only for compile-time-only types
}

bitflags! { pub struct TypeFlags: u16 {
    const COMPTIME_ONLY = 1 << 0;         // inferred: holds a root
    const ROOT          = 1 << 1;         // the compiler binding says so, or the .comptime variant
    const COPY          = 1 << 2;
    const HAS_DROP      = 1 << 3;
    const DISPLAY       = 1 << 4;         // has Display (else `{x}` is an error)
}}

/// One link of the error chain: "Change holds Code through payload `add`".
pub struct ComptimeWhy { root: TypeId, via: TypeId, at: Via }
pub enum Via { Field(u16), Payload(u16), Element, Arg(u8) }
```

### 12.7 Where code runs

```rust
/// Decided per function at Header. Host code (#run, meta functions, build.dk, form builders, functions with Code
/// parameters) uses compile-time-only types freely; Target code may not.
pub enum ExecSide { Host, Target, Either }
```

A value or a call of a `COMPTIME_ONLY` type in `Target` code is an error whose chain comes from `TypeTable.why`
(`frontend-syntax.md` section 4). The flags are set once, at Header; the chain is kept only for the types that need it.

### 12.8 Generics, type functions, bake, `some`

```rust
pub enum ArgValue { Type(TypeId), Value(ConstId), Fn(EntityId) }

pub struct Instances {
    map: DashMap<(EntityId, ArgsId), EntityId>,         // one instance per argument list
    baked: DashMap<EntityId, AtomicU8>,                 // $$ instances so far: cap 16, then the run-time version
}

/// A type function's result is interned per (function, args), so one application is one type.
pub struct TypeFnMemo { map: DashMap<(EntityId, ArgsId), TypeId> }

/// A `some Tr` result: the hidden type is filled at the function's Body; a caller that needs it sized waits on
/// Key::Entity(func, Body).
pub struct OpaqueResult { func: EntityId, bound: TraitSetId, hidden: OnceLock<TypeId> }
```

Instances, baked constants and type functions share one shape, a `(function, args)` key into a concurrent map, so
they take no lock and give the same ids in deterministic and parallel mode.

### 12.9 Compile-time values, handles, bindings

```rust
pub enum CtValue {
    Int(ConstId), Float(ConstId), Bool(bool), Str(StrId), Type(TypeId),
    Aggregate(ListId),
    Handle(Handle),
}

/// The compiler's opaque types (Code, Decl, Token, Span, Workspace, ...). A handle names a generation, so a stale
/// one is caught.
pub struct Handle { kind: HandleKind, id: u32, gen: Gen }

pub struct CodeData { tree: TreeId, range: NodeRange, scope: ScopeId }

pub struct Bindings {
    by_path: HashMap<&'static str, BindingId>,          // "Meta.Decl.name"
    entries: Vec<Binding>,
}

pub enum BindingKind {
    Type { comptime_root: bool },
    Fn(HostFn),
    Variant, Field, Literal(LiteralHook),
}

pub type HostFn = fn(&mut HostCx<'_>, &[CtValue]) -> Result<CtValue, HostError>;
```

### 12.10 Meta functions

```rust
pub struct TagIndex {
    by_tag: DashMap<TagId, Vec<EntityId>>,
    by_entity: DashMap<EntityId, SmallVec<[(TagId, ConstId); 2]>>,
}

pub struct MetaFn { entity: EntityId, event: EventSpec, from: Activation, args: ListId }

pub struct EventSpec {
    stage: MetaStage,
    kinds: DeclKindSet,                   // .function | .record | ... | .any
    tagged: Option<TagId>,
    nodes: NodeKindSet,                   // Checked(K, nodes = [...])
}

pub enum MetaStage {
    Declared, Header, Sized, Checked, Lowered,
    Missing(MissingKind), All(EntityStage), Diagnostic, Output,
}

pub enum Activation { Attr(EntityId), OnTag(PackageId), Use(Select) }

/// Dispatch is a table lookup by (stage, kind), then a tag-bit test; only `Select.filter` runs code.
pub struct MetaRegistry {
    by_stage: [Vec<MetaFnId>; META_STAGES],
    fns: Vec<MetaFn>,
}

pub enum Change {
    None,
    Add(Handle), Replace(Handle), Rewrite(Handle),
    RewriteEach(EntityId),
    Provide(Handle),
    Passes(StrId),
    File { path: StrId, bytes: BytesId },
    Note(StrId), Hint { text: StrId, fix: Option<StrId> }, Fold(StrId),
    Section { name: StrId, bytes: BytesId },
    Symbol { name: StrId, value: u64 },
    Many(Vec<Change>),
}
```

`advance(Entity(e, stage))` publishes in four steps:

1. The task finishes the stage; the key is not resolved yet.
2. The matching meta functions run as `RunTask`s; the waiters stay parked.
3. Their `Change`s are applied: inserted code becomes new units, a rewrite resets `e` within the same generation.
4. The key is resolved, so nothing ever read the old version.

With no meta function for a stage, step 2 is one load of an empty `by_stage` slot.

### 12.11 Build program and the intercept loop

```rust
pub struct Workspace {
    name: StrId,
    target: Target,
    mode: BuildMode,
    options: Options,                     // set by w.set(.{...})
    packages: Vec<PackageId>,
    core: Option<PackageId>,              // the language's minimum (forms, types, operators); none in a bare build
    std: Option<PackageId>,               // the standard library on core; none without a stdlib
    trusted: Vec<PackageId>,              // the trusted syntax list (core, std by default): forms active in every later package
    uses: Vec<MetaFnId>,
    grants: Vec<(PackageId, Capability)>,
    parent: Option<WorkspaceId>,
}

pub struct Intercept { want: EventKindSet, select: Select, held: VecDeque<HeldEvent> }

/// The held key stays unresolved until `e.reply(change)`.
pub struct HeldEvent { event: EventData, holds: Key }
```

### 12.12 Printing

```rust
/// What check/interp.rs makes of "{n} items in {ms:.2} ms"; lower/interp.rs turns it into writer calls.
pub struct InterpPlan {
    pieces: Vec<StrId>,
    holes: Vec<Hole>,
    lands: Landing,                       // Str (all folded) | String | Text parameter
}

pub struct Hole {
    value: NodeId,
    style: FormatId,                      // the interned compile-time Format: style, fill, align, sign, ...
    width: Option<NodeId>,
    precision: Option<NodeId>,
}
```

### 12.13 Lowering

```rust
pub struct LowerCx<'a> {
    cx: Cx<'a>,
    b: dil::Builder<'a>,
    types: &'a DashMap<TypeId, dil::TypeId>,   // the struct word (none, reorder, packed) comes from the type
    locals: Vec<dil::ValueId>,
}
```

## 13. A worked example

```text
main :: fn() {
    p := make(3)              // a call of `make`, declared below
    print(p.next.x)           // a field of `Node`, declared below
}
make :: fn(x: i32) -> Node = .{ x = x, next = null }
Node :: struct { x: i32, next: Ptr(Node) }
```

1. `EmitTask` needs `File(main.dark, Declared)`: `DeclareTask` is made and run inline; it needs `Parsed`, so `ParseTask`
   is made and run inline; that needs `Lexed`, so `LexTask` runs. Entities `main`, `make`, `Node` are at `Declared`.
2. `EmitTask` needs `Entity(main, Lowered)`, which pulls `main`'s `Body`. At `make(3)` the checker needs
   `Entity(make, Header)`: not started, so its header task runs inline, needing only `Node: Declared`. Done, typed `Node`.
3. At `p.next.x` it needs `Entity(Node, Header)`: run inline, its fields need `i32` and `Ptr(Node)` (only `Declared`). Done.
4. `main` finishes with nothing deferred; nothing parked. `make`'s body and `Node`'s layout run when lowering asks.

The deferral path: had another worker been running `make`'s header task in step 2, the call node would have been
deferred on `Entity(make, Header)`, the walk would have gone on, `main` would have parked on that one key, and it would
have revisited only that node and its parents when the key was resolved.

## 14. Build order

1. Keys, stage tables, the task enum and slab, the keyed worklist, deterministic mode; a fake checker in which each node
   waits on a random earlier unit. The chaos test and the stuck-graph errors work here first.
2. Lexing, parsing (the §18 machine) and declaring as tasks; syntax imports waiting on `Grammar`.
3. Headers and sizes for structs, functions and constants; layout through DIL's rules.
4. Bodies: names, locals, calls, soft types, coercions, `if` and loops; lowering to DIL; running on the VM.
5. `#run` and comptime calls (`Runnable`), the effects cursor, defaults and the idle phase.
6. Generics: the lower-once path, then instances.
7. Code insertion (detached ranges), metaprograms as `RunTask`s.
8. Updates: generations, the read log, invalidation waves, effects by generation, the generation limit.
9. Parallel mode, `.dilm` caching keyed by interface hashes, the language server as an updater.

Each step ships with its gate from 11.

## 15. Open

1. Whether a function's header and body should be two entities (simpler keys) or one entity with two tasks (as written).
2. The exact soft types: is a closure with untyped parameters soft, or does it wait for the call's overload choice?
3. How much overload resolution may run inline before deferring (a bound on the work per `need`).
4. The interface hash of a generic that may move between the lower-once path and instances (9).
5. Whether a `#run` for its effect may run before an earlier deferred node, as an opt-in.
6. Whether the first version ships the epoch worklist (6) or goes straight to the keyed one.
7. Which stage an update goes back to for each kind of change (a renamed field, a new overload, a changed default), and
   whether a metaprogram may update a unit while that unit's own task is running (proposed: no, it waits for the
   task's next pause).
8. The generation limit's default, and whether an update that changes nothing (same hashes) counts toward it.
