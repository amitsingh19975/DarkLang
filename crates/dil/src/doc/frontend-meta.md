# Compile-time metaprogramming (draft)

Status: design; built so far only the declaration and checking of tags (section 3): `tag()`, `tag(T)`, `tag(..fieldsOf(T))`, and
`#[x(...)]` on declarations and members checked against them or against a meta function's parameters (E359). A reflected struct member answers
`tag(t)`, `defaultValue(F)` and `doc()` at compile time (`#for m in r.members`), which is enough for a generic function to read
a struct's marks. No meta function runs, and a declaration's own tags can't be read. The rest is design. Written 2026-11-29, restarting the compile-time API from its goals. It replaces the `#[...]`
role rules of `frontend-syntax.md` section 40 (quotes, `#insert( )`, `#run`, `Code` and hygiene stay as they are there) and fits the task model of
`frontend-arch.md` (stages, `need`, the worklist, generations).

## 1. Goals

1. **As powerful as Jai's build-time interception, or more.** Everything a Jai metaprogram can see or do through its message loop must be
   possible: see every declaration and every typed body, add code at any time, change function bodies after they are checked, decide from
   the whole program, react to errors, run steps around linking, drive several builds.
2. **Easy.** Four ideas cover it: a **tag** marks a declaration, a **meta function** runs on a declaration at a stage and returns a
   **change**, and the **build program** chooses what runs where. Ordinary code, typed, completable in an editor.
3. **No compile-time cost from the feature itself.** What is not used costs nothing; what is used costs one task per matching declaration,
   runs in parallel, is cached, and never makes the compiler redo published work.

## 2. The model in five lines

```text
test   :: tag()                                     // a tag: a typed mark on a declaration, with optional data
#[test] addsTwo :: fn() { ... }                     // tagging: no code runs

debug  :: fn(t: Header(.record)) -> Change { ... }  // a meta function: its parameter says which declarations and at which stage
#[debug] Point :: struct { ... }                    // applying it to one declaration
w.use(overflowChecks, in = .{ package = app })     // or, in build.dk, to many
```

A meta function, and the build program, are ordinary programs the compiler runs: their own control flow is plain `match`, `for` and `if`
over ordinary values (an event, a node, a diagnostic). The `#` forms (`#match`, `#for`, `#if`) appear only inside a quote `#code { ... }` or at item
level of the program being compiled, where they choose what code exists (`#for f in #insert(fields) { ... }` writes one line per field).

The types are declared in the stdlib: `meta.dk` holds what meta functions use (tags, the events, `Change`, `Decl`, the typed nodes) and
`compiler.dk` what the build program uses (`Workspace`, `Select`, options, the intercept loop). They are compile time only
(inferred from the compiler's roots, `frontend-syntax.md` section 4) and the compiler's data is reached through opaque handles and `@compiler` getters, so payloads are read with
calls: `f.decl().name()`, `t.members()`. Nothing is copied, and nothing is computed until it is asked for.

A meta function's **parameter type** is the event it runs on (which kind of declaration, how much is known about it); its **result** is what it
changes. The compiler runs it as a task when the event happens for a matching declaration, applies the change before anyone else reads that
stage, and moves on.

## 3. Tags

```text
test   :: tag()                                     // no data: a Tag(())
route  :: tag(Route)                                // with data: #[route(.get, "/users")] builds a Route from the arguments
Route  :: struct { method: Method, path: str }

d.has(test)          -> bool
d.tag(route)         -> Option(Route)                      // the data written at the declaration
```

- A tag is a declaration like any other: imported, named, documented, private or public. `#[x]` above a declaration is a tag when `x` is a
  `Tag(T)` (made by `tag(T)`), and an application when `x` is a meta function (5). Several may be written: `#[route(.get, "/users"), trace]`.
- Tagging runs no code and costs one entry in the compiler's tag index (a list of declarations per tag), which is what makes "every
  declaration tagged `test`" a lookup instead of a scan.
- Tags replace user `@attributes` (which stay the compiler's own) and the registries of the earlier drafts: the data lives on the
  declaration, and a meta function over `All(...)` reads it.

## 4. Meta functions: events and changes

### Events: what the parameter type means

| Parameter type | Runs | Knows | May return |
|---|---|---|---|
| `Declared(K)` | when the declaration exists | name, kind, tags, place, doc, the syntax as written (`code()`) | `.replace`, `.add` |
| `Header(K)` | when its signature or fields are known | `sig()` (functions); `type()`, `info()`, `members()` (types) | `.replace`, `.add` |
| `Sized(K)` | when its layout is known | `size()`, `align()`, members with offsets | `.add` |
| `Checked(K, nodes = [...])` | after its body is checked, before the body is published (functions, constants) | `body()` (typed nodes), `locals()`, `facts()` | `.rewrite`, `.replace`, `.add` |
| `Lowered(K)` | after it is lowered to DIL, before it is published | `ir()` | `.passes`, `.add` |
| `Missing(.member \| .name, name = ...)` | when a lookup finds nothing | `name()`, `owner()`, `span()` | `.provide` |
| `All(S, K, tagged = ...)` | once, when every matching declaration has reached stage `S` | `items()`, in source order | `.add`, `.file`, `.rewriteEach` (8) |
| `Diagnostic` | when an error or warning is reported | `kind()`, `code()`, `message()`, `span()`, `name()`, `owner()` | `.note`, `.hint` (`.fold` in the intercept loop) |
| `Output` | before the executable or library is written | `target()`, `symbols()` | `.section`, `.symbol` |

`K` is a `DeclKind` value, named as the type records name them: `.function`, `.record` (a struct), `.variants` (an enum), `.type` (any type),
`.constant`, `.any`; `S` is a `Stage`: `.declared`, `.header`, `.sized`, `.checked`, `.lowered`. Every event type also takes `tagged = t`
(`Header(.record, tagged = component)`): the filter is then a lookup in the tag index, and no code runs for untagged declarations. A meta
function may also take parameters after the
event (`retry :: fn(f: Header(.function), times: u32 = 3)`), filled from `#[retry(times = 5)]` or from `w.use(retry, times = 5, in = ...)`.

Every payload has `decl()`: a `Decl` with `name()`, `ident()`, `span()` (compile time), `loc()` (the run-time `Loc` of it), `package()`,
`doc()`, `isPublic()`, `has(tag)` and `tag(t)`. Then the getters its stage allows, as the table says; `declOf(x)` gives the `Decl` of a type
or a function value. In a `.replace`, `value()` is the value as it was before the replacement, so a wrapper calls it. Every handle prints
(`frontend-syntax.md` section 46): `{d}` is a declaration's name, `{d:?}` its kind, name and place, `{f.body()}` the code, `{span}` the
place; so `error("`{d}` must not allocate")` and `w.log("{f:?}")` need nothing more.

### Changes: what the result means

```text
Change :: enum.comptime {
    none,
    add(Code),              // new declarations, placed after the subject (same module, a generated file)
    replace(Code),          // the subject's new value; its later stages are computed from it
    rewrite(Code),          // the subject's new body, same signature (Checked only); `body().map(...)` makes one
    rewriteEach(fn(f: Checked(.any)) -> Option(Code)),   // a new body per matched function (All over .checked only, 8)
    provide(Code),          // the missing declaration (Missing only)
    passes(str),            // a DIL pipeline run on this function (Lowered only)
    file(FileOut),          // an output file under the build directory: .{ path, bytes }
    note(str),              // added to the diagnostic (Diagnostic only)
    hint(Hint),             // a suggestion, with a replacement for the marked span: .{ text, fix } (Diagnostic only)
    fold(str),              // show the diagnostic once and count the rest (intercept loop only)
    section(SectionOut), symbol(SymbolOut),      // Output only
    many(Slice(Change)),
}
```

A result an event doesn't allow is a compile error in the meta function, at its `return` ("`.rewrite` needs a `Checked` event; this one runs
at `Header`"). Errors and warnings are reported from any meta function with `error(msg, at = ...)` and `warn(...)`; with no `at` they point
at the subject.

### The one rule that keeps it fast and safe

**A change is applied before the stage it belongs to is published.** A `Header` replacement is the header everyone reads; a `Checked`
rewrite is the body everyone reads; nothing ever read the old version, so nothing is invalidated and nothing runs twice. The only exceptions
are named: `All` that gains a member later (8), the intercept loop (9), and edits from the editor (`frontend-arch.md` 7).

## 5. Activation: who runs what

| Written | Runs on | Typical |
|---|---|---|
| `#[f]` above a declaration | that declaration | derive, wrap, async, one-off checks |
| `#on f` at item level in a package | declarations tagged with that package's own tags, misses and diagnostics in code that uses the package | a library's whole-program or on-demand part: test runner, router, `toJson` on demand |
| `w.use(f, in = Select)` in `build.dk` | every declaration the selection matches | cross-cutting: overflow checks, tracing, lints, anything over code nobody tagged |

- `#on` is how a library acts without the user writing anything but tags: by tagging, the user opted in. A library can't reach untagged code
  of other packages; that takes a `w.use` line in the root `build.dk`, which is the user's explicit consent (and compile-time code of external
  packages runs under the grants of `frontend-syntax.md` 23).
- `Select` is a struct literal of optional fields, all of which must match: `package`, `path` (glob), `kind`, `name` (glob), `isPublic`,
  `tagged`, and `filter: fn(Decl) -> bool` for the rest. The compiler turns the fields into index lookups and bit tests; only `filter` runs
  code.

## 6. Order and determinism

- Events of one declaration happen in stage order, so a `Declared` replacement is done before any `Header` meta function sees the result.
- Several meta functions on one event of one declaration run in this order, each on the previous one's result: its own `#[...]` left to
  right, then `#on` functions by package order in the build, then `w.use` in `build.dk` order.
- `All` lists are in source order (package order, file, line). Changes are keyed by (meta function, subject, event), so a re-run replaces its
  earlier output instead of adding to it. One thread and sixteen produce the same bytes.
- A meta function never sees its own output: a `Checked` rewrite is not given the body it just made.

## 7. Build control

```text
build :: fn(w: Workspace) {
    app := w.package("app", entry = "main.dk")
    w.set(.{ opt = .speed })
    w.define("LOG_LEVEL", 2)                               // read with #if build.define("LOG_LEVEL") > 1

    if w.mode() == .debug { w.use(overflowChecks, in = .{ package = app }) }
    w.use(noAlloc, in = .{ package = app, path = "audio/**", kind = .function })

    // another build, with its own options: a code generator for this one
    gen := w.workspace(.{ name = "protoc", target = "host" })
    gen.package("protoc", path = "tools/protoc")
    protoc := gen.build().executable("protoc")             // built first; its result is a value here
    for p in fs.glob("proto/*.proto") { w.addSource("proto/{p.stem}.dk", protoc.run([p.path])) }

    result := w.build()                                    // optional: build now, then read the result
    if result.ok() { fs.write("{w.outDir()}/symbols.txt", symbolTable(result.symbols())) }
}
```

- Without `w.build()`, the build starts when `build` returns. `w.build()` returns a read-only view: declarations, sizes, the call graph, facts,
  symbols, errors.
- Workspaces are values: each has its packages, options and `w.use` lines, they build in parallel when independent, and one can use another's
  result. A workspace can't change another's code.

## 8. Whole-program changes: `All`

`All(S, K, ...)` runs once, when every declaration it matches has reached stage `S`, and no task that could still make a matching declaration is
running (the closing rule of `frontend-arch.md`: everything left is waiting on an `All`). Its list is complete and in source order.

- `.add` and `.file` don't hold anything: other declarations go on being checked and lowered meanwhile.
- `.rewriteEach(fn(f) -> Option(Code))` changes the bodies of the matched functions from one view of all of them (Jai's "collect everything, then modify"). Its
  matched functions are held at `Checked` until it runs, so it is a barrier, and it says so in `--trace=meta`. Functions it does not match are
  never held.
- If code made afterwards adds a match, the `All` gets a new generation and runs again; its earlier output is replaced. The generation limit
  stops a build that never settles.
- Reading everything in scope means the files in scope are all parsed and declared: an `All` over `in = .{ package = app }` reads `app`, one
  with no `in` reads the build.

## 9. The intercept loop (Jai's, kept as the escape hatch)

```text
for e in w.intercept(.{ events = [...], in = Select }) { ... e.reply(change) }
```

- **Events:** `.package(p)` (a package is reached), `.declared(d)`, `.header(h)`, `.checked(f)`, `.lowered(f)`, `.missing(m)`,
  `.diagnostic(d)`, `.idle(s)` (nothing else can run: Jai's "typechecked all we can"; `s.missing` lists every unresolved name), and
  `.done(result)`.
- **Replies:** every event the loop receives gets exactly one `e.reply(change)`, with the changes its stage allows (4) plus `.fold(reason)` for
  a diagnostic shown once and counted after. `w.stop(reason)` ends every workspace cleanly.
- **Holding:** until the reply, the compiler holds that stage of that declaration only; everything else goes on in parallel.
- **Order:** events come in a deterministic order (stage, then source position), so what a loop computes from them is reproducible.
- **Exhaustive `match`:** the loop's element type has only the events it asked for, so `match e` needs no `_` arm.
- **Cost:** the loop is serial by nature. `--trace=meta` names it as the reason a build was serial and shows how long each held stage waited
  for its reply.

When to use it:

| The tool needs | Use |
|---|---|
| state across many events, in one order (numbering, grouping, counting) | the loop (12.3, 12.5) |
| a decision from everything seen so far, then more building | the loop with `.idle` (12.2) |
| a person or measurements (prompts, benchmarks) | the loop (12.4, 12.6) |
| one result assembled at the end (source edits, maps, reports) | the loop (12.1); `All(...)` when order and holding don't matter |
| the same change for each declaration, independently | **a meta function** (10): parallel and cached |

## 10. Examples: meta functions

Each shows what the user writes and the library's meta function, trimmed to the mechanism. The types are in `meta.dk`.

### 10.1 JSON with field options (`Header`, `.add`; tags on fields)

```text
// user
#[json] User :: struct {
    #[json.rename("id")] userId: u64,
    name: str,
    #[json.skip]         passwordHash: str,
    #[json.default(0)]   loginCount: u32,
}
u := json.decode(User, text)?
out := json.encode(u)

// std.json
rename  :: tag(str)
skip    :: tag()
default :: tag(Code)

json :: fn(t: Header(.record)) -> Change {
    fields := t.members().filter(fn(f) = !f.has(skip))
    return .add(#code {
        extend #insert(t.type()) {
            toJson :: fn(self, w: inout Writer) {
                w.begin()
                #for f in #insert(fields) { w.key(#insert(f.tag(rename) ?? f.name())); self.#insert(f.ident()).toJson(w) }
                w.end()
            }
            fromJson :: fn(r: inout Reader) -> Result(Self, JsonError) {
                #for f in #insert(fields) { #insert(f.ident()): ?#insert(f.type()) = #insert(f.tag(default) ?? #code { .none }) }
                while r.nextKey()? is .some(k) {
                    match k {
                        #for f in #insert(fields) { #insert(f.tag(rename) ?? f.name()) => #insert(f.ident()) = r.read(#insert(f.type()))?, }
                        _ => r.skip()?,
                    }
                }
                return .{ #for f in #insert(fields) { #insert(f.ident()) = #insert(f.ident()) ?? return .err(.missing(#insert(f.name()))), } }
            }
        }
    })
}
```

### 10.2 A CLI from a struct (`Header`, `.add`)

```text
// user
#[cli("backup", about = "Copies files to a remote")]
Options :: struct {
    #[cli.short('v')]                 verbose: bool,
    #[cli.short('o'), cli.required]   output: str,
    #[cli.help("files to copy")]      files: Array(str),
    retries: u32 = 3,
}
main :: fn() { opts := Options.parseArgs() ?? exit(2) ... }

// std.cli
cli :: fn(t: Header(.record), name: str, about: str = "") -> Change {
    for f in t.members() {
        if !Parsable(f.type()) { error("`{f.name()}`: a {f.type()} can't be read from the command line", at = f.span()) }
    }
    return .add(#code {
        extend #insert(t.type()) {
            parseArgs :: fn() -> Option(Self) { ... #for f in #insert(t.members()) { /* one arm per flag, typed by f.type() */ } ... }
            help :: fn() -> str = #insert(helpText(name, about, t.members()))      // a constant, made while compiling
        }
    })
}
```

### 10.3 Routes with checked path parameters (`Header` check, `All`, `.add`)

```text
// user
#[get("/users/{id}/posts/{page}")]
userPosts :: fn(id: u64, page: u32, db: inout Db) -> Slice(Post) { ... }

#[get("/users/{name}")]
byName :: fn(id: u64) -> User { ... }        // error: `{name}` has no parameter called `name`; parameters: id

// web
get :: tag(str)
#on checkRoute
checkRoute :: fn(f: Header(.function, tagged = get)) -> Change {
    path := f.decl().tag(get) ?? return .none
    for p in pathParams(path) {
        if f.sig().param(p) is .none { error(#"`{#{p}}` has no parameter called `#{p}`; parameters: #{f.sig().paramNames()}"#) }
    }
    return .none
}
#on makeRouter
makeRouter :: fn(hs: All(.header, .function, tagged = get)) -> Change {
    return .add(#code { router :: #insert(compileTrie(hs.items())) })           // one routing trie, built while compiling
}
```

### 10.4 SQL checked against the schema (`Header`, `.replace`)

```text
// user: a declaration with no body; the query gives it one
#[query("SELECT id, name, email FROM users WHERE id = ?")]
findUser :: fn(id: u64) -> Option(User)

#[query("SELECT id, nmae FROM users")]       // error: no column `nmae` in `users`; did you mean `name`?
allUsers :: fn() -> Slice(User)

// sql
query :: tag(str)
#on implement
implement :: fn(f: Header(.function, tagged = query)) -> Change {
    sql := f.decl().tag(query) ?? return .none
    schema := parseSchema(fs.read("db/schema.sql"))          // its hash joins the cache key
    plan := schema.check(sql, params = f.sig().params(), result = f.sig().resultType()) ?? { |err|
        error(err.text, at = err.span)
        return .none
    }
    return .replace(#code {
        fn(...args: #insert(f.sig().paramsType())) -> #insert(f.sig().resultType()) { return db.run(#insert(plan.prepared), ...args) }
    })
}
```

### 10.5 Tests with tags and fixtures (`All`, `.add`)

```text
// user
#[test] addsTwo :: fn() { assert(add(1, 1) == 2) }
#[test(.slow), fixture(tmpDir)] writesFile :: fn(dir: Dir) { ... }

// std.testing
test    :: tag(Option(Speed))
fixture :: tag(Code)
#on runner
runner :: fn(ts: All(.header, .function, tagged = test)) -> Change {
    return .add(#code {
        tests :: [ #for t in #insert(ts.items()) {
            .{ name = #insert(t.decl().name()), at = #insert(t.decl().loc()), slow = #insert(t.decl().tag(test) == .some(.slow)), run = #insert(withFixtures(t)) },
        } ]
    })
}
```

### 10.6 An ECS schedule from system signatures (`All`, `.add`)

```text
// user
#[system] move    :: fn(q: Query(inout Position, in Velocity)) { ... }
#[system] gravity :: fn(q: Query(inout Velocity)) { ... }
#[system] render  :: fn(q: Query(in Position, in Sprite), gpu: inout Gpu) { ... }

// ecs
system :: tag()
#on schedule
schedule :: fn(ss: All(.header, .function, tagged = system)) -> Change {
    stages := parallelStages(ss.items().map(fn(s) = accessSet(s.sig())))     // reads and writes, from in/inout
    return .add(#code { runFrame :: fn(w: inout World) { #for st in #insert(stages) { for.parallel s in #insert(st) { s.run(w) } } } })
}
```

### 10.7 GPU kernels compiled with the program (`Lowered`, `.passes`, `.add`)

```text
// user
#[kernel] blur :: fn(img: in Image, out: inout Image, r: u32) { ... }
main :: fn() { gpu.launch(blur, grid = img.size, img, out, 3) }

// gpu
kernel :: tag()
#on compileKernel
compileKernel :: fn(f: Lowered(.function, tagged = kernel)) -> Change {
    return .many([
        .passes("gpu-outline, legalize-gpu, gpu-to-spirv"),                             // DIL's GPU pipeline
        .add(#code { #insert(Ident.make("{f.decl().name()}Blob")) :: #insert(embedBlob(f.ir())) }),      // the binary, as a constant beside it
    ])
}
```

### 10.8 No allocation in realtime code (`Checked`, errors with a reason)

```text
// user
#[realtime] mix :: fn(a: Slice(f32), b: Slice(f32), out: inout Slice(f32)) {
    tmp := Array(f32).withCapacity(a.len)           // error: `mix` must not allocate
    ...
}

// audio
realtime :: tag()
#on noAlloc
noAlloc :: fn(f: Checked(.function, tagged = realtime)) -> Change {
    if f.facts().allocates() { error("`{f.decl().name()}` must not allocate", because = f.facts().why(.allocates)) }
    return .none
}
```

```text
error: `mix` must not allocate
  --> audio/mix.dk:3:12
   |
 3 |     tmp := Array(f32).withCapacity(a.len)
   |            ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^ allocates: withCapacity -> reserve -> ctx.allocator.alloc
```

### 10.9 Profiling a package in profile builds (`Checked`, `.rewrite`; `build.dk` line)

```text
// build.dk
if w.mode() == .profile {
    w.use(prof.profile, in = .{ package = app, kind = .function, filter = fn(d) = !d.has(noProfile) })
}

// std.prof
profile :: fn(f: Checked(.function)) -> Change {
    if f.body().nodeCount() < 20 { return .none }               // tiny functions would be all overhead
    return .rewrite(#code { span := prof.enter(#insert(f.decl().loc())); defer prof.leave(span); #insert(f.body()) })
}
```

### 10.10 A library explains its own errors (`Diagnostic`, `.hint`)

```text
// user, after upgrading http 2 -> 3
resp := http.get(url).body                   // error: no member `body` in `Response`

// http
#on migrate
migrate :: fn(d: Diagnostic) -> Change {
    if d.kind() == .unknownMember && d.owner() == .some(Response) && d.name() == .some("body") {
        return .hint(.{ text = "renamed to `content` in http 3.0", fix = "content" })
    }
    return .none
}
```

### 10.11 More, in short

```text
// wrap a function (std)
trace :: fn(f: Header(.function)) -> Change {
    return .replace(#code {
        fn(...args: #insert(f.sig().paramsType())) -> #insert(f.sig().resultType()) {
            name :: #insert(f.decl().name())
            log("enter {name}"); defer log("leave {name}")
            return #insert(f.value())(...args)
        }
    })
}

// overflow checks in debug builds: typed nodes in every function of a package (enabled in build.dk)
overflowChecks :: fn(f: Checked(.function, nodes = [.binary])) -> Change {
    return .rewrite(f.body().map(fn(n: Node) -> Option(Code) {
        match n {
            .binary(e) if (e.op() == .add || e.op() == .mul) && Integer(e.type()) => #code { builtin.checked(#insert(e.code())) },
            _ => .none,
        }
    }))
}

// observable state: a tag on the type, a rewrite of the functions that assign to it (ui library + one build.dk line)
observable :: tag()
notify :: fn(f: Checked(.function, nodes = [.assign])) -> Change {
    return .rewrite(f.body().map(fn(n: Node) -> Option(Code) {
        match n {
            .assign(a) if a.target() is .field(x) && declOf(x.owner()) is .some(o) && o.has(observable) =>
                #code { #insert(a.code()); #insert(x.base()).changed(#insert(x.name())) },
            _ => .none,
        }
    }))
}

// async: a new value from the checked body (its header waits for it)
async :: fn(f: Checked(.function)) -> Change { return .replace(stateMachine(f.body(), f.locals(), f.sig())) }

// toJson made on demand, only for types something serializes (std.json)
#on deriveJson
deriveJson :: fn(m: Missing(.member, name = "toJson")) -> Change {
    t := m.owner() ?? return .none
    if !Record(t) { return .none }
    return .provide(#code { extend #insert(t) { toJson :: fn(self, w: inout Writer) { ... } } })
}

// ECS: a field added to every component; the replacement is the header everyone reads
component :: tag()
#on addId
addId :: fn(s: Header(.record, tagged = component)) -> Change {
    return .replace(#code { struct { entity: EntityId, #for m in #insert(s.members()) { #insert(m.ident()): #insert(m.type()), } } })
}

// a C header for exported functions
export :: tag()
#on cHeader
cHeader :: fn(fs: All(.sized, .function, tagged = export)) -> Change {
    return .file(.{ path = "app.h", bytes = headerText(fs.items()) })
}
```

### 10.12 What each uses

| Example | Event | Change | Why that stage |
|---|---|---|---|
| JSON, CLI | `Header(.record)` | `.add` | needs field types |
| routes | `Header(.function)`, `All(.header, .function)` | errors, `.add` | needs parameter names; needs every route |
| SQL | `Header(.function)` | `.replace` | gives a body-less declaration its body, from its signature |
| tests, ECS schedule | `All(.header, .function)` | `.add` | needs every one of them |
| GPU kernels | `Lowered(.function)` | `.passes`, `.add` | needs the DIL function |
| realtime | `Checked(.function)` | errors | needs the inferred facts of the body |
| profiling, overflow, observable | `Checked(.function)` | `.rewrite` | needs typed nodes; edits code nobody tagged (a `build.dk` line) |
| async | `Checked(.function)` | `.replace` | a new signature from the body |
| toJson on demand | `Missing(.member)` | `.provide` | only what is used |
| ECS fields | `Header(.record)` | `.replace` | the changed struct is the header everyone reads |
| migration hints | `Diagnostic` | `.hint` | only when there is an error |

## 11. Examples: `build.dk`

The types are in `compiler.dk`. Some names (`fs`, `git`, `cLibrary`, `cbind`, `zip`, `assets`) stand for library and toolchain pieces not
designed yet; they show the shape.

### 11.1 No `build.dk`

The default build program is this:

```text
build :: fn(w: Workspace) {
    w.package(w.dirName(), entry = "main.dk")
}
```

### 11.2 A typical app: modes, dependencies, rules

```text
build :: fn(w: Workspace) {
    w.addRoot("deps")                                  // packages under deps/ are found from `use` paths
    app := w.package("app", entry = "src/main.dk")
    w.grant("sqlgen", .fsRead("db/**"))                // a dependency's compile-time code may read the schema

    match w.mode() {                                   // dark build --mode=release (default: debug)
        .debug => {
            w.use(std.debug.overflowChecks, in = .{ package = app })
            w.use(std.debug.boundsChecks, in = .{ package = app })
        }
        .release => w.set(.{ opt = .speed, lto = true }),
        .profile => {
            w.set(.{ opt = .speed })
            w.use(std.prof.profile, in = .{ package = app, kind = .function })
        }
        .test => {}
    }

    w.use(lint.noPrintInLib, in = .{ path = "src/lib/**" })
    w.use(lint.docPublic, in = .{ package = app, isPublic = true }, level = .warning)

    w.define("VERSION", git.describe() ?? "dev")       // read in code with build.define("VERSION")
}
```

### 11.3 Code generation: build a tool first, then use it

```text
build :: fn(w: Workspace) {
    app := w.package("app", entry = "src/main.dk")

    gen := w.workspace(.{ name = "protoc", target = "host", mode = .release })
    gen.package("protoc", path = "tools/protoc")
    protoc := gen.build().executable("protoc")             // built first, cached like everything else

    for p in fs.glob("proto/**/*.proto") {
        w.addSource("proto/{p.stem}.dk", protoc.run(["--lang=dark", p.path]))   // runs again only if the .proto or protoc changed
    }

    zlib := cLibrary(w, "zlib", sources = fs.glob("third_party/zlib/*.c"), flags = ["-O2"])
    w.addSource("zlib.dk", cbind.fromHeader("third_party/zlib/zlib.h", link = zlib))
}
```

### 11.4 A game: targets, kernels, assets, plugins, packaging

```text
build :: fn(w: Workspace) {
    engine := w.package("engine", path = "engine")
    game   := w.package("game", entry = "game/main.dk", deps = [engine])

    w.set(.{
        targets     = w.args().list("targets"),            // dark build --targets=windows-x64,linux-x64,macos-arm64; none: the host
        gpuBackends = [.spirv, .metal],                    // #[kernel] functions, through DIL's GPU pipeline
    })

    pak := assets.pack(fs.glob("assets/**"), compress = .zstd)
    w.addSource("assets.dk", assets.embed("ASSETS", pak))  // packed again only when an asset changes

    for dir in fs.dirs("plugins") {
        plugin := w.workspace(.{ name = dir.name, kind = .sharedLibrary, deps = [engine] })
        plugin.package(dir.name, path = dir.path)
        if w.mode() == .debug { plugin.set(.{ hotReload = true }) }
    }

    result := w.build()
    if result.ok() && w.mode() == .release {
        for a in result.artifacts() {
            zip.make("dist/game-{a.target()}.zip", [a.path(), "README.md", "licenses/**"])
        }
        fs.write("dist/symbols.txt", symbolTable(result.symbols()))
    }
}
```

### 11.5 CI: tests, rules as errors, a size budget

```text
build :: fn(w: Workspace) {
    app := w.package("app", entry = "src/main.dk")

    if w.mode() == .test {
        w.package("tests", path = "tests", deps = [app])
        w.set(.{ testFilter = w.args().get("filter"), testSkipSlow = !w.ci() })    // dark test --filter=parser
    }

    if w.ci() {
        w.set(.{ warningsAsErrors = true })
        w.use(lint.noTodo, in = .{ package = app })
    }

    result := w.build()
    if w.ci() && result.ok() {
        size := result.executable("app").size()
        if size > 8 * 1024 * 1024 { error("the binary is {size} bytes, over the 8 MB budget; biggest: {biggest(result.symbols(), 5)}") }
    }
}
```

### 11.6 What `build.dk` uses

| Group | Calls |
|---|---|
| Packages | `w.package`, `w.addRoot`, `deps = [...]` |
| Options | `w.mode()`, `w.args()`, `w.ci()`, `w.set(.{ ... })`, `w.define(...)` |
| Meta functions | `w.use(f, in = Select, args...)` |
| Generated code | `w.addSource(name, text)` |
| Other builds | `w.workspace(...)`, `.build()`, `.executable(...)`, `.run(...)` |
| Trust | `w.grant(pkg, caps...)` |
| After the build | `result := w.build()`, then `result.ok() / executable / artifacts / symbols / errors` |
| Escape hatch | `w.intercept(...)` (9, 12) |

## 12. Examples: intercept loops

### 12.1 A typed codemod: migrate an API and write the fix back to source

```text
// dark build --tool=migrate-http3
build :: fn(w: Workspace) {
    app := w.package("app", entry = "src/main.dk")
    edits := Array(Edit).new()
    for e in w.intercept(.{ events = [.checked], in = .{ package = app } }) {
        match e {
            .checked(f) => {
                for c in f.body().calls() {
                    if c.target() == declOf(http.get) && c.args().len == 2 {       // only http's old get, resolved by type
                        a := c.args()
                        edits.push(.{ span = c.span(), text = "http.request(.get, {a[0].text()}, timeout = {a[1].text()})" })
                    }
                }
                for m in f.body().members() {
                    if m.owner() == http.Response && m.name() == "body" { edits.push(.{ span = m.nameSpan(), text = "content" }) }
                }
                e.reply(.none)
            }
        }
    }
    fs.applyEdits(edits)                     // rewrites the .dk files, prints a diff summary
}
```

### 12.2 Generate what is missing when the build is stuck

```text
build :: fn(w: Workspace) {
    w.package("app", entry = "src/main.dk")
    for e in w.intercept(.{ events = [.idle] }) {
        match e {
            .idle(s) => {
                gl := s.missing().filter(fn(m) = m.name().startsWith("gl"))
                if gl.len == 0 { e.reply(.none) }
                else { e.reply(.add(glBindings(gl.map(fn(m) = m.name())))) }   // only what is used; .idle comes again if more is missing
            }
        }
    }
}
```

### 12.3 Error policy: group, explain, stop early

```text
build :: fn(w: Workspace) {
    w.package("app", entry = "src/main.dk")
    count := 0
    seen := Set(str).new()
    for e in w.intercept(.{ events = [.diagnostic] }) {
        match e {
            .diagnostic(d) => {
                count += 1
                if d.kind() == .unresolved && !seen.insert(d.name() ?? "") {
                    e.reply(.fold("same unresolved name as before"))
                } else if d.package() == legacy {
                    e.reply(.note("legacy code: see docs/legacy.md"))
                } else {
                    e.reply(.none)
                }
                if count == 50 { w.stop("50 errors; fix these first") }
            }
        }
    }
}
```

### 12.4 Autotuning: try pipelines, measure, keep the fastest

```text
build :: fn(w: Workspace) {
    w.package("app", entry = "src/main.dk")
    pipelines := ["simplify", "unroll(4), simplify", "vectorize, simplify", "unroll(8), vectorize, simplify"]
    for e in w.intercept(.{ events = [.lowered], in = .{ tagged = tune } }) {
        match e {
            .lowered(f) => {
                input := (f.decl().tag(tune) ?? Tune{}).input
                bestPipeline := pipelines[0]
                bestNs := u64.max
                for p in pipelines {
                    v := w.variant(f, passes = p)                       // a copy of f with these passes, runnable now
                    ns := bench(v, input = input, runs = 20)
                    if ns < bestNs { bestNs = ns; bestPipeline = p }
                }
                w.log("{f.decl().name()}: {bestPipeline} ({bestNs} ns)")
                e.reply(.passes(bestPipeline))                          // cached by the function's body hash
            }
        }
    }
}
```

### 12.5 Coverage with stable ids and a map file

```text
build :: fn(w: Workspace) {
    app := w.package("app", entry = "src/main.dk")
    next: u32 = 0
    entries := Array(CoverEntry).new()
    for e in w.intercept(.{ events = [.checked], in = .{ package = app, kind = .function } }) {
        match e {
            .checked(f) => {
                body := f.body().mapBlocks(fn(b: BlockNode) -> Code {
                    id := next
                    next += 1
                    entries.push(.{ id = id, at = b.span() })
                    return #code { cover.hit(#insert(id)); #insert(b.code()) }        // the only code built here: a quote with two splices
                })
                e.reply(.rewrite(body))
            }
        }
    }
    fs.write("{w.outDir()}/coverage.map", CoverMap.encode(entries))
}
```

### 12.6 An interactive explorer: stop at a function and look

```text
// dark build --tool=explore --stop-at=parseHeader
build :: fn(w: Workspace) {
    w.package("app", entry = "src/main.dk")
    for e in w.intercept(.{ events = [.checked, .lowered], in = .{ name = w.args().get("stop-at") } }) {
        match e {
            .checked(f) => {
                print(f.body().typedTree())
                answer := ask("rewrite? (empty: keep) ")
                if answer.len() == 0 { e.reply(.none) } else { e.reply(.rewrite(Code.parse(answer))) }
            }
            .lowered(f) => { print(f.ir().text()); e.reply(.none) }
        }
    }
}
```

### 12.7 Dependency audit before anything is compiled

```text
build :: fn(w: Workspace) {
    w.package("app", entry = "src/main.dk")
    allowed := ["MIT", "Apache-2.0", "BSD-3-Clause"]
    for e in w.intercept(.{ events = [.package] }) {
        match e {
            .package(p) => {
                if !allowed.contains(p.license()) {
                    error("`{p.name()}` is {p.license()}; allowed: {allowed}", at = p.usedAt())   // the `use` that pulled it in
                    w.stop("license audit failed")
                }
                if p.grants().contains(.native) { warn("`{p.name()}` asks for native code (ffi/asm)") }
                e.reply(.none)
            }
        }
    }
}
```

## 13. Cost model

| What | Unused | Per declaration that doesn't match | Per match | Barrier |
|---|---|---|---|---|
| A tag | nothing | nothing | one index entry | no |
| `Declared` / `Header` / `Sized` | nothing | a bit test (kind, tag, selection) | a task | no; readers of the replaced stage wait for it, as for any stage |
| a `filter:` or an `if` in the meta function | — | the VM runs it (prefer `tagged =` and `Select` fields) | — | no |
| `Checked(K, nodes = [...])` | nothing | a bit test, then the node-kind bitset the checker records per function (no code runs) | a task and one walk | no |
| `Lowered` | nothing | a bit test | a task | no |
| `Missing` | nothing | a hash lookup on the missed name | a task | no |
| `Diagnostic` | nothing | a test on the code | a task | no |
| `All` | nothing | — | one task, once | parses and declares the files in its scope; `.rewriteEach` holds its matches |
| Intercept loop | nothing | — | the loop, serial | yes, for the events it intercepts |

- **Cached.** A meta function inferred pure (`frontend-syntax.md` 43) is memoized by (its code hash, its extra arguments, the interface hash
  of what it read). The language server re-runs only meta functions whose inputs changed.
- **Parallel.** Each run is its own task on the scheduler; meta functions called for many declarations are JIT-compiled by the VM's tiering.
- **Small re-checks.** A rewrite re-checks only the nodes it replaced and their parents (the post-order tree, `frontend-arch.md` 5).
- **Seen.** Every change is written to a generated file (`dark expand`), hover on a declaration lists what ran on it and from where, and
  `--trace=meta` gives the time per meta function and names every barrier.

## 14. On the compiler side

- A meta function run is a task per (meta function, subject, event), made when the subject reaches the event's point: between finishing a
  stage's work and advancing it. The change is applied in that gap; the stage is advanced after the last run.
- Dispatch tables per event, filled when `#on`, `#[...]` and `w.use` are known: kind mask, tag index, selection filter, node-kind mask for
  `Checked`. A subject with no matching entry pays one table lookup.
- `All` is the registry unit of the earlier drafts: one stage, `Closed`, resolved at the closing point; a late match bumps its generation.
- `Missing` runs inside `need`'s miss path, before a miss is deferred; a provider's code is keyed by (provider, owner, name) and made once.
- `Diagnostic` runs in the reporting path; `Output` in the emit task; the intercept loop is a channel plus held stage keys.
- Workspaces are separate sessions in one scheduler, sharing the interner and the cache.

## 15. Against Jai's interception

| Jai | Here |
|---|---|
| typechecked messages with every declaration and body | `Header`, `Checked` events; `All(...)` for "everything" |
| `compiler_modify_procedure` after typechecking | `.rewrite` at `Checked` (before publication: no re-check of anything else) |
| `add_build_string` at any time | `.add`, `.provide`, `w.addSource` |
| "typechecked all we can", then generate | `All(...)` and `Missing(...)`; `Missing` is more precise (only what is used) |
| error messages in the loop | `Diagnostic` events, scoped to code that uses the library |
| pre/post write executable | `Output`, `w.build()` result |
| several workspaces | `w.workspace(...)`, built in parallel |
| one loop does everything | meta functions in parallel; the loop is still there (9) |
| not available | DIL passes per function (`Lowered`), libraries that act through tags alone, caching and incremental rebuilds, deterministic output |

## 16. Open

1. Spellings: `#on`, `tag()`, the event type names, the `Change` members.
2. `Declared(K).code()` is the declaration as written. A typed view of it before its header (to add a struct's fields at `Declared`) is open;
   the examples replace at `Header` instead, which is equally early for every reader.
3. `Node` is a curated set (`meta.dk`): the compiler's own nodes map onto it, so meta functions survive compiler changes. Which kinds to add
   next is open.
4. Whether a library's `#on` may see untagged declarations that use its tagged types (observable state), or always needs the `build.dk` line.
5. Limits per meta function (fuel, memory) for external packages, reusing the grants of `frontend-syntax.md` section 23.
6. Payloads are read with getter calls (`f.decl().name()`). If that reads heavy in practice, a compiler-property form could drop the
   parentheses; not adopted.
