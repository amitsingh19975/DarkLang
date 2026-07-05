# Stacktrace renderer — locked spec

Status: **locked** (2026-07-03). A terminal renderer for call stacks, reusing the
diagnostics `Terminal`, styling (truecolor + dark/light scheme), `character_set`,
`AnnotatedString`, and source-snippet rendering.

## Principle

Generic frame list — the caller supplies frames from anywhere (comptime VM eval,
runtime unwind, deadlock dump). The renderer knows nothing about types or the VM;
values arrive pre-formatted as `AnnotatedString`.

## Data model

```
Thread      { info: ThreadInfo, trace: StackTrace }
ThreadInfo  { name: Option<String>, id: Option<u64>,
              state: Option<AnnotatedString>, role: ThreadRole }
ThreadRole  = Normal | Crashed | Current

StackTrace  { message: AnnotatedString, frames: Vec<Frame>,
              cause: Option<Box<StackTrace>> }

Frame {
    function:  AnnotatedString,          // name (+ generics/module)
    location:  Option<Location>,         // file:line:col; None = builtin/no-source
    snippet:   Option<AnnotatedString>,  // the call-site source line
    call_span: Option<Span>,             // region to underline in the snippet
    vars:      Vec<FrameVar>,            // args/locals, caller-formatted
    kind:      FrameKind,
    note:      Option<AnnotatedString>,
}
FrameVar { name: AnnotatedString, ty: Option<AnnotatedString>, value: AnnotatedString }
FrameKind = Normal | Hidden | Inlined
```

Render entry takes **either** a single `Thread` (common panic) or `Vec<Thread>`
(a dump).

## Layout — adaptive

- **Frame weight:** frame 0 (innermost = error site) is RICH (snippet + caret +
  values); other frames are COMPACT one-liners (`n  fn   call   file:line`).
  `--verbose` makes all frames rich. A frame the caller marks `expand`, or that
  carries a note, also goes rich. Compact frames overflowing width truncate the
  call/location with `…`.
- **Values (per rich frame):** adaptive — INLINE `%a = 10 : !i32   %b = 0` when
  ≤~3 short vars that fit the width; else a TABLE (aligned name/type/value
  columns) below the snippet. A long value degrades to max-lines then `…`/`(+N)`.
- **Ordering:** `order: InnermostFirst | OutermostFirst`, default innermost;
  CLI-overridable.
- **Cause chains:** each `cause` renders as its own `caused by: <message>` header
  + frame list, sequentially.
- **Collapsing (#5a+#5c):** consecutive `Hidden` frames collapse to
  `⋮  N frames hidden · <reason>` (reason from the run's frames/state). `--full`
  expands them. The caller decides what is `Hidden` (e.g. a path-prefix predicate
  it applies while building frames); the renderer only honors the tag.

## Threads

- Single thread: a one-line header `thread "main" #1 · panicked` above the trace.
- Dump: each thread = header + trace; `Crashed`/`Current` → heavy `━━` rule +
  accent, `Normal` → dim `──` rule (still shown). Dump order crashed-first by
  default (configurable). Caller-provided `state` text carries deadlock markers
  (`blocked on mutex M1`, `◀ deadlock`).

## Glyph vocabulary

`▸` rich frame · `·` compact frame · `⋮` collapsed run · `╭╴`/`╰╴` trace spine ·
`━━`/`──` thread rules · caret uses `^` (primary) / `╍` (found/offending value).
ASCII fallback via `character_set`.

## Reuse from diagnostics

`Terminal` + put/box/fill, `Style`/`Color`/`Theme`, truecolor + `ColorScheme`
detection, `character_set`, `Location`/source rendering, `AnnotatedString`,
`focus_window`/windowing helpers, the `├─[file:line]` chrome.

## Build order

1. Data model + config enums (this module), compiling.
2. Single-thread adaptive render (compact + rich frames, values inline/table).
3. Cause chains + collapsing (`Hidden` runs, `--full`).
4. Thread header + multi-thread dump (rules, crashed-first).
5. Value windowing, ordering flag, ASCII fallback polish + showcase examples.
