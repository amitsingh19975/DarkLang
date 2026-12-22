# `std.ui` Lifecycle & Threading Guide

`std.ui` is designed so heavy work (HTTP requests, disk I/O, database queries, image decoding, compute) **never blocks the UI thread**, while **preventing cross-thread UI corruption at compile time**.

---

## 1. Compile-Time UI Thread Safety (`~Send, ~Sync`)

In `std.ui`, UI-thread ownership is enforced by Dark’s type system—not runtime crashes:

- **UI Thread Only (`: ~Send, ~Sync`)**: `UiSession`, `UiFrame`, `State(T)`, and `Signal(T)` opt out of `Send` and `Sync`.
  - Attempting to capture a `State(T)` inside `useTask`, `spawnBg`'s `work`, or `std.thread.spawn` is a **compile-time error**.
- **Thread-Safe Bridges (`Send + Sync + Clone`)**: `UiDispatcher`, `UiSender(T)`, and `CancelToken` are backed by Dark’s wait-free `Arc(MpscQueue(...))` and atomics.
  - `UiDriver.tick(...)` drains all background completions and wakeups on the UI thread in one batch before layout and painting.

---

## 2. View Lifecycle Hooks (`std.ui.lifecycle`)

Every hook is automatically scoped to its call-site identity in the UI tree. At the end of each frame, `UiSession.sweepUnmounted()` detects any view that left the tree (route change, closed modal, `if` branch turned `false`) and automatically runs its `onUnmount` cleanup and cancels any attached background tasks.

### `onMount` & `onUnmount`
```dark
use std.ui

settingsPage :: fn() {
    onMount {
        log("Settings mounted")
    }

    onUnmount(cleanup = move {
        log("Settings unmounted — flushing draft")
    })

    vstack {
        heading("Settings")
    }
}
```

### `onChange`
Runs whenever a hashed dependency value changes between frames (set `fireOnMount = true` to also run on the first frame):

```dark
query := useState(String.from(""))

onChange(query.get()) { |q|
    log(f"Query changed to: {q.view()}")
}
```

---

## 3. App & OS Lifecycle Hooks (macOS, iOS, Android, Windows, Linux, Web)

### Reactive Phase (`useAppLifecycle`)
Returns `AppPhase` (`.active`, `.inactive`, or `.background`):

```dark
phase := useAppLifecycle()
if phase == .background {
    // Pause video, hide sensitive content, etc.
}
```

### Imperative Events (`onAppLifecycle`)
Handles one-shot OS lifecycle events (`.foreground`, `.background`, `.focusGained`, `.focusLost`, `.lowMemory`, `.closing`):

```dark
onAppLifecycle { |ev|
    match ev {
        .background => saveDraft(),
        .lowMemory  => evictOptionalCaches(),
        .closing    => flushLogs(),
        _ => {},
    }
}
```

---

## 4. Background Threading Hooks (`std.ui.task`)

### A. Declarative Async Data (`useTask`)
Runs `work(dep, cancel)` on a background OS thread whenever `dep` changes.
- **Auto-cancel on change**: If `dep` changes mid-flight, the previous run’s `CancelToken` flips to `true` and its stale result is silently discarded.
- **Auto-cancel on unmount**: Leaving the view automatically cancels any in-flight work.

```dark
userId := useState(1i64)

profile := useTask(userId.get()) { |id, cancel|
    if cancel.isCancelled() { return String.from("") }
    return fetchUserName(id)
}

match profile {
    .idle       => text("Idle"),
    .loading    => text("Loading..."),
    .ready(name) => heading(name.view()),
    .failed(err) => text(err.view()),
}
```

### B. One-Shot Background Actions (`spawnBg`)
Ideal for button clicks: `work` runs on a background thread (`Send`-only), while `onDone` runs safely **back on the UI thread** where capturing `State(T)` is completely safe:

```dark
saving := useState(false)
status := useState(String.from("Ready"))

if button("Save") {
    saving.set(true)
    spawnBg(
        docSnapshot,
        work = { |doc| writeDocumentToDisk(doc) },
        onDone = { |ok|
            saving.set(false)
            status.set(if ok { String.from("Saved!") } else { String.from("Failed") })
        },
    )
}
```

If the `UiSession` is dropped before `work` finishes, `onDone` is safely discarded without executing.

### C. Live Background Streams (`useChannel`)
For WebSockets, audio meters, build logs, or progress streams from any background thread:

```dark
(tx, latestLevel) := useChannel(f32)

// `tx: UiSender(f32)` is `Send + Sync + Clone`
// Pass `tx` to any background thread -> `tx.send(0.75)` wakes the UI thread!
// Automatically closes (`tx.isOpen() == false`) when this view unmounts.
progressBar(latestLevel ?? 0.0)
```

---

## 5. Low-Level `UiDispatcher`

For external subsystems (audio callbacks, network reactors, OS notifications), grab a cloneable `Send + Sync` dispatcher from `UiSession`:

```dark
dispatcher := session.dispatcher() // Send + Sync + Clone
dispatcher.post(move {
    // Runs on the UI thread on the next `UiDriver.tick(...)`
})
```
