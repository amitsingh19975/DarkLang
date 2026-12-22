# Responsive UI, Mobile/Desktop Adaptation, Preview & Hot Reload

Dark `std.ui` lets you write **one declarative UI tree** that automatically adapts across phones (`.compact`), tablets (`.medium`), and desktops (`.expanded`), preview it live in an Xcode-like multi-device canvas, and hot-reload on save using the cross-platform `std.fs_watch.FileWatcher`.

---

## 1. Responsive Breakpoints (`std.ui.responsive`)

| `SizeClass` | Viewport Width | Typical Device |
| :--- | :--- | :--- |
| `.compact` | `< 600px` | iPhone / Android portrait, narrow split pane |
| `.medium` | `600px ..< 960px` | iPad / tablet, half-screen desktop |
| `.expanded` | `>= 960px` | Desktop / widescreen |

Helpers:
- `activeViewport() -> f32x2` — current logical viewport size (or simulated preview device size via `withViewport`).
- `activeSizeClass() -> SizeClass` / `isCompact() -> bool`
- `responsive(compact, medium, expanded)` — overloaded for `f32`, `u32`, and `str`.
- `adaptiveStack(gap) { ... }` — `hstack` on `.medium`/`.expanded`, `vstack` on `.compact`.
- `adaptiveGrid(compactCols = 1, mediumCols = 2, expandedCols = 3, gap = 12.0) { ... }`

---

## 2. Adaptive Mobile ↔ Desktop Components

| Component | Mobile (`.compact`) | Desktop (`.medium` / `.expanded`) |
| :--- | :--- | :--- |
| `adaptiveSheet(open, title)` | Full-width bottom sheet with grab handle, `22px` top corners, safe-area bottom inset, and `Expand`/`Half` toggle | Centered floating modal dialog with spring scale + scrim |
| `adaptiveActionSheet(open, title, actions)` | iOS-style bottom grouped action stack + separated `Cancel` pill | Compact centered confirmation dialog |
| `adaptiveNavigation(selected, items)` | Content above a floating Liquid Glass bottom tab bar with safe-area padding | Left navigation sidebar beside main content |
| `adaptiveSplitView(showDetail, sidebar, detail)` | Single-pane master list → pushes to detail pane with `< Back` `navigationBar` | Side-by-side master-detail two-pane layout |
| `navigationBar(title, backLabel, trailingLabel)` | Compact top bar respecting top `safeAreaInsets()` (Dynamic Island / status bar) | Standard desktop top bar |

Every adaptive overlay accepts `elevation: Elevation = .glass` (or `.raised` / `.overlay` / `.flat`) and respects `withGlassDisabled` and `withAnimationsDisabled`.

---

## 3. Xcode-Like Live Preview (`std.ui.preview`)

Wrap any view in `runPreview` to preview it live across **iPhone**, **iPad**, **Desktop**, and **Side-by-Side (Phone + Desktop)** frames with simulated Dynamic Island + home indicator safe-area insets and live Dark/Light, Glass, and Animation toggles:

```dark
use std.ui.{ PreviewDevice, runPreview }

main :: fn() {
    runPreview(title = "My App Preview", initialDevice = .sideBySide) {
        myResponsiveApp()
    }
}
```

Try the included preview showcase:
```bash
./target/release/dark run ./examples/ui_preview
```

---

## 4. Cross-Platform File Watcher (`std.fs_watch`) & Hot Reload

`std.fs_watch.FileWatcher` provides a zero-dependency, cross-platform recursive file watcher (`created`, `modified`, `removed`) backed by `std.fs.metadata`, `std.fs.readDir`, and `std.hash.DefaultHasher` — working identically on macOS, Linux, Windows, iOS, and Android:

```dark
use std.fs_watch.{ FileWatcher, WatchConfig }
use std.string.{ String }

w := FileWatcher.new(WatchConfig.{
    recursive = true,
    extensionFilter = String.from(".dk"),
    pollIntervalMs = 150u64,
})
_ = w.watch("./examples/ui_preview")
events := w.waitNext(0u64)       // sync or async-aware (yields via std.async.sleep inside async.run)
events := w.waitNextAsync(1000u64) // cooperative async wait with timeout
events := w.waitNextCancelable(&cancelFlag, 0u64) // cooperative cancelable wait for UI tasks
```

### Live Hot Reload Runner (`examples/ui_hotreload`)

Run any Dark UI app or `runPreview` target with automatic rebuild + instant preview relaunch on `.dk` file save (preserving the previous window if a compile error occurs):

```bash
DARK_WATCH_TARGET=examples/ui_preview ./target/release/dark run ./examples/ui_hotreload
```
