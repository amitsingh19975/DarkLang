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
| `adaptiveSheet(open, title)` | Floating bottom sheet (`34px` corners) with a `dragHandle`: drag up for the full detent, down to shrink or dismiss, tap to toggle | Centered modal dialog with spring scale + scrim |
| `adaptiveActionSheet(open, title, actions)` | Floating sheet with a segmented action list; drag the handle down to dismiss | Compact centered confirmation dialog |
| `adaptiveNavigation(selected, items, icons)` | Full-height content scrolling behind a floating glass tab capsule | Left navigation sidebar with vector icons + pill badges |
| `adaptiveSplitView(showDetail, sidebar, detail)` | Single-pane list that pushes to a detail pane with a glass back pill | Side-by-side master-detail with selected row highlight |
| `navigationBar(title, backLabel, trailingLabel, trailingIcon, largeTitle, subtitle)` | Large title with optional subtitle and round action button | Compact top bar |
| `groupedList(header, footer)` | Segmented list: each row a tonal surface, `2px` gaps, `22px` outer corners | Compact grouped surface (`10px` corners) with `listDivider` hairlines |
| `settingsRow(title, isOn, subtitle, icon)` | Tonal rounded-square icon + check-thumb switch | Bare glyph + small switch |
| `floatingActionButton(icon, label)` | Tonal rounded square; extended when `label` is set | Same, if you use it |

Every adaptive overlay accepts `elevation: Elevation = .glass` (or `.raised` / `.overlay` / `.flat`) and respects `withGlassDisabled` and `withAnimationsDisabled`.

### Design language

There is one design for phones and tablets and one for desktop, held in `Theme.language` (`DesignLanguage.mobile` / `.desktop`). `Theme.fromSeed` picks it with `DesignLanguage.platformDefault()` (`.mobile` on iOS and Android), and `theme.withLanguage(.mobile)` restyles a theme explicitly. The mobile design takes floating glass chrome, large titles and floating sheets from SwiftUI, and tonal surfaces, segmented lists, check-thumb switches, the floating action button and the press shape morph from Material 3 Expressive.

### Floating chrome and content insets

`adaptiveNavigation` draws content behind the tab capsule and publishes its height as `contentBottomInset()`. `scrollView` pads its end by that amount, so the last row can scroll clear. Content that does not scroll, or your own floating buttons, should add the inset themselves. `withContentInset(bottom) { ... }` sets it for custom chrome.

### Collapsing large title

`largeTitleScrollView(title, subtitle, backLabel, trailingLabel, trailingIcon) { ... }` is an iOS-style header for phones. The large title scrolls away with the content, and a compact centered title appears on a blurred glass bar only once the large one has left the screen, so the two never show together. With glass off or in high contrast the bar is solid. `largeTitle = false` gives a pushed screen with just the compact title. On tablet and desktop it is a `navigationBar` above a `scrollView` (an empty title gives only the scroll view).

Inside `adaptiveSplitView`, pass `sidebarPadding = 0.0` so the bar reaches the screen edges. The split view's phone detail screen already shows the item title as its large title, so draw your own heading there only when `!isCompact()`.

### Navigation stack

`std/ui/navigation.dk` is a push/pop stack whose screens are values of your own enum, so a push cannot name a screen that does not exist and a `match` that misses one does not compile.

```dark
Screen :: enum { account, device(u32) }

extend Screen: NavRoute {
    navTitle :: fn(in self) -> str {
        return match self {
            .account => "Account",
            .device(_) => "Device",
        }
    }
}

nav := useNavigationStack(Screen)
navigationStack(nav, "Settings",
    root = {
        if listRow("Account") {
            nav.push(.account)
        }
    },
    destination = { |screen|
        match screen {
            .account => accountScreen(nav),
            .device(id) => deviceScreen(nav, id),
        }
    },
)
```

`nav` also has `pop()`, `popToRoot()`, `replace(route)`, `depth()` and `top()`. The root screen gets the collapsing large title; pushed screens get a back button named after the screen below. Routes must be `Copy`. Scroll position is kept per pushed screen.

`transition` chooses how screens change:

| `NavTransition` | Phone | Desktop |
|-----------------|-------|---------|
| `.slide` (default) | Slides in from the right; swipe from the left edge to go back | Crossfade |
| `.fade` | Crossfade, and widgets sharing a `Style.transitionId` morph between screens; no swipe | Crossfade |

There is no Escape key back yet.

### Gestures

`gestureArea(key, style, a11y) { ... }` wraps any content and returns what happened this frame as `GestureInfo` (`gesture`, `delta`, `velocity`):

```dark
g := gestureArea(key = "row") {
    listRow("Inbox")
}
match g.gesture {
    .swipe(.left) => archive(),
    .longPress => showMenu(),
    _ => {},
}
```

| `Gesture` | When |
|-----------|------|
| `.press`, `.drag` | Held down, still or moving (8px slop) |
| `.longPress` | Once, after 0.5s without moving |
| `.tap`, `.doubleTap` | Released in place; a double tap reports `.tap` first |
| `.swipe(direction)` | Released after 60px, or a fast flick |
| `.drop` | Released after a small slow drag, or after a long press |
| `.cancel` | A vertical drag turned into a list scroll |

`isHeld()` and `isReleased()` group these. Buttons inside an area keep their own taps. `trackGesture(id)` gives a custom interactive node the same recognizer; `dragHandle` and the stack's edge swipe are built on it. There is no pinch or rotate.

A `scrollView` no longer squeezes its content to fit: what does not fit scrolls.

### Scrolling

- Wheel and trackpad deltas are logical pixels (`Event.mouseWheel`); vertical motion is eased.
- At `.touch` density, dragging scrolls the list, a flick keeps gliding, and pulling past an end rubber-bands and springs back. A drag never activates the control it started on.
- `withAnimationsDisabled` / reduce motion turns off easing, momentum and bounce.

### Drag handle

`dragHandle(key, width, height, vertical, a11yLabel) -> DragInfo` reports a gesture (`dragging`, `delta`, `released`, `tapped`) and draws the grip. The caller decides what moves; `adaptiveSheet`, `adaptiveActionSheet` and `detentDrawer` are built on it.

```dark
offset := useState(0.0f32)
drag := dragHandle(key = "panel-grip")
if drag.dragging { offset.set(drag.delta.y) }
if drag.released { offset.set(0.0) }
```

The handle is pointer / touch only, so keep a button for keyboard users (the sheets keep `Expand` and `Done`).

---

## 3. Xcode-Like Live Preview (`std.ui.preview`)

Wrap any view in `runPreview` to preview it live across **Phone**, **iPad**, **Desktop**, and **Side-by-Side (Phone + Desktop)** frames with simulated camera cutout + home indicator safe-area insets and live Dark/Light, Glass, and Animation toggles:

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
