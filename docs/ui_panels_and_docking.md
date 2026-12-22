# `std.ui` Attachable, Detachable & Tabbed Panels Guide

`std.ui.panel` provides **windows-within-a-window** with three seamless placement modes—all sharing a single `UiSession` so `useState`, `Signal`, and animations stay **100% live-synced** when docking, floating, or tearing out into a real OS window.

---

## 1. Three Placement Modes (`PanelMode`)

| Mode | Behavior | Platforms |
| :--- | :--- | :--- |
| **`.docked(DockSlot)`** | Attached to `.left`, `.right`, `.top`, or `.bottom`. When 2+ panels share a slot, they **automatically merge into tabs**. | All 6 platforms |
| **`.floating(Rect)`** | Draggable, resizable Adaptive Liquid Glass sub-window inside `dockSpace`, with live edge drop-zone preview to re-attach. | All 6 platforms |
| **`.detached(Rect)`** | Real native OS window (`std.window.Window`) managed by `NativeShell`, sharing the exact same `UiSession`. | macOS, Windows, Linux *(gracefully falls back to `.floating` on iOS/Android/Web)* |

---

## 2. Quick Start

```dark
use std.core.geom.{ Rect }
use std.ui.{ DockSlot, PanelMode, dockSpace, panel, usePanel, workspace }

myApp :: fn() {
    inspector := usePanel(
        title = "Inspector",
        initial = .docked(.right),
        dockSize = 280.0,
        detachable = true,   // set `false` to prevent OS window detach
        key = "inspector",
    )
    layers := usePanel(
        title = "Layers",
        initial = .docked(.right), // same slot -> automatically tabbed with Inspector!
        key = "layers",
    )

    dockSpace(flex = 1.0) {
        workspace {
            // Main editor content (automatically skipped inside detached OS windows)
            heading("Canvas")
        }

        panel(inspector) {
            heading("Properties")
        }
        panel(layers) {
            heading("Layer Stack")
        }
    }
}
```

---

## 3. Locking & Programmatic Control

Control permissions per panel in `usePanel`:
- `detachable: bool = true` — allow/disallow tearing out into a native OS window
- `dockable: bool = true` — allow/disallow docking into edge slots
- `floatable: bool = true` — allow/disallow in-window floating mode
- `resizable: bool = true` — enable/disable corner resize grip on floating windows
- `closable: bool = true` — show/hide title-bar close button (`×`)

Imperative methods on `PanelHandle`:
- `handle.dock(.left | .right | .top | .bottom)`
- `handle.floatAt(Rect.new(x, y, w, h))`
- `handle.detach()` / `handle.attach()`
- `handle.show()` / `handle.hide()` / `handle.isVisible()`

Closing a detached native OS window automatically re-attaches the panel back to its last dock slot so panels are never lost.
