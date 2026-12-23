# Dark `std.ui` Inspector & Visual Debugging Guide

`std.ui.inspector` provides a **deterministic, zero-dependency headless UI driver** built directly into `std.ui` (`runApp` and `UiInspector`). It allows developers, CI pipelines, and AI assistants to **see** rendered frames as PNGs, **inspect** layout/accessibility/animation state, **interact** with controls by label or coordinates, and **control the animation clock** frame-by-frame.

---

## 1. Zero-Code CLI Inspection (`DARK_UI_INSPECT`)

Every app launched via `runApp(...)` automatically checks the `DARK_UI_INSPECT` environment variable. When set, `runApp` runs headlessly using the exact same `UiDriver.tickWithDt`, `DefaultTextBackend` (CoreText on macOS), and `SoftwareRenderer` pipeline as `NativeShell`, executes the semicolon-separated command script, and exits cleanly with status `0`.

```sh
DARK_UI_INSPECT="
  shot frame0.png;
  click Overlays & Motion;
  settle;
  shot overlays.png;
  click Expand Hero Card;
  tick 4;
  shot hero_mid.png;
  dump
" ./examples/ui_components/build/aarch64-apple-darwin/debug/ui_components
```

### Optional HiDPI Scale

Set `DARK_UI_INSPECT_SCALE=2` to capture 2x Retina screenshots:

```sh
DARK_UI_INSPECT_SCALE=2 DARK_UI_INSPECT="shot retina.png" ./my_app
```

---

## 2. Script Command Reference

Commands are separated by `;` or newlines:

| Command | Description |
|---|---|
| `shot <path.png>` | Encodes the current framebuffer to an RGBA8 PNG using pure-Dark `encodePng` and writes it to `<path.png>`. |
| `dump` | Prints the frame number, `activeAnimCount`, `focusVisible`, every `A11yTree` node (`label`, `rect`, `focused`), and every active `AnimTrack` (`value`, `target`, `velocity`). |
| `hover <label>` | Moves the pointer to the center of the first widget matching `<label>` (exact match first, then substring). |
| `move <x> <y>` | Moves the pointer to logical coordinates `(x, y)`. |
| `down <label>` | Presses and holds primary mouse button on `<label>` (useful for inspecting tactile press scale / corner morphs). |
| `up <label>` | Releases primary mouse button on `<label>`. |
| `click <label>` | Moves, presses, renders, releases, and renders on the center of `<label>`. |
| `clickAt <x> <y>` | Clicks logical coordinates `(x, y)`. |
| `key <name>` | Dispatches a keyboard press: a letter, digit, `tab`, `enter`, `space`, `left`, `right`, `up`, `down`, `home`, `end`, `backspace`, `delete` or `esc`, with optional `shift+` and `cmd+` (Ctrl off Apple platforms) prefixes, e.g. `cmd+k`. Activates CSS `:focus-visible` outlines. |
| `scroll <x> <y> <dy>` | Sends a wheel delta of `dy` logical pixels at `(x, y)`; negative scrolls down. Follow with `tick` to let it ease. |
| `type <text>` | Sends UTF-8 `.textInput` events into the focused `textField`. |
| `tick [n] [dt_ms]` | Advances `n` deterministic frames (default `1` frame at `16.6667ms` = 60Hz). |
| `settle` | Advances 60Hz frames until `!session.hasActiveAnimations()` (up to 180 frames). |

---

## 3. Programmatic API (`UiInspector`)

You can also drive `UiInspector` directly from Dark unit tests or custom visual-regression harnesses:

```dark
use std.ui.{ Theme, UiInspector, button, useState, vstack }

insp := UiInspector.new(width = 640u32, height = 400u32, scale = 1.0, theme = Theme.dark())
view :: fn() {
    count := useState(0i64, key = "cnt")
    vstack(gap = 12.0, padding = .all(20.0)) {
        if button("Increment") {
            count.update { |n| n + 1i64 }
        }
    }
}

insp.renderFrame { view() }
_ = insp.click("Increment") { view() }
insp.tickFrames(4usize) { view() }
_ = insp.savePng("after_click.png")
insp.dumpTree()
```

### Pure-Dark PNG Encoding (`encodePng`)

`encodePng(width: u32, height: u32, in pixels: Vec(Rgba8)) -> Vec(u8)` is exported from `std.ui` and `std.ui.inspector`. It writes standard 8-bit RGBA PNG streams (uncompressed stored DEFLATE blocks + Adler-32 + CRC-32) with zero external C or system image dependencies.

---

## 4. Debugging Workflow Tips

- **Inspecting mid-flight animations**: Use `down <label>; shot pressed.png; up <label>; shot start.png; tick 4; shot mid.png; settle; shot end.png` to verify exact spring motion frame-by-frame.
- **Inspecting keyboard `:focus-visible`**: Use `key tab; key tab; shot focus.png` — pointer clicks keep `focusVisible = false`, while keyboard navigation sets `focusVisible = true`.
- **Inspecting layout & clipped widgets**: Run `dump` to see exact `(x, y, w, h)` logical rectangles for every node alongside active `AnimTrack` vectors.

## GPU frames

The inspector renders on the CPU unless `DARK_UI_RENDERER=gpu` is set, which draws each frame with the Metal renderer and
reads it back for `shot`. Use it to check the GPU path and to time it; compare its PNGs with the CPU ones for differences.

