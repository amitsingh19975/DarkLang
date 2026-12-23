# Inspecting a UI

A `std.ui` program can run without a window. You give it a script, and it renders frames, clicks and types, and saves screenshots. It is how to check a layout in CI, follow an animation frame by frame, or let a tool see what the program draws.

## From the command line

Every program that starts with `runApp` obeys `DARK_UI_INSPECT`. Nothing in the program changes:

```bash
DARK_UI_INSPECT="shot first.png; click Overlays; settle; shot overlays.png; dump" ./ui_components
```

The program runs the commands, which are separated by `;` or new lines, and exits.

| Command | Does |
|---|---|
| `shot FILE.png` | saves the current frame |
| `dump` | prints every widget with its label and rectangle, and the running animations |
| `click LABEL`, `clickAt X Y` | clicks a widget or a point |
| `down LABEL`, `up LABEL` | presses and releases, to see the pressed state |
| `hover LABEL`, `move X Y` | moves the pointer |
| `key NAME` | a key: `tab`, `enter`, `space`, `esc`, arrows, `home`, `end`, `backspace`, `delete`, a letter or digit, with `shift+` or `cmd+` |
| `type TEXT` | types into the focused field |
| `scroll X Y DY` | turns the wheel; negative scrolls down |
| `tick [N] [MS]` | advances frames, one of 16.7 ms unless said |
| `settle` | advances until the animations stop, at most 180 frames |

A label matches exactly, or else as part of a label. A label that matches nothing is reported and the script goes on, so read the output:

```text
[inspect] saved first.png (980x680, frame=1)
[inspect] click: widget not found: Overlays & Motion
```

`DARK_UI_INSPECT_SCALE=2` saves at twice the resolution. Frames are drawn on the CPU; `DARK_UI_RENDERER=gpu` draws them with the GPU renderer instead, to compare the two.

## Finding your way

Run `dump` first. It lists what can be clicked:

```text
[inspect] === frame=3 activeAnims=0 focusVisible=true ===
  node[2] label="Dark" rect=(786,24,46,28) focused=true
  node[22] label="Overlays" rect=(300,132,85,34) focused=false
```

To look at an animation halfway, advance a few frames instead of settling: `click Expand Hero Card; tick 4; shot mid.png`.

To check keyboard focus outlines, use `key tab`. Clicking does not show them.

## From a program

`UiInspector` does the same from Dark. The view is written as a closure after each call:

```dark ignore
use std.ui.{ Theme, UiInspector, button, text, useState, vstack }

counter :: fn() {
    count := useState(0i64, key = "count")
    vstack(gap = 12.0, padding = .all(20.0)) {
        text(count.get().toString())
        if button("Increment") {
            count.update { |n| n + 1i64 }
        }
    }
}

main :: fn() {
    insp := UiInspector.new(width = 320u32, height = 200u32, scale = 1.0, theme = Theme.dark())
    insp.renderFrame { counter() }
    found := insp.click("Increment") { counter() }
    insp.settle(180usize, 1.0 / 60.0) { counter() }
    println(f"clicked={found}")
    println(f"shown={insp.findBounds("1") is .some(_)}")
    _ = insp.savePng("counter.png")
}
```

| Method | Does |
|---|---|
| `renderFrame`, `tick`, `tickFrames`, `settle` | draw and advance |
| `click`, `hover`, `press`, `release`, `clickAt`, `moveTo` | the pointer |
| `pressKey`, `typeText` | the keyboard |
| `findBounds` | where a labelled widget is |
| `savePng`, `dumpTree` | look |
| `runScript` | run the command form above |

Give `tick`, `tickFrames` and `settle` all their arguments. Leaving out the frame time is refused at present ("a call that leaves a parameter to its default isn't lowered yet").
