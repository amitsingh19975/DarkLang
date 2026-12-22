# `std.ui` Animation & View Transitions Guide

`std.ui` ships with a frame-rate-independent, 4-lane SIMD animation engine (`std.ui.anim`) and **CSS-style shared-element view transitions** (`Style.transitionId` + `viewTransition`).

Key design goals:
- **Zero boilerplate**: no `@Namespace`, no nested `SharedTransitionScope` / `AnimatedVisibilityScope`, no manual ticker wiring.
- **Interruptible physics**: closed-form analytical damped harmonic oscillators preserve velocity when retargeted mid-flight and remain unconditionally stable at any refresh rate (30Hz–240Hz).
- **Perceptual color blending**: `Color` animates in **OKLabA** so transitions never pass through muddy gray.
- **Zero-cost idle**: when all tracks settle, `UiDriver` automatically stops rendering and drops to **0% animation CPU** (and pauses automatically on mobile `.suspended`).
- **Accessibility first**: setting `session.reduceMotion = true` automatically resolves all springs and tweens as instant `.snap` transitions.

---

## 1. Quick Start: `useAnimate`

Animate any `Animatable` value (`f32`, `f32x2`, `Color`, `Rect`, `CornerRadius`, `Insets`) right inside your view function:

```dark
use std.ui

myCard :: fn() {
    expanded := useState(false)

    // Smoothly spring height, corner radius, and OKLab color on state change
    height := useAnimate(if expanded.get() { 180.0f32 } else { 72.0f32 }, Animation.spatialDefault())
    radius := useAnimate(
        if expanded.get() { CornerRadius.all(20.0) } else { CornerRadius.all(10.0) },
        Animation.spatialFast(),
    )
    bg := useAnimate(
        if expanded.get() { activeTheme().surfaceHover } else { activeTheme().surface },
        Animation.effectsFast(),
    )

    card(style = .{
        height = .px(height),
        radius = radius,
        bg = .some(Paint.color(bg)),
    }) {
        if button(if expanded.get() { "Collapse" } else { "Expand" }) {
            expanded.update { |v| !v }
        }
    }
}
```

---

## 2. CSS-Style View Transitions (`transitionId` + `viewTransition`)

Unlike SwiftUI’s `matchedGeometryEffect` or Jetpack Compose’s `SharedTransitionLayout`, `std.ui` adopts the mental model of **CSS View Transitions**: simply give matching widgets on two different pages/states the same `Style.transitionId`.

```dark
appView :: fn() {
    selected := useState(false)
    route := if selected.get() { "detail" } else { "gallery" }

    viewTransition(route) {
        if selected.get() {
            // Page B: Detail screen
            vstack(gap = 12.0, padding = .all(20.0)) {
                card(style = .{
                    width = .px(480.0),
                    height = .px(240.0),
                    radius = .all(18.0),
                    transitionId = "album-hero",
                }) {
                    heading("Midnight Synth")
                    text("Full album details...")
                }
                if button("Back") { selected.set(false) }
            }
        } else {
            // Page A: Gallery grid
            vstack(gap = 12.0, padding = .all(20.0)) {
                card(style = .{
                    width = .px(160.0),
                    height = .px(100.0),
                    radius = .all(10.0),
                    transitionId = "album-hero",
                }) {
                    text("Midnight Synth")
                }
                if button("Open") { selected.set(true) }
            }
        }
    }
}
```

### How It Works Under the Hood
1. After Flexbox/Grid layout finishes each frame, `UiFrame` records `{ rect, radius }` for every node with a non-empty `Style.transitionId` in `UiSession.transitionSnapshots`.
2. When the next frame lays out a node with the same `transitionId` at a different `Rect` or `CornerRadius`, `UiSession` automatically starts (or **retargets mid-flight**, preserving velocity!) a 4-lane SIMD spring track from the old bounds/radius to the new bounds/radius.
3. During painting, active transitions apply a live FLIP `Affine2` transform so the element and its children glide seamlessly from Page A’s position/size to Page B’s position/size.
4. `viewTransition(routeKey)` optionally adds a smooth route crossfade whenever `routeKey` changes.

Customize the spring per element with `Style.transitionAnim`:

```dark
card(style = .{
    transitionId = "hero",
    transitionAnim = .some(Animation.bouncy()),
}) { ... }
```

---

## 3. Enter / Exit Visibility (`animatedVisibility`)

In declarative UI, writing `if showModal.get() { ... }` unmounts the subtree immediately with no exit animation. Use `animatedVisibility` to keep the subtree mounted while animating out (`1.0 → 0.0`) and automatically unmount once settled:

```dark
animatedVisibility(showToast.get(), anim = Animation.spatialFast()) { |progress|
    card(style = .{ opacity = progress }) {
        text("Saved to workspace!")
    }
}
```

---

## 4. Gesture & Imperative Control (`useAnimatable`)

When tracking a live pointer/touch drag and flinging into a spring on release, use `useAnimatable`:

```dark
dragOffset := useAnimatable(0.0f32)

// During drag: snap immediately with zero lag
dragOffset.snapTo(currentY)

// On release: hand off release velocity into a spring
dragOffset.animateTo(0.0f32, Animation.spatialDefault(), velocity = f32x4.new(releaseVelY, 0.0, 0.0, 0.0))
```

---

## 5. Built-In Curves & Presets

### Material 3 Expressive + Apple Spring Presets

| Preset | `response` | `dampingRatio` | Best Used For |
| :--- | :---: | :---: | :--- |
| `Animation.spatialFast()` | `0.22s` | `0.85` | Toggles, checkboxes, press scale, shape morphs |
| `Animation.spatialDefault()` | `0.35s` | `0.82` | Sheets, drawers, sliding indicators, `transitionId` morphs |
| `Animation.spatialSlow()` | `0.50s` | `0.85` | Full-screen modals, large hero transitions |
| `Animation.effectsFast()` | `0.14s` | `1.00` | Hover/focus colors, opacity (zero overshoot) |
| `Animation.effectsDefault()` | `0.24s` | `1.00` | Theme crossfades, route fades (zero overshoot) |
| `Animation.bouncy()` | `0.38s` | `0.65` | Playful expressive pop |

### Timed Tweens & Easing
- `Animation.easeOut(duration)` — cubic ease-out (`default = 0.2s`)
- `Animation.emphasized(duration)` — Material 3 emphasized cubic-bezier `(0.2, 0.0, 0.0, 1.0)`
- `Animation.tween(duration, Easing.cubicBezier(x1, y1, x2, y2))`
- `Animation.snap` — instant jump (zero duration)

---

## 6. Supported `Animatable` Types

All types pack into a single 16-byte `f32x4` SIMD vector stepped in parallel:

| Type | SIMD Lanes | Settle Epsilon |
| :--- | :--- | :---: |
| `f32` | `(x, 0, 0, 0)` | `0.0005` |
| `f32x2` | `(x, y, 0, 0)` | `0.05` px |
| `Color` | OKLabA `(L, a, b, alpha)` | `0.001` |
| `Rect` | `(x, y, w, h)` | `0.05` px |
| `CornerRadius` | `(tl, tr, br, bl)` | `0.05` px |
| `Insets` | `(top, right, bottom, left)` | `0.05` px |

You can animate any custom struct by implementing `extend MyType: Animatable`.

---

## 7. Headless Deterministic Testing

`UiHarness` exposes `advanceAnimations(dt) { ... }` for deterministic, wall-clock-independent unit tests:

```dark
harness.advanceAnimations(1.0 / 60.0) {
    myView()
}
assert(!harness.session.hasActiveAnimations())
```
