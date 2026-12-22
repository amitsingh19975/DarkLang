# `std.ui` Design System & Component Guide

`std.ui` combines the strongest ideas from **Material 3 Expressive**, **Apple Liquid Glass**, **Radix / Shadcn**, and **Fluent 2** into a single cohesive, cross-platform design system:

- **OKLCH Seed-Generated Palettes (`Theme.fromSeed`)** with automatic WCAG perceptual contrast (`Theme.onColor`).
- **Adaptive Liquid Glass (`Elevation.glass` / `Variant.glass`)** backed by a fast O(1)-per-pixel separable SIMD frosted backdrop blur (`Canvas.backdropBlur`) + top-to-bottom specular rim highlight, automatically turning opaque in `.highContrast` mode so legibility never breaks.
- **Cross-Platform Density (`Density`)**: auto-selects `.touch` (≥44px hit targets) on iOS/Android and `.comfortable` (34px) on desktop/web, with `.compact` (28px) for pro desktop tools.
- **Orthogonal Component Axes (`Variant`, `Tone`, `ControlSize`)**: one composable API across all interactive controls, with M3 Expressive press shape-morphing and spring-driven motion.
- **Optical Concentric Radii (`Theme.concentricRadius`)**: nested controls automatically align with their outer container’s curvature.

---

## 1. OKLCH Seed Themes

Generate an entire harmonious palette (surface ladder, brand-tinted borders, glass chrome, semantic tones, and guaranteed-contrast foregrounds) from a single seed color:

```dark
use std.gfx.color.{ Color }
use std.ui.{ Density, Theme, ThemeMode, withTheme }

violetDark  := Theme.fromSeed(Color.hex(0x8B5CF6u32), .dark)
emeraldLite := Theme.fromSeed(Color.hex(0x10B981u32), .light, .compact)
highContrast := Theme.fromSeed(Color.hex(0xFACC15u32), .highContrast)
```

Built-in presets: `Theme.dark()`, `Theme.light()`, `Theme.highContrast()`.

---

## 2. Orthogonal Component Axes

| Axis | Values | Purpose |
| :--- | :--- | :--- |
| **`Variant`** | `.solid`, `.tonal`, `.outline`, `.ghost`, `.glass` | Visual emphasis & material |
| **`Tone`** | `.accent`, `.neutral`, `.success`, `.warning`, `.danger` | Semantic color intent |
| **`ControlSize`** | `.sm`, `.md`, `.lg` | Control height & padding (scaled by `Density`) |
| **`Elevation`** | `.flat`, `.raised`, `.overlay`, `.glass` | Container depth & Liquid Glass backdrop blur |

```dark
hstack(gap = 8.0) {
    button("Deploy",  variant = .solid,   tone = .accent)
    button("Preview", variant = .tonal,   tone = .accent)
    button("Export",  variant = .outline, tone = .neutral)
    button("Cancel",  variant = .ghost,   tone = .neutral)
    button("Delete",  variant = .tonal,   tone = .danger)
}
```

---

## 3. Core Component Catalog

### Containers & Chrome
- `safeArea`, `vstack`, `hstack`, `zstack`, `grid`, `box`, `scrollView`, `spacer`, `divider`
- `card(elevation = .flat | .raised | .overlay | .glass)` — elevated surfaces with specular rim lighting or frosted Liquid Glass backdrop blur
- `toolbar(elevation = .glass)` — floating Liquid Glass chrome bar with concentric radii

### Interactive Controls
- `button(label, variant, tone, size)` — pressable control with M3 Expressive press corner-radius morph
- `chip(label, selected, tone)` — compact pill filter/selection chip
- `segmentedControl(selected, items, variant, tone)` — horizontal pill switcher with concentric inner radius
- `tabs(selected, items, tone)` — horizontal tab bar
- `toggle(label, value)` — spring-animated switch knob + OKLab track color transition
- `checkbox(label, value)`
- `slider(label, value, min, max, step)`
- `textField(value, placeholder)` — OS-native keyboard editing (`Cmd/Ctrl+A/C/X/V`, word/line jump & delete)

### Overlays & Feedback
- `sheet(open, title, elevation = .glass) { ... }` — Adaptive Liquid Glass modal sheet with `animatedVisibility`
- `toast(open, message, tone)` — floating Liquid Glass notification pill with `animatedVisibility`
- `badge(label, tone)`, `progressBar(ratio)`, `heading`, `text`, `image`, `customCanvas`

---

## 4. Named Dynamic Type (`FontRole` + `shrinkToFit`)

Instead of hardcoding pixel sizes, pass a semantic `FontRole` (`.largeTitle`, `.title`, `.title2`, `.title3`, `.headline`, `.body`, `.callout`, `.subheadline`, `.footnote`, `.caption`, `.caption2`). Every role automatically scales with `Theme.baseFontSize` (auto-adjusted by `Density`) and `Theme.textScale` (OS / accessibility Dynamic Type):

```dark
heading("Workspace", role = .largeTitle, shrinkToFit = true)
text("Section Header", role = .headline)
text("Supporting note", role = .caption, muted = true)

// Scale the entire app's typography for accessibility:
withTheme(activeTheme().withTextScale(1.25)) {
    myView()
}
```
