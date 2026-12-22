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

### 2.3 Adaptive Liquid Glass (`GlassStyle` & `GlassVariant`)
Modeled after Apple's SwiftUI Liquid Glass (`glassEffect`), `std.gfx` and `std.ui` implement a physical optical glass rasterizer (`Canvas.drawLiquidGlass` / `SoftwareRenderer.rasterLiquidGlass`):
1. **Separable SIMD Gaussian Backdrop Blur** (`blurRadius`, O(1) per pixel).
2. **Convex Squircle Bevel Heightfield + 3D Snell's Law Refraction** (`ior`, `thickness`, `rimWidth`) — uses $h(x) = (1 - (1 - x)^4)^{1/4}$ and true 3D Snell's law ray refraction across the glass thickness for crisp meniscus lensing at the rim while keeping the flat interior calm.
3. **Spectral Chromatic Dispersion** (`dispersion`) — evaluates Snell's law at spread R/G/B indices of refraction along the curved bevel.
4. **Dynamic Backdrop Luminance Adaptation & Vibrance** (`adaptiveLuminance`, `saturation`, `tint`, `tintOpacity`) — samples average luminance behind the glass to auto-balance tint and specular contrast over changing content.
5. **Razor-Thin Schlick Fresnel Specular Rim & Hover Lift** (`specularIntensity`, `hoverAmount`) — crisp 1.65px directional catchlight + subtle SwiftUI-style hover lift.

Presets & customization via `Theme.withGlass(...)` or per-widget `Style.glass`:
```dark
// Global theme glass preset: .regular, .clear, .tinted, or .opaque (auto in highContrast)
th := Theme.dark().withGlass(
    GlassStyle.clear(dark = true)
        .withBlur(2.0)
        .withIor(1.54)
        .withThickness(22.0)
        .withDispersion(0.30),
)

// Or per-widget override:
card(elevation = .glass, style = .{ glass = .some(GlassStyle.tinted(activeTheme().accent)) }) {
    heading("Crystal Card", role = .title3)
}

// iOS / macOS vibrancy blur materials (`ultraThin`, `thin`, `regular`, `thick`, `ultraThick`, `chrome`):
blurBox(material = .ultraThin, padding = .all(14.0)) {
    text("iOS UltraThin Material")
}

// iOS progressive / variable edge blur in Canvas:
canvas.progressiveBlur(rect, CornerRadius.zero(), 22.0, .bottomToTop, Color.black().withAlpha(0.25))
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

---

## 5. Expressive Component Motion, `:focus-visible` & Inspection

Every interactive `std.ui` component is driven by the 4-lane SIMD `AnimTrack` spring engine (respecting `UiSession.reduceMotion` and idling at 0% CPU once settled):

- **`button` / `chip`**: tactile press scale (`1.0 → 0.96`), continuous M3 Expressive corner-radius morph (`+4px`), and smooth OKLab hover/press color crossfade.
- **`toggle`**: macOS 27 / iOS 26 capsule knob (`1.42×` aspect at rest, stretching when pressed) with bouncy spring glide, morphing into a crystal-clear refractive Liquid Glass lens (`blur = 0`, `Shadow.outerOnly = true` elevation shadow, and directional specular rim) while pressed.
- **`checkbox`**: bouncy spring check-pop with crisp vector checkmark (`✓`) + press scale + OKLab fill/border crossfade.
- **`slider` / `progressBar`**: spring-interpolated track fill, density-adaptive capsule thumb (`34×22px` on `.touch`, `22×16px` desktop), in-place thumb grab (`sliderGrabOffset` so clicking the thumb never jumps the value), and an iOS 26 / macOS 26 crystal-clear Liquid Glass droplet with Snell rim refraction and two-layer `outerOnly` drop shadow while dragged.
- **`segmentedControl` / `tabs`**: dedicated spring-animated sliding indicator (elevated pill for `segmentedControl`, 3px M3 accent underline bar for `tabs`) behind stationary labels.
- **`sheet` / `toast`**: spring scale + slide-up entrance/exit (`Style.scale` + `Style.offset`) with centered modal scrim and floating pill layout.
- **Shared-element `transitionId`**: morphs container bounds and clamped corner radius directly at crisp 1x resolution while translating children cleanly inside the morphing rounded clip.
- **CSS `:focus-visible`**: outer focus rings on `button`, `toggle`, `checkbox`, and `slider` appear only on keyboard/assistive navigation (`Tab`, arrows, `Space`/`Enter`) and stay hidden on pointer/touch clicks.

### Showcase & Visual Debugging
- Run the complete component gallery: `dark run ./examples/ui_components`
- Capture deterministic screenshots and step animations from the CLI or tests: see [`docs/ui_inspector.md`](./ui_inspector.md) (`DARK_UI_INSPECT` & `UiInspector`).
