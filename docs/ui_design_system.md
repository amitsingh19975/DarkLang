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

// Liquid Glass is optional — disable globally via Theme, per-subtree via `withGlass(false)`,
// or per-component via `elevation = .raised | .flat | .overlay` (or an explicit `style.bg`):
withGlassDisabled {
    picker("Renderer", pickIdx, items) // renders as a crisp solid surface!
}
picker("Renderer", pickIdx, items, elevation = .raised)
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
- `radioGroup(selected, options)` — spring-pop inner dot radio group with active row tint
- `stepper(label, value, min, max, step)` — SwiftUI compact capsule `- | value | +` stepper
- `picker(label, selected, items)` — trigger button + floating Liquid Glass dropdown menu
- `searchBar(query, placeholder, shortcut)` — pill search bar with vector magnifying glass, live clear `×`, and shortcut badge
- `splitButton(items, selected, tone)` — M3 Expressive primary action pill + connected chevron dropdown
- `buttonGroup(selected, items, tone)` — M3 Expressive connected button group where the active item spring-expands while neighbors compress
- `fabMenu(open, items, tone)` — morphing squircle→circle FAB + stacked Liquid Glass action pills
- `floatingTabBar(selected, items, badgeIndex, badgeText)` — SwiftUI iOS 26 floating Liquid Glass tab bar with active glass pill & badge
- `disclosureGroup(title, expanded) { ... }` — SwiftUI accordion with spring-rotating vector chevron
- `avatar(initials, size, tone, status)` & `listRow(title, subtitle, initials, badgeText)` — grouped inset list rows & presence avatars

### Morphing Loaders, Overlays & Cross-Library Patterns
- `loadingIndicator(variant = .morph | .spinner | .ring, progress, phase)` — M3 Expressive continuous polar-radial `MorphShape` loader (`.softBurst`, `.clover`, `.squircle`, `.star`, `.pill`, `.circle`), SwiftUI spinner, and determinate ring
- `actionButton(label, state = .idle | .loading | .done)` — pill → spinner circle → success pill morph
- `glassMorphDroplets(expanded)` — SwiftUI `GlassEffectContainer`-style Liquid Glass droplet merge/split via `Canvas.drawLiquidGlassMorph` (smooth-min SDF `smin` liquid bridge)
- `dynamicPill(expanded, title, trailing, detail)` — Dynamic Island pill→card Liquid Glass morph
- `sheet(open, title, elevation = .glass) { ... }` — Adaptive Liquid Glass modal sheet with `animatedVisibility`
- `alertDialog(open, title, message, destructive)` — centered Liquid Glass confirmation dialog
- `commandPalette(open, query, commands, shortcuts)` — Raycast / Shadcn `⌘K` fuzzy-filtered Liquid Glass command palette
- `toast(open, message, tone)` & `toastStack(items, expanded)` — floating Liquid Glass toast & Sonner-style 3D stacked expanding toast deck
- `detentDrawer(detent = .peek | .half | .full, title) { ... }` — Vaul / SwiftUI spring detent drawer
- `badge(label, tone)`, `progressBar(ratio)`, `heading`, `text`, `image`, `customCanvas`

---

### Mobile and Desktop Design Languages

Components style themselves from `Theme.language` (`.mobile` or `.desktop`). Single-line labels use `text(..., singleLine = true)`, which shrinks to `minFontSize` and then ends with `...` instead of wrapping. `dragHandle`, `settingsRow` and `floatingActionButton` are described in [ui_responsive_preview.md](ui_responsive_preview.md).

---

### Modal layers

Sheets, dialogs and drawers are modal, like an HTML `<dialog>` opened with `showModal()`. While one is open:

- everything outside it is inert: no clicks, hover, scrolling, drags, keyboard activation or assistive-technology actions;
- Tab and Shift+Tab stay inside it, and focus returns to where it was when the layer closes;
- it is drawn above everything else and dims the whole window, wherever it is declared (so a `toast` shows beneath it);
- several stack by `Style.zIndex`, then by the order they opened, and only the top one takes input.

`Style.modal = true` gives a custom container the same behaviour.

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

Every interactive `std.ui` component is driven by the 4-lane SIMD `AnimTrack` spring engine (respecting `UiSession.reduceMotion`, scoped `withAnimations(false) { ... }` / `withAnimationsDisabled { ... }` on any component or subtree, and idling at 0% CPU once settled):

- **`button` / `chip`**: tactile press scale (`1.0 → 0.96`), continuous M3 Expressive corner-radius morph (`+4px`), and smooth OKLab hover/press color crossfade.
- **`toggle`**: macOS 27 / iOS 26 capsule knob (`1.42×` aspect at rest, stretching when pressed) with bouncy spring glide, morphing into a crystal-clear refractive Liquid Glass lens (`blur = 0`, `Shadow.outerOnly = true` elevation shadow, and directional specular rim) while pressed.
- **`checkbox`**: bouncy spring check-pop with crisp vector checkmark (`✓`) + press scale + OKLab fill/border crossfade.
- **`slider` / `progressBar`**: spring-interpolated track fill, density-adaptive capsule thumb (`34×22px` on `.touch`, `22×16px` desktop), in-place thumb grab (`sliderGrabOffset` so clicking the thumb never jumps the value), and an iOS 26 / macOS 26 crystal-clear Liquid Glass droplet with Snell rim refraction and two-layer `outerOnly` drop shadow while dragged.
- **`segmentedControl` / `tabs`**: dedicated spring-animated sliding indicator (elevated pill for `segmentedControl`, 3px M3 accent underline bar for `tabs`) behind stationary labels.
- **`sheet` / `toast`**: spring scale + slide-up entrance/exit (`Style.scale` + `Style.offset`) with centered modal scrim and floating pill layout.
- **Shared-element `transitionId`**: morphs container bounds and clamped corner radius directly at crisp 1x resolution while translating children cleanly inside the morphing rounded clip.
- **CSS `:focus-visible`**: outer focus rings on `button`, `toggle`, `checkbox`, and `slider` appear only on keyboard/assistive navigation (`Tab`, arrows, `Space`/`Enter`) and stay hidden on pointer/touch clicks.

### Showcase, Responsive Preview & Visual Debugging
- Run the complete component gallery (including the **Icons** tab): `dark run ./examples/ui_components`
- Run the Xcode-like responsive mobile + desktop preview: `dark run ./examples/ui_preview` (see [`docs/ui_responsive_preview.md`](./ui_responsive_preview.md) for adaptive components, `runPreview`, `std.fs_watch.FileWatcher`, and hot reload)
- Capture deterministic screenshots and step animations from the CLI or tests: see [`docs/ui_inspector.md`](./ui_inspector.md) (`DARK_UI_INSPECT` & `UiInspector`).
- Draw screens sent as JSON, for example by an AI agent: see [`docs/ui_documents.md`](./ui_documents.md) (`std.ui.doc`).

---

## 6. Vector Icons & SVG Rendering (`std.gfx.svg` + `std.ui`)

`std.gfx.svg` provides a pure-Dark, cross-platform SVG path and document renderer that draws crisp vector graphics directly onto `Canvas` (`fillPath` / `strokePath`) with 4× supersampled anti-aliasing and non-zero winding (clean inner cutouts/holes) at any DPI:

- **Path data (`d="..."`)**: Full SVG path command set — `M/m`, `L/l`, `H/h`, `V/v`, `C/c`, `S/s`, `Q/q`, `T/t`, `A/a` (exact W3C F.6.5/F.6.6 center-parameterized elliptical arc to cubic Bezier conversion), and `Z/z`, including compact Material/Lucide syntax (`10-5`, `.5.5`, `a4 4 0 014 4`).
- **SVG elements**: `<svg viewBox>`, `<path>`, `<circle>`, `<ellipse>`, `<rect rx ry>`, `<line>`, `<polyline>`, `<polygon>`.
- **Presentation attributes**: `fill`, `stroke`, `stroke-width`, `stroke-linecap`, `stroke-linejoin`, `opacity`, `fill-opacity`, `stroke-opacity`, `#RGB`/`#RRGGBB`/`#RRGGBBAA`, `currentColor`, `none`, and named colors.

### High-Level `std.ui` Icon Components

```dark
use std.ui.{ Icons, iconPath, svgIcon }

// Built-in 24x24 Material Symbols (or any Material / custom `d="..."` string):
iconPath(Icons.settings(), size = 24.0, tone = .accent)
iconPath(Icons.search(), size = 20.0)

// Full `<svg>` document (Lucide, Heroicons, or multi-color brand SVGs):
svgIcon(
    "<svg viewBox=\"0 0 24 24\" fill=\"none\" stroke=\"currentColor\" stroke-width=\"2\" stroke-linecap=\"round\" stroke-linejoin=\"round\"><circle cx=\"12\" cy=\"12\" r=\"10\"/><path d=\"M2 12h20\"/></svg>",
    size = 24.0,
    tone = .accent,
)
```

- **`Icons`**: Built-in 24×24 Material Symbols paths: `home`, `search`, `settings`, `check`, `close`, `add`, `star`, `heart`, `bell`, `inbox`, `bolt`, `trash`, `chevronRight`, `chevronLeft`, `chevronDown`, `chevronUp`, `unfoldMore`, `compass`, `sparkles`.
- **Direct `Canvas` API (`std.gfx.svg`)**: `SvgDocument.parse(svg)` + `doc.draw(&canvas, dst, tint = ...)` or `drawSvgPath(&canvas, d, dst, color, ...)`, plus `parseSvgPath(d)` and `parseSvgColor(s)`.

---

## 7. GPU Rendering (`MetalRenderer` + `RendererMode`)

On Apple targets `NativeShell` draws the whole frame on the GPU (`std.gfx.platform.apple.renderer.MetalRenderer`,
`ShellConfig.renderer = .auto`):

- Rects, strokes, shadows, glyphs and images are instanced quads whose shader uses the same distance functions as the
  CPU renderer, so the two look alike. Backdrop blur and Liquid Glass blur a half resolution copy of what is behind them.
- Vector paths (icons) are rasterized once on the CPU into a mask atlas and reused.
- `DARK_UI_RENDERER=software` or `ShellConfig.{ renderer = .software }` selects the CPU `SoftwareRenderer`, which is also
  the fallback where there is no Metal.
- Limits: a rotated or skewed rect, glyph or image draws its bounding box; detached panel windows still use the CPU.
- `std.gfx.platform.apple.metal.MetalBackend` is separate: a `MeshBackend` (`lowerToMesh` + `submitMesh`) for triangle
  meshes. A mesh cannot blur, so glass draws as its flat tint there.

---

## 8. Virtualized Lists & Infinite Scrolling (`std.ui.virtual_list`)

For large or unbounded/infinite datasets (tens of thousands to millions of items), use the virtualized containers exported from `std.ui` so layout, hit-testing, and rendering stay **O(visible)** rather than O(N):

- **`virtualList(itemCount, ...)` / `virtualListFor(items, id = \.id, ...)`**: Virtualized vertical list — **no `itemHeight` required** (just like Jetpack Compose's `LazyColumn` and SwiftUI's `LazyVStack`). Automatically measures each rendered row's actual laid-out height using a lazy Fenwick tree (O(log visited) time, O(visited) memory — handles 1,000,000+ variable-height items) with scroll anchoring and ID-keyed height caching across prepends/inserts/reorders. Optionally pass `itemHeight = .some(px)` for the O(1) uniform-height fast path. Returns `true` when scrolled within `nearEndThreshold` logical pixels of the bottom for effortless infinite-scroll pagination.
- **`virtualGrid(itemCount, columns, ...)` / `virtualGridFor(items, id = \.id, columns, ...)`**: Multi-column virtualized grid with automatic or optional fixed `rowHeight = .some(px)`.
- **`useScrollState(key)` -> `ScrollState`**: SwiftUI / Jetpack Compose-style scroll state & controller with `scrollToItem(idx, align, offset, animated)`, `animateScrollToItem(idx, align, offset)`, `scrollToId(id, align, offset, animated)`, `animateScrollToId(id, align, offset)`, `scrollToOffset(y, animated)`, `animateScrollToOffset(y)`, `scrollBy(delta, animated)`, `scrollToTop(animated)`, `scrollToBottom(animated)`, `firstVisibleItemIndex()`, `firstVisibleItemScrollOffset()`, `visibleRange()`, `scrollOffset()`, `viewportHeight()`, `totalHeight()`, `canScrollBackward()`, `canScrollForward()`, `isScrolling()`, `isNearEnd(threshold)`, and `invalidateHeights()`.

```dark
use std.ui.{ ScrollAlign, button, listRow, useScrollState, virtualListFor }

scroll := useScrollState("feed")
if button("Jump to pinned") {
    scroll.animateScrollToId(pinnedId, align = .center)
}

nearEnd := virtualListFor(
    items = items.asSlice(),
    id = \.id,
    gap = 8.0,
    state = .some(scroll),
    key = "feed",
) { |item, _idx|
    listRow(item.title.view(), subtitle = item.subtitle.view())
}
if nearEnd {
    loadNextPage(&items)
}
```

---

## 9. Rich Styled Text (`AnnotatedString` + `richText` / `text`)

`std.ui.annotated` provides a Jetpack Compose `AnnotatedString` / SwiftUI `AttributedString`-style rich text model exported directly from `std.ui`:

- **`SpanStyle`**: Inline style overrides (`color`, `background`, `backgroundRadius`, `fontSize`, `fontScale`, `weight`, `slant`, `underline`, `strikethrough`, `letterSpacing`, `baselineShift` for superscript/subscript) with shorthand constructors (`bold()`, `semibold()`, `italic()`, `colored(c)`, `highlighted(bg, fg, radius)`, `underlined()`, `struck()`, `superscript()`, `subscript()`).
- **`AnnotatedStringBuilder` / `buildAnnotatedString`**: Fluent builder supporting `append`, `appendStyled`, `appendBold`, `appendItalic`, `appendColor`, `appendHighlight`, `appendCode`, `appendLink`, plus nested `withStyle(span, ...)` and `withAnnotation(tag, item, ...)`.
- **`text(rich)` / `richText(rich)`**: Baseline-aligned multi-span word-wrapping widget rendering on both `SoftwareRenderer` and `MetalRenderer`, with full accessibility (`A11yNode.label = rich.plainText()`).

```dark
use std.ui.{ AnnotatedStringBuilder, SpanStyle, activeTheme, buildAnnotatedString, text }

th := activeTheme()
rich := buildAnnotatedString(fn(inout b: AnnotatedStringBuilder) {
    b.append("Hello ")
    b.appendBold("Dark", color = .some(th.accent))
    b.append(" with ")
    b.appendHighlight("pills", th.accent.withAlpha(0.2), fg = .some(th.accent))
    b.append(" and ")
    b.appendLink("docs", "https://darklang.dev", th.accent)
})
text(rich)
```
