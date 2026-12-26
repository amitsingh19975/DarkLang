# Graphics library: `std.core.geom` and `std.gfx` (draft)

Status: design only, nothing here is built. Written 2026-12-16. A raylib-like library made for Dark: easy to pick up
(one import, an immediate-mode loop), and every layer is plain data so a user can plug in their own renderer. This
first part covers geometry and text; canvas, layout, input and backends come later. Points marked *(proposed)* are not
decided.

## 1. Principles

- **Layers, each usable alone.** A layer imports only the ones below it: `geom` → `gfx.color` → `gfx.text` → (later)
  `gfx.canvas`, `gfx.layout`, `gfx.backend`, `gfx.ui`.
- **Data, not calls into a device.** Drawing writes a command list; text shaping returns glyph runs. Nothing draws into
  a window behind the user's back, so a user renderer only has to consume data (no global GL-style state, unlike raylib).
- **Native where the platform does it better.** Text shaping, bidi, font fallback and rasterization come from the OS
  text stack (Core Text, DirectWrite, HarfBuzz + FreeType); a small pure-Dark engine exists for tests and freestanding.
- **Values, not references.** Fonts, layouts and atlases are owned values passed `in` / `inout`; native handles are
  wrapped in owned values with `@drop` and never reach user types.
- **Allocation through `context`.** Per-frame data lives in `tempScope`; long-lived caches use the allocator they were
  made with.

## 2. Where things live

```text
std/core/geom.dk          umbrella (`use.export`), NOT in the core prelude
std/core/geom/
  vec.dk                  geometry & swizzle extensions directly on fixed 2..=4-lane SIMD vectors (`f32x2`, `f32x3`, `f32x4`, `Simd(T, .fixed(D))`)
  rect.dk                 Size, Rect, Insets
  mat.dk                  Affine2 (2D transform), Mat / Mat2 / Mat3 / Mat4
  angle.dk                Angle (radians newtype)

std/gfx.dk                umbrella: re-exports geom, color, text
std/gfx/
  color.dk                Color (sRGB u8), LinearColor (f32)
  text.dk                 umbrella for text
  text/
    font.dk               FontDesc, Weight, Slant, Stretch, FontId, FontMetrics
    style.dk              TextStyle, Align, Wrap, Truncate
    layout.dk             TextLayout, Line, GlyphRun, hit testing, carets, selection rects
    engine.dk             TextEngine trait, FontError
    cache.dk              LayoutCache (LRU)
    atlas.dk              GlyphAtlas (skyline packer)
    coretext.dk           macOS / iOS engine (the only file with `@import`)
    basic.dk              pure-Dark engine + embedded font
    (later) directwrite.dk, harfbuzz.dk, canvas.dk (wasm)
```

- **Geometry is core, color is gfx.** `std.core.geom` is pure, generic and allocation-free, so it is available in
  core-only builds (`configureStd(core = true)`) and to users with no graphics (term cell rects, layout, physics, GPU
  kernels). It stays out of the core prelude so geometry extensions / `Rect` are not in every file. Color spaces and gamma are
  graphics meaning, so `Color` lives in `std.gfx`.
- `std.core.math` stays the lane-wise scalar functions; it gets no types.
- `std.gfx` re-exports `geom`: `gfx :: use std.gfx` gives `gfx.Rect`, `gfx.Mat4`, `gfx.Color`, `gfx.text`, and the SIMD vector geometry extensions.
- Only `gfx/text/coretext.dk` (and later the other native engines) use FFI, imported behind `#if` on the target, so a
  package using `std.gfx` needs the `.native` permission only when a native engine is linked.

## 3. `std.core.geom`

```dark
// Vectors are native fixed-width SIMD types (`f32x2`, `f32x3`, `f32x4`, `i32x2`, `Simd(T, .fixed(D))`),
// extended in `std.core.geom.vec` with swizzles (`.x`, `.zyx`, `.rgba`), bounded `[]`, scalar `*`/`/`, `Display`, and geom methods.
@repr(c) Size   :: struct($T: type = f32) { w: T, h: T }
@repr(c) Rect   :: struct($T: type = f32) { x: T, y: T, w: T, h: T }
@repr(c) Insets :: struct($T: type = f32) { top: T, right: T, bottom: T, left: T }
@repr(c) Affine2 :: struct { a: f32, b: f32, c: f32, d: f32, tx: f32, ty: f32 }
Mat    :: struct($T: type = f32, $R: usize where R >= 2 && R <= 4, $C: usize where C >= 2 && C <= 4 = R) { cols: [C]Simd(T, .fixed(R)) }
Angle  :: struct { rad: f32 }
```

- **Native SIMD vectors, no wrapper struct.** `f32x2` / `f32x3` / `f32x4` (and `i32x2`, `f64x4`, `Simd(T, .fixed(D))`)
  get geometry methods, GLSL/WGSL swizzles, bounded `[]` indexing, scalar `*`/`/`, and `Display` directly from `std.core.geom.vec`.
  `Rect(i32)` is a pixel rect (atlas, term cells).
- **Plain fields, `@repr(c)` on `Size`/`Rect`/`Insets`.** C layout so values upload to the GPU and cross FFI as they are (`Rect` is `CGRect`'s
  shape, `Affine2` is `CGAffineTransform`'s).
- **`f32x2` and `Size` are distinct**: a size is not a point. `rect.origin()` / `rect.size()` convert explicitly.
- **`Rect` is origin + size** (Core Graphics, DirectWrite) with `minX`, `maxX`, `minY`, `maxY`, `center`, `contains`,
  `intersect`, `union`, `inset(Insets)`, `offset`. Geometry has no "up": the y-down convention is `std.gfx`'s rule.
- **Matrices are column major** (GPU convention). `Affine2` covers 2D (`translate`, `scale`, `rotate(Angle)`, `then`,
  `invert`, `apply(f32x2)`); `Mat4` covers 3D math now (`perspective`, `lookAt`, `ortho`), no 3D rendering yet.
- **Operators** via `fn.op`: `+ - * /` between vectors, scalar `*` and `/`, unary `-`, `==`. Methods for `dot`,
  `cross`, `length`, `lengthSquared`, `normalize`, `lerp`, `min`, `max`, `clamp`, `abs`, `floor`, `round`.
- **`Angle`** stops degree / radian mix-ups: `Angle.deg(90)`, `Angle.rad(x)`, `a.degrees()`.

## 4. `std.gfx.color`

```dark
@repr(c) Color       :: struct { r: u8, g: u8, b: u8, a: u8 }        // sRGB, straight alpha
@repr(c) LinearColor :: struct { r: f32, g: f32, b: f32, a: f32 }    // linear, for blending
```

- `Color` is what APIs take and what is stored; `LinearColor` is for math. Conversion is explicit (`c.linear()`,
  `l.srgb()`), so gamma is never applied twice or skipped.
- `Color.hex(0xFF8800)`, `Color.hex(0xFF880080)` (with alpha), `Color.rgb(...)`, `Color.hsl(...)`, `c.withAlpha(a)`;
  with constant arguments they fold at compile time. Named constants (`Color.red`, `Color.transparent`) are `::` values.

## 5. `std.gfx.text`

### Model

The native engine shapes and rasterizes; Dark owns layout data, caching and pixels.

1. `engine.shape(text, style, maxWidth)` returns a `TextLayout`: lines, glyph runs, size. Wrapping and line breaks are
   the engine's, so they are right for every script.
2. A canvas draws a layout by emitting its glyph runs as data.
3. A renderer looks each glyph up in a `GlyphAtlas`; on a miss it calls `engine.raster` and uploads the bitmap, then
   draws textured quads. A renderer that draws text natively (a `CGContext` backend) can draw the runs directly, since
   glyph ids are the engine's own.

### Types

```dark
FontDesc :: struct {
    family: str = "",                // "" = the system UI font
    weight: Weight = .regular,       // thin..black, or a number 1..=1000
    slant: Slant = .upright,         // upright, italic, oblique
    stretch: Stretch = .normal,
    size: f32 = 14,                  // points
}
FontId      :: struct { raw: u32 }   // copy, hash: an index into the engine's table
FontMetrics :: struct { ascent: f32, descent: f32, lineGap: f32, capHeight: f32, xHeight: f32, unitsPerEm: u32 }

TextStyle :: struct {
    font: FontDesc,
    lineHeight: Option(f32) = .none, // none = the font's natural line height
    letterSpacing: f32 = 0,
    align: Align = .start,           // start, end, center, justify (start/end follow the paragraph direction)
    wrap: Wrap = .word,              // none, word, char
    truncate: Truncate = .none,      // none, end, middle, start (ellipsis)
    maxLines: Option(u32) = .none,
}

GlyphRun :: struct {
    font: FontId,
    size: f32,
    glyphs: []u16,                   // the engine's glyph ids
    positions: []f32x2,              // baseline origins, relative to the layout's top-left, y down
    clusters: []u32,                 // glyph -> UTF-8 byte offset in the source text
    rtl: bool,
}
Line :: struct { range: Range(u32), baseline: f32, width: f32, ascent: f32, descent: f32 }
TextLayout :: struct { size: Size, lines: Vec(Line), runs: Vec(GlyphRun) }
```

Queries on a `TextLayout`: `hitTest(point) -> u32` (byte offset), `caretRect(offset) -> Rect`,
`selectionRects(range) -> Vec(Rect)`, `lineAt(offset)`.

### The engine

```dark
TextEngine :: trait {
    font    :: fn(inout self, desc: FontDesc) -> Result(FontId, FontError)
    shape   :: fn(inout self, text: str, style: in TextStyle, maxWidth: Option(f32)) -> TextLayout
    raster  :: fn(inout self, glyph: GlyphKey, out bitmap: GlyphBitmap)   // alpha8, or rgba8 for color emoji
    metrics :: fn(self, font: FontId) -> FontMetrics
}
GlyphKey :: struct { font: FontId, glyph: u16, size: f32, subpixel: u8 }   // subpixel x offset in quarters
```

- **Engines**: `CoreTextEngine` (macOS / iOS, first), `BasicEngine` (pure Dark: Latin, kerning, one embedded font, no
  hinting; deterministic, so pixel and snapshot tests use it), later `DirectWriteEngine` and `HarfBuzzEngine`
  (HarfBuzz + FreeType + fontconfig, system libraries through `@library`, falling back to `BasicEngine` if missing).
- **Native handles** (`CTFontRef`, `IDWriteFontFace`) are refcounted; each is wrapped in an owned value whose `@drop`
  releases it, stored in the engine's table. User code sees only `FontId`.
- **Coordinates**: Core Text is y up; the engine flips, so every public position is y down, in points. The window's
  scale factor is applied at raster time (`size * scale`), never in layout.
- **Offsets**: UTF-8 byte offsets everywhere in the public API. Engines that work in UTF-16 (Core Text, DirectWrite)
  keep the mapping themselves.
- `gfx.text.default()` makes the platform's engine (picked with `#if`); engines are passed explicitly (`inout`), not
  through `context`, so code that measures text is testable with `BasicEngine`. *(proposed)*

### Caching

- `LayoutCache` is an LRU keyed by (text hash, style, max width), owned by whoever renders (a window, later); immediate-
  mode `text("hi")` shapes on the first frame only.
- `GlyphAtlas` packs rasterized glyphs into a texture-sized `Rect(i32)` space with a skyline packer; it is plain data
  (a pixel buffer, a dirty rect, `GlyphKey -> slot`), so any renderer uploads it the same way. *(proposed: it lives in
  `text/` for now; moves to a render module once one exists.)*

## 6. Open

1. Rich text (spans with different fonts and colors): not in v1; `shape` takes `[]Span` internally so adding it does not
   break the API. *(proposed)*
2. `TextLayout` storage: `Vec`s from `context.allocator` (per frame in `tempScope`, cached ones long-lived), or
   arena-only. *(proposed: `context.allocator`)*
3. Embedded fallback font for `BasicEngine`: an open font subset (~100KB) through `@paste(as: .bytes)`, linked only when
   `basic.dk` is used. Which font.
4. Windowing: a separate trait from the render backend (offscreen targets, a user's own window), or the backend owns
   it. *(leaning: separate)*
5. Backends after text: `term` (exists in `examples/ui`), a CPU rasterizer (PNG, tests), then one GPU backend.
6. `examples/ui` moves into `std.gfx.ui` once canvas and layout exist.
