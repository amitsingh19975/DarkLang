window.DARK_SRC_FILE = {
  "module": "std.core.geom",
  "file": "std/core/geom.dk",
  "docHref": "std_core_geom.html",
  "lines": [
    "<span class=\"tok-cmt\">//! Geometry for graphics, layout and physics: SIMD vector extensions, sizes, rectangles, transforms and angles.</span>",
    "<span class=\"tok-cmt\">//!</span>",
    "<span class=\"tok-cmt\">//! Pure and freestanding: no allocation, no OS, available in core-only builds. Not in the prelude, so import what you use</span>",
    "<span class=\"tok-cmt\">//! (`use std.core.geom.{ Rect }` or `use std.core.geom.vec`); `std.gfx` re-exports all of it.</span>",
    "<span class=\"tok-cmt\">//!</span>",
    "<span class=\"tok-cmt\">//! - `f32x2`, `f32x3`, `f32x4` / `Simd(T, .fixed(D))`: geometry &amp; swizzle extensions (`std.core.geom.vec`).</span>",
    "<span class=\"tok-cmt\">//! - [`Size`], [`Rect`], [`Insets`]: extents, axis-aligned rectangles, edge widths (`std.core.geom.rect`).</span>",
    "<span class=\"tok-cmt\">//! - [`Affine2`], [`Mat4`]: 2D transforms and 4x4 matrices (`std.core.geom.mat`).</span>",
    "<span class=\"tok-cmt\">//! - [`Angle`]: an angle that knows its unit (`std.core.geom.angle`).</span>",
    "<span class=\"tok-cmt\">//!</span>",
    "<span class=\"tok-cmt\">//! The generic types take `f32` when no element type is written: `Rect(i32)` is a pixel rectangle.</span>",
    "<span class=\"tok-cmt\">//! Every type is laid out as C does (`@repr(c)`), so values upload to a GPU or cross FFI as they are. Geometry has no</span>",
    "<span class=\"tok-cmt\">//! &quot;up&quot;: `std.gfx` puts y down.</span>",
    "",
    "<span class=\"tok-kw\">use</span>.export std.core.geom.angle.{ <span class=\"tok-type\">Angle</span> }",
    "<span class=\"tok-kw\">use</span>.export std.core.geom.vec",
    "<span class=\"tok-kw\">use</span>.export std.core.geom.rect.{ <span class=\"tok-type\">Size</span>, <span class=\"tok-type\">Rect</span>, <span class=\"tok-type\">Insets</span> }",
    "<span class=\"tok-kw\">use</span>.export std.core.geom.mat.{ <span class=\"tok-type\">Affine2</span>, <span class=\"tok-type\">Mat</span>, <span class=\"tok-type\">Mat2</span>, <span class=\"tok-type\">Mat3</span>, <span class=\"tok-type\">Mat4</span> }"
  ]
};
