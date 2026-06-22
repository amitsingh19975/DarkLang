//! Visual style of a styled run / cell: colors + text attributes.

use bitflags::bitflags;

/// A terminal color.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Color {
    /// The terminal's default foreground/background.
    Default,
    /// One of the 16 ANSI colors (0..16).
    Ansi(u8),
    /// 256-color palette index.
    Indexed(u8),
    /// 24-bit truecolor with alpha (alpha 255 = opaque; use [`Color::rgb`] for that).
    Rgba(u8, u8, u8, u8),
    /// Inheritance placeholder: the inherited FOREGROUND (CSS `currentColor`). Resolved
    /// away during the render cascade; never reaches a cell.
    CurrentFg,
    /// Inheritance placeholder: the inherited BACKGROUND. Resolved during the cascade.
    CurrentBg,
}

impl Default for Color {
    fn default() -> Self {
        Color::Default
    }
}

impl Color {
    /// Opaque 24-bit truecolor (`Rgba` with alpha 255).
    pub const fn rgb(r: u8, g: u8, b: u8) -> Color {
        Color::Rgba(r, g, b, 255)
    }

    /// RGB with a **float** alpha in `0.0..=1.0` (clamped). Stored as 8-bit internally.
    pub fn rgba(r: u8, g: u8, b: u8, alpha: f32) -> Color {
        Color::Rgba(r, g, b, (alpha.clamp(0.0, 1.0) * 255.0).round() as u8)
    }

    /// RGB with alpha as a **percentage** `0.0..=100.0`.
    pub fn rgba_pct(r: u8, g: u8, b: u8, pct: f32) -> Color {
        Self::rgba(r, g, b, pct / 100.0)
    }

    /// Resolve this color for a FOREGROUND slot against the inherited pair. `Default` and
    /// `CurrentFg` → inherited fg; `CurrentBg` → inherited bg (cross-channel); else concrete.
    pub fn resolve_fg(self, in_fg: Color, in_bg: Color) -> Color {
        match self {
            Color::CurrentFg | Color::Default => in_fg,
            Color::CurrentBg => in_bg,
            other => other,
        }
    }

    /// Resolve this color for a BACKGROUND slot. `Default`/`CurrentBg` → inherited bg;
    /// `CurrentFg` → inherited fg (paint a background with the inherited text color).
    pub fn resolve_bg(self, in_fg: Color, in_bg: Color) -> Color {
        match self {
            Color::CurrentBg | Color::Default => in_bg,
            Color::CurrentFg => in_fg,
            other => other,
        }
    }

    /// Composite `self` (top) over `bottom`, returning an **opaque** color (terminals have
    /// no alpha). Only translucent `Rgba` blends; opaque tops overwrite. Blending needs a
    /// truecolor bottom — over a palette/`Default` bottom it falls back to the top's solid color.
    pub fn over(self, bottom: Color) -> Color {
        match self {
            Color::Rgba(_, _, _, 0) => bottom,
            Color::Rgba(r, g, b, 255) => Color::Rgba(r, g, b, 255),
            Color::Rgba(tr, tg, tb, a) => match bottom {
                Color::Rgba(br, bg, bb, _) => {
                    Color::Rgba(mix(tr, br, a), mix(tg, bg, a), mix(tb, bb, a), 255)
                }
                // TODO: resolve palette/Default to truecolor so they can blend too.
                _ => Color::Rgba(tr, tg, tb, 255),
            },
            opaque => opaque, // Default / Ansi / Indexed → straight overwrite
        }
    }
}

/// `top·a + bottom·(1−a)` for one 8-bit channel (straight alpha).
#[inline]
fn mix(top: u8, bottom: u8, a: u8) -> u8 {
    ((top as u16 * a as u16 + bottom as u16 * (255 - a as u16)) / 255) as u8
}

bitflags! {
    /// Cell text attributes. Mapped to SGR at ANSI emit time.
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
    pub struct Attrs: u16 {
        const BOLD      = 1 << 0;
        const DIM       = 1 << 1;
        const ITALIC    = 1 << 2;
        const UNDERLINE = 1 << 3;
        const STRIKE    = 1 << 4;
        const REVERSE   = 1 << 5;
        const BLINK     = 1 << 6;
    }
}

/// The visual style applied to a run of text or a single cell.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Style {
    pub fg: Color,
    pub bg: Color,
    pub attrs: Attrs,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_style() {
        let s = Style::default();
        assert_eq!(s.fg, Color::Default);
        assert_eq!(s.bg, Color::Default);
        assert!(s.attrs.is_empty());
    }

    #[test]
    fn attrs_combine() {
        let a = Attrs::BOLD | Attrs::ITALIC;
        assert!(a.contains(Attrs::BOLD));
        assert!(a.contains(Attrs::ITALIC));
        assert!(!a.contains(Attrs::UNDERLINE));
    }

    #[test]
    fn rgba_float_and_percent() {
        assert_eq!(Color::rgba(10, 20, 30, 0.5), Color::Rgba(10, 20, 30, 128)); // 127.5 → 128
        assert_eq!(Color::rgba_pct(10, 20, 30, 50.0), Color::Rgba(10, 20, 30, 128));
        assert_eq!(Color::rgba(1, 2, 3, 0.0), Color::Rgba(1, 2, 3, 0));
        assert_eq!(Color::rgba(1, 2, 3, 1.0), Color::Rgba(1, 2, 3, 255));
        assert_eq!(Color::rgba(1, 2, 3, 2.0), Color::Rgba(1, 2, 3, 255)); // clamped
    }
}
