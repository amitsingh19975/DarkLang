//! Programmatic styled-text construction — a Compose `AnnotatedString.Builder`-style API.
//!
//! Build text with nested style **scopes**: a `push`ed [`SpanStyle`] *merges* onto the
//! surrounding style (it only overrides the fields it sets; attrs are OR-ed). `build()`
//! produces a [`StaticText`] (a `TextSource`), so it feeds straight into the engine.
//!
//! ```ignore
//! let s = annotated(|b| {
//!     b.append("Hello ");
//!     b.with(SpanStyle::fg(Color::Ansi(1)).bold(), |b| { b.append("world"); });
//!     b.append("!");
//! });
//! ```

use crate::source::StaticText;
use crate::style::{Attrs, Color, Style};
use std::ops::Range;

/// A partial style for a span — unset fields inherit the surrounding style.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SpanStyle {
    pub fg: Option<Color>,
    pub bg: Option<Color>,
    /// Attributes added on top of the surrounding ones.
    pub attrs: Attrs,
}

impl SpanStyle {
    pub fn new() -> Self {
        Self::default()
    }
    pub fn fg(c: Color) -> Self {
        Self { fg: Some(c), ..Self::default() }
    }
    pub fn bg(c: Color) -> Self {
        Self { bg: Some(c), ..Self::default() }
    }
    pub fn with_fg(mut self, c: Color) -> Self {
        self.fg = Some(c);
        self
    }
    pub fn with_bg(mut self, c: Color) -> Self {
        self.bg = Some(c);
        self
    }
    pub fn bold(mut self) -> Self {
        self.attrs |= Attrs::BOLD;
        self
    }
    pub fn dim(mut self) -> Self {
        self.attrs |= Attrs::DIM;
        self
    }
    pub fn italic(mut self) -> Self {
        self.attrs |= Attrs::ITALIC;
        self
    }
    pub fn underline(mut self) -> Self {
        self.attrs |= Attrs::UNDERLINE;
        self
    }
    pub fn strike(mut self) -> Self {
        self.attrs |= Attrs::STRIKE;
        self
    }
    pub fn reverse(mut self) -> Self {
        self.attrs |= Attrs::REVERSE;
        self
    }
    pub fn blink(mut self) -> Self {
        self.attrs |= Attrs::BLINK;
        self
    }

    /// Merge onto `base`: set fields override; attrs are OR-ed.
    fn apply(self, base: Style) -> Style {
        Style {
            fg: self.fg.unwrap_or(base.fg),
            bg: self.bg.unwrap_or(base.bg),
            attrs: base.attrs | self.attrs,
        }
    }
}

/// Builds styled text with nested style scopes.
#[derive(Debug)]
pub struct Builder {
    text: String,
    spans: Vec<(Range<usize>, Style)>,
    stack: Vec<Style>, // effective style per scope; top = current
}

impl Default for Builder {
    fn default() -> Self {
        Self::new()
    }
}

impl Builder {
    pub fn new() -> Self {
        Self {
            text: String::new(),
            spans: Vec::new(),
            stack: vec![Style::default()],
        }
    }

    fn current(&self) -> Style {
        *self.stack.last().unwrap() // the base is never popped
    }

    /// Append text in the current style.
    pub fn append(&mut self, s: &str) -> &mut Self {
        let start = self.text.len();
        self.text.push_str(s);
        let end = self.text.len();
        let style = self.current();
        if style != Style::default() {
            // Extend the previous span if it's adjacent + same style; else start a new one.
            match self.spans.last_mut() {
                Some((range, prev)) if range.end == start && *prev == style => range.end = end,
                _ => self.spans.push((start..end, style)),
            }
        }
        self
    }

    /// Enter a style scope: `span` merges onto the surrounding style.
    pub fn push(&mut self, span: SpanStyle) -> &mut Self {
        let merged = span.apply(self.current());
        self.stack.push(merged);
        self
    }

    /// Leave the most recent style scope.
    pub fn pop(&mut self) -> &mut Self {
        if self.stack.len() > 1 {
            self.stack.pop();
        }
        self
    }

    /// Run `f` inside a style scope (push + body + pop).
    pub fn with(&mut self, span: SpanStyle, f: impl FnOnce(&mut Self)) -> &mut Self {
        self.push(span);
        f(self);
        self.pop()
    }

    /// Finish into a `StaticText`.
    pub fn build(self) -> StaticText {
        StaticText::from_parts(self.text, self.spans)
    }
}

/// Build a styled `StaticText` with a Compose-style closure.
pub fn annotated(f: impl FnOnce(&mut Builder)) -> StaticText {
    let mut b = Builder::new();
    f(&mut b);
    b.build()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::source::TextSource;

    #[test]
    fn nested_styles_merge() {
        let red = Color::Ansi(1);
        let s = annotated(|b| {
            b.append("a"); // default
            b.with(SpanStyle::fg(red), |b| {
                b.append("b"); // red
                b.with(SpanStyle::new().bold(), |b| {
                    b.append("c"); // red + bold (merged)
                });
                b.append("d"); // red again
            });
            b.append("e"); // default
        });

        assert_eq!(s.text(), "abcde");
        let spans = s.spans();
        assert_eq!(spans.len(), 3); // b(red), c(red+bold), d(red) — a/e default = no span
        assert_eq!(spans[0], (1..2, Style { fg: red, ..Style::default() }));
        assert_eq!(spans[1].0, 2..3);
        assert_eq!(spans[1].1.fg, red); // bold scope inherited the red
        assert!(spans[1].1.attrs.contains(Attrs::BOLD));
        assert_eq!(spans[2], (3..4, Style { fg: red, ..Style::default() }));
    }

    #[test]
    fn adjacent_same_style_merges() {
        let s = annotated(|b| {
            b.with(SpanStyle::fg(Color::Ansi(2)), |b| {
                b.append("a");
                b.append("b"); // adjacent + same style → one span
            });
        });
        assert_eq!(s.spans().len(), 1);
        assert_eq!(s.spans()[0].0, 0..2);
    }

    #[test]
    fn feeds_the_engine() {
        use crate::config::RenderConfig;
        use crate::measure::measure;

        let s = annotated(|b| {
            b.append("hi ");
            b.with(SpanStyle::fg(Color::Ansi(1)), |b| {
                b.append("red");
            });
        });
        let m = measure(&s, &RenderConfig::default());
        // run splits at the style boundary: "hi " (default) + "red" (styled)
        assert_eq!(m.styles.len(), 2); // default + the styled run
        let last = m.clusters.last().unwrap(); // 'd' of "red"
        assert_eq!(m.styles[last.style()].fg, Color::Ansi(1));
    }
}
