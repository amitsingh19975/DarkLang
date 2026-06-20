//! Styled-text sources. Two impls: `StaticText` (one-shot) and, later, `RopeText` (editable).

use crate::style::Style;
use std::borrow::Cow;
use std::ops::Range;

/// A source of styled text fed into the measure pass.
///
/// Style spans are assumed sorted and non-overlapping over the byte range.
pub trait TextSource {
    fn text(&self) -> Cow<'_, str>;
    fn len_bytes(&self) -> usize;
    fn spans(&self) -> &[(Range<usize>, Style)];
}

/// Static styled text — for labels and diagnostics. No incremental machinery.
#[derive(Debug, Clone, Default)]
pub struct StaticText {
    text: String,
    spans: Vec<(Range<usize>, Style)>,
}

impl StaticText {
    pub fn new(text: impl Into<String>) -> Self {
        Self {
            text: text.into(),
            spans: vec![],
        }
    }

    /// Attach a style span. Builder style.
    pub fn with_span(mut self, range: Range<usize>, style: Style) -> Self {
        self.spans.push((range, style));
        self
    }

    /// Construct from pre-built text + spans (used by the annotated-string builder).
    pub(crate) fn from_parts(text: String, spans: Vec<(Range<usize>, Style)>) -> Self {
        Self { text, spans }
    }
}

impl TextSource for StaticText {
    fn text(&self) -> Cow<'_, str> {
        Cow::Borrowed(&self.text)
    }

    fn len_bytes(&self) -> usize {
        self.text.len()
    }

    fn spans(&self) -> &[(Range<usize>, Style)] {
        &self.spans
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn new_and_len() {
        let t = StaticText::new("hi");
        assert_eq!(t.len_bytes(), 2);
        assert_eq!(t.text().as_ref(), "hi");
        assert!(t.spans().is_empty());
    }

    #[test]
    fn with_span_pushes() {
        let t = StaticText::new("hello").with_span(0..2, Style::default());
        assert_eq!(t.spans().len(), 1);
        assert_eq!(t.spans()[0].0, 0..2);
    }

    #[test]
    fn len_is_bytes_not_chars() {
        let t = StaticText::new("世"); // 1 char, 3 UTF-8 bytes
        assert_eq!(t.len_bytes(), 3);
    }
}
