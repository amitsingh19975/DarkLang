use crate::renderer::style::Style;
use dark_lang_adt::immutable_str::ImmutableStr;

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct AnnotatedString {
    segments: Vec<Segment>,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub(crate) struct Segment {
    text: ImmutableStr,
    style: Option<Style>,
}

impl AnnotatedString {
    /// Create a new empty annotated string
    pub fn new() -> Self {
        Self {
            segments: Vec::new(),
        }
    }

    /// Create a builder for constructing an annotated string
    pub fn builder() -> AnnotatedStringBuilder {
        AnnotatedStringBuilder::new()
    }

    /// Get total character length
    pub fn len(&self) -> usize {
        self.segments.iter().map(|s| s.text.len()).sum()
    }

    /// Check if empty
    pub fn is_empty(&self) -> bool {
        self.segments.is_empty() || self.segments.iter().all(|s| s.text.is_empty())
    }

    /// Iterate over segments
    pub fn segments(&self) -> impl Iterator<Item = (&str, &Option<Style>)> {
        self.segments.iter().map(|s| (s.text.as_str(), &s.style))
    }

    /// Get plain text (without styles)
    pub fn to_plain_string(&self) -> String {
        self.segments.iter().map(|s| s.text.as_str()).collect()
    }

    /// Push a new segment
    pub fn push(&mut self, text: impl Into<ImmutableStr>, style: Style) {
        let text = text.into();
        if !text.is_empty() {
            self.segments.push(Segment {
                text,
                style: Some(style),
            });
        }
    }

    /// Extend with another annotated string
    pub fn extend(&mut self, other: AnnotatedString) {
        self.segments.extend(other.segments);
    }

    /// Clear all segments
    pub fn clear(&mut self) {
        self.segments.clear();
    }

    pub fn iter(&self) -> Iter<'_> {
        Iter {
            inner: self.segments.iter(),
        }
    }
}

impl Default for AnnotatedString {
    fn default() -> Self {
        Self::new()
    }
}

impl From<&str> for AnnotatedString {
    fn from(s: &str) -> Self {
        Self::builder().text(s).build()
    }
}

impl From<String> for AnnotatedString {
    fn from(s: String) -> Self {
        Self::builder().text(s).build()
    }
}

impl From<ImmutableStr> for AnnotatedString {
    fn from(value: ImmutableStr) -> Self {
        Self {
            segments: vec![Segment {
                text: value,
                style: None,
            }],
        }
    }
}

#[derive(Debug, Clone)]
pub struct Iter<'a> {
    inner: std::slice::Iter<'a, Segment>,
}

impl<'a> Iterator for Iter<'a> {
    type Item = (&'a str, &'a Option<Style>);

    fn next(&mut self) -> Option<Self::Item> {
        self.inner.next().map(|s| (s.text.as_str(), &s.style))
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        self.inner.size_hint()
    }
}

impl<'a> ExactSizeIterator for Iter<'a> {
    fn len(&self) -> usize {
        self.inner.len()
    }
}

impl<'a> DoubleEndedIterator for Iter<'a> {
    fn next_back(&mut self) -> Option<Self::Item> {
        self.inner.next_back().map(|s| (s.text.as_str(), &s.style))
    }
}

/// Iterator over annotated string segments (by value, consuming)
#[derive(Debug)]
pub struct IntoIter {
    inner: std::vec::IntoIter<Segment>,
}

impl Iterator for IntoIter {
    type Item = (ImmutableStr, Option<Style>);

    fn next(&mut self) -> Option<Self::Item> {
        self.inner.next().map(|s| (s.text, s.style))
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        self.inner.size_hint()
    }
}

impl ExactSizeIterator for IntoIter {
    fn len(&self) -> usize {
        self.inner.len()
    }
}

impl DoubleEndedIterator for IntoIter {
    fn next_back(&mut self) -> Option<Self::Item> {
        self.inner.next_back().map(|s| (s.text, s.style))
    }
}

// IntoIterator for &AnnotatedString
impl<'a> IntoIterator for &'a AnnotatedString {
    type Item = (&'a str, &'a Option<Style>);
    type IntoIter = Iter<'a>;

    fn into_iter(self) -> Self::IntoIter {
        self.iter()
    }
}

// IntoIterator for AnnotatedString (consuming)
impl IntoIterator for AnnotatedString {
    type Item = (ImmutableStr, Option<Style>);
    type IntoIter = IntoIter;

    fn into_iter(self) -> Self::IntoIter {
        IntoIter {
            inner: self.segments.into_iter(),
        }
    }
}

/// Builder for constructing annotated strings
#[derive(Debug, Clone)]
pub struct AnnotatedStringBuilder {
    segments: Vec<Segment>,
    current_style: Option<Style>,
}

impl AnnotatedStringBuilder {
    /// Create a new builder with default style
    pub fn new() -> Self {
        Self {
            segments: Vec::new(),
            current_style: None,
        }
    }

    /// Build the final annotated string
    pub fn build(self) -> AnnotatedString {
        AnnotatedString {
            segments: self.segments,
        }
    }

    /// Set the current style for subsequent segments
    pub fn style(mut self, style: Style) -> Self {
        self.current_style = Some(style);
        self
    }

    /// Reset to default style
    pub fn reset_style(mut self) -> Self {
        self.current_style = None;
        self
    }

    /// Add text with current style
    pub fn text(mut self, text: impl Into<ImmutableStr>) -> Self {
        let text = text.into();
        if !text.is_empty() {
            self.segments.push(Segment {
                text,
                style: self.current_style.clone(),
            });
        }
        self
    }

    /// Add text with a specific style (doesn't change current style)
    pub fn styled(mut self, text: impl Into<ImmutableStr>, style: Style) -> Self {
        let text = text.into();
        if !text.is_empty() {
            self.segments.push(Segment {
                text,
                style: Some(style),
            });
        }
        self
    }

    /// Add plain text (default style)
    pub fn plain(self, text: impl Into<ImmutableStr>) -> Self {
        self.styled(text, Style::default())
    }

    /// Add bold text
    pub fn bold(self, text: impl Into<ImmutableStr>) -> Self {
        self.styled(text, Style::new().with_bold(true))
    }

    /// Add italic text
    pub fn italic(self, text: impl Into<ImmutableStr>) -> Self {
        self.styled(text, Style::new().with_italic(true))
    }

    /// Add dimmed text
    pub fn dimmed(self, text: impl Into<ImmutableStr>) -> Self {
        self.styled(text, Style::new().with_dimmed(true))
    }

    /// Add underlined text
    pub fn underline(self, text: impl Into<ImmutableStr>) -> Self {
        self.styled(text, Style::new().with_underline(true))
    }

    /// Add text with foreground color
    pub fn fg(self, text: impl Into<ImmutableStr>, color: crate::renderer::style::Color) -> Self {
        self.styled(text, Style::new().with_fg(Some(color)))
    }

    /// Add text with background color
    pub fn bg(self, text: impl Into<ImmutableStr>, color: crate::renderer::style::Color) -> Self {
        self.styled(text, Style::new().with_bg(Some(color)))
    }

    /// Add error-styled text (red + bold)
    pub fn error(self, text: impl Into<ImmutableStr>) -> Self {
        self.styled(
            text,
            Style::new()
                .with_fg(Some(crate::renderer::style::Color::Red))
                .with_bold(true),
        )
    }

    /// Add warning-styled text (yellow + bold)
    pub fn warning(self, text: impl Into<ImmutableStr>) -> Self {
        self.styled(
            text,
            Style::new()
                .with_fg(Some(crate::renderer::style::Color::Yellow))
                .with_bold(true),
        )
    }

    /// Add success-styled text (green + bold)
    pub fn success(self, text: impl Into<ImmutableStr>) -> Self {
        self.styled(
            text,
            Style::new()
                .with_fg(Some(crate::renderer::style::Color::Green))
                .with_bold(true),
        )
    }

    /// Add info-styled text (cyan)
    pub fn info(self, text: impl Into<ImmutableStr>) -> Self {
        self.styled(
            text,
            Style::new().with_fg(Some(crate::renderer::style::Color::Cyan)),
        )
    }

    /// Extend with another annotated string
    pub fn extend(mut self, other: AnnotatedString) -> Self {
        self.segments.extend(other.segments);
        self
    }
}

impl Default for AnnotatedStringBuilder {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_empty() {
        let s = AnnotatedString::new();
        assert!(s.is_empty());
        assert_eq!(s.len(), 0);
    }

    #[test]
    fn test_builder_basic() {
        let s = AnnotatedString::builder()
            .text("Hello")
            .text(" ")
            .text("World")
            .build();

        assert_eq!(s.len(), 11);
        assert_eq!(s.to_plain_string(), "Hello World");
    }

    #[test]
    fn test_builder_styled() {
        let s = AnnotatedString::builder()
            .plain("Normal ")
            .bold("Bold ")
            .italic("Italic")
            .build();

        assert_eq!(s.to_plain_string(), "Normal Bold Italic");
        assert_eq!(s.iter().len(), 3);
    }

    #[test]
    fn test_iter() {
        let s = AnnotatedString::builder()
            .text("Hello")
            .text(" ")
            .text("World")
            .build();

        let texts: Vec<&str> = s.iter().map(|(text, _)| text).collect();
        assert_eq!(texts, vec!["Hello", " ", "World"]);
    }

    #[test]
    fn test_iter_ref() {
        let s = AnnotatedString::builder()
            .text("A")
            .text("B")
            .text("C")
            .build();

        // Can iterate multiple times with &s
        assert_eq!(s.iter().count(), 3);
        assert_eq!(s.iter().count(), 3);

        // for loop uses IntoIterator for &AnnotatedString
        let mut count = 0;
        for (text, _style) in &s {
            count += 1;
            assert!(["A", "B", "C"].contains(&text));
        }
        assert_eq!(count, 3);
    }

    #[test]
    fn test_into_iter() {
        let s = AnnotatedString::builder()
            .text("A")
            .text("B")
            .text("C")
            .build();

        // Consuming iterator
        let texts: Vec<String> = s.into_iter().map(|(text, _)| text.to_string()).collect();

        assert_eq!(texts, vec!["A", "B", "C"]);
    }

    #[test]
    fn test_iter_double_ended() {
        let s = AnnotatedString::builder()
            .text("A")
            .text("B")
            .text("C")
            .build();

        let mut iter = s.iter();
        assert_eq!(iter.next().map(|(t, _)| t), Some("A"));
        assert_eq!(iter.next_back().map(|(t, _)| t), Some("C"));
        assert_eq!(iter.next().map(|(t, _)| t), Some("B"));
        assert_eq!(iter.next(), None);
    }

    #[test]
    fn test_iter_exact_size() {
        let s = AnnotatedString::builder()
            .text("A")
            .text("B")
            .text("C")
            .build();

        let iter = s.iter();
        assert_eq!(iter.len(), 3);
    }

    #[test]
    fn test_extend() {
        let s1 = AnnotatedString::builder().text("Hello").build();
        let s2 = AnnotatedString::builder().text(" World").build();

        let s3 = AnnotatedString::builder().extend(s1).extend(s2).build();

        assert_eq!(s3.to_plain_string(), "Hello World");
    }

    #[test]
    fn test_from_str() {
        let s: AnnotatedString = "Hello".into();
        assert_eq!(s.to_plain_string(), "Hello");
    }
}
