use std::borrow::Cow;
use std::fmt;

use dark_lang_adt::immutable_str::ImmutableStr;
use smallvec::SmallVec;
use unicode_width::UnicodeWidthStr;

use crate::renderer::style::Style;

/// A run of text tagged with a *semantic* role rather than a concrete color.
///
/// The role is resolved to a [`Style`] at render time via
/// [`Theme`](crate::theme::Theme), which lets terminal output pick colors while
/// structured output (JSON) keeps the meaning intact.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum TextAnnotation {
    /// No styling; inherits the ambient style when rendered.
    Plain,
    /// Emphasised text (typically italic).
    Emphasis,
    /// Strongly emphasised text (typically bold).
    Strong,
    /// Inline code / literal source fragment.
    Code,
    /// The "expected" side of a mismatch.
    Expected,
    /// The "found" / actual side of a mismatch.
    Found,
    /// An identifier (symbol, variable, type name).
    Identifier,
    /// An explicit style escape hatch, bypassing the theme.
    Custom(Style),
}

/// Reusable syntax-highlighting roles. A small, fixed palette for rendering
/// source / IR / CST tokens with color. Each role resolves to a concrete
/// [`Style`] via [`Syntax::style`] and is emitted as `TextAnnotation::Custom`
/// through the builder's [`AnnotatedStringBuilder::syntax`] scope — so it reuses
/// the whole `AnnotatedString` → `Theme` → `Terminal` rendering path, no separate
/// color system. Callers classify their own tokens into these roles.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Syntax {
    /// SSA value (`%a`).
    Value,
    /// Global / symbol (`@f`).
    Global,
    /// Type (`!i32`).
    Type,
    /// Block label / ref (`^bb`).
    Block,
    /// Attribute (`#attr`).
    Attr,
    /// Language keyword (`module`, `to`, `floordiv`, …).
    Keyword,
    /// Dialect op name (`arith.addi`).
    OpName,
    /// Numeric literal.
    Number,
    /// Boolean literal.
    Bool,
    /// String literal.
    Str,
    /// Operator (`+ - * / -> =`).
    Operator,
    /// Punctuation (`, : ; ( ) { } < >`).
    Punct,
    /// Comment.
    Comment,
    /// No special styling.
    Plain,
}

impl Syntax {
    /// The default (dark-background) palette. Override by mapping roles yourself
    /// if you need a different theme.
    pub fn style(self) -> Style {
        use crate::renderer::style::Color;
        let mut s = Style::new();
        match self {
            Syntax::Value => {
                s.set_fg(Some(Color::Cyan));
            }
            Syntax::Global => {
                s.set_fg(Some(Color::Yellow));
                s.set_bold(true);
            }
            Syntax::Type => {
                s.set_fg(Some(Color::Green));
            }
            Syntax::Block => {
                s.set_fg(Some(Color::Magenta));
            }
            Syntax::Attr => {
                s.set_fg(Some(Color::Blue));
            }
            Syntax::Keyword => {
                s.set_fg(Some(Color::Magenta));
                s.set_bold(true);
            }
            Syntax::OpName => {
                s.set_fg(Some(Color::Blue));
                s.set_bold(true);
            }
            Syntax::Number | Syntax::Bool => {
                s.set_fg(Some(Color::Yellow));
            }
            Syntax::Str => {
                s.set_fg(Some(Color::Green));
            }
            Syntax::Operator => {
                s.set_fg(Some(Color::White));
            }
            Syntax::Punct => {
                s.set_dimmed(true);
            }
            Syntax::Comment => {
                s.set_dimmed(true);
                s.set_italic(true);
            }
            Syntax::Plain => {}
        }
        s
    }
}

impl Default for TextAnnotation {
    fn default() -> Self {
        Self::Plain
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct AnnotatedString {
    segments: SmallVec<[Segment; 2]>,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub(crate) struct Segment {
    text: ImmutableStr,
    annotation: TextAnnotation,
}

/// A borrowed view of one segment, yielded while iterating.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SegmentRef<'a> {
    pub text: &'a str,
    pub annotation: &'a TextAnnotation,
}

/// Append `text` under `annotation`, skipping empties and merging into the
/// previous segment when it carries the same annotation.
fn push_segment(
    segments: &mut SmallVec<[Segment; 2]>,
    text: impl Into<ImmutableStr>,
    annotation: TextAnnotation,
) {
    let text = text.into();
    if text.is_empty() {
        return;
    }
    if let Some(last) = segments.last_mut() {
        if last.annotation == annotation {
            let mut merged = String::with_capacity(last.text.len() + text.len());
            merged.push_str(last.text.as_str());
            merged.push_str(text.as_str());
            last.text = merged.into();
            return;
        }
    }
    segments.push(Segment { text, annotation });
}

impl AnnotatedString {
    /// Create a new empty annotated string
    pub fn new() -> Self {
        Self {
            segments: SmallVec::new(),
        }
    }

    /// Create a builder for constructing an annotated string
    pub fn builder() -> AnnotatedStringBuilder {
        AnnotatedStringBuilder::new()
    }

    /// Total length in UTF-8 bytes.
    pub fn byte_len(&self) -> usize {
        self.segments.iter().map(|s| s.text.len()).sum()
    }

    /// Total number of Unicode scalar values (`char`s).
    pub fn char_len(&self) -> usize {
        self.segments.iter().map(|s| s.text.chars().count()).sum()
    }

    /// Total rendered terminal column width.
    pub fn display_width(&self) -> usize {
        self.segments
            .iter()
            .map(|s| UnicodeWidthStr::width(s.text.as_str()))
            .sum()
    }

    /// Deprecated: ambiguous name that returned the byte length. Use
    /// [`byte_len`](Self::byte_len), [`char_len`](Self::char_len), or
    /// [`display_width`](Self::display_width).
    #[deprecated(note = "use byte_len(), char_len(), or display_width()")]
    pub fn len(&self) -> usize {
        self.byte_len()
    }

    /// Check if empty
    pub fn is_empty(&self) -> bool {
        self.segments.is_empty() || self.segments.iter().all(|s| s.text.is_empty())
    }

    /// Iterate over segments as borrowed [`SegmentRef`]s.
    pub fn segments(&self) -> impl Iterator<Item = SegmentRef<'_>> {
        self.segments.iter().map(Segment::as_ref)
    }

    /// Render to a [`WriteColor`], resolving each segment's annotation to a
    /// concrete style via `theme` (a `Custom` segment carries its own style).
    /// The reusable output path for syntax-highlighted text — CST/source dumps,
    /// REPL echoes, anything.
    pub fn write_colored(
        &self,
        out: &mut dyn termcolor::WriteColor,
        theme: &crate::theme::Theme,
    ) -> std::io::Result<()> {
        use std::io::Write;
        for seg in self.segments() {
            match theme.resolve(seg.annotation) {
                Some(style) => {
                    out.set_color(&style.into())?;
                    write!(out, "{}", seg.text)?;
                    out.reset()?;
                }
                None => write!(out, "{}", seg.text)?,
            }
        }
        Ok(())
    }

    /// Plain text without styling, borrowing when there is a single segment.
    pub fn as_plain(&self) -> Cow<'_, str> {
        match self.segments.as_slice() {
            [] => Cow::Borrowed(""),
            [only] => Cow::Borrowed(only.text.as_str()),
            _ => Cow::Owned(self.segments.iter().map(|s| s.text.as_str()).collect()),
        }
    }

    /// Get plain text (without styles)
    pub fn to_plain_string(&self) -> String {
        self.segments.iter().map(|s| s.text.as_str()).collect()
    }

    /// Push a new segment carrying an explicit style (escape hatch).
    pub fn push(&mut self, text: impl Into<ImmutableStr>, style: Style) {
        push_segment(&mut self.segments, text, TextAnnotation::Custom(style));
    }

    /// Push a new segment carrying a semantic annotation.
    pub fn push_annotated(&mut self, text: impl Into<ImmutableStr>, annotation: TextAnnotation) {
        push_segment(&mut self.segments, text, annotation);
    }

    /// Extend with another annotated string
    pub fn extend(&mut self, other: AnnotatedString) {
        for segment in other.segments {
            push_segment(&mut self.segments, segment.text, segment.annotation);
        }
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

impl Segment {
    fn as_ref(&self) -> SegmentRef<'_> {
        SegmentRef {
            text: self.text.as_str(),
            annotation: &self.annotation,
        }
    }
}

impl Default for AnnotatedString {
    fn default() -> Self {
        Self::new()
    }
}

impl fmt::Display for AnnotatedString {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        for segment in &self.segments {
            f.write_str(segment.text.as_str())?;
        }
        Ok(())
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
        let mut segments = SmallVec::new();
        push_segment(&mut segments, value, TextAnnotation::Plain);
        Self { segments }
    }
}

impl<S: Into<ImmutableStr>> FromIterator<(S, TextAnnotation)> for AnnotatedString {
    fn from_iter<T: IntoIterator<Item = (S, TextAnnotation)>>(iter: T) -> Self {
        let mut segments = SmallVec::new();
        for (text, annotation) in iter {
            push_segment(&mut segments, text, annotation);
        }
        Self { segments }
    }
}

impl<S: Into<ImmutableStr>> Extend<(S, TextAnnotation)> for AnnotatedString {
    fn extend<T: IntoIterator<Item = (S, TextAnnotation)>>(&mut self, iter: T) {
        for (text, annotation) in iter {
            push_segment(&mut self.segments, text, annotation);
        }
    }
}

#[derive(Debug, Clone)]
pub struct Iter<'a> {
    inner: std::slice::Iter<'a, Segment>,
}

impl<'a> Iterator for Iter<'a> {
    type Item = SegmentRef<'a>;

    fn next(&mut self) -> Option<Self::Item> {
        self.inner.next().map(Segment::as_ref)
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
        self.inner.next_back().map(Segment::as_ref)
    }
}

/// Iterator over annotated string segments (by value, consuming)
#[derive(Debug)]
pub struct IntoIter {
    inner: smallvec::IntoIter<[Segment; 2]>,
}

impl Iterator for IntoIter {
    type Item = (ImmutableStr, TextAnnotation);

    fn next(&mut self) -> Option<Self::Item> {
        self.inner.next().map(|s| (s.text, s.annotation))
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
        self.inner.next_back().map(|s| (s.text, s.annotation))
    }
}

// IntoIterator for &AnnotatedString
impl<'a> IntoIterator for &'a AnnotatedString {
    type Item = SegmentRef<'a>;
    type IntoIter = Iter<'a>;

    fn into_iter(self) -> Self::IntoIter {
        self.iter()
    }
}

// IntoIterator for AnnotatedString (consuming)
impl IntoIterator for AnnotatedString {
    type Item = (ImmutableStr, TextAnnotation);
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
    segments: SmallVec<[Segment; 2]>,
    current: TextAnnotation,
}

impl AnnotatedStringBuilder {
    /// Create a new builder with default (plain) annotation
    pub fn new() -> Self {
        Self {
            segments: SmallVec::new(),
            current: TextAnnotation::Plain,
        }
    }

    /// Build the final annotated string
    pub fn build(self) -> AnnotatedString {
        AnnotatedString {
            segments: self.segments,
        }
    }

    /// Set the current style for subsequent `text` segments (escape hatch).
    pub fn style(mut self, style: Style) -> Self {
        self.current = TextAnnotation::Custom(style);
        self
    }

    /// Set the current semantic annotation for subsequent `text` segments.
    pub fn with_annotation(mut self, annotation: TextAnnotation) -> Self {
        self.current = annotation;
        self
    }

    /// Reset to the default (plain) annotation.
    pub fn reset_style(mut self) -> Self {
        self.current = TextAnnotation::Plain;
        self
    }

    /// Add text with the current annotation.
    pub fn text(mut self, text: impl Into<ImmutableStr>) -> Self {
        let annotation = self.current.clone();
        push_segment(&mut self.segments, text, annotation);
        self
    }

    /// Add a run under an explicit annotation (doesn't change the current one).
    pub fn annotated(mut self, text: impl Into<ImmutableStr>, annotation: TextAnnotation) -> Self {
        push_segment(&mut self.segments, text, annotation);
        self
    }

    /// Add text with a specific style (doesn't change current style)
    pub fn styled(self, text: impl Into<ImmutableStr>, style: Style) -> Self {
        self.annotated(text, TextAnnotation::Custom(style))
    }

    /// Add plain text.
    pub fn plain(self, text: impl Into<ImmutableStr>) -> Self {
        self.annotated(text, TextAnnotation::Plain)
    }

    // --- Semantic helpers -------------------------------------------------

    /// Add inline code / a literal source fragment.
    pub fn code(self, text: impl Into<ImmutableStr>) -> Self {
        self.annotated(text, TextAnnotation::Code)
    }

    /// Add the "expected" side of a mismatch.
    pub fn expected(self, text: impl Into<ImmutableStr>) -> Self {
        self.annotated(text, TextAnnotation::Expected)
    }

    /// Add the "found" / actual side of a mismatch.
    pub fn found(self, text: impl Into<ImmutableStr>) -> Self {
        self.annotated(text, TextAnnotation::Found)
    }

    /// Add an identifier (symbol, variable, type name).
    pub fn identifier(self, text: impl Into<ImmutableStr>) -> Self {
        self.annotated(text, TextAnnotation::Identifier)
    }

    /// Add emphasised text (semantic; typically italic).
    pub fn emphasis(self, text: impl Into<ImmutableStr>) -> Self {
        self.annotated(text, TextAnnotation::Emphasis)
    }

    /// Add strongly emphasised text (semantic; typically bold).
    pub fn strong(self, text: impl Into<ImmutableStr>) -> Self {
        self.annotated(text, TextAnnotation::Strong)
    }

    // --- Style escape hatches (bypass the theme) --------------------------

    /// Add bold text (semantic strong).
    pub fn bold(self, text: impl Into<ImmutableStr>) -> Self {
        self.annotated(text, TextAnnotation::Strong)
    }

    /// Add italic text (semantic emphasis).
    pub fn italic(self, text: impl Into<ImmutableStr>) -> Self {
        self.annotated(text, TextAnnotation::Emphasis)
    }

    /// Add dimmed text.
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
        for segment in other.segments {
            push_segment(&mut self.segments, segment.text, segment.annotation);
        }
        self
    }

    /// Build a run of syntax-highlighted segments through a closure. Each call in
    /// the scope emits a `Custom`-styled segment from a [`Syntax`] role.
    ///
    /// ```ignore
    /// let hl = AnnotatedString::builder()
    ///     .syntax(|s| s.value("%r").punct(" = ").op("arith.add").plain(" ")
    ///                  .value("%a").punct(", ").value("%b").punct(" : ").ty("!i32"))
    ///     .build();
    /// ```
    /// For dynamic input (e.g. a token stream), use `emit(role, text)` in a loop.
    pub fn syntax<F>(self, build: F) -> Self
    where
        F: FnOnce(SyntaxScope) -> SyntaxScope,
    {
        build(SyntaxScope { builder: self }).builder
    }
}

/// The scope handed to [`AnnotatedStringBuilder::syntax`]. Each method appends a
/// `Custom`-styled segment for a [`Syntax`] role.
pub struct SyntaxScope {
    builder: AnnotatedStringBuilder,
}

impl SyntaxScope {
    /// Append `text` styled for `role` — the dynamic form (loop over tokens).
    pub fn emit(mut self, role: Syntax, text: impl Into<ImmutableStr>) -> Self {
        self.builder = self.builder.styled(text, role.style());
        self
    }

    pub fn value(self, t: impl Into<ImmutableStr>) -> Self {
        self.emit(Syntax::Value, t)
    }
    pub fn global(self, t: impl Into<ImmutableStr>) -> Self {
        self.emit(Syntax::Global, t)
    }
    pub fn ty(self, t: impl Into<ImmutableStr>) -> Self {
        self.emit(Syntax::Type, t)
    }
    pub fn block(self, t: impl Into<ImmutableStr>) -> Self {
        self.emit(Syntax::Block, t)
    }
    pub fn attr(self, t: impl Into<ImmutableStr>) -> Self {
        self.emit(Syntax::Attr, t)
    }
    pub fn keyword(self, t: impl Into<ImmutableStr>) -> Self {
        self.emit(Syntax::Keyword, t)
    }
    pub fn op(self, t: impl Into<ImmutableStr>) -> Self {
        self.emit(Syntax::OpName, t)
    }
    pub fn number(self, t: impl Into<ImmutableStr>) -> Self {
        self.emit(Syntax::Number, t)
    }
    pub fn boolean(self, t: impl Into<ImmutableStr>) -> Self {
        self.emit(Syntax::Bool, t)
    }
    pub fn string(self, t: impl Into<ImmutableStr>) -> Self {
        self.emit(Syntax::Str, t)
    }
    pub fn operator(self, t: impl Into<ImmutableStr>) -> Self {
        self.emit(Syntax::Operator, t)
    }
    pub fn punct(self, t: impl Into<ImmutableStr>) -> Self {
        self.emit(Syntax::Punct, t)
    }
    pub fn comment(self, t: impl Into<ImmutableStr>) -> Self {
        self.emit(Syntax::Comment, t)
    }
    /// Unstyled text (spacing, newlines, tree chrome).
    pub fn plain(self, t: impl Into<ImmutableStr>) -> Self {
        self.emit(Syntax::Plain, t)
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
        assert_eq!(s.byte_len(), 0);
    }

    #[test]
    fn test_builder_basic() {
        let s = AnnotatedString::builder()
            .text("Hello")
            .text(" ")
            .text("World")
            .build();

        assert_eq!(s.byte_len(), 11);
        assert_eq!(s.to_plain_string(), "Hello World");
    }

    #[test]
    fn test_length_semantics() {
        // "λ" is 2 bytes, 1 char, 1 column.
        let s = AnnotatedString::builder().text("aλ世").build();
        assert_eq!(s.byte_len(), 1 + 2 + 3);
        assert_eq!(s.char_len(), 3);
        assert_eq!(s.display_width(), 1 + 1 + 2);
    }

    #[test]
    fn test_adjacent_same_annotation_merges() {
        let s = AnnotatedString::builder()
            .text("Hello")
            .text(" ")
            .text("World")
            .build();
        // All three are Plain, so they merge into one segment.
        assert_eq!(s.iter().count(), 1);
        assert_eq!(s.to_plain_string(), "Hello World");
    }

    #[test]
    fn test_distinct_annotations_do_not_merge() {
        let s = AnnotatedString::builder()
            .text("expected ")
            .code("!i32")
            .text(", found ")
            .found("!f32")
            .build();
        assert_eq!(s.iter().count(), 4);
        let anns: Vec<&TextAnnotation> = s.iter().map(|seg| seg.annotation).collect();
        assert_eq!(
            anns,
            vec![
                &TextAnnotation::Plain,
                &TextAnnotation::Code,
                &TextAnnotation::Plain,
                &TextAnnotation::Found,
            ]
        );
    }

    #[test]
    fn test_empty_segments_ignored() {
        let s = AnnotatedString::builder()
            .text("")
            .code("")
            .text("x")
            .build();
        assert_eq!(s.iter().count(), 1);
        assert_eq!(s.to_plain_string(), "x");
    }

    #[test]
    fn test_as_plain_borrows_single_segment() {
        let s = AnnotatedString::builder().text("solo").build();
        assert!(matches!(s.as_plain(), Cow::Borrowed(_)));

        let mixed = AnnotatedString::builder().text("a").code("b").build();
        assert!(matches!(mixed.as_plain(), Cow::Owned(_)));
        assert_eq!(mixed.as_plain(), "ab");
    }

    #[test]
    fn test_display() {
        let s = AnnotatedString::builder()
            .text("expected ")
            .code("!i32")
            .build();
        assert_eq!(s.to_string(), "expected !i32");
    }

    #[test]
    fn test_from_iter_and_extend() {
        let mut s: AnnotatedString = [
            ("a", TextAnnotation::Plain),
            ("b", TextAnnotation::Plain),
            ("c", TextAnnotation::Code),
        ]
        .into_iter()
        .collect();
        // a+b merge (both Plain), c distinct.
        assert_eq!(s.iter().count(), 2);

        Extend::extend(&mut s, [("d", TextAnnotation::Code)]);
        // "c" and "d" both Code and adjacent -> merge.
        assert_eq!(s.to_plain_string(), "abcd");
        assert_eq!(s.iter().count(), 2);
    }

    #[test]
    fn test_iter() {
        let s = AnnotatedString::builder()
            .text("Hello")
            .code(" ")
            .text("World")
            .build();

        let texts: Vec<&str> = s.iter().map(|seg| seg.text).collect();
        assert_eq!(texts, vec!["Hello", " ", "World"]);
    }

    #[test]
    fn test_iter_ref() {
        let s = AnnotatedString::builder()
            .code("A")
            .text("B")
            .code("C")
            .build();

        assert_eq!(s.iter().count(), 3);
        assert_eq!(s.iter().count(), 3);

        let mut count = 0;
        for seg in &s {
            count += 1;
            assert!(["A", "B", "C"].contains(&seg.text));
        }
        assert_eq!(count, 3);
    }

    #[test]
    fn test_into_iter() {
        let s = AnnotatedString::builder()
            .code("A")
            .text("B")
            .code("C")
            .build();

        let texts: Vec<String> = s.into_iter().map(|(text, _)| text.to_string()).collect();

        assert_eq!(texts, vec!["A", "B", "C"]);
    }

    #[test]
    fn test_iter_double_ended() {
        let s = AnnotatedString::builder()
            .code("A")
            .text("B")
            .code("C")
            .build();

        let mut iter = s.iter();
        assert_eq!(iter.next().map(|seg| seg.text), Some("A"));
        assert_eq!(iter.next_back().map(|seg| seg.text), Some("C"));
        assert_eq!(iter.next().map(|seg| seg.text), Some("B"));
        assert!(iter.next().is_none());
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
