//! Mapping from semantic [`TextAnnotation`]s to concrete terminal [`Style`]s.
//!
//! Segments in an [`AnnotatedString`] carry *meaning* (e.g. "this is the
//! expected type") rather than a baked-in color. A [`Theme`] is consulted at
//! render time to turn that meaning into a concrete style, so the same
//! diagnostic can render with different palettes (or none at all, for JSON
//! output, which keeps the semantic annotation intact).
//!
//! [`AnnotatedString`]: crate::annotated_string::AnnotatedString
//! [`TextAnnotation`]: crate::annotated_string::TextAnnotation

use crate::{annotated_string::TextAnnotation, renderer::style::Color, renderer::style::Style};

/// Resolves semantic [`TextAnnotation`]s into concrete [`Style`]s.
///
/// Each semantic role holds the style it renders with. `Plain` intentionally
/// has no entry: it resolves to `None`, meaning "inherit the surrounding
/// style" (the renderer falls back to the ambient style for such segments).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Theme {
    pub emphasis: Style,
    pub strong: Style,
    pub code: Style,
    pub expected: Style,
    pub found: Style,
    pub identifier: Style,
}

impl Default for Theme {
    fn default() -> Self {
        Self {
            emphasis: Style::new().with_italic(true),
            strong: Style::new().with_bold(true),
            code: Style::new().with_bold(true),
            expected: Style::new().with_fg(Some(Color::Green)).with_bold(true),
            found: Style::new().with_fg(Some(Color::Red)).with_bold(true),
            identifier: Style::new().with_fg(Some(Color::Cyan)),
        }
    }
}

impl Theme {
    /// Resolve an annotation to a concrete style.
    ///
    /// Returns `None` for `Plain`, signalling the renderer to inherit the
    /// ambient style rather than overriding it.
    pub fn resolve(&self, annotation: &TextAnnotation) -> Option<Style> {
        match annotation {
            TextAnnotation::Plain => None,
            TextAnnotation::Emphasis => Some(self.emphasis.clone()),
            TextAnnotation::Strong => Some(self.strong.clone()),
            TextAnnotation::Code => Some(self.code.clone()),
            TextAnnotation::Expected => Some(self.expected.clone()),
            TextAnnotation::Found => Some(self.found.clone()),
            TextAnnotation::Identifier => Some(self.identifier.clone()),
            TextAnnotation::Custom(style) => Some(style.clone()),
        }
    }
}
