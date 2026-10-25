use dark_lang_adt::immutable_str::ImmutableStr;
use smallvec::{SmallVec, smallvec};

use crate::{
    renderer::style::{Color, Style},
    span::Span,
};

#[derive(Debug, Clone, PartialEq, Eq, Default, Hash)]
pub(crate) struct Token {
    /// Token text
    pub(crate) text: ImmutableStr,
    /// Token offset inside the file
    pub(crate) caret: u32,
    /// Token kind for syntax highlight
    pub(crate) kind: TokenKind,
}

impl Token {
    pub(super) fn col(&self, line: u32) -> u32 {
        self.caret.saturating_sub(line)
    }

    pub(super) fn span(&self) -> Span {
        Span::from_size(self.caret as usize, self.text.len())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Hash)]
pub enum TokenKind {
    #[default]
    Plain,
    Identifier,
    Keyword,
    Punctuation,
    StringLiteral,
    NumberLiteral,
    Comment,
    Type,
    Function,

    /// SSA value (`%a`).
    Value,
    /// Global / symbol (`@f`).
    Global,
    /// Block label / ref (`^bb`).
    Block,
    /// Attribute sigil (`#attr`).
    Attribute,
    /// Dialect op name (`arith.addi`).
    Operation,

    Marker,
    Inserted, // Virtually added token
}

#[derive(Debug, Default, Clone, PartialEq, Eq, Hash)]
pub struct Location {
    pub(crate) filename: ImmutableStr,
    /// 1-based line number; 0 means invalid
    pub(crate) line: u32,
    /// Absolute line offset
    pub(crate) line_caret: u32,
    pub(crate) tokens: SmallVec<[Token; 1]>,
}

impl Location {
    /// Assumption: tokens are sorted based on caret
    pub(super) fn span(&self) -> Span {
        if self.tokens.is_empty() {
            return Span::from_size(self.line_caret as usize, 0);
        } else if self.tokens.len() == 1 {
            return self.tokens[0].span();
        } else {
            return Span::new(
                self.tokens[0].caret as usize,
                self.tokens.last().unwrap().span().end(),
            );
        }
    }

    pub(super) fn col(&self) -> u32 {
        (self.span().start() as u32).saturating_sub(self.line_caret)
    }

    /// The classified tokens, in caret order: `(text, kind)`. Exposed so callers
    /// (and their tests) can inspect how a line was syntax-highlighted.
    pub fn token_kinds(&self) -> impl Iterator<Item = (&str, TokenKind)> {
        self.tokens
            .iter()
            .map(|token| (token.text.as_str(), token.kind))
    }

    pub fn builder(filename: impl AsRef<str>, line: usize, line_caret: usize) -> LocationBuilder {
        let s = Location {
            filename: filename.as_ref().into(),
            line: line as u32,
            line_caret: line_caret as u32,
            tokens: smallvec![],
        };
        LocationBuilder(s)
    }

    pub fn plain(
        filename: impl AsRef<str>,
        line: usize,
        line_offset: usize,
        text: impl Into<ImmutableStr>,
        caret: usize,
    ) -> Self {
        Self::builder(filename, line, line_offset)
            .with_plain(text, caret)
            .build()
    }
}

pub struct LocationBuilder(Location);

impl LocationBuilder {
    pub fn build(mut self) -> Location {
        self.0.tokens.sort_by_key(|token| token.caret);
        self.0
    }

    // Internal token adder - by reference
    pub fn add_token(
        &mut self,
        text: impl Into<ImmutableStr>,
        caret: usize,
        kind: TokenKind,
    ) -> &mut Self {
        self.0.tokens.push(Token {
            text: text.into(),
            caret: caret as u32,
            kind,
        });
        self
    }

    // Internal token adder - by value
    pub fn with_token(
        mut self,
        text: impl Into<ImmutableStr>,
        caret: usize,
        kind: TokenKind,
    ) -> Self {
        self.0.tokens.push(Token {
            text: text.into(),
            caret: caret as u32,
            kind,
        });
        self
    }

    // ============================================================================
    // MUTABLE STYLE (takes &mut self, returns &mut Self)
    // ============================================================================

    pub fn add_plain(&mut self, text: impl Into<ImmutableStr>, caret: usize) -> &mut Self {
        self.add_token(text, caret, TokenKind::Plain)
    }

    pub fn add_identifier(&mut self, text: impl Into<ImmutableStr>, caret: usize) -> &mut Self {
        self.add_token(text, caret, TokenKind::Identifier)
    }

    pub fn add_keyword(&mut self, text: impl Into<ImmutableStr>, caret: usize) -> &mut Self {
        self.add_token(text, caret, TokenKind::Keyword)
    }

    pub fn add_punctuation(&mut self, text: impl Into<ImmutableStr>, caret: usize) -> &mut Self {
        self.add_token(text, caret, TokenKind::Punctuation)
    }

    pub fn add_string(&mut self, text: impl Into<ImmutableStr>, caret: usize) -> &mut Self {
        self.add_token(text, caret, TokenKind::StringLiteral)
    }

    pub fn add_number(&mut self, text: impl Into<ImmutableStr>, caret: usize) -> &mut Self {
        self.add_token(text, caret, TokenKind::NumberLiteral)
    }

    pub fn add_comment(&mut self, text: impl Into<ImmutableStr>, caret: usize) -> &mut Self {
        self.add_token(text, caret, TokenKind::Comment)
    }

    pub fn add_type(&mut self, text: impl Into<ImmutableStr>, caret: usize) -> &mut Self {
        self.add_token(text, caret, TokenKind::Type)
    }

    pub fn add_function(&mut self, text: impl Into<ImmutableStr>, caret: usize) -> &mut Self {
        self.add_token(text, caret, TokenKind::Function)
    }

    pub fn add_value(&mut self, text: impl Into<ImmutableStr>, caret: usize) -> &mut Self {
        self.add_token(text, caret, TokenKind::Value)
    }

    pub fn add_global(&mut self, text: impl Into<ImmutableStr>, caret: usize) -> &mut Self {
        self.add_token(text, caret, TokenKind::Global)
    }

    pub fn add_block(&mut self, text: impl Into<ImmutableStr>, caret: usize) -> &mut Self {
        self.add_token(text, caret, TokenKind::Block)
    }

    pub fn add_attribute(&mut self, text: impl Into<ImmutableStr>, caret: usize) -> &mut Self {
        self.add_token(text, caret, TokenKind::Attribute)
    }

    pub fn add_operation(&mut self, text: impl Into<ImmutableStr>, caret: usize) -> &mut Self {
        self.add_token(text, caret, TokenKind::Operation)
    }

    // ============================================================================
    // BUILDER STYLE (consumes self, returns Self)
    // ============================================================================

    pub fn with_plain(self, text: impl Into<ImmutableStr>, caret: usize) -> Self {
        self.with_token(text, caret, TokenKind::Plain)
    }

    pub fn with_identifier(self, text: impl Into<ImmutableStr>, caret: usize) -> Self {
        self.with_token(text, caret, TokenKind::Identifier)
    }

    pub fn with_keyword(self, text: impl Into<ImmutableStr>, caret: usize) -> Self {
        self.with_token(text, caret, TokenKind::Keyword)
    }

    pub fn with_punctuation(self, text: impl Into<ImmutableStr>, caret: usize) -> Self {
        self.with_token(text, caret, TokenKind::Punctuation)
    }

    pub fn with_string(self, text: impl Into<ImmutableStr>, caret: usize) -> Self {
        self.with_token(text, caret, TokenKind::StringLiteral)
    }

    pub fn with_number(self, text: impl Into<ImmutableStr>, caret: usize) -> Self {
        self.with_token(text, caret, TokenKind::NumberLiteral)
    }

    pub fn with_comment(self, text: impl Into<ImmutableStr>, caret: usize) -> Self {
        self.with_token(text, caret, TokenKind::Comment)
    }

    pub fn with_type(self, text: impl Into<ImmutableStr>, caret: usize) -> Self {
        self.with_token(text, caret, TokenKind::Type)
    }

    pub fn with_function(self, text: impl Into<ImmutableStr>, caret: usize) -> Self {
        self.with_token(text, caret, TokenKind::Function)
    }
}
impl TokenKind {
    pub(super) fn to_style(&self) -> Option<Style> {
        Some(match self {
            TokenKind::Plain => return None,
            // Identifiers - cyan for visibility
            TokenKind::Identifier => Style::new().with_fg(Some(Color::Cyan)),

            // Keywords - bold magenta (stands out)
            TokenKind::Keyword => Style::new().with_fg(Some(Color::Magenta)).with_bold(true),

            // Types - bright green
            TokenKind::Type => Style::new().with_fg(Some(Color::Green)).with_bold(true),

            // Functions - bright blue
            TokenKind::Function => Style::new().with_fg(Some(Color::Blue)).with_bold(true),

            // Punctuation - dimmed white (subtle)
            TokenKind::Punctuation => Style::new().with_dimmed(true),

            // String literals - yellow
            TokenKind::StringLiteral => Style::new().with_fg(Some(Color::Yellow)),

            // Numbers - cyan
            TokenKind::NumberLiteral => Style::new().with_fg(Some(Color::Cyan)),

            // Comments - dimmed green
            TokenKind::Comment => Style::new()
                .with_fg(Some(Color::Green))
                .with_dimmed(true)
                .with_italic(true),

            // SSA values - cyan
            TokenKind::Value => Style::new().with_fg(Some(Color::Cyan)),
            // Globals / symbols - bold yellow
            TokenKind::Global => Style::new().with_fg(Some(Color::Yellow)).with_bold(true),
            // Block labels - magenta
            TokenKind::Block => Style::new().with_fg(Some(Color::Magenta)),
            // Attributes - blue
            TokenKind::Attribute => Style::new().with_fg(Some(Color::Blue)),
            // Operation names - bold blue
            TokenKind::Operation => Style::new().with_fg(Some(Color::Blue)).with_bold(true),

            TokenKind::Marker | TokenKind::Inserted => return None,
        })
    }
}

impl From<TokenKind> for Style {
    fn from(value: TokenKind) -> Self {
        value.to_style().unwrap_or(Style::default())
    }
}
