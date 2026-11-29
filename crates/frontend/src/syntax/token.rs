use dark_lang_common::lexer::token_buffer::TokenKind;

#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Tok {
    Identifier,
    // `r#name`
    RawIdentifier,

    IntLiteral,
    RealLiteral,
    StringLiteral,
    CharLiteral,
    TrueLiteral,
    FalseLiteral,

    /// A string with a placeholder: `FormatBegin`,
    /// then `FormatText` and placeholders (`{`, tokens, `}`) in any order,
    /// then `FormatEnd`. The text's escapes are resolved: its payload is the string.
    FormatBegin,
    FormatText,
    /// A placeholder's format spec after its `:` (`>8`, `.2`),
    /// up to a `{w}` hole or the `}`; the payload is its text.
    FormatSpec,
    FormatEnd,

    LParen,
    RParen,
    LBrace,
    RBrace,
    LBracket,
    RBracket,
    Comma,
    Semi,
    Colon,
    ColonColon,

    /// A lone `.`: member access, `.x`, `.{`.
    Dot,
    At,
    Hash,
    Dollar,

    /// `=`
    Eq,
    /// `->`
    Arrow,
    /// `=>`
    FatArrow,
    /// Any other operator run; the payload is the identifier id of its spelling.
    Operator,

    FileStart,
    FileEnd,
    /// Text that is no token, or a bracket with no partner; the payload is its length.
    Error,
}

impl Tok {
    pub const fn spelling(self) -> &'static str {
        match self {
            Tok::TrueLiteral => "true",
            Tok::FalseLiteral => "false",
            Tok::FormatBegin | Tok::FormatEnd => "\"",
            Tok::LParen => "(",
            Tok::RParen => ")",
            Tok::LBrace => "{",
            Tok::RBrace => "}",
            Tok::LBracket => "[",
            Tok::RBracket => "]",
            Tok::Comma => ",",
            Tok::Semi => ";",
            Tok::Colon => ":",
            Tok::ColonColon => "::",
            Tok::Dot => ".",
            Tok::At => "@",
            Tok::Hash => "#",
            Tok::Dollar => "$",
            Tok::Eq => "=",
            Tok::Arrow => "->",
            Tok::FatArrow => "=>",
            Tok::FileStart => "<file-start>",
            Tok::FileEnd => "<file-end>",
            _ => "",
        }
    }

    /// The kind of an operator run with this spelling.
    pub fn of_operator(run: &str) -> Tok {
        match run {
            "=" => Tok::Eq,
            "->" => Tok::Arrow,
            "=>" => Tok::FatArrow,
            "." => Tok::Dot,
            _ => Tok::Operator,
        }
    }
}

impl std::fmt::Display for Tok {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self.spelling() {
            "" => write!(f, "{self:?}"),
            s => write!(f, "'{s}'"),
        }
    }
}

impl TokenKind for Tok {
    fn is_opening_symbol(&self) -> bool {
        matches!(self, Tok::LParen | Tok::LBrace | Tok::LBracket)
    }

    fn is_closing_symbol(&self) -> bool {
        matches!(self, Tok::RParen | Tok::RBrace | Tok::RBracket)
    }

    fn opening_symbol(&self) -> Option<Self> {
        match self {
            Tok::RParen => Some(Tok::LParen),
            Tok::RBrace => Some(Tok::LBrace),
            Tok::RBracket => Some(Tok::LBracket),
            _ => None,
        }
    }

    fn closing_symbol(&self) -> Option<Self> {
        match self {
            Tok::LParen => Some(Tok::RParen),
            Tok::LBrace => Some(Tok::RBrace),
            Tok::LBracket => Some(Tok::RBracket),
            _ => None,
        }
    }

    fn fixed_spelling(&self) -> &'static str {
        self.spelling()
    }

    fn is_error(&self) -> bool {
        *self == Tok::Error
    }

    // the language's sized types (`i32`, `f64`) are names, not tokens
    fn is_bool_type(&self) -> bool {
        false
    }
    fn is_char_type(&self) -> bool {
        false
    }
    fn is_integer_type(&self) -> bool {
        false
    }
    fn is_unsigned_integer_type(&self) -> bool {
        false
    }
    fn is_float_type(&self) -> bool {
        false
    }
    fn is_bfloat_type(&self) -> bool {
        false
    }
    fn is_sized_type_literal(&self) -> bool {
        false
    }

    fn is_real_literal(&self) -> bool {
        *self == Tok::RealLiteral
    }
    fn is_integer_literal(&self) -> bool {
        *self == Tok::IntLiteral
    }
    fn is_string_literal(&self) -> bool {
        *self == Tok::StringLiteral
    }
    // both carry their text as a string payload
    fn is_format_text(&self) -> bool {
        matches!(self, Tok::FormatText | Tok::FormatSpec)
    }
    fn is_char_literal(&self) -> bool {
        *self == Tok::CharLiteral
    }
    fn is_bool_literal(&self) -> bool {
        matches!(self, Tok::TrueLiteral | Tok::FalseLiteral)
    }
    fn is_file_start(&self) -> bool {
        *self == Tok::FileStart
    }
    fn is_file_end(&self) -> bool {
        *self == Tok::FileEnd
    }
    // a raw identifier's payload is an identifier id too
    fn is_identifier(&self) -> bool {
        matches!(self, Tok::Identifier | Tok::RawIdentifier | Tok::Operator)
    }
}
