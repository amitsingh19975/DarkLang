use dark_lang_common::lexer::token_buffer::TokenKind;

#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum IrTokenKind {
    Identifier,

    // == Literals
    IntLiteral,
    FloatLiteral,
    StringLiteral,
    CharLiteral,
    // == Format strings: a string with a placeholder, `"index {%i} of {%n:u}"`, is FormatBegin, FormatText, `{`, tokens, `}`, FormatText,
    // FormatEnd. A string without one is a StringLiteral.
    FormatBegin, // "
    FormatText, // the text between placeholders (escapes such as `\{` already resolved: the payload is the string)
    FormatEnd,  // "
    TrueBoolLiteral,
    FalseBoolLiteral,

    // == Punctuation
    LParen,       // (
    RParen,       // )
    LBrace,       // {
    RBrace,       // }
    LBracket,     // [
    RBracket,     // ]
    LAngle,       // <
    LAngleEq,     // <=
    RAngleEq,     // >=
    RAngle,       // >
    Comma,        // ,
    Colon,        // :
    ColonColon,   // ::
    Eq,           // =
    Arrow,        // ->
    FatArrow,     // =>
    Semi,         // ;
    Question,     // ?   dynamic dimension
    DotDotDot,    // ... varargs
    Dollar,       // $ for
    Dot,          // .
    At,           // @
    Bang,         // !
    Caret,        // ^
    Hash,         // #
    Tilde,        // ~   a capture table (`~name`)
    Underscore,   // _
    Percentage,   // %
    DoubleQuotes, // "
    SingleQueote, // '
    Minus,        // -
    Plus,         // +
    Star,         // *
    Divide,       // /

    // == Special
    FileStart,
    FileEnd,
    Error,
}

impl IrTokenKind {
    pub fn is_opening(&self) -> bool {
        matches!(self, Self::LParen | Self::LBrace | Self::LBracket)
    }

    pub fn is_closing(&self) -> bool {
        matches!(self, Self::RParen | Self::RBrace | Self::RBracket)
    }

    pub fn fixed_spelling(&self) -> &'static str {
        match self {
            Self::TrueBoolLiteral => "true",
            Self::FalseBoolLiteral => "false",
            Self::LParen => "(",
            Self::RParen => ")",
            Self::LBrace => "{",
            Self::RBrace => "}",
            Self::LBracket => "[",
            Self::RBracket => "]",
            Self::LAngle => "<",
            Self::LAngleEq => "<=",
            Self::RAngle => ">",
            Self::RAngleEq => ">=",
            Self::Comma => ",",
            Self::Colon => ":",
            Self::ColonColon => "::",
            Self::Eq => "=",
            Self::Arrow => "->",
            Self::FatArrow => "=>",
            Self::Semi => ";",
            Self::Question => "?",
            Self::DotDotDot => "...",
            Self::Bang => "!",
            Self::Dollar => "$",
            Self::Dot => ".",
            Self::At => "@",
            Self::Caret => "^",
            Self::Hash => "#",
            Self::Tilde => "~",
            Self::FormatBegin => "\"",
            Self::FormatEnd => "\"",
            Self::Underscore => "_",
            Self::Percentage => "%",
            Self::DoubleQuotes => "\"",
            Self::SingleQueote => "'",
            Self::Minus => "-",
            Self::Plus => "+",
            Self::Star => "*",
            Self::Divide => "/",
            Self::FileStart => "<file-start>",
            Self::FileEnd => "<file-end>",
            _ => "", // variable-content tokens
        }
    }
}

impl std::fmt::Display for IrTokenKind {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let s = self.fixed_spelling();
        if s.is_empty() {
            write!(f, "{:?}", self)
        } else {
            write!(f, "'{}'", s)
        }
    }
}

impl TokenKind for IrTokenKind {
    fn is_opening_symbol(&self) -> bool {
        self.is_opening()
    }
    fn is_closing_symbol(&self) -> bool {
        self.is_closing()
    }
    fn opening_symbol(&self) -> Option<Self> {
        match self {
            Self::RParen => Some(Self::LParen),
            Self::RBrace => Some(Self::LBrace),
            Self::RBracket => Some(Self::LBracket),
            _ => None,
        }
    }

    fn closing_symbol(&self) -> Option<Self> {
        match self {
            Self::LParen => Some(Self::RParen),
            Self::LBrace => Some(Self::RBrace),
            Self::LBracket => Some(Self::RBracket),
            _ => None,
        }
    }

    fn fixed_spelling(&self) -> &'static str {
        IrTokenKind::fixed_spelling(self)
    }
    fn is_error(&self) -> bool {
        matches!(self, Self::Error)
    }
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
    fn is_real_literal(&self) -> bool {
        matches!(self, Self::FloatLiteral)
    }
    fn is_integer_literal(&self) -> bool {
        matches!(self, Self::IntLiteral)
    }
    fn is_string_literal(&self) -> bool {
        matches!(self, Self::StringLiteral)
    }
    fn is_format_text(&self) -> bool {
        matches!(self, Self::FormatText)
    }
    fn is_char_literal(&self) -> bool {
        matches!(self, Self::CharLiteral)
    }
    fn is_bool_literal(&self) -> bool {
        matches!(self, Self::TrueBoolLiteral | Self::FalseBoolLiteral)
    }
    fn is_file_start(&self) -> bool {
        matches!(self, Self::FileStart)
    }
    fn is_file_end(&self) -> bool {
        matches!(self, Self::FileEnd)
    }
    fn is_identifier(&self) -> bool {
        matches!(self, Self::Identifier)
    }
    fn is_sized_type_literal(&self) -> bool {
        false
    }
}
