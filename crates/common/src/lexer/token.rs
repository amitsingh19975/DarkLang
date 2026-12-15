//! The token kinds of both languages, the language's (`.dk`) and the IR's: one enum, so one buffer type holds a file of
//! either and a `.dk` file with IR inside it (`fn.ir` bodies, `#ir` snippets, lexed by the IR's rules into the same
//! buffer, see [`super::engine::Lexer::embed`]), and DIL's parser reads such IR where it is. Each lexer makes only its
//! own kinds; the ones both have (names, literals, brackets, most punctuation) are shared.

use super::token_buffer::TokenKind;

#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Tok {
    Identifier,
    /// `` `name` `` (the language's): a name that may be a word the grammar uses.
    RawIdentifier,

    // == Literals
    IntLiteral,
    RealLiteral,
    StringLiteral,
    CharLiteral,
    TrueLiteral,
    FalseLiteral,
    /// A string with a placeholder is `FormatBegin`, then `FormatText` and placeholders (`{`, tokens, `}`) in any order,
    /// then `FormatEnd`; `"index {%i} of {%n:u}"` in the IR. The text's escapes are resolved: its payload is the string.
    FormatBegin,
    FormatText,
    /// A placeholder's format spec after its `:` (`>8`, `.2`), up to a `{w}` hole or the `}` (the language's); the
    /// payload is its text.
    FormatSpec,
    FormatEnd,

    // == Punctuation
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
    /// `\` (starts a key path: `\Point.x`, `\.name`).
    Backslash,
    /// `=`
    Eq,
    /// `->`
    Arrow,
    /// `=>`
    FatArrow,
    /// The language's: any other operator run; the payload is the identifier id of its spelling.
    Operator,

    // == IR sections in a `.dk` file: a pair around the IR's tokens, a bracket for the language's parser
    /// An `fn.ir` body (its `{ ... }`).
    IrFnBegin,
    IrFnEnd,
    /// An `#ir` snippet's body.
    IrSnippetBegin,
    IrSnippetEnd,

    // == The IR's punctuation
    LAngle,       // <
    LAngleEq,     // <=
    RAngleEq,     // >=
    RAngle,       // >
    Question,     // ?   dynamic dimension
    DotDotDot,    // ... varargs
    Bang,         // !
    Caret,        // ^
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
    /// Text that is no token, or a bracket with no partner; the payload is its length.
    Error,
}

impl Tok {
    pub fn is_opening(&self) -> bool {
        matches!(
            self,
            Self::LParen | Self::LBrace | Self::LBracket | Self::IrFnBegin | Self::IrSnippetBegin
        )
    }

    pub fn is_closing(&self) -> bool {
        matches!(
            self,
            Self::RParen | Self::RBrace | Self::RBracket | Self::IrFnEnd | Self::IrSnippetEnd
        )
    }

    pub const fn fixed_spelling(self) -> &'static str {
        match self {
            Self::TrueLiteral => "true",
            Self::FalseLiteral => "false",
            Self::FormatBegin | Self::FormatEnd => "\"",
            Self::LParen => "(",
            Self::RParen => ")",
            Self::LBrace => "{",
            Self::RBrace => "}",
            Self::LBracket => "[",
            Self::RBracket => "]",
            Self::Comma => ",",
            Self::Semi => ";",
            Self::Colon => ":",
            Self::ColonColon => "::",
            Self::Dot => ".",
            Self::At => "@",
            Self::Hash => "#",
            Self::Dollar => "$",
            Self::Backslash => "\\",
            Self::Eq => "=",
            Self::Arrow => "->",
            Self::FatArrow => "=>",
            Self::LAngle => "<",
            Self::LAngleEq => "<=",
            Self::RAngle => ">",
            Self::RAngleEq => ">=",
            Self::Question => "?",
            Self::DotDotDot => "...",
            Self::Bang => "!",
            Self::Caret => "^",
            Self::Tilde => "~",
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
            // variable-content tokens, and the section markers (no text of their own)
            _ => "",
        }
    }
}

impl std::fmt::Display for Tok {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self.fixed_spelling() {
            "" => write!(f, "{self:?}"),
            s => write!(f, "'{s}'"),
        }
    }
}

impl TokenKind for Tok {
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
            Self::IrFnEnd => Some(Self::IrFnBegin),
            Self::IrSnippetEnd => Some(Self::IrSnippetBegin),
            _ => None,
        }
    }

    fn closing_symbol(&self) -> Option<Self> {
        match self {
            Self::LParen => Some(Self::RParen),
            Self::LBrace => Some(Self::RBrace),
            Self::LBracket => Some(Self::RBracket),
            Self::IrFnBegin => Some(Self::IrFnEnd),
            Self::IrSnippetBegin => Some(Self::IrSnippetEnd),
            _ => None,
        }
    }

    fn fixed_spelling(&self) -> &'static str {
        Tok::fixed_spelling(*self)
    }

    fn is_marker(&self) -> bool {
        matches!(
            self,
            Self::IrFnBegin | Self::IrFnEnd | Self::IrSnippetBegin | Self::IrSnippetEnd
        )
    }

    fn is_error(&self) -> bool {
        matches!(self, Self::Error)
    }

    // sized types (`i32`, `f64`) are names in both languages, not tokens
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

    /// Dark's reserved words (the library-defined syntax forms' leading words and the declaration and mode
    /// words); lexed as plain identifiers, so only their text tells them apart.
    fn is_keyword_text(text: &str) -> bool {
        matches!(
            text,
            "fn" | "struct"
                | "enum"
                | "union"
                | "trait"
                | "extend"
                | "use"
                | "return"
                | "break"
                | "continue"
                | "defer"
                | "if"
                | "else"
                | "for"
                | "while"
                | "loop"
                | "match"
                | "in"
                | "inout"
                | "out"
                | "move"
                | "where"
                | "unsafe"
                | "using"
                | "some"
                | "is"
                | "within"
                | "from"
                | "rewrite"
                | "self"
                | "Self"
        )
    }

    fn is_real_literal(&self) -> bool {
        matches!(self, Self::RealLiteral)
    }
    fn is_integer_literal(&self) -> bool {
        matches!(self, Self::IntLiteral)
    }
    fn is_string_literal(&self) -> bool {
        matches!(self, Self::StringLiteral)
    }
    // both carry their text as a string payload
    fn is_format_text(&self) -> bool {
        matches!(self, Self::FormatText | Self::FormatSpec)
    }
    fn is_char_literal(&self) -> bool {
        matches!(self, Self::CharLiteral)
    }
    fn is_bool_literal(&self) -> bool {
        matches!(self, Self::TrueLiteral | Self::FalseLiteral)
    }
    fn is_file_start(&self) -> bool {
        matches!(self, Self::FileStart)
    }
    fn is_file_end(&self) -> bool {
        matches!(self, Self::FileEnd)
    }
    // a raw identifier's and an operator's payload is an identifier id too
    fn is_identifier(&self) -> bool {
        matches!(self, Self::Identifier | Self::RawIdentifier | Self::Operator)
    }
}
