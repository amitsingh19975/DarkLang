use std::fmt::Display;

#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum AsmTokenKind {
    // === Literals ===
    CharLiteral,
    StringLiteral,
    IntegerLiteral,
    FloatLiteral,
    BoolLiteral,
    Identifier,

    // === Keywords ===
    // Declaration
    Function,
    Struct,
    Enum,
    Union,

    // Control Flow
    If,
    Else,
    Switch,
    Case,
    Default,
    For,
    In,
    Repeat,
    Step,
    Break,
    Continue,
    Return,

    // Built-in Operators
    As,
    SizeOf,
    AlignOf,
    OffsetOf,
    TypeOf,
    Call,

    // Primitive Types
    Int8,
    Int16,
    Int32,
    Int64,
    UInt8,
    UInt16,
    UInt32,
    UInt64,
    Float32,
    Float64,
    Ptr,
    Bool,
    Char,

    // Boolean Constants
    True,
    False,

    // === Delimiters ===
    LParen,
    RParen, // ( )
    LBracket,
    RBracket, // [ ]
    LBrace,
    RBrace, // { }

    // === Punctuation ===
    Comma,       // ,
    Semi,        // ;
    Colon,       // :
    At,          // @
    Backtick,    // `
    SingleQuote, // '
    DoubleQuote, // "

    // === Operators ===
    // Arithmetic
    Plus,  // +
    Minus, // -
    Star,  // *
    Slash, // /

    // Bitwise
    Amp,    // &
    Pipe,   // |
    Caret,  // ^
    Tilde,  // ~
    LShift, //
    RShift, // >>

    // Comparison
    Eq, // ==
    Ne, // !=
    Lt, //
    Le, // <=
    Gt, // >
    Ge, // >=

    // Logical
    And, // &&
    Or,  // ||
    Not, // !

    // Assignment
    Assign, // =

    // Other
    Dot,   // .
    Arrow, // ->

    // Special At macros
    AtImport,
    AtTarget,
    AtEntry,
    AtExport,
    AtExtern,
    AtConst,
    AtAlias,
    AtMap,
    AtIf,
    AtElif,
    AtElse,
    AtConvention,
    AtPublic,
    AtPrivate,
    AtInline,
    AtNoInline,
    AtAlloc,
    AtEmit,
    AtUnroll,
    AtDefine,

    // Special
    Error,     // Lexer error token
    FileStart, // Synthetic token for start of file
    FileEnd,   // Synthetic token for end of file (EOF)
}

impl AsmTokenKind {
    pub(crate) fn is_directive(&self) -> bool {
        matches!(
            self,
            AsmTokenKind::AtImport
                | AsmTokenKind::AtTarget
                | AsmTokenKind::AtEntry
                | AsmTokenKind::AtExport
                | AsmTokenKind::AtExtern
                | AsmTokenKind::AtConst
                | AsmTokenKind::AtAlias
                | AsmTokenKind::AtMap
                | AsmTokenKind::AtIf
                | AsmTokenKind::AtElif
                | AsmTokenKind::AtElse
                | AsmTokenKind::AtConvention
                | AsmTokenKind::AtPublic
                | AsmTokenKind::AtPrivate
                | AsmTokenKind::AtInline
                | AsmTokenKind::AtNoInline
                | AsmTokenKind::AtAlloc
                | AsmTokenKind::AtEmit
                | AsmTokenKind::AtUnroll
                | AsmTokenKind::AtDefine
        )
    }
}

impl Display for AsmTokenKind {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let s = match self {
            // Literals
            Self::CharLiteral => "char literal",
            Self::StringLiteral => "string literal",
            Self::IntegerLiteral => "integer literal",
            Self::FloatLiteral => "float literal",
            Self::BoolLiteral => "boolean literal",
            Self::Identifier => "identifier",

            // Keywords - Declaration
            Self::Function => "`function`",
            Self::Struct => "`struct`",
            Self::Enum => "`enum`",
            Self::Union => "`union`",

            // Keywords - Control Flow
            Self::If => "`if`",
            Self::Else => "`else`",
            Self::Switch => "`switch`",
            Self::Case => "`case`",
            Self::Default => "`default`",
            Self::For => "`for`",
            Self::In => "`in`",
            Self::Repeat => "`repeat`",
            Self::Step => "`step`",
            Self::Break => "`break`",
            Self::Continue => "`continue`",
            Self::Return => "`ret`",

            // Keywords - Built-in Operators
            Self::As => "`as`",
            Self::SizeOf => "`sizeof`",
            Self::AlignOf => "`alignof`",
            Self::OffsetOf => "`offsetof`",
            Self::TypeOf => "`typeof`",
            Self::Call => "`call`",

            // Primitive Types
            Self::Int8 => "`int8`",
            Self::Int16 => "`int16`",
            Self::Int32 => "`int32`",
            Self::Int64 => "`int64`",
            Self::UInt8 => "`uint8`",
            Self::UInt16 => "`uint16`",
            Self::UInt32 => "`uint32`",
            Self::UInt64 => "`uint64`",
            Self::Float32 => "`float32`",
            Self::Float64 => "`float64`",
            Self::Ptr => "`ptr`",
            Self::Bool => "`bool`",
            Self::Char => "`char`",

            // Boolean Constants
            Self::True => "`true`",
            Self::False => "`false`",

            // Delimiters
            Self::LParen => "`(`",
            Self::RParen => "`)`",
            Self::LBracket => "`[`",
            Self::RBracket => "`]`",
            Self::LBrace => "`{`",
            Self::RBrace => "`}`",

            // Punctuation
            Self::Comma => "`,`",
            Self::Semi => "`;`",
            Self::Colon => "`:`",
            Self::At => "`@`",
            Self::Backtick => "`` ` ``",
            Self::SingleQuote => "`'`",
            Self::DoubleQuote => "`\"`",

            // Arithmetic
            Self::Plus => "`+`",
            Self::Minus => "`-`",
            Self::Star => "`*`",
            Self::Slash => "`/`",

            // Bitwise
            Self::Amp => "`&`",
            Self::Pipe => "`|`",
            Self::Caret => "`^`",
            Self::Tilde => "`~`",
            Self::LShift => "`<<`",
            Self::RShift => "`>>`",

            // Comparison
            Self::Eq => "`==`",
            Self::Ne => "`!=`",
            Self::Lt => "`<`",
            Self::Le => "`<=`",
            Self::Gt => "`>`",
            Self::Ge => "`>=`",

            // Logical
            Self::And => "`&&`",
            Self::Or => "`||`",
            Self::Not => "`!`",

            // Assignment
            Self::Assign => "`=`",

            // Other
            Self::Dot => "`.`",
            Self::Arrow => "`->`",

            // @ Directives
            Self::AtImport => "`@import`",
            Self::AtTarget => "`@target`",
            Self::AtEntry => "`@entry`",
            Self::AtExport => "`@export`",
            Self::AtExtern => "`@extern`",
            Self::AtConst => "`@const`",
            Self::AtAlias => "`@alias`",
            Self::AtMap => "`@map`",
            Self::AtIf => "`@if`",
            Self::AtElif => "`@elif`",
            Self::AtElse => "`@else`",
            Self::AtConvention => "`@convention`",
            Self::AtPublic => "`@public`",
            Self::AtPrivate => "`@private`",
            Self::AtInline => "`@inline`",
            Self::AtNoInline => "`@noinline`",
            Self::AtAlloc => "`@alloc`",
            Self::AtEmit => "`@emit`",
            Self::AtUnroll => "`@unroll`",
            Self::AtDefine => "`@define`",

            // Special
            Self::Error => "error token",
            Self::FileStart => "start of file",
            Self::FileEnd => "end of file",
        };
        write!(f, "{}", s)
    }
}

impl dark_lang_common::lexer::token_buffer::TokenKind for AsmTokenKind {
    fn is_opening_symbol(&self) -> bool {
        matches!(self, Self::LParen | Self::LBracket | Self::LBrace)
    }

    fn is_closing_symbol(&self) -> bool {
        matches!(self, Self::RParen | Self::RBracket | Self::RBrace)
    }

    fn fixed_spelling(&self) -> &'static str {
        match self {
            // Delimiters
            Self::LParen => "(",
            Self::RParen => ")",
            Self::LBracket => "[",
            Self::RBracket => "]",
            Self::LBrace => "{",
            Self::RBrace => "}",

            // Punctuation
            Self::Comma => ",",
            Self::Semi => ";",
            Self::Colon => ":",
            Self::At => "@",
            Self::Backtick => "`",
            Self::SingleQuote => "'",
            Self::DoubleQuote => "\"",

            // Arithmetic
            Self::Plus => "+",
            Self::Minus => "-",
            Self::Star => "*",
            Self::Slash => "/",

            // Bitwise
            Self::Amp => "&",
            Self::Pipe => "|",
            Self::Caret => "^",
            Self::Tilde => "~",
            Self::LShift => "<<",
            Self::RShift => ">>",

            // Comparison
            Self::Eq => "==",
            Self::Ne => "!=",
            Self::Lt => "<",
            Self::Le => "<=",
            Self::Gt => ">",
            Self::Ge => ">=",

            // Logical
            Self::And => "&&",
            Self::Or => "||",
            Self::Not => "!",

            // Assignment
            Self::Assign => "=",

            // Other
            Self::Dot => ".",
            Self::Arrow => "->",

            // Keywords
            Self::Function => "function",
            Self::Struct => "struct",
            Self::Enum => "enum",
            Self::Union => "union",
            Self::If => "if",
            Self::Else => "else",
            Self::Switch => "switch",
            Self::Case => "case",
            Self::Default => "default",
            Self::For => "for",
            Self::In => "in",
            Self::Repeat => "repeat",
            Self::Step => "step",
            Self::Break => "break",
            Self::Continue => "continue",
            Self::Return => "ret",
            Self::As => "as",
            Self::SizeOf => "sizeof",
            Self::AlignOf => "alignof",
            Self::OffsetOf => "offsetof",
            Self::TypeOf => "typeof",
            Self::Call => "call",
            Self::True => "true",
            Self::False => "false",

            // Type keywords
            Self::Int8 => "i8",
            Self::Int16 => "i16",
            Self::Int32 => "i32",
            Self::Int64 => "i64",
            Self::UInt8 => "ui8",
            Self::UInt16 => "ui16",
            Self::UInt32 => "ui32",
            Self::UInt64 => "ui64",
            Self::Float32 => "f32",
            Self::Float64 => "f64",
            Self::Ptr => "ptr",
            Self::Bool => "bool",
            Self::Char => "char",

            // @ Directives
            Self::AtImport => "@import",
            Self::AtTarget => "@target",
            Self::AtEntry => "@entry",
            Self::AtExport => "@export",
            Self::AtExtern => "@extern",
            Self::AtConst => "@const",
            Self::AtAlias => "@alias",
            Self::AtMap => "@map",
            Self::AtIf => "@if",
            Self::AtElif => "@elif",
            Self::AtElse => "@else",
            Self::AtConvention => "@convention",
            Self::AtPublic => "@public",
            Self::AtPrivate => "@private",
            Self::AtInline => "@inline",
            Self::AtNoInline => "@noinline",
            Self::AtAlloc => "@alloc",
            Self::AtEmit => "@emit",
            Self::AtUnroll => "@unroll",
            Self::AtDefine => "@define",

            // Literals, identifiers, and special tokens have no fixed spelling
            _ => "",
        }
    }

    fn is_error(&self) -> bool {
        matches!(self, Self::Error)
    }

    fn is_real_literal(&self) -> bool {
        matches!(self, Self::FloatLiteral)
    }

    fn is_integer_literal(&self) -> bool {
        matches!(self, Self::IntegerLiteral)
    }

    fn is_string_literal(&self) -> bool {
        matches!(self, Self::StringLiteral)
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

    fn opening_symbol(&self) -> Option<Self> {
        match self {
            Self::RParen => Some(Self::LParen),
            Self::RBracket => Some(Self::LBracket),
            Self::RBrace => Some(Self::LBrace),
            _ => None,
        }
    }

    fn closing_symbol(&self) -> Option<Self> {
        match self {
            Self::LParen => Some(Self::RParen),
            Self::LBracket => Some(Self::RBracket),
            Self::LBrace => Some(Self::RBrace),
            _ => None,
        }
    }
}
