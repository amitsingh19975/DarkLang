//! What a language tells the shared lexer ([`super::engine::Lexer`]): its token kinds, and the few rules that differ
//! between languages. Everything else (lines, comments, names, numbers, strings and format strings, brackets and their
//! recovery, the space and line-end flags, lexing in chunks) is the lexer's.

use std::fmt::Debug;

use super::engine::Lexer;
use super::token_buffer::TokenKind;

pub trait Language: Sized + 'static {
    type Kind: TokenKind + Copy + Eq + Debug + Send + Sync + 'static;

    const IDENTIFIER: Self::Kind;
    const INT_LITERAL: Self::Kind;
    const REAL_LITERAL: Self::Kind;
    const STRING_LITERAL: Self::Kind;
    const CHAR_LITERAL: Self::Kind;
    /// A string with a placeholder is `FORMAT_BEGIN`, then `FORMAT_TEXT` and placeholders (`{`, tokens, `}`), then
    /// `FORMAT_END`.
    const FORMAT_BEGIN: Self::Kind;
    const FORMAT_TEXT: Self::Kind;
    const FORMAT_END: Self::Kind;
    const L_PAREN: Self::Kind;
    const R_PAREN: Self::Kind;
    const L_BRACE: Self::Kind;
    const R_BRACE: Self::Kind;
    const L_BRACKET: Self::Kind;
    const R_BRACKET: Self::Kind;
    const FILE_START: Self::Kind;
    const FILE_END: Self::Kind;
    /// Text that is no token, or a bracket with no partner; its payload is its length.
    const ERROR: Self::Kind;

    /// `Some(kind)`: a `:` at a placeholder's own depth starts a format spec (`{x:>8}`), lexed as text of this kind
    /// with `{w}` holes (`{x:>{w}.{p}}`). `None`: a placeholder holds tokens only.
    const FORMAT_SPEC: Option<Self::Kind> = None;
    /// `Some(kind)`: `r#name` is one token of this kind whose payload is `name`.
    const RAW_IDENTIFIER: Option<Self::Kind> = None;
    /// `//` must be followed by whitespace (E026).
    const COMMENT_NEEDS_SPACE: bool = false;

    /// The kind of a word that is not a name (`true`, `false`), or `None`.
    fn word(text: &str) -> Option<Self::Kind>;

    /// A token at `pos` that starts with a byte the lexer leaves to the language: anything but whitespace, an ASCII
    /// letter, a digit, a quote, a raw string's `#`, a bracket, a comment, or a non-ASCII name. Returns where the next
    /// token starts (an unknown byte is `lx.error(pos)`).
    fn punctuation(lx: &mut Lexer<'_, Self>, pos: usize) -> usize;

    /// A number starting at `start`, whose digits and letters end at `end`, may continue past a `.` there as a real
    /// number (`1.5`). Asked before the number is lexed, so the byte at `end` may be anything.
    fn can_form_real(lx: &Lexer<'_, Self>, start: usize, end: usize) -> bool;

    /// An unknown run of bytes ends before this byte, which starts a token of the language.
    fn starts_token(b: u8) -> bool;
}
