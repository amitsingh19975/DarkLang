macro_rules! define_diagnostics {
    // No arguments
    (@single $name:ident, $code:expr, $fmt:expr) => {
        pub struct $name;
        impl $name {
            pub const CODE: &'static str = $code;
            pub const FORMAT: &'static str = $fmt;
            pub fn message() -> &'static str {
                $fmt
            }
        }
    };

    // With arguments - uses Display trait bound
    (@single $name:ident, $code:expr, $fmt:expr, $($arg:ident: $ty:ty),+) => {
        pub struct $name;
        impl $name {
            pub const CODE: &'static str = $code;
            pub const FORMAT: &'static str = $fmt;
            pub fn message($($arg: $ty),+) -> String {
                format!($fmt $(, $arg)+)
            }
        }
    };

    // Entry point - dispatch each diagnostic
    (
        $(
            $name:ident($code:expr, $fmt:expr $(, $arg:ident: $ty:ty)*)
        );* $(;)?
    ) => {
        $(
            define_diagnostics!(@single $name, $code, $fmt $(, $arg: $ty)*);
        )*
    };
}

pub mod diganostic_error {
    define_diagnostics! {
        InvalidDigitSeparator("E001", "Misplaced digit separator in numeric literal.");
        InvalidDigit("E002", "Invalid digit '{}' in base-{}", digit: char, radix: impl std::fmt::Display);
        EmptyDigitSequence("E003", "Empty digit sequence in numeric literal.");
        IrregularDigitSeparators("E004", "Digit separators in base-{} number should appear every {} characters from the right.", radix: impl std::fmt::Display, count: usize);
        UnknownBaseSpecifier("E005", "Unknown base specifier in numeric literal.");
        BinaryRealLiteral("E006", "Binary real number literals are not supported.");
        OctalRealLiteral("E007", "Octal real number literals are not supported.");
        WrongRealLiteralExponent("E008", "Expected '{}' to introduce exponent.", c: char);
        UnicodeEscapeMissingClosingBrace("E009", "Unicode escape sequence is missing closing brace.");
        UnicodeEscapeMissingBracedDigits("E010", "Unicode escape sequence is missing digits.");
        UnicodeEscapeMissingOpeningBrace("E011", "Unicode escape sequence is missing opening brace.");
        UnicodeEscapeDigitsTooLarge("E012", "Unicode escape sequence has too many digits.");
        UnicodeEscapeInvalidDigits("E013", "Unicode escape sequence contains invalid hexadecimal digits.");
        UnicodeEscapeTooLarge("E014", "Invalid unicode escape sequence. Code point is too large.");
        UnicodeEscapeSurrogate("E015", "Invalid unicode escape sequence. Code point is a surrogate.");
        DecimalEscapeSequence("E016", "Invalid octal digit.");
        HexadecimalEscapeMissingDigits("E017", "Hexadecimal escape sequence is too short.");
        HexadecimalEscapeNotValid("E018", "Hexadecimal escape sequence contains invalid digit.");
        UnknownEscapeSequence("E019", "Unknown escape sequence `{}`", c: char);
        MismatchedIndentInString(
            "E020",
            "Indentation does not match that of the closing `{}` in multi-line string literal.",
            terminator: &str
        );
        InvalidHorizontalWhitespaceInString(
            "E021",
            "Whitespace other than plain space must be expressed with an escape sequence in a string literal."
        );
        ContentBeforeStringTerminator("E022", "Only whitespace is permitted before the closing `{}` of a multi-line string.", terminator: &str);
        UnsupportedLfCrLineEnding("E023", "the LF+CR line ending is not supported, only LF and CR+LF are supported");
        UnsupportedCrLineEnding("E024", "a raw CR line ending is not supported, only LF and CR+LF are supported");
        TrailingComment("E025", "Trailing comments are not permitted; a comment must be the only non-whitespace on its line.");
        NoSpaceAfterCommentSlashes("E026", "Whitespace is required after '//'.");
        UnterminatedBlockComment("E027", "Unterminated block comment; expected closing '*/'.");
        EmptyCharLiteral("E028", "Character literal must contain exactly one character, but is empty.");
        MultipleCharsInCharLiteral("E029", "Character literal must contain exactly one character, but contains {}.", count: usize);
        UnterminatedString("E030", "{} literal is missing a terminator", type_: &str);
        CharLiteralRaw("E031", "Unexpected `#` before character literal.");
        CharLiteralControlCharacter("E032", "Control character in character literal; specify as escape sequence `\\u{{{}}}`.", code_point: String);
        CharLiteralHexEscape("E033", "Escape sequence `\\x` in character literal; specify as escape sequence `\\u{{{}}}`.", code_point: String);
        CharLiteralUnderflow("E034", "Incomplete UTF-8 sequence in character literal.");
        CharLiteralOverflow("E035", "Too many characters in character literal.");
        CharLiteralInvalidUTF8("E036", "Invalid UTF-8 in character literal.");
        TooManyTokens("E037", "Too many tokens in source file; try splitting into multiple source files.");
        UnmatchedOpening("E038", "Opening symbol without a corresponding closing symbol.");
        UnmatchedClosing("E039", "Closing symbol without a corresponding opening symbol.");
        UnrecognizedCharacters("E040", "Encountered unrecognized characters while parsing.");
        UnexpectedCharWidth("E041", "Unexpected character width '{}'. 'char' type does not support width.", w: u16);
        UnexpectedBoolWidth("E042", "Unexpected bool width '{}'. 'bool' type does not support width.", w: u16);
        UnexpectedToken("E043", "Unexpected token `{}` here.", token: &str);
        ExpectedToken("E044", "Expected `{}`, found `{}`.", expected: &str, found: &str);
        ExpectedKeyword("E045", "Expected keyword `{}`.", keyword: &str);
        UnknownOp("E046", "Unknown op `{}`; no handler registered for this dialect.", name: &str);
        UnterminatedRegion("E047", "Unterminated region; expected closing `}`.");
        UnterminatedBlock("E048", "Block has no terminator op.");
        Unterminated("E049", "Unterminated {}; expected closing `{}`.", what: &str, closing: &str);
        InvalidRegisterName("E050", "`{}` is not a valid {} register.", name: &str, arch: &str);
        OperandTypeMismatch("E051", "Operand {} of `{}` must be {}, found {}.", idx: usize, op: &str, expected: &str, found: &str);
        UnexpectedOperandCount("E052", "`{}` expects {} operand(s), got {}.", op: &str, expected: &str, got: usize);
        DuplicateSsaDefinition("E053", "Duplicate SSA value definition `%{}`.", name: &str);
        UndefinedSsaValue("E054", "Use of undefined SSA value `%{}`.", name: &str);
        UnexpectedModuleItem("E055", "Unexpected module-level item `{}`.", item: &str);
        ImmediateOutOfRange("E056", "Immediate value `{}` is out of range for a {}-bit instruction encoding.", value: &str, bits: u32);
        ReturnTypeMismatch("E057", "`ctrl.ret` value type `{}` does not match function return type `{}`.", found: &str, expected: &str);
        ReturnArityMismatch("E058", "`ctrl.ret` returns {} value(s) but function signature expects {}.", got: usize, expected: usize);
        TypeMismatch("E059", "Type mismatch: operand {} of `{}` has type `{}` but expected `{}`.", idx: usize, op: &str, found: &str, expected: &str);
        CannotInferType("E060", "Cannot infer type for result `%{}` of `{}`; add an explicit type annotation.", name: &str, op: &str);
        DuplicateAggregateField("E061", "Duplicate member `{}` in `{}`; member names must be unique.", name: &str, agg: &str);
        InfiniteType("E062", "Infinitely-sized recursive type `{}`; recursion must pass through a pointer (`!ptr`).", name: &str);
        UnresolvedSymbol("E063", "Unresolved symbol `@{}`; no such symbol in scope.", name: &str);
        DuplicateSymbol("E064", "Duplicate symbol `@{}` in this scope; symbol names must be unique.", name: &str);
        CallArityMismatch("E065", "`@{}` expects {} argument(s), got {}.", callee: &str, expected: &str, got: usize);
        CallTypeMismatch("E066", "`{}` in call to `@{}`: expected `{}`, found `{}`.", what: &str, callee: &str, expected: &str, found: &str);
        MissingTerminator("E067", "block `^{}` does not end in a terminator.", label: &str);
        BranchArgArity("E068", "branch to `^{}` passes {} argument(s), but the block declares {}.", label: &str, got: usize, expected: usize);
        BranchArgType("E069", "branch argument `{}` to `^{}`: expected `{}`, found `{}`.", arg: &str, label: &str, expected: &str, found: &str);
        SsaNotDominated("E070", "use of `{}` is not dominated by its definition.", name: &str);
        UnknownField("E071", "no field `{}` on `{}`.", field: &str, agg: &str);
        FieldTypeMismatch("E072", "field `{}` of `{}` has type `{}`, not `{}`.", field: &str, agg: &str, actual: &str, expected: &str);
        NotAUnionMember("E073", "`{}` is not a member of union `{}`.", ty: &str, agg: &str);
        ComptimeNotEvaluable("E074", "`@{}` is required at compile time but cannot be evaluated: {}.", func: &str, reason: &str);
        AsmBindingArity("E075", "`asm.block` `{}` binds {} register(s) but the op has {} {}.", binding: &str, listed: usize, actual: usize, kind: &str);
        AsmBlockArgs("E076", "`asm.block` body block `^{}` cannot declare arguments; pass values through the `in` register interface instead.", label: &str);
    }
}
