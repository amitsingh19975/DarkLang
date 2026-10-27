//! Catalogued diagnostics.
//!
//! Each `Kind::diag(args)` builds a [`Diag`] — an annotated message + code +
//! optional help/notes — which `Emitter::emit(loc, diag)` turns into a
//! pre-filled builder. Messages use semantic roles (`code`/`expected`/`found`)
//! via [`diag_msg!`], so terminal themes colour them and JSON keeps the meaning.

use crate::annotated_string::AnnotatedString;

/// A ready-to-emit diagnostic built from a catalogued kind. The **level** is
/// chosen by the caller (`emitter.error(loc, diag)` vs `emitter.warn(...)`),
/// not baked in here — the same kind can be an error or a warning by context.
#[derive(Debug, Clone)]
pub struct Diag {
    pub code: &'static str,
    pub message: AnnotatedString,
    pub help: Option<AnnotatedString>,
    pub notes: Vec<AnnotatedString>,
}

impl Diag {
    /// A bare message with no code/help (used for ad-hoc, uncatalogued errors).
    pub fn plain(message: impl Into<AnnotatedString>) -> Self {
        Self {
            code: "",
            message: message.into(),
            help: None,
            notes: Vec::new(),
        }
    }
}

/// Anything the emitter's level methods accept: a catalogued [`Diag`] or a bare
/// message (`&str` / `String` / [`AnnotatedString`]).
pub trait IntoDiag {
    fn into_diag(self) -> Diag;
}

impl IntoDiag for Diag {
    fn into_diag(self) -> Diag {
        self
    }
}
impl IntoDiag for AnnotatedString {
    fn into_diag(self) -> Diag {
        Diag::plain(self)
    }
}
impl IntoDiag for &str {
    fn into_diag(self) -> Diag {
        Diag::plain(self)
    }
}
impl IntoDiag for String {
    fn into_diag(self) -> Diag {
        Diag::plain(self)
    }
}

/// Build an [`AnnotatedString`] from interleaved text literals and
/// `role(expr)` segments: `diag_msg!("expected " code(x) ", found " found(y))`.
///
/// Roles: `code`, `expected`, `found`, `ident`; `val(x)` is plain interpolation.
#[macro_export]
macro_rules! diag_msg {
    // Internal accumulator arms first, so the public rule below doesn't swallow
    // the `@acc …` recursive calls.
    (@acc $b:ident,) => {};
    (@acc $b:ident, code($e:expr) $($rest:tt)*) => {
        $b = $b.code(format!("{}", $e));
        $crate::diag_msg!(@acc $b, $($rest)*);
    };
    (@acc $b:ident, expected($e:expr) $($rest:tt)*) => {
        $b = $b.expected(format!("{}", $e));
        $crate::diag_msg!(@acc $b, $($rest)*);
    };
    (@acc $b:ident, found($e:expr) $($rest:tt)*) => {
        $b = $b.found(format!("{}", $e));
        $crate::diag_msg!(@acc $b, $($rest)*);
    };
    (@acc $b:ident, ident($e:expr) $($rest:tt)*) => {
        $b = $b.identifier(format!("{}", $e));
        $crate::diag_msg!(@acc $b, $($rest)*);
    };
    (@acc $b:ident, val($e:expr) $($rest:tt)*) => {
        $b = $b.text(format!("{}", $e));
        $crate::diag_msg!(@acc $b, $($rest)*);
    };
    (@acc $b:ident, $lit:literal $($rest:tt)*) => {
        $b = $b.text($lit);
        $crate::diag_msg!(@acc $b, $($rest)*);
    };
    // Public entry.
    ($($t:tt)*) => {{
        #[allow(unused_mut)]
        let mut __b = $crate::annotated_string::AnnotatedString::builder();
        $crate::diag_msg!(@acc __b, $($t)*);
        __b.build()
    }};
}

macro_rules! define_diagnostics {
    ($(
        $name:ident ( $code:literal $(, $arg:ident : $ty:ty )* ) {
            msg: [ $($msg:tt)* ]
            $(, help: [ $($help:tt)* ] )?
        }
    );* $(;)?) => {
        $(
            pub struct $name;

            impl $name {
                pub const CODE: &'static str = $code;

                pub fn diag( $($arg: $ty),* ) -> $crate::errors::Diag {
                    $crate::errors::Diag {
                        code: $code,
                        message: $crate::diag_msg!($($msg)*),
                        help: define_diagnostics!(@help $($($help)*)?),
                        notes: Vec::new(),
                    }
                }
            }
        )*

        /// Every catalogued diagnostic code, in definition order — feed this to a
        /// [`DiagnosticCodeRegistry`](crate::code_registry::DiagnosticCodeRegistry)
        /// so `Emitter::with_registry` can validate codes at emit time.
        pub const ALL_CODES: &[&str] = &[ $( $code ),* ];

        /// Register every catalogued code into `registry`. Duplicate registrations
        /// are ignored, so calling this more than once is safe.
        pub fn register_all_codes(registry: &$crate::code_registry::DiagnosticCodeRegistry) {
            for code in ALL_CODES {
                let _ = registry.register(*code);
            }
        }
    };

    (@help) => { None };
    (@help $($help:tt)+) => { Some($crate::diag_msg!($($help)+)) };
}

pub mod diganostic_error {
    define_diagnostics! {
        InvalidDigitSeparator("E001") { msg: ["misplaced digit separator in numeric literal"] };
        InvalidDigit("E002", digit: char, radix: usize) {
            msg: ["invalid digit " code(digit) " in base-" val(radix)]
        };
        EmptyDigitSequence("E003") { msg: ["empty digit sequence in numeric literal"] };
        IrregularDigitSeparators("E004", radix: usize, count: usize) {
            msg: ["digit separators in a base-" val(radix) " number should appear every " val(count) " characters from the right"]
        };
        UnknownBaseSpecifier("E005") { msg: ["unknown base specifier in numeric literal"] };
        BinaryRealLiteral("E006") { msg: ["binary real-number literals are not supported"] };
        OctalRealLiteral("E007") { msg: ["octal real-number literals are not supported"] };
        WrongRealLiteralExponent("E008", c: char) {
            msg: ["expected " code(c) " to introduce the exponent"]
        };
        UnicodeEscapeMissingClosingBrace("E009") { msg: ["unicode escape sequence is missing its closing " code("}")] };
        UnicodeEscapeMissingBracedDigits("E010") { msg: ["unicode escape sequence is missing digits"] };
        UnicodeEscapeMissingOpeningBrace("E011") { msg: ["unicode escape sequence is missing its opening " code("{")] };
        UnicodeEscapeDigitsTooLarge("E012") { msg: ["unicode escape sequence has too many digits"] };
        UnicodeEscapeInvalidDigits("E013") { msg: ["unicode escape sequence contains invalid hexadecimal digits"] };
        UnicodeEscapeTooLarge("E014") { msg: ["invalid unicode escape sequence — code point is too large"] };
        UnicodeEscapeSurrogate("E015") { msg: ["invalid unicode escape sequence — code point is a surrogate"] };
        DecimalEscapeSequence("E016") { msg: ["invalid octal digit"] };
        HexadecimalEscapeMissingDigits("E017") { msg: ["hexadecimal escape sequence is too short"] };
        HexadecimalEscapeNotValid("E018") { msg: ["hexadecimal escape sequence contains an invalid digit"] };
        UnknownEscapeSequence("E019", c: char) { msg: ["unknown escape sequence " code(c)] };
        MismatchedIndentInString("E020", terminator: &str) {
            msg: ["indentation does not match that of the closing " code(terminator) " in the multi-line string literal"]
        };
        InvalidHorizontalWhitespaceInString("E021") {
            msg: ["whitespace other than a plain space must be written as an escape sequence in a string literal"]
        };
        ContentBeforeStringTerminator("E022", terminator: &str) {
            msg: ["only whitespace is permitted before the closing " code(terminator) " of a multi-line string"]
        };
        UnsupportedLfCrLineEnding("E023") { msg: ["the LF+CR line ending is not supported; use LF or CR+LF"] };
        UnsupportedCrLineEnding("E024") { msg: ["a raw CR line ending is not supported; use LF or CR+LF"] };
        TrailingComment("E025") { msg: ["trailing comments are not permitted — a comment must be the only non-whitespace on its line"] };
        NoSpaceAfterCommentSlashes("E026") { msg: ["whitespace is required after " code("//")] };
        UnterminatedBlockComment("E027") { msg: ["unterminated block comment; expected closing " code("*/")] };
        EmptyCharLiteral("E028") { msg: ["character literal must contain exactly one character, but is empty"] };
        MultipleCharsInCharLiteral("E029", count: usize) {
            msg: ["character literal must contain exactly one character, but contains " val(count)]
        };
        UnterminatedString("E030", type_: &str) {
            msg: [val(type_) " literal is missing its terminator"]
        };
        CharLiteralRaw("E031") { msg: ["unexpected " code("#") " before character literal"] };
        CharLiteralControlCharacter("E032", code_point: String) {
            msg: ["control character in character literal; write it as " code("\\u{") code(code_point) code("}")]
        };
        CharLiteralHexEscape("E033", code_point: String) {
            msg: [code("\\x") " escape in character literal; write it as " code("\\u{") code(code_point) code("}")]
        };
        CharLiteralUnderflow("E034") { msg: ["incomplete UTF-8 sequence in character literal"] };
        CharLiteralOverflow("E035") { msg: ["too many characters in character literal"] };
        CharLiteralInvalidUTF8("E036") { msg: ["invalid UTF-8 in character literal"] };
        TooManyTokens("E037") { msg: ["too many tokens in source file; split it into multiple files"] };
        UnmatchedOpening("E038") { msg: ["opening symbol without a corresponding closing symbol"] };
        UnmatchedClosing("E039") { msg: ["closing symbol without a corresponding opening symbol"] };
        UnrecognizedCharacters("E040") { msg: ["unrecognized characters while parsing"] };
        UnexpectedCharWidth("E041", w: u16) { msg: ["unexpected width " val(w) " — " code("char") " does not support a width"] };
        UnexpectedBoolWidth("E042", w: u16) { msg: ["unexpected width " val(w) " — " code("bool") " does not support a width"] };
        UnexpectedToken("E043", token: &str) { msg: ["unexpected token " code(token) " here"] };
        ExpectedToken("E044", expected: &str, found: &str) {
            msg: ["expected " expected(expected) ", found " found(found)]
        };
        ExpectedKeyword("E045", keyword: &str) { msg: ["expected keyword " code(keyword)] };
        UnknownOp("E046", name: &str) { msg: ["unknown op " code(name) "; no handler registered for this dialect"] };
        UnterminatedRegion("E047") { msg: ["unterminated region; expected closing " code("}")] };
        UnterminatedBlock("E048") { msg: ["block has no terminator op"] };
        Unterminated("E049", what: &str, closing: &str) {
            msg: ["unterminated " val(what) "; expected closing " code(closing)]
        };
        InvalidRegisterName("E050", name: &str, arch: &str) {
            msg: [code(name) " is not a valid " val(arch) " register"]
        };
        OperandTypeMismatch("E051", operand: &str, op: &str, expected: &str, found: &str) {
            msg: [ident(operand) " of " code(op) " must be " expected(expected) ", found " found(found)]
            , help: ["the type of a value is fixed where it is defined" "\nuse a value of the right type, or change the type at its definition"]
        };
        UnexpectedOperandCount("E052", op: &str, expected: &str, got: usize) {
            msg: [code(op) " expects " expected(expected) " operand(s), got " found(got)]
        };
        DuplicateSsaDefinition("E053", name: &str) { msg: ["duplicate SSA value definition " ident(name)] };
        UndefinedSsaValue("E054", name: &str) { msg: ["use of undefined SSA value " ident(name)] };
        UnexpectedModuleItem("E055", item: &str) { msg: ["unexpected module-level item " code(item)] };
        ImmediateOutOfRange("E056", value: &str, bits: u32) {
            msg: ["immediate " code(value) " is out of range for a " val(bits) "-bit instruction encoding"]
        };
        ReturnTypeMismatch("E057", found: &str, expected: &str) {
            msg: [code("func.return") " returns " found(found) ", but the function returns " expected(expected)]
            , help: ["a function's result type is a promise to its callers, and every return keeps it"
                     "\nto fix it, change one side:"
                     "\n  1  the returned value (and the type written after it) to " expected(expected)
                     "\n  2  the function's result type to " found(found)]
        };
        ReturnArityMismatch("E058", got: &str, expected: &str) {
            msg: [code("func.return") " returns " found(got) " value(s), but the function returns " expected(expected)]
            , help: ["a function's result list is a promise to its callers, and every return keeps it"
                     "\nreturn one value, with its type, for each result the function declares"]
        };
        ReturnDeclaredHere("E123", ty: &str) {
            msg: ["the function returns " expected(ty) ", declared here"]
        };
        ValueTypeHere("E124", name: &str, ty: &str) {
            msg: [ident(name) " is " found(ty) ", defined here"]
        };
        TypeMismatch("E059", operand: &str, op: &str, found: &str, expected: &str) {
            msg: ["type mismatch: " ident(operand) " of " code(op) " has type " found(found) " but expected " expected(expected)]
        };
        CannotInferType("E060", name: &str, op: &str) {
            msg: ["cannot infer type for result " ident(name) " of " code(op) "; add an explicit type annotation"]
        };
        DuplicateAggregateField("E061", name: &str, agg: &str) {
            msg: ["duplicate member " code(name) " in " code(agg) "; member names must be unique"]
        };
        InfiniteType("E062", name: &str) {
            msg: ["infinitely-sized recursive type " code(name) "; recursion must pass through a pointer (" code("!ptr") ")"]
        };
        UnresolvedSymbol("E063", name: &str) { msg: ["unresolved symbol " ident(name) "; no such symbol in scope"] };
        DuplicateSymbol("E064", name: &str) { msg: ["duplicate symbol " ident(name) " in this scope; symbol names must be unique"] };
        CallArityMismatch("E065", callee: &str, expected: &str, got: usize) {
            msg: [ident(callee) " expects " expected(expected) " argument(s), got " found(got)]
        };
        CallTypeMismatch("E066", what: &str, callee: &str, expected: &str, found: &str) {
            msg: [val(what) " in call to " ident(callee) ": expected " expected(expected) ", found " found(found)]
        };
        MissingTerminator("E067", label: &str) { msg: ["block " ident(label) " does not end in a terminator"] };
        BranchArgArity("E068", label: &str, got: usize, expected: usize) {
            msg: ["branch to " ident(label) " passes " found(got) " argument(s), but the block declares " expected(expected)]
        };
        BranchArgType("E069", arg: &str, label: &str, expected: &str, found: &str) {
            msg: ["branch argument " code(arg) " to " ident(label) ": expected " expected(expected) ", found " found(found)]
        };
        SsaNotDominated("E070", name: &str) { msg: ["use of " ident(name) " is not dominated by its definition"] };
        UnknownField("E071", field: &str, agg: &str) { msg: ["no field " code(field) " on " code(agg)] };
        FieldTypeMismatch("E072", field: &str, agg: &str, actual: &str, expected: &str) {
            msg: ["field " code(field) " of " code(agg) " has type " found(actual) ", not " expected(expected)]
        };
        NotAUnionMember("E073", ty: &str, agg: &str) { msg: [code(ty) " is not a member of union " code(agg)] };
        ComptimeNotEvaluable("E074", func: &str, reason: &str) {
            msg: [ident(func) " is required at compile time but cannot be evaluated: " val(reason)]
        };
        AsmBindingArity("E075", binding: &str, listed: usize, actual: usize, kind: &str) {
            msg: [code("asm.block") " " code(binding) " binds " found(listed) " register(s) but the op has " expected(actual) " " val(kind)]
        };
        AsmBlockArgs("E076", label: &str) {
            msg: [code("asm.block") " body block " ident(label) " cannot declare arguments; pass values through the " code("in") " register interface instead"]
        };
        DuplicateBlockLabel("E077", label: &str) {
            msg: ["duplicate block label " ident(label)]
            , help: ["block labels are unique within a region; rename one label or update its branches"]
        };
        FirstBlockLabel("E078", label: &str) {
            msg: ["first block label " ident(label) " is here"]
        };
        UnknownBlockLabel("E079", label: &str) {
            msg: ["unknown block label " ident(label)]
        };
        DuplicateAlias("E080", name: &str, kind: &str) {
            msg: ["duplicate " val(kind) " alias " ident(name)]
            , help: ["rename it or remove the redefinition; the first definition is the one used\nnames only need to be unique within their own alias kind (`#`, `!` and `@` do not collide)"]
        };
        FirstAlias("E081", name: &str) {
            msg: [ident(name) " is first defined here"]
        };
        UnknownAlias("E082", name: &str, kind: &str) {
            msg: ["unknown " val(kind) " alias " ident(name)]
        };
        WrongAliasKind("E083", name: &str, expected: &str, found: &str) {
            msg: ["alias " ident(name) " is a " found(found) " alias, but this position expects a " expected(expected) " alias"]
        };
        AliasArity("E084", name: &str, expected: usize, got: usize) {
            msg: ["alias " ident(name) " expects " expected(expected) " argument(s), got " found(got)]
        };
        ResultArityMismatch("E085", op: &str, got: usize, expected: usize) {
            msg: [code(op) " binds " found(got) " result(s) but its signature declares " expected(expected)]
        };
        ResultTypeMismatch("E086", idx: usize, op: &str, found: &str, expected: &str) {
            msg: ["output " val(idx) " of " code(op) " is inferred as " found(found) " but annotated as " expected(expected)]
        };
        YieldArityMismatch("E087", got: &str, expected: &str) {
            msg: [code("ctrl.yield") " yields " found(got) " but all region branches must yield " expected(expected)]
        };
        YieldTypeMismatch("E088", idx: usize, found: &str, expected: &str) {
            msg: [code("ctrl.yield") " value " val(idx) " has type " found(found) " but all region branches must yield " expected(expected)]
        };
        IntegerLiteralOutOfRange("E089", value: &str, ty: &str) {
            msg: ["integer literal " code(value) " does not fit in " expected(ty)]
        };
        FloatBitPatternOutOfRange("E090", value: &str, ty: &str) {
            msg: ["hexadecimal floating-point bit pattern " code(value) " does not fit in " expected(ty)]
        };
        InvalidConstantLiteral("E091", literal: &str, ty: &str) {
            msg: ["literal " code(literal) " cannot be used to construct a value of type " expected(ty)]
        };
        AggregateInitArity("E092", agg: &str, expected: usize, got: usize) {
            msg: [code("agg.make") " of " code(agg) " needs " expected(expected) " field value(s), got " found(got)]
        };
        ConstQualifierPosition("E093") {
            msg: [code("!const") " may only qualify a parameter type"]
        };
        CyclicDataflowRegion("E094", op: &str) {
            msg: ["dataflow region of " code(op) " contains a cycle, so its operations cannot be ordered"]
        };
        UnknownAsmArch("E095", name: &str) {
            msg: ["unknown assembly architecture " code(name)]
        };
        UnknownType("E096", name: &str) {
            msg: ["unknown type " code(name)]
            , help: ["builtin types are `iN`, `f16`/`bf16`/`f32`/`f64`, `index`, `tensor`, `memref`, `vector`, `complex`, `tuple` and function types; dialect types are written `!dialect.name<…>`"]
        };
        InvalidShape("E097", text: &str) {
            msg: ["invalid shape " code(text)]
            , help: ["a shape is dimensions separated by `x`, then the element type: `4x?x8xf32`, `*xf32`, `[4]xf32` (scalable, vectors only)"]
        };
        Unsupported("E098", what: &str) {
            msg: [val(what) " is not supported by the converter yet"]
        };
        DenseElementCount("E099", got: usize, expected: usize) {
            msg: ["dense attribute has " found(got) " element(s), but its type holds " expected(expected)]
        };
        FirstSymbol("E100", name: &str) {
            msg: ["symbol " ident(name) " is first defined here"]
        };
        UnknownPredicate("E101", pred: &str, op: &str, known: &str) {
            msg: ["unknown predicate " code(pred) " for " code(op)]
            , help: ["the predicates are " code(known)]
        };
        GenericArgCount("E102", callee: &str, expected: usize, got: usize) {
            msg: [ident(callee) " has " expected(expected) " generic parameter(s), but " found(got) " were given"]
        };
        MissingElse("E104", op: &str) {
            msg: [code(op) " with results needs an " code("else") " region that yields them too"]
        };
        InvalidAffine("E105", why: &str) {
            msg: ["invalid affine expression: " val(why)]
        };
        UseTypeMismatch("E106", name: &str, used: &str, defined: &str) {
            msg: [code(name) " was used as " expected(used) " before it was defined, but it is defined as " found(defined)]
        };
        UnknownTrait("E107", name: &str) {
            msg: ["unknown trait " code(name)]
            , help: ["the traits are `type`, `integer`, `float`, `number` and the ones a `type.trait` defines"]
        };
        DuplicateField("E108", name: &str) {
            msg: ["field " ident(name) " is declared twice"]
        };
        ConstraintNotSatisfied("E103", arg: &str, param: &str, constraint: &str) {
            msg: [code(arg) " does not satisfy " code(constraint) ", the constraint of " code(param)]
        };
        InstructionNeedsFeature("E109", mnemonic: &str, features: &str) {
            msg: [code(mnemonic) " needs " ident(features) ", which this target does not have"]
        };
        UnknownCore("E110", core: &str, arch: &str) {
            msg: [code(core) " is not a core of LLVM's " val(arch) " table"]
        };
        RegisterTooNarrow("E111", reg: &str, have: u32, ty: &str, want: u32) {
            msg: [code(reg) " holds " expected(have) " bits, but the value bound to it is " found(ty) ", " found(want) " bits"]
            , help: ["use a register of at least the value's width, or narrow the value before the block"]
        };
        SpirvUndefinedId("E112", name: &str) {
            msg: [code(name) " is used, but nothing defines it"]
            , help: ["bind it with " code("ins(%name = %v)") ", or define it with " code("%name = Op...") " earlier in the block"]
        };
        SpirvIdBeforeDefinition("E113", name: &str) {
            msg: [code(name) " is used before the instruction that defines it"]
            , help: ["an instruction like this needs its ids defined first; move the definition up"]
        };
        SpirvResultNeverDefined("E114", name: &str) {
            msg: [code(name) " is declared as a result by " code("outs(...)") ", but no instruction in the block defines it"]
        };
        SpirvOperandCount("E115", mnemonic: &str, wanted: &str, found: usize, signature: &str) {
            msg: [code(mnemonic) " takes " expected(wanted) " operand(s), found " found(found)]
            , help: ["the operands, in the grammar's order: " val(signature)]
        };
        SpirvOperandKind("E116", mnemonic: &str, position: usize, expected: &str) {
            msg: ["operand " val(position) " of " code(mnemonic) " should be " expected(expected)]
        };
        SpirvBadEnumerant("E117", word: &str, kind: &str, options: &str) {
            msg: [code(word) " is not a value of " ident(kind)]
            , help: [val(options)]
        };
        SpirvNoResult("E118", mnemonic: &str) {
            msg: [code(mnemonic) " has no result"]
            , help: ["write it without " code("%name =")]
        };
        SpirvUnknownOpcode("E119", mnemonic: &str) {
            msg: [code(mnemonic) " is not a SPIR-V instruction this check knows"]
            , help: ["an extension may add it, or it is a misspelling (the grammar is SPIR-V 1.6)"]
        };
        AsmImmediateRange("E121", mnemonic: &str, position: usize, value: &str, lo: &str, hi: &str, step: &str) {
            msg: ["operand " val(position) " of " code(mnemonic) " is " found(value) ", but it only holds " expected(lo) " to " expected(hi) val(step)]
            , help: ["the encoding has a fixed number of bits for it" "\nuse a value in range, or put the value in a register first"]
        };
        UntypedValue("E122", name: &str) {
            msg: [code(name) " has no type"]
            , help: ["write the type where the value is defined" "\ntypes are explicit: nothing is inferred from how a value is used"]
        };
        SpirvIdSyntax("E120", mnemonic: &str, position: usize, found: &str) {
            msg: ["operand " val(position) " of " code(mnemonic) " should be an id written " code("%name") ", found " found(found)]
        };
    }
}
