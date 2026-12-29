//! Catalogued diagnostics.
//!
//! Each `Kind::diag(args)` builds a [`Diag`] — an annotated message + code +
//! optional help/notes — which `Emitter::emit(loc, diag)` turns into a
//! pre-filled builder. Messages use semantic roles (`code`/`expected`/`found`)
//! via `diag_msg!`, so terminal themes colour them and JSON keeps the meaning.

use crate::annotated_string::AnnotatedString;

/// A ready-to-emit diagnostic built from a catalogued kind. The **level** is
/// chosen by the caller (`emitter.error(loc, diag)` vs `emitter.warn(...)`),
/// not baked in here — the same kind can be an error or a warning by context.
#[derive(Debug, Clone)]
pub struct Diag {
    /// Whose fault it is: a catalog entry marked `class: User` is something a user's program can
    /// cause; every other is a rule of the IR that was broken.
    pub class: DiagClass,
    /// The arguments the entry was made with, by the name the catalog gives them (`callee`,
    /// `binding`): what a front end fills into its own words for the code.
    pub args: Vec<(&'static str, String)>,
    pub code: &'static str,
    pub message: AnnotatedString,
    pub help: Option<AnnotatedString>,
    pub notes: Vec<AnnotatedString>,
}

/// Whose fault a diagnostic is.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum DiagClass {
    /// The user's program: a front end words it in its own terms.
    User,
    /// A rule of the IR was broken: a bug of whoever made the IR, shown as the IR.
    #[default]
    Invariant,
}

impl Diag {
    /// A bare message with no code/help (used for ad-hoc, uncatalogued errors).
    pub fn plain(message: impl Into<AnnotatedString>) -> Self {
        Self {
            class: DiagClass::Invariant,
            args: Vec::new(),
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
            $(, class: $class:ident )?
        }
    );* $(;)?) => {
        $(
            pub struct $name;

            impl $name {
                pub const CODE: &'static str = $code;

                pub fn diag( $($arg: $ty),* ) -> $crate::errors::Diag {
                    $crate::errors::Diag {
                        class: define_diagnostics!(@class $($class)?),
                        args: vec![ $( (stringify!($arg), format!("{}", $arg)) ),* ],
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

    (@class) => { $crate::errors::DiagClass::Invariant };
    (@class $c:ident) => { $crate::errors::DiagClass::$c };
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
        NoSpaceAfterCommentSlashes("E026") { msg: ["whitespace is required after " code("//")] };
        UnterminatedBlockComment("E027") { msg: ["unterminated block comment; expected closing " code("*/")] };
        EmptyCharLiteral("E028") { msg: ["character literal must contain exactly one character, but is empty"] };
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
        CharLiteralOverflow("E035") { msg: ["too many characters in character literal"] };
        CharLiteralInvalidUTF8("E036") { msg: ["invalid UTF-8 in character literal"] };
        ByteLiteralNotAscii("E342", ch: String) {
            msg: ["a byte literal holds one ASCII character or a " code("\\xNN") " escape, not " code(ch)]
            , help: ["write a byte above " code("0x7F") " as " code("b'\\xE9'") "; for a Unicode character use a " code("char") " literal such as " code("'é'") ", and for UTF-8 text a string"]
            , class: User
        };
        TooManyTokens("E037") { msg: ["too many tokens in source file; split it into multiple files"] };
        UnmatchedOpening("E038") { msg: ["opening symbol without a corresponding closing symbol"] };
        UnmatchedClosing("E039") { msg: ["closing symbol without a corresponding opening symbol"] };
        UnrecognizedCharacters("E040") { msg: ["unrecognized characters while parsing"] };
        ExpectedToken("E044", expected: &str, found: &str) {
            msg: ["expected " expected(expected) ", found " found(found)]
        };
        UnknownOp("E046", name: &str) { msg: ["unknown op " code(name) "; no handler registered for this dialect"] };
        Unterminated("E049", what: &str, closing: &str) {
            msg: ["unterminated " val(what) "; expected closing " code(closing)]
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
        InfiniteType("E062", name: &str) {
            msg: ["infinitely-sized recursive type " code(name) "; recursion must pass through a pointer (" code("!ptr") ")"]
        };
        UnresolvedSymbol("E063", name: &str) {
            msg: ["unresolved symbol " ident(name) "; no such symbol in scope"]
            , help: ["a name must be defined in the table where it is looked up" "\ncheck the spelling, or define it before using it"]
        };
        DuplicateSymbol("E064", name: &str) {
            msg: ["duplicate symbol " ident(name) " in this scope; symbol names must be unique"]
            , help: ["a symbol table maps each name to one thing" "\nrename one of them, or put one in its own " code("module")]
        };
        CallArityMismatch("E065", callee: &str, expected: &str, got: usize) {
            msg: [ident(callee) " expects " expected(expected) " argument(s), got " found(got)]
        };
        CallTypeMismatch("E066", what: &str, callee: &str, expected: &str, found: &str) {
            msg: [val(what) " in call to " ident(callee) ": expected " expected(expected) ", found " found(found)]
        };
        BranchArgArity("E068", label: &str, got: usize, expected: usize) {
            msg: ["branch to " ident(label) " passes " found(got) " argument(s), but the block declares " expected(expected)]
            , help: ["a block's arguments are its inputs: every branch to it supplies each one"
                     "\nwrite them after the block name: " code("cf.br ^bb1(%a, %b : i32, i32)")]
        };
        BranchArgType("E069", arg: &str, label: &str, expected: &str, found: &str) {
            msg: ["branch argument " code(arg) " to " ident(label) ": expected " expected(expected) ", found " found(found)]
            , help: ["each value passed to a block must have the type of the argument it fills"]
        };
        SsaNotDominated("E070", name: &str) {
            msg: ["use of " ident(name) " is not dominated by its definition"]
            , help: ["a value can only be used where its definition is sure to have run"
                     "\nthat is after it in the same block, in a block it dominates, or in a region nested in either"
                     "\nto carry it across other paths, pass it as a block argument"]
        };
        UnknownField("E071", field: &str, agg: &str) { msg: ["no field " code(field) " on " code(agg)] };
        DuplicateBlockLabel("E077", label: &str) {
            msg: ["duplicate block label " ident(label)]
            , help: ["block labels are unique within a region; rename one label or update its branches"]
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
        InvalidConstantLiteral("E091", literal: &str, ty: &str) {
            msg: ["literal " code(literal) " cannot be used to construct a value of type " expected(ty)]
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
        EmptyBlock("E125") {
            msg: ["this block is empty"]
            , help: ["every block ends in exactly one terminator: a branch, a return or a yield" "\nadd one, or remove the block"]
        };
        NoTerminator("E126") {
            msg: ["this block does not end in a terminator"]
            , help: ["control has to go somewhere when a block ends"
                     "\nend it with a branch (" code("cf.br") "), a return (" code("func.return") ") or a yield (" code("scf.yield") ")"]
        };
        TerminatorInMiddle("E127", op: &str) {
            msg: [code(op) " ends the block, but ops follow it"]
            , help: ["nothing after a terminator can run" "\nmove it to the end of the block, or split the block"]
        };
        BranchTargetMissing("E128") {
            msg: ["this branch goes to a block that does not exist"]
            , help: ["name a block of the same region: " code("cf.br ^bb1")]
        };
        BranchLeavesRegion("E129") {
            msg: ["this branch goes to a block of another region"]
            , help: ["a branch stays inside its region"
                     "\nto leave one, use the op that owns it: " code("func.return") " or " code("scf.yield")]
        };
        ReadsUndefined("E130") {
            msg: ["this reads a value that was never defined"]
            , help: ["define a value before using it" "\nas the result of an op, or as a block or function argument"]
        };
        EscapesIsolation("E131", boundary: &str) {
            msg: ["this uses a value defined outside " code(boundary) ", which cannot see outside itself"]
            , help: ["an op that is isolated from above only sees what is inside it" "\npass the value in as an argument, or define it inside"]
        };
        AsmBodyArgs("E132") {
            msg: ["an asm body takes no block arguments"]
            , help: ["values enter an asm block through " code("ins(x0 = %a)") ", not through block arguments"]
        };
        AsmBodyValues("E133") {
            msg: ["an asm body holds no SSA values"]
            , help: ["values enter the block through " code("ins(x0 = %a)") " and leave through " code("outs(x0 : i64)")]
        };
        ErasedTypeDef("E134") {
            msg: ["a type here applies a " code("type.def") " that no longer exists"]
            , help: ["keep the definition, or replace this type"]
        };
        AsmNoArch("E135") {
            msg: ["this asm block names no architecture"]
            , help: ["write the architecture right after " code("asm.block") ":" "\n  " code("asm.block aarch64 ins(x0 = %a) outs(x0 : i64) { ... }")]
        };
        AsmWrongArch("E136", arch: &str, target: &str) {
            msg: ["this " code(arch) " assembly is in a module for " code(target)]
            , help: ["assembly only runs on its own architecture, so it must be gone on other targets"
                     "\n  1  put the block in a " code("target.if") " that names " code(arch)
                     "\n  2  or build it only when compiling for " code(arch)]
        };
        AsmDuplicateLabel("E137", name: &str) {
            msg: ["the label " code(name) " is defined twice in this block"]
            , help: ["labels are local to the block and must be unique" "\nrename one, or use a numeric label (" code("1:") " with " code("1b") " and " code("1f") "), which may repeat"]
        };
        AsmClassMissing("E138", name: &str) {
            msg: ["the virtual register " code(name) " needs a class"]
            , help: ["the class tells the allocator which kind of register to choose" "\nwrite it before the name: " code("ins(gp64 $a = %a)")]
        };
        AsmUnknownClass("E139", word: &str) {
            msg: [code(word) " is not a register class of this architecture"]
            , help: ["a class names a family of registers the allocator may pick from"]
        };
        AsmBoundTwice("E140", name: &str) {
            msg: [code(name) " is bound twice as an input"]
            , help: ["a register holds one input" "\nbind each register once, or use a virtual register and let the allocator choose"]
        };
        AsmClassConflict("E141", name: &str) {
            msg: [code(name) " is declared with two different classes"]
            , help: ["a virtual register has one class" "\nuse the same class everywhere it is declared"]
        };
        AsmNotRegister("E142", name: &str) {
            msg: [code(name) " is not a register of this architecture"]
            , help: ["registers are written the way the architecture's assembler writes them"]
        };
        AsmCannotClobber("E143", name: &str) {
            msg: [code(name) " cannot be clobbered"]
            , help: ["a clobber is a register the block changes, or " code("memory") " or a flag register"
                     "\n" code("clobbers(x9, memory)") " adds to what is inferred from the body"
                     "\n" code("clobbers exact(...)") " replaces it"]
        };
        AsmUndeclaredVirtual("E144", name: &str) {
            msg: ["the virtual register " code(name) " is not declared"]
            , help: ["a virtual register is declared where the block binds values"
                     "\nfor an input: " code("ins(gp64 $a = %v)") "; for a result: " code("outs(gp64 $a : i64)")]
        };
        AsmNotPrefix("E145", prefix: &str) {
            msg: [code(prefix) " is not an instruction prefix of this architecture"]
        };
        AsmUnknownMnemonic("E146", written: &str, arch: &str) {
            msg: [code(written) " is not in the instruction table of " code(arch)]
            , help: ["a misspelling, or an assembler alias the table cannot see" "\nthe table lists encodings, not aliases"]
        };
        AsmOperandCount("E147", written: &str, wanted: &str, found: usize) {
            msg: [code(written) " takes " expected(wanted) " operand(s), found " found(found)]
            , help: ["an instruction has a fixed shape: the table lists each form"]
        };
        AsmOperandWrong("E148", position: usize, written: &str, wanted: &str) {
            msg: ["operand " val(position) " of " code(written) " should be " expected(wanted)]
            , help: ["each form of an instruction fixes the kind of every operand"]
        };
        CalleeRemoved("E149", callee: &str, triple: &str) {
            msg: ["the callee " ident(callee) " does not exist for the target " code(triple)]
            , help: ["it was removed because its " code("target") " attribute does not hold for this target"
                     "\n  1  give the caller the same " code("target") " attribute"
                     "\n  2  or call it from inside a " code("target.if") " that selects the same targets"]
        };
        QueryEmpty("E150") {
            msg: ["this target query asks nothing"]
            , help: ["list what the target must be: " code("{arch = \"aarch64\"}") "\nseveral properties must all hold: " code("{arch = \"aarch64\", os = \"linux\"}")]
        };
        QueryNotAValue("E151", key: &str) {
            msg: ["the value of " code(key) " must be a string, or a number for " code("pointer_width")]
            , help: ["write the value the property can have, or a list of them"]
        };
        QueryUnknownKey("E152", key: &str) {
            msg: [code(key) " is not a property of the target"]
            , help: ["a query names properties of the target" "\nsuch as arch, os, family, cpu, feature, pointer_width"]
        };
        QueryBadValue("E153", key: &str, value: &str) {
            msg: [code(value) " is not a value of the target property " code(key)]
            , help: ["each property has its own values" "\na value may be a list (any of them) or start with " code("!") " (not)"]
        };
        NoLowering("E161", op: &str, to: &str) {
            msg: [code(op) " is still here after lowering to " code(to)]
            , help: ["lowering turns an op into ops of " code(to) " and removes it"
                     "\nit survives when it sits outside the op it belongs to (a " code("scf.yield") " with no " code("scf.for") " around it)"
                     "\nor when its dialect has no lowering to " code(to)]
        };
        NotLoadable("E162", ty: &str) {
            msg: ["a pointer cannot lead to " code(ty)]
            , help: ["an address leads to a value that has a size" "\nnot a function type, and not a type that is unresolved"]
        };
        AliasInCall("E166", name: &str, callee: &str) {
            msg: [code(name) " is passed twice to " code(callee) ", once as an exclusive argument"]
            , help: ["a " code("{mut}") " or " code("{out}") " parameter is the only way to reach the value during the call"
                     "\npass it once, or pass a copy as the other argument"]
            , class: User
        };
        MixedOwnership("E170", name: &str) {
            msg: [code(name) " takes an owned value from one branch and a value that is not owned from another"]
            , help: ["every path into a block must give it an owned value, or none"]
            , class: User
        };
        BadOwnershipMode("E171", why: &str) {
            msg: ["ownership mode: " val(why)]
            , help: ["a parameter or result has one of " code("{own}") ", " code("{borrow}") ", " code("{mut}") ", " code("{out}") ", " code("{alias}")
                     "\nand only a " code("memref") ", a " code("ptr") " or a struct or union that holds one has one"]
        };
        FreeUnowned("E172", name: &str) {
            msg: [code("memref.dealloc") " frees " code(name) ", which is not owned"]
            , help: ["only the result of " code("memref.alloc") " or a parameter marked " code("{own}") " can be freed"
                     "\na borrowed value belongs to its owner, and a stack slot is freed with its frame"]
            , class: User
        };
        UseAfterMove("E163", name: &str, how: &str, fix: &str) {
            msg: [code(name) " is used after it was moved"]
            , help: ["the owner's lifetime of " code(name) " ended when " val(how)
                     "\n" val(fix)]
            , class: User
        };
        ConsumeBorrowed("E164", name: &str, mode: &str, action: &str, why: &str, fix: &str) {
            msg: [code(name) " is " code(mode) ", so it cannot " val(action)]
            , help: [val(why) "\n" val(fix)]
            , class: User
        };
        WriteThroughBorrow("E165", name: &str) {
            msg: [code(name) " is " code("{borrow}") ", which is read only, and this writes to it"]
            , help: ["a " code("{borrow}") " is lent for the call, and its owner may be reading it at the same time"
                     "\nmake the parameter " code("{mut}") " if this function writes to it"]
            , class: User
        };
        OutNotInitialized("E167", name: &str) {
            msg: [code(name) " is " code("{out}") " but a path returns without writing it"]
            , help: ["an " code("{out}") " slot is uninitialized from the start of the function until its first write; this path returns first, and the caller would read garbage"
                     "\nwrite it (" code("memref.store") ", " code("memref.copy") " or a call that takes it as " code("{out}") ") before every return"]
            , class: User
        };
        ReadUninitialized("E168", name: &str) {
            msg: [code(name) " is " code("{out}") " and is read before it is written"]
            , help: ["an " code("{out}") " slot is uninitialized until its first write, and this read comes before it"
                     "\nwrite it first"]
            , class: User
        };
        OwnershipLeak("E169", name: &str) {
            msg: [code(name) " is owned and a path ends without consuming it"]
            , help: ["the owner's lifetime ends at this return, and nothing freed " code(name) ": it is leaked"
                     "\nfree it with " code("memref.dealloc") " (or the function that releases a resource), pass it to an " code("{own}") " parameter, or return it as " code("{own}")]
            , class: User
        };
        StackEscapes("E173", name: &str, action: &str) {
            msg: [code(name) " is a stack slot and cannot " val(action)]
            , help: ["stack memory (a " code("memref.alloca") ") lives only until this function returns, and doing that would let it outlive its frame"
                     "\nlend it with " code("{borrow}") ", " code("{mut}") " or " code("{out}") ", or allocate with " code("memref.alloc") " to give it away"]
            , class: User
        };
        PureFunctionEffect("E174", func: &str, op: &str) {
            msg: ["the " code("pure") " function " code(func) " does something with an effect: " code(op)]
            , help: ["a " code("pure") " function writes nothing but its own local buffers, calls only " code("pure") " functions and has no other effect"
                     "\nit may read what it is given, but not change it"]
        };
        NoUnwindBroken("E364", func: &str, op: &str) {
            msg: ["the " code("no_unwind") " function " code(func) " may trap or unwind: " code(op)]
            , help: ["a " code("no_unwind") " function has no " code("assert") ", no division, and calls only functions that are " code("no_unwind") " too"
                     "\nremove it, or drop the tag"]
            , class: User
        };
        NoAllocBroken("E365", func: &str, op: &str) {
            msg: ["the " code("no_alloc") " function " code(func) " may allocate: " code(op)]
            , help: ["a " code("no_alloc") " function allocates nothing itself and calls only functions that are " code("no_alloc") " too"
                     "\nan " code("@import") " function with no body counts as allocating unless it is tagged " code("no_alloc")]
            , class: User
        };
        ContextNotThreadSafe("E366", field: &str, why: &str) {
            msg: ["this call starts a thread or a task with the context, and the context's " code(field) " " val(why)]
            , help: ["give the thread an allocator that is safe to share, such as the heap, or assign the context back before this call"
                     "\nan allocator that is safe says so with " code("extend T: Send {}") " and " code("extend T: Sync {}")
                     "\nwhen you know it is, say so: " code("unsafe { a.assumeShareable() }")]
            , class: User
        };
        UserDataMissing("E368") {
            msg: [code("context.user.require") " asks for a value that not every path here has put in the chain"]
            , help: ["add it before this call with " code("context.user = prev.with(..)")
                     "\nwhen it may be absent, ask with " code("find") " and handle " code(".none")]
            , class: User
        };
        TaskInvalidates("E369", why: &str) {
            msg: ["this resets or rewinds an allocator " val(why)]
            , help: ["a task may only reset what it made; whoever shares an allocator with tasks resets it after " code("async.scope") " returns"
                     "\ngive the task an allocator of its own"]
            , class: User
        };
        TaskResultInScratch("E370") {
            msg: ["what this task or thread returns may point into its scratch memory, which ends with it"]
            , help: ["make the result with " code("context.allocator") ", or keep the scratch work inside " code("tempScope")]
            , class: User
        };
        ClosureEscapes("E372", root: &str) {
            msg: ["this closure borrows " code(root) " and outlives it"]
            , help: ["write " code("move { .. }") " or " code("{ [move x] .. }") " so the closure takes what it uses"]
            , class: User
        };
        KeptGlobally("E389", root: &str) {
            msg: ["what this borrows from " code(root) " is kept in a global, which outlives it"]
            , help: ["give it a value of its own: a " code("move { .. }") " closure, or a " code(".clone()")]
            , class: User
        };
        UnprovenAssert("E386") {
            msg: ["cannot show that this " code("assert") " always holds"]
            , help: ["it is still checked as the program runs"
                     "\nstate what it rests on, with a " code("pre") " or an earlier check, or set " code("unproven") " to " code("ignore")]
            , class: User
        };
        KeptAssert("E390", why: &str) {
            msg: ["cannot prove this " code("assert") ", so it stays"]
            , help: [val(why) "\n" "it is checked as the program runs, and relied on only where safety checks are on"
                     "\nstate what it rests on with " code("pre") ", or make this an error with " code("--unproven error")]
            , class: User
        };
        KernelRejected("E373", why: &str) {
            msg: ["Metal cannot take this kernel, so it will not run on the GPU: " val(why)]
            , help: ["it runs on the CPU instead, many times slower, and a " code("device(\"apple\")") " launch fails"
                     "\nchange what the message names, or write " code("device(\"cpu\")") " if the CPU is what you want"]
            , class: User
        };
        RegionStillOpen("E371") {
            msg: ["this takes from or resets an allocator while a child region of it is open"]
            , help: ["the region's end rewinds the allocator, losing what was taken meanwhile"
                     "\ndo it after the region's last use, make room before opening it, or give the region memory of its own with " code("Arena.new()")]
            , class: User
        };
        PostNamesMoved("E367", name: &str) {
            msg: [code("post") " cannot name " code(name) ": it is moved into this function"]
            , help: ["a " code("post") " condition is checked after the body, which may have given the value away"
                     "\ntake it as " code("in") " or " code("inout") ", or say this of " code("result") " or in a " code("pre") " clause"]
            , class: User
        };
        InvariantFieldWrite("E375", field: &str, ty: &str) {
            msg: [code(field) " cannot be written here: an " code("@invariant") " of " code(ty) " names it"]
            , help: ["only the package that declares the type writes such a field, as it is the one that keeps the invariant"
                     "\nadd a method to the type that makes the change, and call it"]
            , class: User
        };
        Unproved("E379", what: &str, why: &str) {
            msg: ["cannot prove " val(what)]
            , help: [val(why) "\n" "state what makes it true with " code("pre") ", or change the code"]
            , class: User
        };
        CannotVerify("E380", what: &str) {
            msg: ["a proof cannot follow " val(what) " yet"]
            , help: ["straight-line code and branches over integers and " code("bool") " are what is proved so far"]
            , class: User
        };
        ContradictoryPre("E381") {
            msg: ["no value satisfies this function's " code("pre") " clauses, which would prove anything"]
            , class: User
        };
        SolverFailed("E382", why: &str) {
            msg: ["the solver could not read a question of the verifier's: " val(why)]
            , help: ["this is a bug in the compiler; " code("--verify=off") " builds without proofs"]
            , class: User
        };
        GlobalAliased("E378", name: &str) {
            msg: ["the global " code(name) " is passed by reference to a function that also uses it by name"]
            , help: ["pass a local copy and store it back, or have the function reach " code(name) " only through the parameter"]
            , class: User
        };
        BadMeasure("E384", ty: &str) {
            msg: [code("decreases") " and " code("increases") " take an unsigned integer, not " code(ty)]
            , help: ["give it one that moves one way on every recursive call or loop, such as an unsigned counter"]
            , class: User
        };
        OldValue("E376", why: &str) {
            msg: [code("old(..)") " " val(why)]
            , help: ["write " code("old(x)") " in a " code("post") ", of a number or a struct of numbers, to compare with what it was on entry"]
            , class: User
        };
        OverwriteOwned("E175", name: &str, field: &str) {
            msg: ["the field " code(field) " of " code(name) " owns a buffer, and this overwrites it"]
            , help: ["nothing freed or moved the buffer in " code(field) ", so replacing it leaks it"
                     "\nmove it out first with " code("struct.extract {own}") " and free it or pass it on, then insert the new value"]
            , class: User
        };
        LoanConflict("E176", name: &str, holder: &str, loan: &str, access: &str) {
            msg: [code(name) " is " val(access) " while " code(holder) " still holds " val(loan) " loan of it"]
            , help: [code(holder) " borrowed from " code(name) " and is used again after this, so the loan has not ended"
                     "\nfinish with " code(holder) " first, or borrow again after this"]
            , class: User
        };
        ReturnsLocalView("E177", name: &str, root: &str, why: &str) {
            msg: [code(name) " is a view of " code(root) " and cannot be returned: " val(why)]
            , help: ["a returned view outlives this function, so it can only view memory the caller lent: a " code("{borrow}") " or " code("{mut}") " parameter"
                     "\nreturn " code(root) " itself as an " code("{own}") " result, or copy what is needed into a new buffer"]
            , class: User
        };
        ReturnsOtherView("E178", name: &str, root: &str, from: &str) {
            msg: [code(name) " is a view of " code(root) ", but the result says it comes from " val(from)]
            , help: ["a result written " code("from = [i]") " is a view of those parameters only, and callers rely on it: they keep only those lent while the result is used"
                     "\nreturn a view of one of them, or list " code(root) "'s parameter in " code("from")]
            , class: User
        };
        EmptySlot("E179", name: &str, place: &str, state: &str) {
            msg: [code(name) " " val(state) " in " val(place) ", so there is nothing to load"]
            , help: ["on " val("some") " path to this load nothing was stored there, or the buffer was moved out with " code("memref.load {own}")
                     "\nstore a buffer on every path first, or load it before it is moved out"]
            , class: User
        };
        SlotStillOwns("E180", name: &str, place: &str, how: &str) {
            msg: [code(name) " is " val(how) " while " val(place) " still owns a buffer"]
            , help: ["a buffer stored in memory is owned by that memory, and nothing frees it once the memory is gone"
                     "\nmove it out first with " code("memref.load {own}") " and free it or pass it on, or leak it on purpose"]
            , class: User
        };
        ViewOutlives("E181", name: &str, root: &str, container: &str) {
            msg: [code(name) " is a view of " code(root) ", which this function owns, and it is stored in " code(container) ", which outlives it"]
            , help: ["the view would be left pointing at memory that is freed or gone when this function returns"
                     "\nstore a view only of memory the caller lent, or move the buffer itself in"]
            , class: User
        };
        AliasInAggregate("E182", name: &str, op: &str) {
            msg: [code(name) " is put into one " code(op) " twice, and one of them can change it"]
            , help: ["moving a buffer in, or lending it " code("mut") ", leaves no other way to reach it while the struct is built"
                     "\nput it in once, or lend it read only (" code("borrow") ") both times"]
            , class: User
        };
        RegionMismatch("E183", name: &str, regions: &str) {
            msg: [code(name) " holds views of memory other than what this call passes as " val(regions)]
            , help: ["the callee takes " code(name) " to be views of the argument it names as " val(regions) ", and works on them as such"
                     "\npass the memory " code(name) " views as that argument, or build " code(name) " from the memory that is passed"]
            , class: User
        };
        CannotBufferize("E184", op: &str, why: &str) {
            msg: [code(op) " cannot be bufferized: " val(why)]
            , help: ["a tensor becomes a " code("memref") " only through the " code("tensor") " ops, calls, returns, branches and loop-carried values"
                     "\nlower the op on tensors first, or write it on a " code("memref")]
            , class: User
        };
        BadAlignment("E186", op: &str, why: &str) {
            msg: [code(op) " has an unusable " code("align") ": " val(why)]
            , help: ["" code("align") " is the number of bytes the address is a multiple of: a power of two, 1 when the access may be at any address"
                     "\nleave it out for the alignment of the type, and give an atomic access no less than that"]
            , class: User
        };
        MlirAttrsFailed("E189", op: &str, why: &str) {
            msg: [code(op) " cannot be given the attributes MLIR wants: " val(why)]
            , help: ["the dialect of the op says what MLIR wants on it (" code("mlir_op_attrs") "), and this is what it could not make of the attributes written"]
            , class: User
        };
        MlirFallback("E190", op: &str, lowered: &str) {
            msg: [code(op) " has no MLIR form and is lowered to " code(lowered) " first"]
            , help: ["the lowering the VM gets is used, and what it makes may be less than MLIR could optimize"
                     "\nwrite the op in terms MLIR has, or give its dialect a " code("lower_to_mlir")]
            , class: User
        };
        MlirConvertFailed("E191", op: &str, why: &str) {
            msg: [code(op) " cannot be converted for MLIR: " val(why)]
            , help: ["the dialect of the op converts it (" code("mlir_convert") ") into ops MLIR has, and could not for this one"]
            , class: User
        };
        NoVectorSplit("E201", op: &str, lanes: u64, why: &str) {
            msg: ["a vector of " val(lanes) " lanes at " code(op) " cannot be split for the device: " val(why)]
            , help: ["a kernel's vectors are cut into pieces the device has, and only lane-wise ops, " code("vector.splat") ", " code("vector.reduction") ", constant-position element ops and " code("llvm.load") " and " code("llvm.store") " can be"
                     "\nwrite the op on pieces of the width the device has, or keep the vector out of the kernel"]
            , class: User
        };
        BadVectorOp("E202", op: &str, why: &str) {
            msg: [code(op) ": " val(why)]
            , help: ["the shapes and attributes of the op have to fit, as " code("vector") " ops in MLIR require"]
            , class: User
        };
        TosaCustomOperator("E240", name: &str, domain: &str) {
            msg: [code("tosa.custom") " names the operator " val(name) " of the domain " val(domain) ", which has no definition here"]
            , help: ["a custom operator is an operation that a hardware backend adds to TOSA, and it is not portable: it has no meaning but the backend's"
                     "\nwrite the operation with the ops of " code("tosa") " (or " code("linalg") "), or lower the op with the backend that defines it before this pass"]
            , class: User
        };
        TargetOnlyOp("E203", op: &str, dialect: &str, needs: &str, target: &str) {
            msg: [code(op) " is an instruction of " code(dialect) " (" val(needs) "), but the target is " val(target)]
            , help: ["put it where only that target runs it: " code("target.if {key = \"value\"} { … }") " or " code("attributes {target = {key = \"value\"}}") " on the function"
                     "\nan op of a target's dialect is not emulated: it runs on that target, or not at all"]
            , class: User
        };
        BadGpuDim("E199", op: &str, found: &str) {
            msg: [code(op) " needs " code("{dim = \"x\"}") ", " code("\"y\"") " or " code("\"z\"") ", found " val(found)]
            , help: ["the dimension of the grid or the block the op asks about: " code("x") ", " code("y") " or " code("z")]
            , class: User
        };
        BadGpuWord("E200", op: &str, key: &str, allowed: &str, found: &str) {
            msg: [code(op) " needs " code(key) " to be one of " val(allowed) ", found " val(found)]
            , help: ["write it as an attribute: " code("{key = \"…\"}")]
            , class: User
        };
        AsmValueNotRegister("E198", what: &str, ty: &str, hint: &str) {
            msg: ["the " val(what) " of this assembly is " code(ty) ", which does not fit a register"]
            , help: ["a register holds an integer, a float, a pointer or a vector" "\n" val(hint)]
        };
        ParallelWritesOnePlace("E196", op: &str) {
            msg: ["every iteration of this parallel loop writes the same place with " code(op)]
            , help: ["the iterations run at the same time, so the writes race\nindex the address by an induction variable of the loop, combine the values with " code("scf.reduce") " or write with an atomic (" code("llvm.atomicrmw") "); a store that is fine as it is (the same value from every iteration) is marked " code("{unchecked}")]
            , class: User
        };
        ParallelWritesOverlap("E197", op: &str, why: &str) {
            msg: ["parallel loop: " code(op) " " val(why)]
            , help: ["the iterations run at the same time, so those writes race\ngive each iteration cells of its own (an index that uses every induction variable of the loop, once), or mark a store that is fine as it is " code("{unchecked}")]
            , class: User
        };
        UnknownPanicStrategy("E195", found: &str) {
            msg: ["unknown panic strategy " val(found)]
            , help: ["a function's " code("panic") " attribute is " code("\"abort\"") ": a panic ends the call, and nothing runs on the way out (what it allocated is reported as left by the stop)\nunwinding, and " code("cf.defer") " blocks that run on a panic, are not built yet"]
        };
        NakedFunctionBody("E204", why: &str) {
            msg: ["invalid " code("cc = \"naked\"") " function: " val(why)]
            , help: [code("cc = \"naked\"") " omits the function prologue and epilogue, so it only applies to a function definition with a body"]
        };
        BadFormatString("E194", why: &str) {
            msg: ["format string: " val(why)]
            , help: ["a value is " code("{%x}") " (or " code("{%x:u}") ", " code("{%x:x}") ", " code("{%x:b}") ", " code("{%x:o}") ", " code("{%x:e}") "), a string " code("{(%ptr, %len):str}") ", a part of the source " code("{name:src}") "\na brace in the text is written twice"]
        };
        DuplicateCapture("E193", name: &str, table: &str) {
            msg: ["capture " ident(name) " is named twice in " ident(table)]
            , help: ["the first one is used; give the parts of an expression different names"]
        };
        MlirNote("E192", op: &str, note: &str) {
            msg: [code(op) ": " val(note)]
            , help: ["this does not stop the conversion for MLIR; it is what the dialect noticed on the way"]
            , class: User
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
        GenOpNotInBound("E241", op: &str, param: &str, bound: &str, operation: &str) {
            msg: [code(op) " needs " ident(operation) " of " code(param) ", which its bound " code(bound) " does not give"]
            , help: ["a generic body may use only what its parameter's bound lists: add " ident(operation) " to the bound, or bound "
                     code(param) " by a trait that has it (`integer` gives every operation, `float` all but the bit ones)"]
            , class: User
        };
        GenUnknownOperation("E242", name: &str) {
            msg: [code(name) " is no operation a " code("gen.trait") " can list"]
            , help: ["the operations are add, sub, mul, div, rem, neg, and, or, xor, shl, shr, eq, ord, zero, one, cast"]
            , class: User
        };
        ConcreteOpOnParam("E244", op: &str, param: &str, instead: &str) {
            msg: [code(op) " works on concrete types, and " code(param) " is a type parameter"]
            , help: ["a generic body says what it does to a parameter with " code("gen") " ops, which become the concrete op for each instance: "
                     "use " code(instead)]
            , class: User
        };
        BadGenericParam("E245", written: &str) {
            msg: [code(written) " is not a parameter"]
            , help: ["a type parameter is " code("!gen.t<i>") " or " code("!gen.t<i: trait>") ", a value parameter " code("#gen.v<i>") " or " code("#gen.v<i: i32>")
                     "\n" code("i") " is its position among the parameters of the symbol it is written in"]
            , class: User
        };
        ParamBoundsDiffer("E246", index: &str, first: &str, second: &str) {
            msg: ["parameter " code(index) " is written as both " code(first) " and " code(second)]
            , help: ["a parameter has one bound, written on every use of its position"
                     "\nname it once with an alias, and write the alias everywhere: " code("!T = !gen.t<0: number>")]
            , class: User
        };
        StatementNotEnded("E247") {
            msg: ["the statement goes on after its end"]
            , help: ["a statement ends at a line end or a " code(";") ": put what follows on its own line, or join the two with an operator"]
            , class: User
        };
        NonAssociative("E248", op: &str, group: &str) {
            msg: [code(op) " can't follow another " val(group) " operator"]
            , help: [val(group) " operators don't chain: write " code("a < b && b < c") ", or parenthesize to say which comes first"]
            , class: User
        };
        NoSuchFixity("E249", op: &str, fixity: &str, written: &str) {
            msg: [code(op) " has no " val(fixity) " form"]
            , help: ["the spaces around an operator decide its form: write " code(written)]
            , class: User
        };
        DuplicateOperator("E374", op: &str) {
            msg: [code(op) " is already declared with this fixity"]
            , help: ["an operator has one declaration for each fixity; remove this one, or pick another token"]
            , class: User
        };
        UnknownOperator("E250", op: &str) {
            msg: [code(op) " is not a declared operator"]
            , help: ["an operator is declared with " code("@operator") " before it is used; check the spelling, or split the run with a space"]
            , class: User
        };
        UnclosedPlaceholder("E251") {
            msg: ["this " code("{") " starts a value in the string that never ends"]
            , help: ["write " code("{{") " for a literal " code("{") " in an " code("f\"...\"") " string, or close the value with " code("}") " on the same line"]
            , class: User
        };
        MixedTupleNames("E252") {
            msg: ["a tuple's elements are all named or none"]
            , help: ["name every element (" code("(x = 1, y = 2)") ") or none (" code("(1, 2)") ")"]
            , class: User
        };
        UnknownSyntaxModule("E254", path: &str) {
            msg: ["no module " code(path) " to import syntax from"]
            , help: [code("use.syntax") " names a module: " code(".name") " in this package, or " code("package.name")]
            , class: User
        };
        DuplicateName("E255", name: &str) {
            msg: [code(name) " is declared twice in this module"]
            , help: ["only functions share a name (an overload set): rename one of them"]
            , class: User
        };
        UnknownModule("E256", path: &str) {
            msg: ["no module " code(path) " to import"]
            , help: [code("use") " names a module: " code(".name") " in this package, or " code("package.name")
                     "\n" code("use package") " alone names the package's entry module, " code("module.dk")]
            , class: User
        };
        UnknownImport("E257", name: &str, module: &str) {
            msg: ["module " code(module) " has no name " code(name) " to import"]
            , help: ["an import names something the module declares or re-exports with " code("use.export")]
            , class: User
        };
        PrivateImport("E258", name: &str, module: &str, to: &str) {
            msg: [code(name) " in module " code(module) " is private to its " val(to)]
            , help: [code("@private") " keeps a name in its package, " code("@private(file)") " in its file: drop it to make the name public"]
            , class: User
        };
        UnknownName("E259", name: &str) {
            msg: ["no " code(name) " here"]
            , help: ["a name is a local declared before it, a parameter, a declaration of this module, or imported with " code("use")]
            , class: User
        };
        NotAType("E260") {
            msg: ["a type is expected here"]
            , help: ["a type is a struct, enum or union, a type alias, or a type function applied to its arguments (" code("SInt(32)") ")"]
            , class: User
        };
        NeedsVm("E261") {
            msg: ["this can't be computed at compile time"]
            , help: ["compile-time evaluation runs on the DIL VM and requires all referenced values and types to be known at compile time"]
            , class: User
        };
        UnknownBuilder("E262", path: &str) {
            msg: [code(path) " is no builder the compiler has"]
            , help: ["the builders are " code("builtin.integer.make") ", " code("builtin.index.make") ", " code("builtin.mask.make") " and " code("builtin.float.make")]
            , class: User
        };
        BadArguments("E263", what: &str) {
            msg: ["the call expects " val(what)]
            , class: User
        };
        DependsOnItself("E264", name: &str) {
            msg: [code(name) " depends on itself"]
            , help: ["a constant's value, or a type's header, can't need itself to be computed: break the cycle"]
            , class: User
        };
        AmbiguousName("E265", name: &str) {
            msg: [code(name) " is declared by more than one imported module"]
            , help: ["name the one you mean through its module (" code("c :: use m") ", then " code("c.name") "), or import it by name"]
            , class: User
        };
        NotCompileTime("E266", name: &str) {
            msg: [code(name) " isn't known at compile time"]
            , help: ["a header's values are computed when the program is built: a variable's value isn't one of them"]
            , class: User
        };
        TooDeep("E267") {
            msg: ["the compile-time calls nest too deep"]
            , help: ["a type function that calls itself needs a case that stops it"]
            , class: User
        };
        NoSize("E268", name: &str, why: &str) {
            msg: [code(name) " has no size at run time: " val(why)]
            , class: User
        };
        ContainsItself("E269", name: &str) {
            msg: [code(name) " contains itself by value"]
            , help: ["a value can't hold a whole copy of its own type: hold it behind a pointer"]
            , class: User
        };
        ValueTypeMismatch("E270", expected: &str, found: &str) {
            msg: ["expected " expected(expected) ", found " found(found)]
            , class: User
        };
        NotCallable("E271", name: &str) {
            msg: [code(name) " can't be called"]
            , help: ["a call names a function"]
            , class: User
        };
        NotCheckedYet("E272", what: &str) {
            msg: [val(what) " isn't checked yet"]
            , help: ["the checker grows phase by phase: this comes with operators, overloads, iteration or generics"]
            , class: User
        };
        LiteralDoesntFit("E273", value: &str, ty: &str) {
            msg: [code(value) " doesn't fit in " code(ty)]
            , class: User
        };
        NoDefaultType("E274", path: &str) {
            msg: ["a literal here has no type to take"]
            , help: ["nothing says its type, and no library declares a default: " code("@compiler(") code(path) code(")")
                     " on a type alias in a trusted package does (" code("IntLiteralType :: i32") ")"]
            , class: User
        };
        NotAValue("E275", name: &str) {
            msg: [code(name) " is not a value"]
            , help: ["a type, a module or a function names no value here: call the function, or use a value"]
            , class: User
        };
        NoOverload("E276", what: &str, args: &str) {
            msg: ["no " val(what) " takes " val(args)]
            , class: User
        };
        AmbiguousOverload("E277", what: &str) {
            msg: ["more than one " val(what) " fits these arguments"]
            , help: ["make one overload's parameters or " code("where") " narrower, or give an argument its type"]
            , class: User
        };
        MemberNeedsType("E278", what: &str) {
            msg: [code(what) " has no type to belong to"]
            , help: ["it takes the type it is given: give the value a type, or name it (" code("Color.red") ", " code("P { x = 1 }") ")"]
            , class: User
        };
        MissingField("E279", name: &str, ty: &str) {
            msg: ["this " code(ty) " leaves out the field " code(name)]
            , class: User
        };
        NoSuchField("E280", name: &str, ty: &str) {
            msg: [code(ty) " has no field " code(name)]
            , class: User
        };
        NotAssignable("E281", what: &str) {
            msg: [code(what) " can't be assigned"]
            , help: ["a local, a global, an " code("inout") " or " code("out") " parameter, or a field of one of them can be"]
            , class: User
        };
        NoVariant("E282", name: &str, ty: &str) {
            msg: [code(ty) " has no variant " code(name)]
            , class: User
        };
        StructBaseNotLast("E283") {
            msg: [code("..base") " comes last in a struct literal"]
            , help: ["the fields written before it replace the base's: move this field before it"]
            , class: User
        };
        NotExhaustive("E284", missing: &str) {
            msg: ["the " code("match") " leaves out " val(missing)]
            , class: User
        };
        PatternMismatch("E285", ty: &str) {
            msg: ["this pattern can't match a value of " code(ty)]
            , class: User
        };
        PayloadCount("E286", variant: &str, expected: usize, found: usize) {
            msg: [code(variant) " holds " expected(expected) " value(s), not " found(found)]
            , class: User
        };
        ClosureNeedsTypes("E287") {
            msg: ["this closure's parameters have no types"]
            , class: User
        };
        NotIterable("E288", ty: &str) {
            msg: [code(ty) " doesn't iterate"]
            , class: User
        };
        OutsideLoop("E289", what: &str) {
            msg: [code(what) " is outside a loop"]
            , class: User
        };
        UnknownLabel("E290", name: &str) {
            msg: ["no label " code(name) " here"]
            , class: User
        };
        ContinueBlock("E291", name: &str) {
            msg: [code(name) " labels a block: " code("continue") " needs a loop"]
            , class: User
        };
        BreakValues("E292") {
            msg: ["some " code("break") "s of this loop give a value and some don't"]
            , class: User
        };
        IsBindingHere("E293", name: &str, where_: &str) {
            msg: [code(name) " is bound only " val(where_)]
            , class: User
        };
        NeedsUnsafe("E294", what: &str) {
            msg: [val(what) " needs an " code("unsafe") " block"]
            , class: User
        };
        NotAPointer("E295", ty: &str) {
            msg: [code(ty) " is no pointer"]
            , class: User
        };
        NotIndexable("E296", ty: &str) {
            msg: [code(ty) " can't be indexed"]
            , class: User
        };
        InterpIntoStr("E297") {
            msg: ["a " code("str") " can't hold a string with run-time values"]
            , class: User
        };
        ExportGeneric("E299", name: &str) {
            msg: [code(name) " is generic, so it can't be exported: each instance gets a symbol of its own"]
            , class: User
        };
        ExportName("E300") {
            msg: [code("@export") " takes the symbol's name as a string"]
            , class: User
        };
        ExportArguments("E315", what: &str) {
            msg: [code("@export") " requires " val(what)]
            , class: User
        };
        DetachedDocComment("E316") {
            msg: ["detached " code("///") " doc comment does not attach to any declaration"]
            , help: ["use " code("//") " for a plain comment, or remove the blank line / intervening comment to document the next item"]
            , class: User
        };
        MisplacedInnerDoc("E317") {
            msg: ["inner " code("//!") " doc comment must appear at the top of the file before declarations"]
            , help: ["move it above the first declaration, or use " code("///") " to document the following item"]
            , class: User
        };
        DuplicateReturnDoc("E318") {
            msg: ["return value is documented both inline before " code("->") " and in a " code("> [!RETURNS]") " callout"]
            , help: ["keep only one return description so they cannot contradict each other"]
            , class: User
        };
        InvalidDocAttr("E319", what: &str) {
            msg: [code("@doc") " " val(what)]
            , class: User
        };
        BrokenDocLink("E320", target: &str) {
            msg: ["unresolved intra-doc link " code(target)]
            , class: User
        };
        MissingSafetyDoc("E321", name: &str) {
            msg: ["public " code("@unsafe") " item " code(name) " is missing a " code("> [!SAFETY]") " callout"]
            , class: User
        };
        PinnedMove("E322", ty: &str) {
            msg: ["cannot move or copy " code("~Move") " type " code(ty)]
            , help: ["types marked " code("~Move") " (or containing a " code("~Move") " field) are tied to their memory address: pass them by reference (" code("in") " / " code("inout") ") or construct them in place"]
            , class: User
        };
        PinnedCopyConflict("E323", name: &str) {
            msg: [code(name) " cannot be " code("Copy") " because it is " code("~Move")]
            , help: ["types marked " code("~Move") " (or containing a " code("~Move") " field) are tied to their memory address and can never be copied; remove " code("Copy") " or " code("~Move")]
            , class: User
        };
        BadArgMode("E324", detail: &str) {
            msg: [val(detail)]
            , class: User
        };
        BadPositionalParam("E325", detail: &str) {
            msg: [val(detail)]
            , class: User
        };
        UnmatchedFormatClose("E326") {
            msg: ["unmatched " code("}") " in format string"]
            , help: ["write " code("}}") " for a literal " code("}") " in an " code("f\"...\"") " string"]
            , class: User
        };
        InvalidRawIdentifier("E327") {
            msg: ["invalid or unterminated raw identifier"]
            , help: ["wrap a single identifier name in backticks: " code("`if`") ", " code("`Info`")]
            , class: User
        };
        ClosureCaptureNotAllowed("E328", detail: &str) {
            msg: [val(detail)]
            , class: User
        };
        ClosureModeViolation("E329", detail: &str) {
            msg: [val(detail)]
            , class: User
        };
        ClosureEscape("E330", detail: &str) {
            msg: [val(detail)]
            , class: User
        };
        PrivateField("E331", detail: &str) {
            msg: [val(detail)]
            , class: User
        };
        TraitParamNeedsSome("E332", kind: &str, name: &str) {
            msg: [val(kind) " " code(name) " cannot be used directly as a parameter type"]
            , class: User
        };
        SomeNeedsBound("E333", ty: &str) {
            msg: [code("some") " requires a trait or type predicate, found " code(ty)]
            , help: ["remove " code("some") " to use the concrete type directly"]
            , class: User
        };
        IndexOutOfBounds("E334", index: &str, len: u64) {
            msg: ["index " code(index) " is out of bounds for length " expected(len)]
            , class: User
        };
        UnexpectedTraitMember("E335", detail: &str) {
            msg: [val(detail)]
            , class: User
        };
        DeferEscape("E336", what: &str) {
            msg: ["cannot " code(what) " out of a " code("defer")]
            , class: User
        };
        InvalidDropAttr("E337", detail: &str) {
            msg: [val(detail)]
            , class: User
        };
        UnconsumedLinear("E338", target: &str, ty: &str, reason: &str) {
            msg: ["linear value " ident(target) " of type " code(ty) " " val(reason) " without being explicitly consumed"]
            , class: User
        };
        LinearBranchMismatch("E339", target: &str, ty: &str) {
            msg: ["linear value " ident(target) " of type " code(ty) " is consumed on one branch but not another"]
            , class: User
        };
        DuplicateDeferredDrop("E340", target: &str) {
            msg: ["duplicate deferred drop for " ident(target) " in the same scope"]
            , class: User
        };
        InvalidCopyDecl("E341", detail: &str) {
            msg: [val(detail)]
            , class: User
        };
        EnumValueNeeded("E343", variant: &str) {
            msg: [code(variant) " needs a value: only an integer or a " code("str") " enum can leave it out"]
            , class: User
        };
        EnumValueTwice("E344", variant: &str, first: &str) {
            msg: [code(variant) " has the same value as " code(first)]
            , class: User
        };
        EnumValuePayload("E345", variant: &str) {
            msg: [code(variant) " holds a payload, which a variant of an enum backed by a value can't"]
            , class: User
        };
        EnumValueType("E346", variant: &str, ty: &str) {
            msg: [code(variant) " needs a constant of type " code(ty) " for its value"]
            , class: User
        };
        EnumOpenValue("E347", ty: &str) {
            msg: ["only an integer enum can be " code("@repr(open)") ", not one backed by " code(ty)]
            , class: User
        };
        MissingReturn("E349", ty: &str) {
            msg: ["this function can end without returning a " code(ty)]
            , class: User
        };
        NoFallback("E351", ty: &str) {
            msg: [code("??") " takes an " code("Option") " or a " code("Result") " on its left, not " code(ty)]
            , class: User
        };
        HandlerName("E352", why: &str) {
            msg: [code("|...|") " after " code("??") " names the error of a " code("Result") ": " val(why)]
            , class: User
        };
        InoutBinderOnPlace("E385") {
            msg: ["a write through this " code("inout") " binder would be lost: it binds a copy of the payload"]
            , class: User
        };
        TwoContexts("E354", name: &str) {
            msg: [code(name) " takes two " code("Ptr(Context)") " parameters, and a function has one context"]
            , class: User
        };
        ContextNotLast("E355", name: &str) {
            msg: ["the " code("Ptr(Context)") " parameter of " code(name) " is not its last"]
            , class: User
        };
        NotInCheck("E383") {
            msg: [code("isStripped()") " is asked outside a function marked as a check"]
            , help: ["mark the macro " code("@semantics(check(safety))")]
            , class: User
        };
        UnsafeIr("E377", name: &str) {
            msg: [code(name) " assumes something in its IR and is not " code("@unsafe")]
            , help: ["mark it " code("@unsafe") ": if what it assumes is false, the behaviour is undefined"]
            , class: User
        };
        NoContextHere("E356", name: &str) {
            msg: [code(name) " takes the context, and a C function has none to give it"]
            , class: User
        };
        GpuOnly("E362", name: &str) {
            msg: [code(name) " is a " code("fn.gpu") " function and can only be called inside a GPU context"]
            , class: User
        };
        GpuUnsupportedType("E363", ty: &str, reason: &str) {
            msg: [code(ty) " is not supported in GPU code (" val(reason) ")"]
            , class: User
        };
        NoContextYet("E357", what: &str) {
            msg: [val(what) " needs the context, and there is none here: assign " code("context") " first"]
            , class: User
        };
        ImportOption("E361", what: &str) {
            msg: [val(what)]
            , class: User
        };
        WhereFalse("E360", of: &str) {
            msg: ["the " val(of) " does not satisfy its " code("where") " constraint"]
            , class: User
        };
        TagError("E359", what: &str) {
            msg: [val(what)]
            , class: User
        };
        ErrorName("E353", why: &str) {
            msg: [code("$err") " is the error of a " code("Result") " on the right of " code("??") ": " val(why)]
            , class: User
        };
        IrSpread("E350", why: &str) {
            msg: [code("..") " in an " code("#ir") " takes a set of attributes: " val(why)]
            , class: User
        };
        IrAttribute("E348", name: &str) {
            msg: [code(name) " needs an integer, bool, float or str known while compiling"]
            , class: User
        };
        ExternBody("E301", name: &str) {
            msg: [code(name) " is " code("@import") ", so it has no body here: its body is in the library"]
            , class: User
        };
        ExternLibrary("E302", name: &str) {
            msg: [code(name) " is not a library"]
            , class: User
        };
        LinkBlock("E387", why: &str) {
            msg: [val(why)]
            , class: User
        };
        ExternArguments("E303", what: &str) {
            msg: [code("@import") " takes " val(what)]
            , class: User
        };
        LibraryName("E304") {
            msg: [code("@library") " takes the library's name as a string"]
            , class: User
        };
        OldHash("E306", old: &str, new: &str) {
            msg: [code(old) " is no longer part of the language: write " code(new)]
            , class: User
        };
        RunReadsLocal("E307", name: &str) {
            msg: [code(name) " only exists at run time, so code that runs while compiling can't read it"]
            , class: User
        };
        CtIfUnknown("E308") {
            msg: [code("#if") " needs a condition known while compiling"]
            , class: User
        };
        NotATrait("E309", name: &str) {
            msg: [code(name) " is not a trait"]
            , class: User
        };
        MissingMembers("E310", ty: &str, tr: &str, what: &str) {
            msg: [code(ty) " doesn't conform to " code(tr) ": " val(what)]
            , class: User
        };
        NotASuffix("E311", name: &str) {
            msg: [code(name) " is not a literal suffix"]
            , class: User
        };
        TraitCycle("E312", name: &str, other: &str) {
            msg: [code(name) " and " code(other) " refine each other"]
            , class: User
        };
        AmbiguousResult("E313", what: &str, results: &str) {
            msg: [val(what) " gives " val(results) " by the type it is expected to be, and nothing here says which"]
            , class: User
        };
        NotAPrefix("E314", name: &str) {
            msg: [code(name) " is not a string prefix"]
            , class: User
        };
        ComptimeFailed("E305", why: &str) {
            msg: ["this failed while running at compile time: " val(why)]
            , class: User
        };
        IsMatchesAll("E298", name: &str) {
            msg: [code(name) " matches everything: a new name in a test always binds"]
            , class: User
        };
        FormMismatch("E253", form: &str, expected: &str, found: &str) {
            msg: [code(form) " expects " expected(expected) " here, found " found(found)]
            , class: User
        };
        GenDropExplicit("E388", ty: &str) {
            msg: ["a " code(ty) " that has to be consumed by hand is dropped here"]
            , help: ["consume it on every path, or give the parameter a type that drops itself"]
            , class: User
        };
        GenNoMeaning("E243", op: &str, ty: &str) {
            msg: [code(op) " has no meaning for " code(ty)]
            , help: ["a " code("gen") " op means one op per kind of type: integers have every operation, floats all but the bit ones, and other types none"]
            , class: User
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
