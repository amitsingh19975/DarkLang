macro_rules! define_diagnostics {
    (
        $(
            $name:ident($code:expr, $fmt:expr $(, $arg:ident: $ty:ty)*)
        );* $(;)?
    ) => {
        $(
            pub struct $name;

            impl $name {
                pub const CODE: &'static str = $code;
                pub const FORMAT: &'static str = $fmt;

                pub fn message($($arg: $ty),*) -> String {
                    format!($fmt $(, $arg)*)
                }
            }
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
    }
}
