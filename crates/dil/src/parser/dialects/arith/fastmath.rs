//! The fast-math flags of a float op: `{fastmath = "reassoc,nnan"}` (or `"fast"`, every flag, or `"none"`), the names and the meaning of MLIR's `#arith.fastmath`.
//!
//! What each licenses: `reassoc` regroups a chain of one op (`(a + b) + c` is `a + (b + c)`) and folds the constants of it; `nnan` and `ninf` say no operand or
//! result is a NaN or an infinity; `nsz` that the sign of a zero does not matter; `arcp` a division as a product by the reciprocal; `contract` a product and a sum as one
//! fused op; `afn` approximate functions. A pass may use a flag only when the op it changes says it.

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct FastMath(u8);

const NAMES: [&str; 7] = ["reassoc", "nnan", "ninf", "nsz", "arcp", "contract", "afn"];

impl FastMath {
    pub const NONE: FastMath = FastMath(0);
    pub const REASSOC: u8 = 1;
    pub const NNAN: u8 = 2;
    pub const NINF: u8 = 4;
    pub const NSZ: u8 = 8;
    pub const ARCP: u8 = 16;
    pub const CONTRACT: u8 = 32;
    pub const AFN: u8 = 64;

    pub fn has(self, flag: u8) -> bool {
        self.0 & flag == flag
    }

    /// The flags of an op, from its attribute (none when it has none or it is not a list of flag names).
    pub fn of(module: &crate::parser::ir::module::Module, attr: Option<&crate::parser::ir::attr::AttrValue>) -> FastMath {
        use crate::parser::ir::attr::AttrValue;
        let text = match attr {
            Some(AttrValue::Str(s, _)) => module.get_string(*s),
            Some(AttrValue::Id(i, _)) => module.get_ident(*i),
            _ => return FastMath::NONE,
        };
        parse(text).unwrap_or(FastMath::NONE)
    }

    /// The names of the flags, separated by commas (`none` for no flag).
    pub fn names(self) -> String {
        if self.0 == 0 {
            return "none".to_owned();
        }
        let names: Vec<&str> = NAMES.iter().enumerate().filter(|(i, _)| self.0 >> i & 1 == 1).map(|(_, n)| *n).collect();
        names.join(",")
    }
}

/// `"reassoc,nsz"`, `"fast"` or `"none"`; a name that is not a flag is an error.
pub fn parse(text: &str) -> Result<FastMath, String> {
    let mut bits = 0u8;
    for word in text.split(',').map(str::trim).filter(|w| !w.is_empty()) {
        match word {
            "none" => {}
            "fast" => bits = (1 << NAMES.len()) - 1,
            _ => match NAMES.iter().position(|n| *n == word) {
                Some(i) => bits |= 1 << i,
                None => return Err(format!("`{word}` is not a fast-math flag (reassoc, nnan, ninf, nsz, arcp, contract, afn, fast, none)")),
            },
        }
    }
    Ok(FastMath(bits))
}

/// The flags an op has become MLIR's attribute (an op of `arith` or `math`); true when it had any.
pub(crate) fn to_mlir(module: &crate::parser::ir::module::Module, attrs: &mut crate::parser::ir::mlir::MlirAttrs) -> Result<bool, String> {
    use crate::parser::ir::mlir::MlirAttr;
    let Some(flags) = attrs.get("fastmath").map(|f| f.as_str(module).map(str::to_owned)) else {
        return Ok(false);
    };
    let flags = flags.ok_or("the fast-math flags are not a name")?;
    attrs.set("fastmath", MlirAttr::FastMath(parse(&flags)?.names()));
    Ok(true)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn flags_read_and_write() {
        assert_eq!(parse("reassoc, nsz").unwrap().names(), "reassoc,nsz");
        assert_eq!(parse("fast").unwrap().names(), "reassoc,nnan,ninf,nsz,arcp,contract,afn");
        assert_eq!(parse("none").unwrap(), FastMath::NONE);
        assert!(parse("reasoc").is_err());
    }
}
