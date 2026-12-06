//! The operator table (frontend-syntax.md section 22). Until `@operator` declarations are read (they register into the
//! grammar like forms, a later phase), the table is the stdlib's `ops.dk` plus the compiler's own: ranges, `??`, postfix
//! `?`, the dereference `.*` and the prefix `&`.
//!
//! An operator token's payload is its spelling's interned id, so the table is keyed by that id: one integer-keyed lookup
//! per operator token gives its infix group and whether it is a prefix or a postfix operator.

use dark_lang_adt::map::FastMap;
use dark_lang_common::value_store::{IdentifierId, SharedValueStores};

/// Groups, tightest first after prefix and postfix (section 22). The binding power is derived from the order.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Group {
    Shift,
    Multiplication,
    Addition,
    Range,
    /// `??`: below ranges, above comparison (Swift's order).
    Coalescing,
    /// Not associative: `a < b < c` is an error.
    Comparison,
    LogicalAnd,
    LogicalOr,
    /// Right-associative: `a += b += c` groups to the right.
    Assignment,
}

impl Group {
    /// The precedence level on the shared Pratt driver: higher binds tighter.
    pub const fn level(self) -> u8 {
        match self {
            Group::Shift => 9,
            Group::Multiplication => 8,
            Group::Addition => 7,
            Group::Range => 6,
            Group::Coalescing => 5,
            Group::Comparison => 4,
            Group::LogicalAnd => 3,
            Group::LogicalOr => 2,
            Group::Assignment => 1,
        }
    }

    /// The operator as the driver sees it: right-associative, not associative, or left.
    pub fn infix<N>(self, tokens: u8) -> dark_lang_common::pratt::Infix<N> {
        use dark_lang_common::pratt::Infix;
        match self {
            Group::Assignment => Infix::right(self.level(), tokens),
            Group::Comparison | Group::Range => Infix::none(self.level(), tokens),
            _ => Infix::left(self.level(), tokens),
        }
    }
}

/// What one operator spelling is.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct OpInfo {
    pub infix: Option<Group>,
    pub prefix: bool,
    pub postfix: bool,
}

impl OpInfo {
    /// Declared in some fixity.
    pub fn is_declared(self) -> bool {
        self.infix.is_some() || self.prefix || self.postfix
    }
}

#[derive(Default)]
pub struct Operators {
    ops: FastMap<IdentifierId, OpInfo>,
}

impl Operators {
    /// The standard operators, interned in `stores` (the store every file of the session lexes into, so the ids are the
    /// ones its operator tokens carry).
    pub fn standard(stores: &SharedValueStores) -> Self {
        use Group::*;
        let mut o = Operators::default();
        let ids = stores.identifiers();
        for (t, g) in [
            ("<<", Shift),
            (">>", Shift),
            ("<<%", Shift),
            (">>%", Shift),
            ("*", Multiplication),
            ("/", Multiplication),
            ("%", Multiplication),
            ("&", Multiplication),
            ("*%", Multiplication),
            ("*|", Multiplication),
            (".&", Multiplication),
            ("+", Addition),
            ("-", Addition),
            ("|", Addition),
            ("^", Addition),
            ("+%", Addition),
            ("-%", Addition),
            ("+|", Addition),
            ("-|", Addition),
            (".|", Addition),
            (".^", Addition),
            ("..", Range),
            ("..=", Range),
            ("??", Coalescing),
            ("!", Coalescing),
            ("==", Comparison),
            ("!=", Comparison),
            ("<", Comparison),
            ("<=", Comparison),
            (">", Comparison),
            (">=", Comparison),
            (".==", Comparison),
            (".!=", Comparison),
            (".<", Comparison),
            (".<=", Comparison),
            (".>", Comparison),
            (".>=", Comparison),
            ("&&", LogicalAnd),
            ("||", LogicalOr),
            ("+=", Assignment),
            ("-=", Assignment),
            ("*=", Assignment),
            ("/=", Assignment),
            ("%=", Assignment),
            ("&=", Assignment),
            ("|=", Assignment),
            ("^=", Assignment),
            ("<<=", Assignment),
            (">>=", Assignment),
        ] {
            o.ops.entry(ids.intern(t)).or_default().infix = Some(g);
        }
        // no prefix `*`: the dereference is postfix `.*` (Zig's, section 27)
        for t in ["-", "!", "~", "&", "*", "?", "..", "..="] {
            o.ops.entry(ids.intern(t)).or_default().prefix = true;
        }
        for t in ["?", "!", "..", ".*"] {
            o.ops.entry(ids.intern(t)).or_default().postfix = true;
        }
        o
    }

    /// What the operator spelled by `id` is (nothing, for a spelling no declaration has).
    #[inline]
    pub fn get(&self, id: IdentifierId) -> OpInfo {
        self.ops.get(&id).copied().unwrap_or_default()
    }
}
