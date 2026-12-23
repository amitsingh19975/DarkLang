//! The operator table (frontend-syntax.md section 22): the stdlib's `ops.dk` plus the compiler's own (ranges, `??`,
//! postfix `?`, the dereference `.*` and the prefix `&`). Any other token is declared by an `@operator` declaration,
//! which the parser reads as it passes it ([`declaration`]): it is in force below, to the end of its block, and in the
//! files that import its module's syntax.
//!
//! An operator token's payload is its spelling's interned id, so the table is keyed by that id: one integer-keyed lookup
//! per operator token gives its infix group and whether it is a prefix or a postfix operator.

use dark_lang_adt::map::FastMap;
use dark_lang_common::lexer::token_buffer::TokenIndex;
use dark_lang_common::value_store::{IdentifierId, SharedValueStores};

use super::Tok;
use super::lex::Tokens;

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
    /// The group `@operator(.infix, group = .name)` names.
    pub fn named(name: &str) -> Option<Group> {
        use Group::*;
        Some(match name {
            "shift" => Shift,
            "multiplication" => Multiplication,
            "addition" => Addition,
            "range" => Range,
            "coalescing" => Coalescing,
            "comparison" => Comparison,
            "logicalAnd" => LogicalAnd,
            "logicalOr" => LogicalOr,
            "assignment" => Assignment,
            _ => return None,
        })
    }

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
    /// Both sets of fixities; a fixity `self` has keeps its group.
    pub fn or(self, other: OpInfo) -> OpInfo {
        OpInfo { infix: self.infix.or(other.infix), prefix: self.prefix || other.prefix, postfix: self.postfix || other.postfix }
    }

    /// Whether some fixity is in both.
    pub fn overlaps(self, other: OpInfo) -> bool {
        (self.infix.is_some() && other.infix.is_some()) || (self.prefix && other.prefix) || (self.postfix && other.postfix)
    }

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

/// The operator declared at token `at`: `<+> :: @operator(.infix, group = .addition)`. `None` for any other tokens, and
/// for a declaration that names no fixity the parser reads (`.subscript`, whose brackets are built in).
pub fn declaration(t: &Tokens, at: usize) -> Option<(IdentifierId, OpInfo)> {
    let kind = |i: usize| (i < t.size()).then(|| t.get_kind(TokenIndex::new(i as i32)));
    if kind(at) != Some(Tok::Operator) || kind(at + 1) != Some(Tok::ColonColon) || kind(at + 2) != Some(Tok::At) {
        return None;
    }
    let is = |i: usize, text: &str| i < t.size() && t.get_token_text(TokenIndex::new(i as i32)) == text;
    if !is(at + 3, "operator") || kind(at + 4) != Some(Tok::LParen) || !is(at + 5, ".") {
        return None;
    }
    let mut info = OpInfo::default();
    if is(at + 6, "prefix") {
        info.prefix = true;
    } else if is(at + 6, "postfix") {
        info.postfix = true;
    } else if is(at + 6, "infix") {
        // `group = .name`, before the closing parenthesis
        let group = (at + 7..t.size())
            .take_while(|&i| kind(i) != Some(Tok::RParen))
            .find(|&i| is(i, "group") && is(i + 2, "."))?;
        let name = t.get_token_text(TokenIndex::new(group as i32 + 3));
        info.infix = Some(Group::named(&name)?);
    } else {
        return None;
    }
    Some((t.get_identifier(TokenIndex::new(at as i32)), info))
}
