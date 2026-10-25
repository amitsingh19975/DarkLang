#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MatchRule {
    /// Exact match: "ctrl.ret" matchs exact op Ctrl::Ret
    Exact(&'static str),
    // Same as exact match but with multiple pattern
    Exacts(&'static [&'static str]),
    /// Prefix match: "arth." matches all ops that starts with "arith.*"
    Prefix(&'static str),
    // Same as prefix match but with multiple pattern
    Prefixes(&'static [&'static str]),
}

impl MatchRule {
    pub fn keys(&self) -> &[&'static str] {
        match self {
            Self::Exact(k) => std::slice::from_ref(k),
            Self::Prefix(k) => std::slice::from_ref(k),
            Self::Exacts(ks) => ks,
            Self::Prefixes(ks) => ks,
        }
    }

    pub fn is_prefix(&self) -> bool {
        matches!(self, Self::Prefix(_) | Self::Prefixes(_))
    }
}
