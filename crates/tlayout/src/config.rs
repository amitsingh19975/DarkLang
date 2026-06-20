//! Engine-wide render configuration. Part of the measure cache key.

/// How non-line-break, non-tab control chars (C0/C1/DEL) are rendered.
///
/// Line-break controls (`\n \r \v \f` NEL/LS/PS) are mandatory breaks, not glyphs,
/// and `\t` is governed by `TextStyle::tab_size` — neither is controlled here.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub enum ControlPolicy {
    /// `^X` caret notation (width 2). Visible, no font dependency.
    #[default]
    Caret,
    /// Unicode Control Pictures (U+2400 block), width 1.
    Pictures,
    /// `<03>` hex notation (width 4).
    Hex,
    /// A single replacement glyph (width 1).
    Replace(char),
    /// Remove entirely (width 0). Opt-in — never the default (no silent drops).
    Strip,
}

/// Engine-wide render configuration.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct RenderConfig {
    pub control: ControlPolicy,
    // TODO: pinned unicode version; per-cluster width override hook (mode-2027 / terminal quirks).
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_control_policy_is_caret() {
        assert_eq!(RenderConfig::default().control, ControlPolicy::Caret);
    }
}
