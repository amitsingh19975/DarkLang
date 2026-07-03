#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum CharacterSet {
    #[default]
    Unicode,
    Ascii,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum DiffStyle {
    /// Inline short insertions; full rows for larger edits.
    #[default]
    Auto,
    /// Always render removed and added rows.
    Full,
    /// Render diff prefixes without background fills.
    Compact,
}

/// Terminal background brightness, which flips diff tints (dark vs light).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ColorScheme {
    /// Detect from the environment (`COLORFGBG`), falling back to dark.
    #[default]
    Auto,
    Dark,
    Light,
}

/// How a diagnostic's label body is laid out over the source.
///
/// See `crates/diagnostics/docs/adaptive-layout.md` for the full spec.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Layout {
    /// Pick per diagnostic from its shape: inline markers when labels don't
    /// cross, the numbered figure when they do. The default.
    #[default]
    Adaptive,
    /// Always the classic inline markers + routed connectors.
    Classic,
    /// Always the numbered badges + aligned legend.
    Figure,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RendererConfig {
    pub width: Option<u16>,
    pub tab_width: u8,
    pub max_message_width: u16,
    pub context_lines: u8,
    pub character_set: CharacterSet,
    pub diff_style: DiffStyle,
    pub layout: Layout,
    pub color_scheme: ColorScheme,
}

impl Default for RendererConfig {
    fn default() -> Self {
        Self {
            width: None,
            tab_width: 4,
            max_message_width: 80,
            context_lines: 2,
            character_set: CharacterSet::Unicode,
            diff_style: DiffStyle::Auto,
            layout: Layout::Adaptive,
            color_scheme: ColorScheme::Auto,
        }
    }
}

impl RendererConfig {
    pub fn normalized(mut self) -> Self {
        self.width = self.width.map(|width| width.clamp(40, 200));
        self.tab_width = self.tab_width.max(1);
        self.max_message_width = self.max_message_width.clamp(16, 200);
        self
    }
}
