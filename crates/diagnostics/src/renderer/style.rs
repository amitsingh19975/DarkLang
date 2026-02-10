use termcolor::ColorSpec;

#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub enum Color {
    Black,
    Blue,
    Green,
    Red,
    Cyan,
    Magenta,
    Yellow,
    White,
    Ansi256(u8),
    Rgb(u8, u8, u8),
}

impl From<Color> for termcolor::Color {
    fn from(value: Color) -> Self {
        match value {
            Color::Black => Self::Black,
            Color::Blue => Self::Blue,
            Color::Green => Self::Green,
            Color::Red => Self::Red,
            Color::Cyan => Self::Cyan,
            Color::Magenta => Self::Magenta,
            Color::Yellow => Self::Yellow,
            Color::White => Self::White,
            Color::Ansi256(c) => Self::Ansi256(c),
            Color::Rgb(r, g, b) => Self::Rgb(r, g, b),
        }
    }
}

#[derive(Clone, Debug, Eq, PartialEq, Hash)]
pub struct Style {
    fg_color: Option<Color>,
    bg_color: Option<Color>,
    bold: bool,
    intense: bool,
    underline: bool,
    dimmed: bool,
    italic: bool,
    reset: bool,
    strikethrough: bool,
}

impl Default for Style {
    fn default() -> Style {
        Style::new()
    }
}

impl From<Style> for ColorSpec {
    fn from(value: Style) -> Self {
        let mut s = Self::default();
        s.set_fg(value.fg_color.map(|c| c.into()))
            .set_bg(value.bg_color.map(|c| c.into()))
            .set_bold(value.bold)
            .set_intense(value.intense)
            .set_underline(value.underline)
            .set_dimmed(value.dimmed)
            .set_italic(value.italic)
            .set_reset(value.reset)
            .set_strikethrough(value.strikethrough);
        s
    }
}

impl Style {
    pub(crate) const MARKER_STYLE: Style = Style::new()
        .with_fg(Some(Color::Red))
        .with_bold(true)
        .with_intense(true);

    pub(crate) const INSERT_STYLE: Style = Style::new()
        .with_fg(Some(Color::Green))
        .with_bold(true)
        .with_intense(true);

    pub(crate) const DELETE_STYLE: Style = Style::new()
        .with_fg(Some(Color::Red))
        .with_intense(false)
        .with_strikethrough(true);

    pub const fn new() -> Self {
        Style {
            fg_color: None,
            bg_color: None,
            bold: false,
            intense: false,
            underline: false,
            dimmed: false,
            italic: false,
            reset: true,
            strikethrough: false,
        }
    }
    pub const fn with_fg(mut self, color: Option<Color>) -> Self {
        self.fg_color = color;
        self
    }
    pub const fn with_bg(mut self, color: Option<Color>) -> Self {
        self.bg_color = color;
        self
    }
    pub const fn with_bold(mut self, yes: bool) -> Self {
        self.bold = yes;
        self
    }
    pub const fn with_intense(mut self, yes: bool) -> Self {
        self.intense = yes;
        self
    }
    pub const fn with_underline(mut self, yes: bool) -> Self {
        self.underline = yes;
        self
    }
    pub const fn with_dimmed(mut self, yes: bool) -> Self {
        self.dimmed = yes;
        self
    }
    pub const fn with_italic(mut self, yes: bool) -> Self {
        self.italic = yes;
        self
    }
    pub const fn with_strikethrough(mut self, yes: bool) -> Self {
        self.strikethrough = yes;
        self
    }
    pub const fn with_reset(mut self, yes: bool) -> Self {
        self.reset = yes;
        self
    }

    pub fn fg(&self) -> Option<&Color> {
        self.fg_color.as_ref()
    }

    pub fn set_fg(&mut self, color: Option<Color>) -> &mut Style {
        self.fg_color = color;
        self
    }

    pub fn bg(&self) -> Option<&Color> {
        self.bg_color.as_ref()
    }

    pub fn set_bg(&mut self, color: Option<Color>) -> &mut Style {
        self.bg_color = color;
        self
    }

    pub fn bold(&self) -> bool {
        self.bold
    }

    pub fn set_bold(&mut self, yes: bool) -> &mut Style {
        self.bold = yes;
        self
    }

    pub fn dimmed(&self) -> bool {
        self.dimmed
    }

    pub fn set_dimmed(&mut self, yes: bool) -> &mut Style {
        self.dimmed = yes;
        self
    }

    pub fn italic(&self) -> bool {
        self.italic
    }

    pub fn set_italic(&mut self, yes: bool) -> &mut Style {
        self.italic = yes;
        self
    }

    pub fn underline(&self) -> bool {
        self.underline
    }

    pub fn set_underline(&mut self, yes: bool) -> &mut Style {
        self.underline = yes;
        self
    }

    pub fn strikethrough(&self) -> bool {
        self.strikethrough
    }

    pub fn set_strikethrough(&mut self, yes: bool) -> &mut Style {
        self.strikethrough = yes;
        self
    }

    pub fn intense(&self) -> bool {
        self.intense
    }

    pub fn set_intense(&mut self, yes: bool) -> &mut Style {
        self.intense = yes;
        self
    }

    pub fn reset(&self) -> bool {
        self.reset
    }

    pub fn set_reset(&mut self, yes: bool) -> &mut Style {
        self.reset = yes;
        self
    }

    pub fn clear(&mut self) {
        *self = Self::default()
    }
}
