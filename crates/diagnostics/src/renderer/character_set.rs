pub(super) mod line_charset {
    pub(crate) const VERTICAL: char = '│';
    pub(crate) const HORIZONTAL: char = '─';
    pub(crate) const TOP_LEFT_CORNER: char = '╭';
    pub(crate) const TOP_RIGHT_CORNER: char = '╮';
    pub(crate) const BOTTOM_RIGHT_CORNER: char = '╯';
    pub(crate) const BOTTOM_LEFT_CORNER: char = '╰';
    pub(crate) const CROSS_INTERSECTION: char = '╳';
    pub(crate) const PLUS_INTERSECTION: char = '┽';
}

pub(super) mod box_charset {
    pub(crate) const VERTICAL: char = '│';
    pub(crate) const HORIZONTAL: char = '─';
    pub(crate) const TOP_LEFT_CORNER: char = '╭';
    pub(crate) const TOP_RIGHT_CORNER: char = '╮';
    pub(crate) const BOTTOM_RIGHT_CORNER: char = '╯';
    pub(crate) const BOTTOM_LEFT_CORNER: char = '╰';
    pub(crate) const LEFT_CONNECTOR: char = '┤';
    pub(crate) const TOP_CONNECTOR: char = '┴';
    pub(crate) const RIGHT_CONNECTOR: char = '├';
    pub(crate) const BOTTOM_CONNECTOR: char = '┬';
}

pub(super) mod arrow_charset {
    pub(crate) const TOP: char = '▲';
    pub(crate) const RIGHT: char = '▶';
    pub(crate) const BOTTOM: char = '▼';
    pub(crate) const LEFT: char = '◀';
}

pub(super) mod ruler_charset {
    pub(crate) const VERTICAL: char = super::line_charset::VERTICAL;
    pub(crate) const ASCII_VERTICAL: char = '|';
    pub(crate) const DOTTED_VERTICAL: char = '┆';
    pub(crate) const LEFT_BRACKET: char = '[';
    pub(crate) const RIGHT_BRACKET: char = ']';
}

pub(super) mod list_charset {
    pub(crate) const CIRCLE: char = '●';
    pub(crate) const SQUARE: char = '◼';
}
