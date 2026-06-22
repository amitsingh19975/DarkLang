//! The text engine facade.
//!
//! Exposes the measure / intrinsic / wrap / render triad that mirrors the layout
//! `compute()` contract, so the engine slots in as the layout protocol's measure-leaf.

use crate::cell::Buffer;
use crate::config::RenderConfig;
use crate::geom::{Point, Rect};
use crate::measure::Measured;
use crate::source::TextSource;
use crate::text_style::TextStyle;
use crate::wrap::{LineLayout, MinMax};

/// Holds engine-wide render config; entry point for all passes.
#[derive(Debug, Clone, Default)]
pub struct TextEngine {
    config: RenderConfig,
}

impl TextEngine {
    pub fn new(config: RenderConfig) -> Self {
        Self { config }
    }

    /// Passes 1, 2 - width-independent. Cache by (content, render-config).
    pub fn measure(&self, source: &dyn TextSource) -> Measured {
        crate::measure::measure(source, &self.config)
    }

    /// Intrinsic content widths for the layout protocol's `MinContent`/`MaxContent` probes.
    pub fn intrinsic(&self, measured: &Measured, style: &TextStyle) -> MinMax {
        crate::wrap::intrinsic(measured, style)
    }

    /// Passes 3, 4 - wrap to `avail`. Cache by (paragraph, width, style-hash).
    pub fn wrap(
        &self,
        measured: &Measured,
        style: &TextStyle,
        avail: u16,
        avail_h: Option<u16>,
        line_height: u16,
    ) -> LineLayout {
        crate::wrap::wrap(measured, style, avail, avail_h, line_height)
    }

    /// Pass 5 - write into the cell buffer.
    pub fn render(
        &self,
        layout: &LineLayout,
        measured: &Measured,
        buf: &mut Buffer,
        origin: Point,
        clip: Rect,
        scroll: Point,
        line_height: u16,
    ) {
        // This low-level API has no cascade; render left-aligned with terminal-default inheritance.
        crate::render::render(
            layout,
            measured,
            buf,
            origin,
            clip,
            scroll,
            line_height,
            crate::text_style::Align::Start,
            layout.size.w,
            crate::style::Color::Default,
            crate::style::Color::Default,
        )
    }
}
