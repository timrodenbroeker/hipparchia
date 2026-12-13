//! Gray-level color state on the [`Context`]: `background`, `fill`, `stroke`,
//! `no_fill`, `no_stroke` and `stroke_weight`. TRCC has no color — everything
//! is one of [`GRAY_LEVELS`] gray levels (0 = black, 127 = white), with a
//! single exception: [`Context::highlight`] sets the fill to one of the six
//! [`HighlightColor`] spot colors (locked by the first call — one spot color
//! per sketch).

use crate::context::Context;
use crate::GRAY_LEVELS;

/// Stroke cap style for `line`. Only [`StrokeCap::Rect`] exists: lines are
/// rendered as quads that end exactly at their endpoints (butt cap), which is
/// what Processing's `strokeCap(RECT)` means.
#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StrokeCap {
    /// Butt cap — the line ends exactly at the endpoint (the only style).
    Rect = 0,
}

/// The six spot colors — the only non-gray colors in the framework (the six
/// non-black/white corners of the RGB cube). Pass one to
/// [`Context::highlight`] to fill shapes in that color, like Processing's
/// `fill(#00ff00)`.
#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HighlightColor {
    /// `#ff0000`
    Red = 0,
    /// `#00ff00`
    Green = 1,
    /// `#0000ff`
    Blue = 2,
    /// `#ffff00`
    Yellow = 3,
    /// `#ff00ff`
    Magenta = 4,
    /// `#00ffff`
    Cyan = 5,
}

impl HighlightColor {
    /// Decode from the stable ABI discriminant.
    pub fn from_u32(v: u32) -> Option<Self> {
        match v {
            0 => Some(HighlightColor::Red),
            1 => Some(HighlightColor::Green),
            2 => Some(HighlightColor::Blue),
            3 => Some(HighlightColor::Yellow),
            4 => Some(HighlightColor::Magenta),
            5 => Some(HighlightColor::Cyan),
            _ => None,
        }
    }

    /// Linear RGBA intensity in [0, 1].
    pub(crate) fn rgba(self) -> [f32; 4] {
        match self {
            HighlightColor::Red => [1.0, 0.0, 0.0, 1.0],
            HighlightColor::Green => [0.0, 1.0, 0.0, 1.0],
            HighlightColor::Blue => [0.0, 0.0, 1.0, 1.0],
            HighlightColor::Yellow => [1.0, 1.0, 0.0, 1.0],
            HighlightColor::Magenta => [1.0, 0.0, 1.0, 1.0],
            HighlightColor::Cyan => [0.0, 1.0, 1.0, 1.0],
        }
    }
}

/// Map a gray level (0..=127, clamped) to a linear RGBA intensity in [0, 1].
pub(crate) fn gray_color(level: u8) -> [f32; 4] {
    let v = gray_f64(level) as f32;
    [v, v, v, 1.0]
}

/// Map a gray level to a linear intensity in [0, 1] (clamped to 0..=127).
fn gray_f64(level: u8) -> f64 {
    level.min(GRAY_LEVELS - 1) as f64 / (GRAY_LEVELS - 1) as f64
}

impl Context {
    /// Set the background/clear gray level (0 = black, 127 = white).
    pub fn background(&mut self, gray: u8) {
        let v = gray_f64(gray);
        let color = wgpu::Color { r: v, g: v, b: v, a: 1.0 };
        if self.render_steps.is_empty() {
            self.clear = color;
        } else {
            self.flush_geometry_step();
            self.render_steps
                .push(crate::context::PendingRenderStep::Clear(color));
        }
    }

    /// Set the fill gray level (0 = black, 127 = white).
    pub fn fill(&mut self, gray: u8) {
        self.fill = gray_color(gray);
        self.fill_is_highlight = false;
        self.do_fill = true;
    }

    /// Lock the sketch's spot highlight color on first call (or return the
    /// already-locked color, logging once if a different color was requested).
    pub(crate) fn lock_highlight_color(&mut self, color: HighlightColor) -> HighlightColor {
        match self.highlight_color {
            None => {
                self.highlight_color = Some(color);
                color
            }
            Some(locked) => {
                if locked != color && !self.highlight_color_warned {
                    self.highlight_color_warned = true;
                    self.report_diagnostic(format!(
                        "highlight: spot color already locked to {locked:?}; ignoring {color:?}"
                    ));
                }
                locked
            }
        }
    }

    /// Set the fill to a spot color (like Processing's `fill(#00ff00)`):
    /// `h.highlight(HighlightColor::Blue)` fills pure blue `#0000ff`, and so
    /// on. The spot color can be chosen **only once per sketch** — the first
    /// call locks it and later calls keep that color (they still re-enable
    /// filling, so calling `highlight` every frame in `draw` is fine).
    pub fn highlight(&mut self, color: HighlightColor) {
        let locked = self.lock_highlight_color(color);
        self.fill = locked.rgba();
        self.fill_is_highlight = true;
        self.do_fill = true;
    }

    /// Disable filling.
    pub fn no_fill(&mut self) {
        self.do_fill = false;
    }

    /// Set the stroke gray level (0 = black, 127 = white).
    pub fn stroke(&mut self, gray: u8) {
        self.stroke = gray_color(gray);
        self.do_stroke = true;
    }

    /// Set the stroke width in canvas pixels (default 1.0; values <= 0 draw no stroke).
    pub fn stroke_weight(&mut self, w: f32) {
        self.stroke_weight = w.max(0.0);
    }

    /// Set the stroke cap. Only [`StrokeCap::Rect`] is supported (and is the
    /// default behavior of `line`), so this is accepted for sketch
    /// compatibility and currently has no further effect.
    pub fn stroke_cap(&mut self, _cap: StrokeCap) {}

    /// Disable stroking.
    pub fn no_stroke(&mut self) {
        self.do_stroke = false;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gray_levels_are_clamped_to_128_and_achromatic() {
        let mut h = Context::new(128, 128);
        h.fill(200); // clamped to 127 = white
        assert_eq!(h.fill, [1.0, 1.0, 1.0, 1.0]);
        h.fill(64);
        let v = 64.0 / 127.0;
        assert!((h.fill[0] - v as f32).abs() < 1e-6);
        assert_eq!(h.fill[0], h.fill[1]);
        assert_eq!(h.fill[1], h.fill[2]);
        assert_eq!(h.fill[3], 1.0);
        h.background(12);
        let b = 12.0 / 127.0;
        assert!((h.clear.r - b).abs() < 1e-6);
        assert_eq!(h.clear.r, h.clear.g);
        assert_eq!(h.clear.g, h.clear.b);
    }

    #[test]
    fn highlight_is_pure_00ff00_and_enables_fill() {
        let mut h = Context::new(128, 128);
        h.fill(64);
        h.highlight(HighlightColor::Green);
        assert_eq!(h.fill, [0.0, 1.0, 0.0, 1.0]); // #00ff00, not a gray level
        assert!(h.do_fill);
        h.no_fill();
        h.highlight(HighlightColor::Green); // re-enables fill, like fill()
        assert!(h.do_fill);
        assert_eq!(h.fill, [0.0, 1.0, 0.0, 1.0]);
    }

    #[test]
    fn highlight_colors_map_to_the_six_rgb_corners() {
        let cases = [
            (HighlightColor::Red, [1.0, 0.0, 0.0, 1.0]),     // #ff0000
            (HighlightColor::Green, [0.0, 1.0, 0.0, 1.0]),   // #00ff00
            (HighlightColor::Blue, [0.0, 0.0, 1.0, 1.0]),    // #0000ff
            (HighlightColor::Yellow, [1.0, 1.0, 0.0, 1.0]),  // #ffff00
            (HighlightColor::Magenta, [1.0, 0.0, 1.0, 1.0]), // #ff00ff
            (HighlightColor::Cyan, [0.0, 1.0, 1.0, 1.0]),    // #00ffff
        ];
        for (color, expected) in cases {
            let mut h = Context::new(128, 128); // fresh context: first call locks the color
            h.highlight(color);
            assert_eq!(h.fill, expected, "{color:?}");
            assert!(h.do_fill, "{color:?}");
        }
    }

    #[test]
    fn highlight_locks_the_first_color_for_the_sketch() {
        let mut h = Context::new(128, 128);
        h.highlight(HighlightColor::Blue);
        assert_eq!(h.fill, [0.0, 0.0, 1.0, 1.0]);
        assert_eq!(h.highlight_color, Some(HighlightColor::Blue));
        h.no_fill();
        h.highlight(HighlightColor::Red); // different color: ignored, still re-enables fill
        assert_eq!(h.fill, [0.0, 0.0, 1.0, 1.0]);
        assert!(h.do_fill);
        assert_eq!(h.highlight_color, Some(HighlightColor::Blue));
        h.highlight(HighlightColor::Blue); // same color again: fine
        assert_eq!(h.fill, [0.0, 0.0, 1.0, 1.0]);
        assert!(h.do_fill);
    }
}
