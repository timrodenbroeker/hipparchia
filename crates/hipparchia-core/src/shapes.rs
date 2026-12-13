//! Shape drawing on the [`Context`]: `line`, `rect`, `ellipse`. All geometry
//! is transformed by the current matrix (see `crate::transform`) at the moment
//! it is drawn. Strokes are emitted as filled quads of the current
//! `stroke_weight` (see `crate::color`).

use crate::context::Context;
use crate::renderer::Vertex;

impl Context {
    /// Draw a line from (x1, y1) to (x2, y2) with the current stroke weight.
    /// Rendered as a filled quad around the segment.
    pub fn line(&mut self, x1: f32, y1: f32, x2: f32, y2: f32) {
        if !self.do_stroke || self.stroke_weight <= 0.0 {
            return;
        }
        let (ax, ay) = self.transform_point(x1, y1);
        let (bx, by) = self.transform_point(x2, y2);
        let (dx, dy) = (bx - ax, by - ay);
        let len = (dx * dx + dy * dy).sqrt();
        if len < 1e-6 {
            return; // zero-length segment: nothing to draw
        }
        // unit normal of the segment, scaled to half the stroke width;
        // the quad spans [p - n, p + n] along the whole segment
        let half = self.stroke_weight / 2.0;
        let (nx, ny) = (-dy / len * half, dx / len * half);
        let c = self.stroke;
        let tag = self.active_dither_tag();
        let quad = [
            Vertex::with_dither(ax + nx, ay + ny, c, false, tag),
            Vertex::with_dither(bx + nx, by + ny, c, false, tag),
            Vertex::with_dither(bx - nx, by - ny, c, false, tag),
            Vertex::with_dither(ax + nx, ay + ny, c, false, tag),
            Vertex::with_dither(bx - nx, by - ny, c, false, tag),
            Vertex::with_dither(ax - nx, ay - ny, c, false, tag),
        ];
        self.strokes.extend_from_slice(&quad);
    }

    /// Draw a rectangle. How `(x, y, w, h)` are interpreted depends on the
    /// current [`RectMode`](crate::RectMode) set via `rect_mode()` — default
    /// `Corner`: top-left corner at `(x, y)`. Under a rotation the four
    /// corners are transformed individually, so the rect becomes a quad.
    pub fn rect(&mut self, x: f32, y: f32, w: f32, h: f32) {
        // normalize the mode-dependent arguments to top-left corner + size
        let (x, y, w, h) = crate::modes::rect_params(self.rect_mode, x, y, w, h);
        let (x2, y2) = (x + w, y + h);
        if self.do_fill {
            let c = self.fill;
            let hl = self.fill_is_highlight;
            let tag = self.active_dither_tag();
            let (ax, ay) = self.transform_point(x, y);
            let (bx, by) = self.transform_point(x2, y);
            let (cx, cy) = self.transform_point(x2, y2);
            let (dx, dy) = self.transform_point(x, y2);
            let quad = [
                Vertex::with_dither(ax, ay, c, hl, tag),
                Vertex::with_dither(bx, by, c, hl, tag),
                Vertex::with_dither(cx, cy, c, hl, tag),
                Vertex::with_dither(ax, ay, c, hl, tag),
                Vertex::with_dither(cx, cy, c, hl, tag),
                Vertex::with_dither(dx, dy, c, hl, tag),
            ];
            self.fills.extend_from_slice(&quad);
        }
        if self.do_stroke {
            self.line(x, y, x2, y);
            self.line(x2, y, x2, y2);
            self.line(x2, y2, x, y2);
            self.line(x, y2, x, y);
        }
    }

    /// Draw a square with side length `extent`. The `(x, y)` anchor is
    /// interpreted like `rect(x, y, extent, extent)` under the current
    /// [`RectMode`](crate::RectMode).
    pub fn square(&mut self, x: f32, y: f32, extent: f32) {
        self.rect(x, y, extent, extent);
    }

    /// Draw a circle with diameter `d` (shorthand for `ellipse(x, y, d, d)`).
    /// The anchor is interpreted under the current
    /// [`EllipseMode`](crate::EllipseMode).
    pub fn circle(&mut self, x: f32, y: f32, d: f32) {
        self.ellipse(x, y, d, d);
    }

    /// Draw an ellipse. How `(x, y, w, h)` are interpreted depends on the
    /// current [`EllipseMode`](crate::EllipseMode) set via `ellipse_mode()` —
    /// default `Center`: `(x, y)` is the center, `w`/`h` the diameters.
    /// Approximated by a 64-segment triangle fan (fill) or stroked segments
    /// via `line`; every point is transformed by the current matrix.
    pub fn ellipse(&mut self, x: f32, y: f32, w: f32, h: f32) {
        const SEGMENTS: u32 = 64;
        // normalize the mode-dependent arguments to center + radii
        let (x, y, rx, ry) = crate::modes::ellipse_params(self.ellipse_mode, x, y, w, h);
        // local (untransformed) point on the ellipse rim at angle t
        let rim = |t: f32| (x + t.cos() * rx, y + t.sin() * ry);
        let m = *self.matrices.last().expect("matrix stack empty");
        if self.do_fill {
            let c = self.fill;
            let hl = self.fill_is_highlight;
            let tag = self.active_dither_tag();
            let (cx, cy) = crate::transform::apply(&m, x, y);
            for i in 0..SEGMENTS {
                let t1 = (i as f32) / (SEGMENTS as f32) * std::f32::consts::TAU;
                let t2 = ((i + 1) as f32) / (SEGMENTS as f32) * std::f32::consts::TAU;
                let (ax, ay) = crate::transform::apply(&m, rim(t1).0, rim(t1).1);
                let (bx, by) = crate::transform::apply(&m, rim(t2).0, rim(t2).1);
                self.fills.push(Vertex::with_dither(cx, cy, c, hl, tag));
                self.fills.push(Vertex::with_dither(ax, ay, c, hl, tag));
                self.fills.push(Vertex::with_dither(bx, by, c, hl, tag));
            }
        }
        if self.do_stroke {
            for i in 0..SEGMENTS {
                let t1 = (i as f32) / (SEGMENTS as f32) * std::f32::consts::TAU;
                let t2 = ((i + 1) as f32) / (SEGMENTS as f32) * std::f32::consts::TAU;
                let (ax, ay) = rim(t1);
                let (bx, by) = rim(t2);
                self.line(ax, ay, bx, by); // emits a weighted quad
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rect_vertices_use_current_transform() {
        let mut h = Context::new(128, 128);
        h.translate(10.0, 20.0);
        h.rect(0.0, 0.0, 5.0, 5.0);
        let (clear, fills, strokes, _) = h.take_commands();
        assert_eq!(clear, wgpu::Color::WHITE);
        assert_eq!(fills.len(), 6);
        assert_eq!(fills[0].pos, [10.0, 20.0]);
        assert_eq!(fills[2].pos, [15.0, 25.0]);
        assert_eq!(strokes.len(), 24); // 4 edges, 6 vertices (quad) each
    }

    #[test]
    fn line_becomes_weighted_quad() {
        let mut h = Context::new(128, 128);
        h.stroke_weight(2.0);
        h.line(0.0, 0.0, 10.0, 0.0);
        let (_, _, strokes, _) = h.take_commands();
        assert_eq!(strokes.len(), 6);
        let ys: Vec<f32> = strokes.iter().map(|v| v.pos[1]).collect();
        let xs: Vec<f32> = strokes.iter().map(|v| v.pos[0]).collect();
        assert!(ys.contains(&-1.0) && ys.contains(&1.0)); // 2 px wide
        assert!(xs.contains(&0.0) && xs.contains(&10.0));
    }

    #[test]
    fn zoom_does_not_affect_geometry() {
        // zoom only scales the preview window; canvas coordinates stay as-is
        let mut h = Context::new(128, 128);
        h.zoom(2.0);
        h.stroke_weight(2.0);
        h.line(0.0, 0.0, 10.0, 0.0);
        let (_, _, strokes, _) = h.take_commands();
        let ys: Vec<f32> = strokes.iter().map(|v| v.pos[1]).collect();
        let xs: Vec<f32> = strokes.iter().map(|v| v.pos[0]).collect();
        assert!(ys.contains(&-1.0) && ys.contains(&1.0));
        assert!(xs.contains(&0.0) && xs.contains(&10.0));
    }

    #[test]
    fn zero_weight_draws_no_stroke() {
        let mut h = Context::new(128, 128);
        h.stroke_weight(0.0);
        h.line(0.0, 0.0, 10.0, 10.0);
        let (_, _, strokes, _) = h.take_commands();
        assert!(strokes.is_empty());
    }

    #[test]
    fn ellipse_stroke_is_weighted_quads() {
        let mut h = Context::new(128, 128);
        h.no_fill();
        h.ellipse(64.0, 64.0, 40.0, 20.0);
        let (_, fills, strokes, _) = h.take_commands();
        assert!(fills.is_empty());
        assert_eq!(strokes.len(), 64 * 6); // one quad (6 vertices) per segment
    }

    #[test]
    fn circle_is_a_filled_ellipse_fan() {
        let mut h = Context::new(128, 128);
        h.no_stroke();
        h.circle(64.0, 64.0, 40.0);
        let (_, fills, strokes, _) = h.take_commands();
        assert_eq!(fills.len(), 64 * 3); // one triangle per segment
        assert!(strokes.is_empty());
        // fan center is the circle center
        assert_eq!(fills[0].pos, [64.0, 64.0]);
    }
}
