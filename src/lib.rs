//! **Hipparchia** — creative coding framework in Rust with WebGPU rendering.
//!
//! Ground rules: the canvas is at most [`MAX_SIZE`] x [`MAX_SIZE`] pixels and
//! everything is drawn in **128 gray levels** (0 = black, 127 = white) — no
//! color, with two exceptions: [`highlight`] fills shapes in one of
//! the six [`HighlightColor`] spot colors (chosen once per sketch — the first
//! call locks the color), and [`image`]/[`image_size`] draw image
//! files converted to the same 128 gray levels. [`run`] always opens a sketch **window** showing the live canvas;
//! [`zoom`] scales that window (preview only). If the sketch calls
//! [`save_gif`] in `setup`, an animated GIF is exported in parallel
//! at the unscaled canvas size.
//!
//! A sketch implements [`Sketch`] (`setup` + `draw`) and is started with
//! [`sketch!`]:
//!
//! ```no_run
//! use hipparchia::prelude::*;
//!
//! #[derive(Default)]
//! struct Rectangle;
//!
//! impl Sketch for Rectangle {
//!     fn setup(&mut self) {
//!         size(128, 128);
//!         save_gif(30, 60, GifMode::EveryFrame); // 60 frames at 30 fps
//!     }
//!     fn draw(&mut self) {
//!         background(12);
//!         push();
//!         translate(64.0, 64.0);
//!         rotate(frame_count() as f32 * 0.05);
//!         fill(100);
//!         stroke(127);
//!         rect(-20.0, -20.0, 40.0, 40.0);
//!         pop();
//!     }
//! }
//!
//! sketch!(Rectangle);
//! ```

mod app;
mod blit;

pub use hipparchia_core::{
    background, canvas_to_texture, canvas_to_texture_new, circle, clear_depth, cos, dispatch,
    dispatch_2d, dispatch_3d, dither, dither_for, dither_for_reset, dither_offset, draw_lines,
    draw_lines_instanced, draw_points, draw_points_instanced, draw_quads, draw_quads_instanced,
    draw_shader, draw_triangles, draw_triangles_instanced, dur, ellipse, ellipse_mode, exit, fill,
    frame_count, height, highlight, image, image_size, is_recording_gif, line, list, log, map,
    mouse_pressed, mouse_x, mouse_y, no_dither_for, no_fill, no_stroke, pop, progress, push,
    random, random_max, random_range, random_unit, rect, rect_mode, rotate, run_headless, save_gif,
    save_gif_to, scale, scale_uniform, sin, size, square, stroke, stroke_cap, stroke_weight, tan,
    texture_to_canvas, time, translate, update_and_draw, width, zoom, Buffer, BufferElement,
    ComputeShader, DitherAlgorithm, EllipseMode, Float, Float2, Float2x2, Float3, Float3x3, Float4,
    Float4x4, GifMode, HighlightColor, List, ListExt, Matrix2, Matrix3, Matrix4, PixelShader,
    RectMode, RenderShader, ShaderError, Sketch, StrokeCap, Texture, Thing, ThingListExt,
    UniformValue, Vec2, Vec3, Vec4, GRAY_LEVELS, MAX_SIZE,
};

/// Generate `fn main()` for a Hipparchia sketch.
///
/// - `sketch!(Name);` runs `Name::default()` where `Name: Sketch + Default`.
/// - `sketch!(fn draw);` wraps a free `fn draw()` function in a stateless sketch.
#[macro_export]
macro_rules! sketch {
    (fn $draw:ident) => {
        fn main() {
            struct __HipparchiaDrawOnly;
            impl $crate::Sketch for __HipparchiaDrawOnly {
                fn draw(&mut self) {
                    $draw();
                }
            }
            $crate::run(__HipparchiaDrawOnly);
        }
    };
    ($name:ty) => {
        fn main() {
            $crate::run(<$name as ::std::default::Default>::default());
        }
    };
}

/// Convenience import for sketches: `use hipparchia::prelude::*;`
pub mod prelude {
    pub use crate::sketch;
    pub use hipparchia_core::prelude::*;
}

/// Run the sketch in a window (always). The window shows the canvas scaled by
/// [`zoom`]; if the sketch called [`save_gif`] in `setup`,
/// the GIF is recorded in parallel at the canvas size (max [`MAX_SIZE`]).
pub fn run<S: Sketch + 'static>(sketch: S) {
    app::run_window(sketch);
}

#[cfg(test)]
mod tests {
    use crate::prelude::*;

    struct SmokeSketch;

    impl Sketch for SmokeSketch {
        fn setup(&mut self) {
            size(32, 32);
            dur(2);
        }
        fn draw(&mut self) {
            background(12);
            no_stroke();
            fill(100);
            rect(4.0, 4.0, 12.0, 12.0);
        }
    }

    #[test]
    fn native_run_headless_exports_valid_gif() {
        let dir =
            std::env::temp_dir().join(format!("hipparchia-native-test-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("smoke.gif");
        crate::run_headless(SmokeSketch, path.to_str().unwrap(), 10, 5)
            .expect("native run_headless failed");
        let bytes = std::fs::read(&path).unwrap();
        assert_eq!(&bytes[0..6], b"GIF89a");
        assert!(bytes.len() > 100);
        std::fs::remove_dir_all(&dir).ok();
    }
}
