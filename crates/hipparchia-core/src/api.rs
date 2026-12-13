//! Plain-function drawing API backed by a thread-local active [`Context`].
//!
//! Runners install the active [`Context`] for the duration of `setup()` and
//! `draw()` using [`with_context`]. Calling any plain function outside of
//! `setup()` or `draw()` panics with a clear message.

use std::cell::RefCell;

use crate::color::{HighlightColor, StrokeCap};
use crate::context::Context;
use crate::dither::DitherAlgorithm;
use crate::gif::GifMode;
use crate::modes::{EllipseMode, RectMode};
use crate::shader::{ComputeShader, PixelShader, RenderShader};
use crate::texture::Texture;

thread_local! {
    static CURRENT_CTX: RefCell<Option<Context>> = const { RefCell::new(None) };
}

const NO_CONTEXT_MSG: &str =
    "Hipparchia drawing functions can only be called inside Sketch::setup or Sketch::draw";

/// Run `f` with `ctx` installed as the active thread-local drawing context.
/// Always restores `ctx` (and any previously installed context) when `f`
/// returns or unwinds from a panic.
pub fn with_context<R>(ctx: &mut Context, f: impl FnOnce() -> R) -> R {
    let owned = std::mem::replace(ctx, Context::placeholder());
    let prev = CURRENT_CTX.with(|slot| slot.borrow_mut().replace(owned));

    struct RestoreGuard<'a> {
        dest: &'a mut Context,
        prev: Option<Context>,
    }

    impl Drop for RestoreGuard<'_> {
        fn drop(&mut self) {
            let restored = CURRENT_CTX.with(|slot| {
                let mut borrow = slot.borrow_mut();
                std::mem::replace(&mut *borrow, self.prev.take())
            });
            if let Some(c) = restored {
                *self.dest = c;
            }
        }
    }

    let _guard = RestoreGuard { dest: ctx, prev };
    f()
}

pub(crate) fn with_current_ctx<R>(f: impl FnOnce(&mut Context) -> R) -> R {
    CURRENT_CTX.with(|slot| {
        let mut borrow = slot.borrow_mut();
        let ctx = borrow.as_mut().expect(NO_CONTEXT_MSG);
        f(ctx)
    })
}

// --- Canvas & frame values ---

/// Canvas width in pixels (at most [`crate::MAX_SIZE`]); also the GIF width.
pub fn width() -> u32 {
    with_current_ctx(|ctx| ctx.width)
}

/// Canvas height in pixels (at most [`crate::MAX_SIZE`]); also the GIF height.
pub fn height() -> u32 {
    with_current_ctx(|ctx| ctx.height)
}

/// Current frame number; starts at 1 and increments every frame.
pub fn frame_count() -> u64 {
    with_current_ctx(|ctx| ctx.frame_count)
}

/// Mouse cursor X in canvas pixels (`0.0..=width`).
///
/// The origin `(0.0, 0.0)` is the top-left corner of the canvas, with X
/// growing right and Y growing down, independent of window size, zoom, DPI,
/// or letterboxing. Always reported in raw canvas coordinates (unaffected by
/// [`translate`], [`rotate`], [`scale`], [`push`], or [`pop`]). Starts at
/// `0.0` until the pointer first enters the canvas, keeps its last position
/// when the pointer leaves (or clamped to the canvas edge) and across sketch
/// restarts, and stays `0.0` in headless GIF runs.
pub fn mouse_x() -> f32 {
    with_current_ctx(|ctx| ctx.mouse_x)
}

/// Mouse cursor Y in canvas pixels (`0.0..=height`).
///
/// The origin `(0.0, 0.0)` is the top-left corner of the canvas, with X
/// growing right and Y growing down, independent of window size, zoom, DPI,
/// or letterboxing. Always reported in raw canvas coordinates (unaffected by
/// [`translate`], [`rotate`], [`scale`], [`push`], or [`pop`]). Starts at
/// `0.0` until the pointer first enters the canvas, keeps its last position
/// when the pointer leaves (or clamped to the canvas edge) and across sketch
/// restarts, and stays `0.0` in headless GIF runs.
pub fn mouse_y() -> f32 {
    with_current_ctx(|ctx| ctx.mouse_y)
}

/// Whether a mouse button is currently pressed in the preview window.
///
/// Reflects the live button state (including across sketch restarts), starts
/// `false`, and stays `false` in headless GIF runs.
pub fn mouse_pressed() -> bool {
    with_current_ctx(|ctx| ctx.mouse_pressed)
}

/// Elapsed sketch time in seconds (same value passed to pixel shaders as `u.time`).
pub fn time() -> f32 {
    with_current_ctx(|ctx| ctx.time())
}

/// Normalized loop progress in `[0.0, 1.0)` over the frames set with [`dur`],
/// or `0.0` when no duration is set (same value passed to pixel shaders as `u.progress`).
pub fn progress() -> f32 {
    with_current_ctx(|ctx| ctx.progress())
}

// --- Lifecycle & canvas configuration ---

/// Stop the sketch after the current frame.
pub fn exit() {
    with_current_ctx(|ctx| ctx.exit());
}

/// Print a message to the console (stdout natively, or the Output pane in the
/// Hipparchia Editor).
pub fn log(msg: impl std::fmt::Display) {
    // Format before borrowing the thread-local context so a custom Display impl
    // can safely query width(), frame_count(), etc.
    let text = msg.to_string();
    with_current_ctx(|ctx| ctx.println(text));
}

/// Set the sketch length in frames. Call in `setup`.
pub fn dur(frames: u64) {
    with_current_ctx(|ctx| ctx.dur(frames));
}

/// Set the canvas size (clamped to [`crate::MAX_SIZE`] x [`crate::MAX_SIZE`]).
/// Call in `setup`.
pub fn size(w: u32, h: u32) {
    with_current_ctx(|ctx| ctx.size(w, h));
}

/// Zoom the preview window by `factor` (call in `setup`). Does not change the
/// canvas or exported GIF size.
pub fn zoom(factor: f32) {
    with_current_ctx(|ctx| ctx.zoom(factor));
}

// --- Color & style ---

/// Set the background/clear gray level (`0` = black, `127` = white).
pub fn background(gray: u8) {
    with_current_ctx(|ctx| ctx.background(gray));
}

/// Set the fill gray level (`0` = black, `127` = white).
pub fn fill(gray: u8) {
    with_current_ctx(|ctx| ctx.fill(gray));
}

/// Set the fill to a spot color (locked on the first call per sketch).
pub fn highlight(color: HighlightColor) {
    with_current_ctx(|ctx| ctx.highlight(color));
}

/// Disable filling.
pub fn no_fill() {
    with_current_ctx(|ctx| ctx.no_fill());
}

/// Set the stroke gray level (`0` = black, `127` = white).
pub fn stroke(gray: u8) {
    with_current_ctx(|ctx| ctx.stroke(gray));
}

/// Set the stroke width in canvas pixels (default `1.0`).
pub fn stroke_weight(w: f32) {
    with_current_ctx(|ctx| ctx.stroke_weight(w));
}

/// Set the stroke cap style for [`line`].
pub fn stroke_cap(cap: StrokeCap) {
    with_current_ctx(|ctx| ctx.stroke_cap(cap));
}

/// Disable stroking.
pub fn no_stroke() {
    with_current_ctx(|ctx| ctx.no_stroke());
}

// --- Shapes ---

/// Draw a line from `(x1, y1)` to `(x2, y2)` with the current stroke weight.
pub fn line(x1: f32, y1: f32, x2: f32, y2: f32) {
    with_current_ctx(|ctx| ctx.line(x1, y1, x2, y2));
}

/// Draw a rectangle under the current [`RectMode`].
pub fn rect(x: f32, y: f32, w: f32, h: f32) {
    with_current_ctx(|ctx| ctx.rect(x, y, w, h));
}

/// Draw a square with side length `extent` under the current [`RectMode`].
pub fn square(x: f32, y: f32, extent: f32) {
    with_current_ctx(|ctx| ctx.square(x, y, extent));
}

/// Draw a circle with diameter `d` under the current [`EllipseMode`].
pub fn circle(x: f32, y: f32, d: f32) {
    with_current_ctx(|ctx| ctx.circle(x, y, d));
}

/// Draw an ellipse under the current [`EllipseMode`].
pub fn ellipse(x: f32, y: f32, w: f32, h: f32) {
    with_current_ctx(|ctx| ctx.ellipse(x, y, w, h));
}

// --- Drawing modes ---

/// Set how [`rect`] and [`square`] interpret their arguments.
pub fn rect_mode(mode: RectMode) {
    with_current_ctx(|ctx| ctx.rect_mode(mode));
}

/// Set how [`ellipse`] and [`circle`] interpret their arguments.
pub fn ellipse_mode(mode: EllipseMode) {
    with_current_ctx(|ctx| ctx.ellipse_mode(mode));
}

// --- Transform stack ---

/// Push a copy of the current transformation matrix onto the stack.
pub fn push() {
    with_current_ctx(|ctx| ctx.push());
}

/// Pop the top transformation matrix from the stack.
pub fn pop() {
    with_current_ctx(|ctx| ctx.pop());
}

/// Translate the coordinate system by `(x, y)` pixels.
pub fn translate(x: f32, y: f32) {
    with_current_ctx(|ctx| ctx.translate(x, y));
}

/// Rotate the coordinate system by `angle` radians (positive = clockwise).
pub fn rotate(angle: f32) {
    with_current_ctx(|ctx| ctx.rotate(angle));
}

/// Scale the coordinate system by `(x, y)`.
pub fn scale(x: f32, y: f32) {
    with_current_ctx(|ctx| ctx.scale(x, y));
}

/// Scale the coordinate system uniformly by `s`.
pub fn scale_uniform(s: f32) {
    with_current_ctx(|ctx| ctx.scale_uniform(s));
}

// --- Post-processing ---

/// Enable dithering to `colors` gray levels (`2..=16`) using `algorithm`.
pub fn dither(algorithm: DitherAlgorithm, colors: u8) {
    with_current_ctx(|ctx| ctx.dither(algorithm, colors));
}

/// Shift the ordered dither threshold map (`Bayer` / `BlueNoise`) by `(x, y)`
/// pixels with wraparound. Ignored by `DitherAlgorithm::Floyd`.
pub fn dither_offset(x: i32, y: i32) {
    with_current_ctx(|ctx| ctx.dither_offset(x, y));
}

/// Set the per-draw ordered dither (`Bayer` or `BlueNoise`) and gray level
/// count (`2..=16`) for shapes and draws emitted after this call.
///
/// `DitherAlgorithm::Floyd` is global-only and ignored with a one-time
/// diagnostic. Use [`no_dither_for`] for explicitly undithered full-128-gray
/// regions and [`dither_for_reset`] to return to untagged (global [`dither`]).
pub fn dither_for(algorithm: DitherAlgorithm, colors: u8) {
    with_current_ctx(|ctx| ctx.dither_for(algorithm, colors));
}

/// Explicitly disable dithering for subsequent draws so their pixels keep full
/// 128 gray levels even when global [`dither`] is active.
pub fn no_dither_for() {
    with_current_ctx(|ctx| ctx.no_dither_for());
}

/// Clear the per-draw dither override back to untagged so subsequent draws
/// inherit the global [`dither`] setting (if any).
pub fn dither_for_reset() {
    with_current_ctx(|ctx| ctx.dither_for_reset());
}

// --- GPU ---

/// Apply `shader` to everything drawn so far in the current frame.
///
/// Anything drawn afterwards lands on top untouched, and multiple calls chain
/// in order.
pub fn draw_shader(shader: &PixelShader) {
    with_current_ctx(|ctx| ctx.draw_shader(shader));
}

/// Draw `count` 1x1 pixel points using `shader` (`PointList`).
pub fn draw_points(shader: &RenderShader, count: u32) {
    with_current_ctx(|ctx| ctx.draw_points(shader, count));
}

/// Draw `vertex_count` vertices as line segments (`LineList`, 2 vertices per line).
pub fn draw_lines(shader: &RenderShader, vertex_count: u32) {
    with_current_ctx(|ctx| ctx.draw_lines(shader, vertex_count));
}

/// Draw `vertex_count` vertices as triangles (`TriangleList`, 3 vertices per triangle).
pub fn draw_triangles(shader: &RenderShader, vertex_count: u32) {
    with_current_ctx(|ctx| ctx.draw_triangles(shader, vertex_count));
}

/// Instanced point draw: invokes `vertex(index, instance)` for `0..vertex_count` x `0..instances`.
pub fn draw_points_instanced(shader: &RenderShader, vertex_count: u32, instances: u32) {
    with_current_ctx(|ctx| ctx.draw_points_instanced(shader, vertex_count, instances));
}

/// Instanced line-list draw: invokes `vertex(index, instance)` for `0..vertex_count` x `0..instances`.
pub fn draw_lines_instanced(shader: &RenderShader, vertex_count: u32, instances: u32) {
    with_current_ctx(|ctx| ctx.draw_lines_instanced(shader, vertex_count, instances));
}

/// Instanced triangle-list draw: invokes `vertex(index, instance)` for `0..vertex_count` x `0..instances`.
pub fn draw_triangles_instanced(shader: &RenderShader, vertex_count: u32, instances: u32) {
    with_current_ctx(|ctx| ctx.draw_triangles_instanced(shader, vertex_count, instances));
}

/// Expand each of `count` vertices into a square of `quad_size` canvas pixels centered
/// on the vertex, copying its `Varyings` to all four corners.
pub fn draw_quads(shader: &RenderShader, count: u32, quad_size: f32) {
    with_current_ctx(|ctx| ctx.draw_quads(shader, count, quad_size));
}

/// Instanced sized-quad draw: expands each `(index, instance)` vertex into a
/// square of `quad_size` canvas pixels centered on the vertex.
pub fn draw_quads_instanced(
    shader: &RenderShader,
    vertex_count: u32,
    instances: u32,
    quad_size: f32,
) {
    with_current_ctx(|ctx| ctx.draw_quads_instanced(shader, vertex_count, instances, quad_size));
}

/// Run `shader` for 1D compute invocations `id.x in 0..count` (`id.y = 0, id.z = 0`).
/// Valid in both `setup()` and `draw()`.
pub fn dispatch(shader: &ComputeShader, count: u32) {
    with_current_ctx(|ctx| ctx.dispatch(shader, count));
}

/// Run `shader` for 2D compute invocations `id.x in 0..w`, `id.y in 0..h` (`id.z = 0`).
/// Valid in both `setup()` and `draw()`.
pub fn dispatch_2d(shader: &ComputeShader, w: u32, h: u32) {
    with_current_ctx(|ctx| ctx.dispatch_2d(shader, w, h));
}

/// Run `shader` for 3D compute invocations `id.x in 0..x`, `id.y in 0..y`, `id.z in 0..z`.
/// Valid in both `setup()` and `draw()`.
pub fn dispatch_3d(shader: &ComputeShader, x: u32, y: u32, z: u32) {
    with_current_ctx(|ctx| ctx.dispatch_3d(shader, x, y, z));
}

/// Clear the 3D depth buffer mid-frame for clip-space [`RenderShader`] draws.
pub fn clear_depth() {
    with_current_ctx(|ctx| ctx.clear_depth());
}

/// Copy the current canvas (128-level grey + highlight layer) in draw order
/// into one reusable internal [`Texture`] and return its handle.
pub fn canvas_to_texture() -> Texture {
    with_current_ctx(|ctx| ctx.canvas_to_texture())
}

/// Copy the current canvas (128-level grey + highlight layer) in draw order
/// into a freshly allocated [`Texture`].
pub fn canvas_to_texture_new() -> Texture {
    with_current_ctx(|ctx| ctx.canvas_to_texture_new())
}

/// Copy `texture` onto the canvas in exact draw order, restoring both
/// 128-level grey values and the highlight layer.
pub fn texture_to_canvas(texture: &Texture) {
    with_current_ctx(|ctx| ctx.texture_to_canvas(texture));
}

// --- GIF export ---

/// Record the next `frames` frames as an animated GIF at `fps` frames per second.
pub fn save_gif(fps: u16, frames: u64, mode: GifMode) {
    with_current_ctx(|ctx| ctx.save_gif(fps, frames, mode));
}

/// Like [`save_gif`], but writes to an explicit file `path`.
pub fn save_gif_to(path: &str, fps: u16, frames: u64, mode: GifMode) -> std::io::Result<()> {
    with_current_ctx(|ctx| ctx.save_gif_to(path, fps, frames, mode))
}

/// Whether a GIF recording is currently active.
pub fn is_recording_gif() -> bool {
    with_current_ctx(|ctx| ctx.is_recording_gif())
}

// --- Images ---

/// Draw the image file at `path` at `(x, y)` at its natural pixel size.
pub fn image(path: &str, x: f32, y: f32) {
    with_current_ctx(|ctx| ctx.image(path, x, y));
}

/// Draw the image file at `path` at `(x, y)` scaled to `w` x `h` canvas pixels.
pub fn image_size(path: &str, x: f32, y: f32, w: f32, h: f32) {
    with_current_ctx(|ctx| ctx.image_size(path, x, y, w, h));
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[should_panic(expected = "only be called inside Sketch::setup or Sketch::draw")]
    fn calling_outside_setup_or_draw_panics_clearly() {
        rect(0.0, 0.0, 10.0, 10.0);
    }

    #[test]
    fn plain_functions_drive_active_context_and_restore_it() {
        let mut ctx = Context::new(64, 48);
        ctx.frame_count = 7;
        ctx.mouse_x = 12.5;
        ctx.mouse_y = 24.5;
        ctx.mouse_pressed = true;
        ctx.enable_log_capture();

        with_context(&mut ctx, || {
            assert_eq!(width(), 64);
            assert_eq!(height(), 48);
            assert_eq!(frame_count(), 7);
            assert_eq!(mouse_x(), 12.5);
            assert_eq!(mouse_y(), 24.5);
            assert!(mouse_pressed());

            background(10);
            no_stroke();
            fill(100);
            push();
            translate(5.0, 6.0);
            rect(0.0, 0.0, 10.0, 10.0);
            pop();
            dur(30);
            zoom(3.0);
            dither(DitherAlgorithm::Bayer, 4);
            dither_offset(3, -2);
            dither_for(DitherAlgorithm::BlueNoise, 6);
            no_dither_for();
            dither_for_reset();
            dither_for(DitherAlgorithm::BlueNoise, 5);
            log("hello plain api");
        });

        assert_eq!(ctx.duration(), Some(30));
        assert_eq!(ctx.zoom_factor(), 3.0);
        assert_eq!(ctx.dither_config(), Some((DitherAlgorithm::Bayer, 4)));
        assert_eq!(ctx.dither_offset_config(), (3, -2));
        assert_eq!(
            ctx.dither_for_config(),
            crate::dither::DitherTag::BlueNoise(5)
        );
        assert_eq!(ctx.take_logs(), vec!["hello plain api"]);
        let (_, fills, strokes, _) = ctx.take_commands();
        assert_eq!(fills.len(), 6);
        assert_eq!(fills[0].pos, [5.0, 6.0]);
        assert!(strokes.is_empty());
    }

    #[test]
    fn context_is_restored_after_panic_inside_with_context() {
        let mut ctx = Context::new(32, 32);
        let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            with_context(&mut ctx, || {
                dur(12);
                panic!("boom");
            });
        }));
        assert!(res.is_err());
        assert_eq!(ctx.duration(), Some(12));
        // Context must no longer be installed after unwind
        let outside = std::panic::catch_unwind(width);
        assert!(outside.is_err());
    }

    #[test]
    fn mouse_coords_ignore_transform_stack() {
        let mut ctx = Context::new(64, 48);
        ctx.mouse_x = 18.5;
        ctx.mouse_y = 27.25;

        with_context(&mut ctx, || {
            push();
            translate(20.0, 10.0);
            rotate(45.0);
            scale(2.0, 0.5);
            assert_eq!(mouse_x(), 18.5);
            assert_eq!(mouse_y(), 27.25);
            pop();
            assert_eq!(mouse_x(), 18.5);
            assert_eq!(mouse_y(), 27.25);
        });
    }

    #[test]
    fn log_display_impl_can_query_context_without_reentrancy_panic() {
        struct FrameLabel;
        impl std::fmt::Display for FrameLabel {
            fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                write!(f, "frame={}", frame_count())
            }
        }

        let mut ctx = Context::new(32, 32);
        ctx.frame_count = 9;
        ctx.enable_log_capture();
        with_context(&mut ctx, || {
            log(FrameLabel);
        });
        assert_eq!(ctx.take_logs(), vec!["frame=9"]);
    }
}
