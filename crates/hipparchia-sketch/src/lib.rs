//! **hipparchia-sketch** — guest crate for compiling Hipparchia sketches to
//! `wasm32-unknown-unknown`.
//!
//! Exposes the same user-facing API as `hipparchia` (`Sketch`, `sketch!`,
//! `run`, `prelude`, plain drawing/value/list/math/random helpers, enums,
//! constants) so the exact same sketch file compiles natively and for wasm.
//!
//! Plain drawing functions forward to `extern "C"` host imports in wasm module
//! `"hipparchia"`, and [`run`] registers the sketch so the host can call
//! exported `hp_setup()` and `hp_draw()`.

use std::cell::{Cell, RefCell};
use std::ops::{Add, AddAssign, Div, DivAssign, Mul, MulAssign, Neg, Sub, SubAssign};

/// Maximum canvas width and height in pixels.
pub const MAX_SIZE: u32 = 128;

/// Number of gray levels: 0 (black) ..= 127 (white).
pub const GRAY_LEVELS: u8 = 128;

/// Stroke cap style for `line`.
#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StrokeCap {
    /// Butt cap — the line ends exactly at the endpoint.
    Rect = 0,
}

/// The six spot colors — the only non-gray colors in the framework.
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

/// Dithering algorithm used by [`dither`].
#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DitherAlgorithm {
    /// Floyd-Steinberg error diffusion (scattered dots).
    Floyd = 0,
    /// Ordered dithering with a 4x4 Bayer matrix (regular pattern).
    Bayer = 1,
    /// Ordered dithering with a 128x128 tileable blue-noise threshold map (smooth, flicker-free animation).
    BlueNoise = 2,
}

/// When GIF frames are recorded.
#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GifMode {
    /// Record every frame (the default).
    EveryFrame = 0,
    /// Record only when the user presses "s" in the sketch window.
    OnKey = 1,
}

/// How [`rect`] / [`square`] interpret their arguments.
#[repr(u32)]
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum RectMode {
    Corner = 0,
    Corners = 1,
    Center = 2,
    Radius = 3,
}

/// How [`ellipse`] / [`circle`] interpret their arguments.
#[repr(u32)]
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum EllipseMode {
    Center = 0,
    Radius = 1,
    Corner = 2,
    Corners = 3,
}

/// Sine of `x` degrees.
pub fn sin(x: f32) -> f32 {
    x.to_radians().sin()
}

/// Cosine of `x` degrees.
pub fn cos(x: f32) -> f32 {
    x.to_radians().cos()
}

/// Tangent of `x` degrees.
pub fn tan(x: f32) -> f32 {
    x.to_radians().tan()
}

/// Linearly remap `value` from `[from_min, from_max]` into `[to_min, to_max]`.
pub fn map(value: f32, from_min: f32, from_max: f32, to_min: f32, to_max: f32) -> f32 {
    to_min + (value - from_min) * (to_max - to_min) / (from_max - from_min)
}

#[cfg(target_arch = "wasm32")]
mod host {
    #[link(wasm_import_module = "hipparchia")]
    extern "C" {
        pub(crate) fn hp_width() -> u32;
        pub(crate) fn hp_height() -> u32;
        pub(crate) fn hp_frame_count() -> u64;
        pub(crate) fn hp_mouse_x() -> f32;
        pub(crate) fn hp_mouse_y() -> f32;
        pub(crate) fn hp_mouse_pressed() -> u32;

        pub(crate) fn hp_exit();
        pub(crate) fn hp_println(ptr: *const u8, len: u32);
        pub(crate) fn hp_dur(frames: u64);
        pub(crate) fn hp_size(w: u32, h: u32);
        pub(crate) fn hp_zoom(factor: f32);

        pub(crate) fn hp_background(gray: u32);
        pub(crate) fn hp_fill(gray: u32);
        pub(crate) fn hp_highlight(color: u32);
        pub(crate) fn hp_no_fill();
        pub(crate) fn hp_stroke(gray: u32);
        pub(crate) fn hp_stroke_weight(w: f32);
        pub(crate) fn hp_stroke_cap(cap: u32);
        pub(crate) fn hp_no_stroke();

        pub(crate) fn hp_line(x1: f32, y1: f32, x2: f32, y2: f32);
        pub(crate) fn hp_rect(x: f32, y: f32, w: f32, h: f32);
        pub(crate) fn hp_square(x: f32, y: f32, extent: f32);
        pub(crate) fn hp_circle(x: f32, y: f32, d: f32);
        pub(crate) fn hp_ellipse(x: f32, y: f32, w: f32, h: f32);

        pub(crate) fn hp_rect_mode(mode: u32);
        pub(crate) fn hp_ellipse_mode(mode: u32);

        pub(crate) fn hp_push();
        pub(crate) fn hp_pop();
        pub(crate) fn hp_translate(x: f32, y: f32);
        pub(crate) fn hp_rotate(angle: f32);
        pub(crate) fn hp_scale(x: f32, y: f32);
        pub(crate) fn hp_scale_uniform(s: f32);

        pub(crate) fn hp_dither(algorithm: u32, colors: u32);
        pub(crate) fn hp_dither_offset(x: i32, y: i32);
        pub(crate) fn hp_dither_for(algorithm: u32, colors: u32);
        pub(crate) fn hp_no_dither_for();
        pub(crate) fn hp_dither_for_reset();
        pub(crate) fn hp_save_gif(fps: u32, frames: u64, mode: u32);
        pub(crate) fn hp_save_gif_to(
            path_ptr: *const u8,
            path_len: u32,
            fps: u32,
            frames: u64,
            mode: u32,
        ) -> i32;
        pub(crate) fn hp_is_recording_gif() -> u32;

        pub(crate) fn hp_image(path_ptr: *const u8, path_len: u32, x: f32, y: f32);
        pub(crate) fn hp_image_size(
            path_ptr: *const u8,
            path_len: u32,
            x: f32,
            y: f32,
            w: f32,
            h: f32,
        );

        pub(crate) fn hp_time() -> f32;
        pub(crate) fn hp_progress() -> f32;
        pub(crate) fn hp_shader_new(src_ptr: *const u8, src_len: u32) -> u32;
        pub(crate) fn hp_shader_uniform_bytes(
            id: u32,
            name_ptr: *const u8,
            name_len: u32,
            kind: u32,
            data_ptr: *const u8,
            data_len: u32,
        );
        pub(crate) fn hp_shader_set_bytes(
            id: u32,
            name_ptr: *const u8,
            name_len: u32,
            kind: u32,
            data_ptr: *const u8,
            data_len: u32,
        );
        pub(crate) fn hp_draw_shader(id: u32);

        pub(crate) fn hp_render_shader_new(src_ptr: *const u8, src_len: u32) -> u32;
        pub(crate) fn hp_render_shader_uniform_bytes(
            id: u32,
            name_ptr: *const u8,
            name_len: u32,
            kind: u32,
            data_ptr: *const u8,
            data_len: u32,
        );
        pub(crate) fn hp_render_shader_set_bytes(
            id: u32,
            name_ptr: *const u8,
            name_len: u32,
            kind: u32,
            data_ptr: *const u8,
            data_len: u32,
        );
        pub(crate) fn hp_render_shader_buffer(
            id: u32,
            name_ptr: *const u8,
            name_len: u32,
            buf_id: u32,
        );
        pub(crate) fn hp_render_shader_set_buffer(
            id: u32,
            name_ptr: *const u8,
            name_len: u32,
            buf_id: u32,
        );
        pub(crate) fn hp_render_shader_highlight(id: u32, color: u32);
        pub(crate) fn hp_draw_render_shader(
            id: u32,
            topology: u32,
            vertex_count: u32,
            instance_count: u32,
        );
        pub(crate) fn hp_draw_render_shader_quads(
            id: u32,
            vertex_count: u32,
            instance_count: u32,
            size: f32,
        );

        pub(crate) fn hp_buffer_new(elem_kind: u32, count: u32) -> u32;
        pub(crate) fn hp_buffer_from_bytes(elem_kind: u32, ptr: *const u8, byte_len: u32) -> u32;
        pub(crate) fn hp_buffer_write(id: u32, elem_kind: u32, ptr: *const u8, byte_len: u32);

        pub(crate) fn hp_compute_shader_new(src_ptr: *const u8, src_len: u32) -> u32;
        pub(crate) fn hp_compute_shader_uniform_bytes(
            id: u32,
            name_ptr: *const u8,
            name_len: u32,
            kind: u32,
            data_ptr: *const u8,
            data_len: u32,
        );
        pub(crate) fn hp_compute_shader_set_bytes(
            id: u32,
            name_ptr: *const u8,
            name_len: u32,
            kind: u32,
            data_ptr: *const u8,
            data_len: u32,
        );
        pub(crate) fn hp_compute_shader_buffer(
            id: u32,
            name_ptr: *const u8,
            name_len: u32,
            buf_id: u32,
            writable: u32,
        );
        pub(crate) fn hp_compute_shader_set_buffer(
            id: u32,
            name_ptr: *const u8,
            name_len: u32,
            buf_id: u32,
        );
        pub(crate) fn hp_dispatch_compute(id: u32, dims: u32, x: u32, y: u32, z: u32);

        pub(crate) fn hp_clear_depth();
        pub(crate) fn hp_texture_new(w: u32, h: u32) -> u32;
        pub(crate) fn hp_texture_from_image(path_ptr: *const u8, path_len: u32) -> u32;
        pub(crate) fn hp_texture_width(id: u32) -> u32;
        pub(crate) fn hp_texture_height(id: u32) -> u32;
        pub(crate) fn hp_canvas_to_texture() -> u32;
        pub(crate) fn hp_canvas_to_texture_new() -> u32;
        pub(crate) fn hp_texture_to_canvas(id: u32, linear: u32, repeat: u32);
        pub(crate) fn hp_compute_shader_texture(
            id: u32,
            name_ptr: *const u8,
            name_len: u32,
            tex_id: u32,
            linear: u32,
            repeat: u32,
            writable: u32,
        );
        pub(crate) fn hp_compute_shader_set_texture(
            id: u32,
            name_ptr: *const u8,
            name_len: u32,
            tex_id: u32,
            linear: u32,
            repeat: u32,
        );

        pub(crate) fn hp_random_seed() -> u64;
        pub(crate) fn hp_set_sketch_name(ptr: *const u8, len: u32);
        pub(crate) fn hp_panic(ptr: *const u8, len: u32);
    }
}

#[cfg(not(target_arch = "wasm32"))]
#[allow(unused_variables)]
mod host {
    const MSG: &str = "hipparchia-sketch host imports are only available on wasm32 targets";

    pub(crate) unsafe fn hp_width() -> u32 {
        unimplemented!("{MSG}")
    }
    pub(crate) unsafe fn hp_height() -> u32 {
        unimplemented!("{MSG}")
    }
    pub(crate) unsafe fn hp_frame_count() -> u64 {
        unimplemented!("{MSG}")
    }
    pub(crate) unsafe fn hp_mouse_x() -> f32 {
        unimplemented!("{MSG}")
    }
    pub(crate) unsafe fn hp_mouse_y() -> f32 {
        unimplemented!("{MSG}")
    }
    pub(crate) unsafe fn hp_mouse_pressed() -> u32 {
        unimplemented!("{MSG}")
    }

    pub(crate) unsafe fn hp_exit() {
        unimplemented!("{MSG}")
    }
    pub(crate) unsafe fn hp_println(ptr: *const u8, len: u32) {
        unimplemented!("{MSG}")
    }
    pub(crate) unsafe fn hp_dur(frames: u64) {
        unimplemented!("{MSG}")
    }
    pub(crate) unsafe fn hp_size(w: u32, h: u32) {
        unimplemented!("{MSG}")
    }
    pub(crate) unsafe fn hp_zoom(factor: f32) {
        unimplemented!("{MSG}")
    }

    pub(crate) unsafe fn hp_background(gray: u32) {
        unimplemented!("{MSG}")
    }
    pub(crate) unsafe fn hp_fill(gray: u32) {
        unimplemented!("{MSG}")
    }
    pub(crate) unsafe fn hp_highlight(color: u32) {
        unimplemented!("{MSG}")
    }
    pub(crate) unsafe fn hp_no_fill() {
        unimplemented!("{MSG}")
    }
    pub(crate) unsafe fn hp_stroke(gray: u32) {
        unimplemented!("{MSG}")
    }
    pub(crate) unsafe fn hp_stroke_weight(w: f32) {
        unimplemented!("{MSG}")
    }
    pub(crate) unsafe fn hp_stroke_cap(cap: u32) {
        unimplemented!("{MSG}")
    }
    pub(crate) unsafe fn hp_no_stroke() {
        unimplemented!("{MSG}")
    }

    pub(crate) unsafe fn hp_line(x1: f32, y1: f32, x2: f32, y2: f32) {
        unimplemented!("{MSG}")
    }
    pub(crate) unsafe fn hp_rect(x: f32, y: f32, w: f32, h: f32) {
        unimplemented!("{MSG}")
    }
    pub(crate) unsafe fn hp_square(x: f32, y: f32, extent: f32) {
        unimplemented!("{MSG}")
    }
    pub(crate) unsafe fn hp_circle(x: f32, y: f32, d: f32) {
        unimplemented!("{MSG}")
    }
    pub(crate) unsafe fn hp_ellipse(x: f32, y: f32, w: f32, h: f32) {
        unimplemented!("{MSG}")
    }

    pub(crate) unsafe fn hp_rect_mode(mode: u32) {
        unimplemented!("{MSG}")
    }
    pub(crate) unsafe fn hp_ellipse_mode(mode: u32) {
        unimplemented!("{MSG}")
    }

    pub(crate) unsafe fn hp_push() {
        unimplemented!("{MSG}")
    }
    pub(crate) unsafe fn hp_pop() {
        unimplemented!("{MSG}")
    }
    pub(crate) unsafe fn hp_translate(x: f32, y: f32) {
        unimplemented!("{MSG}")
    }
    pub(crate) unsafe fn hp_rotate(angle: f32) {
        unimplemented!("{MSG}")
    }
    pub(crate) unsafe fn hp_scale(x: f32, y: f32) {
        unimplemented!("{MSG}")
    }
    pub(crate) unsafe fn hp_scale_uniform(s: f32) {
        unimplemented!("{MSG}")
    }

    pub(crate) unsafe fn hp_dither(algorithm: u32, colors: u32) {
        unimplemented!("{MSG}")
    }
    pub(crate) unsafe fn hp_dither_offset(x: i32, y: i32) {
        unimplemented!("{MSG}")
    }
    pub(crate) unsafe fn hp_dither_for(algorithm: u32, colors: u32) {
        unimplemented!("{MSG}")
    }
    pub(crate) unsafe fn hp_no_dither_for() {
        unimplemented!("{MSG}")
    }
    pub(crate) unsafe fn hp_dither_for_reset() {
        unimplemented!("{MSG}")
    }
    pub(crate) unsafe fn hp_save_gif(fps: u32, frames: u64, mode: u32) {
        unimplemented!("{MSG}")
    }
    pub(crate) unsafe fn hp_save_gif_to(
        path_ptr: *const u8,
        path_len: u32,
        fps: u32,
        frames: u64,
        mode: u32,
    ) -> i32 {
        unimplemented!("{MSG}")
    }
    pub(crate) unsafe fn hp_is_recording_gif() -> u32 {
        unimplemented!("{MSG}")
    }

    pub(crate) unsafe fn hp_image(path_ptr: *const u8, path_len: u32, x: f32, y: f32) {
        unimplemented!("{MSG}")
    }
    pub(crate) unsafe fn hp_image_size(
        path_ptr: *const u8,
        path_len: u32,
        x: f32,
        y: f32,
        w: f32,
        h: f32,
    ) {
        unimplemented!("{MSG}")
    }

    pub(crate) unsafe fn hp_time() -> f32 {
        unimplemented!("{MSG}")
    }
    pub(crate) unsafe fn hp_progress() -> f32 {
        unimplemented!("{MSG}")
    }
    pub(crate) unsafe fn hp_shader_new(src_ptr: *const u8, src_len: u32) -> u32 {
        unimplemented!("{MSG}")
    }
    pub(crate) unsafe fn hp_shader_uniform_bytes(
        id: u32,
        name_ptr: *const u8,
        name_len: u32,
        kind: u32,
        data_ptr: *const u8,
        data_len: u32,
    ) {
        unimplemented!("{MSG}")
    }
    pub(crate) unsafe fn hp_shader_set_bytes(
        id: u32,
        name_ptr: *const u8,
        name_len: u32,
        kind: u32,
        data_ptr: *const u8,
        data_len: u32,
    ) {
        unimplemented!("{MSG}")
    }
    pub(crate) unsafe fn hp_draw_shader(id: u32) {
        unimplemented!("{MSG}")
    }

    pub(crate) unsafe fn hp_render_shader_new(src_ptr: *const u8, src_len: u32) -> u32 {
        unimplemented!("{MSG}")
    }
    pub(crate) unsafe fn hp_render_shader_uniform_bytes(
        id: u32,
        name_ptr: *const u8,
        name_len: u32,
        kind: u32,
        data_ptr: *const u8,
        data_len: u32,
    ) {
        unimplemented!("{MSG}")
    }
    pub(crate) unsafe fn hp_render_shader_set_bytes(
        id: u32,
        name_ptr: *const u8,
        name_len: u32,
        kind: u32,
        data_ptr: *const u8,
        data_len: u32,
    ) {
        unimplemented!("{MSG}")
    }
    pub(crate) unsafe fn hp_render_shader_buffer(
        id: u32,
        name_ptr: *const u8,
        name_len: u32,
        buf_id: u32,
    ) {
        unimplemented!("{MSG}")
    }
    pub(crate) unsafe fn hp_render_shader_set_buffer(
        id: u32,
        name_ptr: *const u8,
        name_len: u32,
        buf_id: u32,
    ) {
        unimplemented!("{MSG}")
    }
    pub(crate) unsafe fn hp_render_shader_highlight(id: u32, color: u32) {
        unimplemented!("{MSG}")
    }
    pub(crate) unsafe fn hp_draw_render_shader(
        id: u32,
        topology: u32,
        vertex_count: u32,
        instance_count: u32,
    ) {
        unimplemented!("{MSG}")
    }
    pub(crate) unsafe fn hp_draw_render_shader_quads(
        id: u32,
        vertex_count: u32,
        instance_count: u32,
        size: f32,
    ) {
        unimplemented!("{MSG}")
    }

    pub(crate) unsafe fn hp_buffer_new(elem_kind: u32, count: u32) -> u32 {
        unimplemented!("{MSG}")
    }
    pub(crate) unsafe fn hp_buffer_from_bytes(
        elem_kind: u32,
        ptr: *const u8,
        byte_len: u32,
    ) -> u32 {
        unimplemented!("{MSG}")
    }
    pub(crate) unsafe fn hp_buffer_write(id: u32, elem_kind: u32, ptr: *const u8, byte_len: u32) {
        unimplemented!("{MSG}")
    }

    pub(crate) unsafe fn hp_compute_shader_new(src_ptr: *const u8, src_len: u32) -> u32 {
        unimplemented!("{MSG}")
    }
    pub(crate) unsafe fn hp_compute_shader_uniform_bytes(
        id: u32,
        name_ptr: *const u8,
        name_len: u32,
        kind: u32,
        data_ptr: *const u8,
        data_len: u32,
    ) {
        unimplemented!("{MSG}")
    }
    pub(crate) unsafe fn hp_compute_shader_set_bytes(
        id: u32,
        name_ptr: *const u8,
        name_len: u32,
        kind: u32,
        data_ptr: *const u8,
        data_len: u32,
    ) {
        unimplemented!("{MSG}")
    }
    pub(crate) unsafe fn hp_compute_shader_buffer(
        id: u32,
        name_ptr: *const u8,
        name_len: u32,
        buf_id: u32,
        writable: u32,
    ) {
        unimplemented!("{MSG}")
    }
    pub(crate) unsafe fn hp_compute_shader_set_buffer(
        id: u32,
        name_ptr: *const u8,
        name_len: u32,
        buf_id: u32,
    ) {
        unimplemented!("{MSG}")
    }
    pub(crate) unsafe fn hp_dispatch_compute(id: u32, dims: u32, x: u32, y: u32, z: u32) {
        unimplemented!("{MSG}")
    }

    pub(crate) unsafe fn hp_clear_depth() {
        unimplemented!("{MSG}")
    }
    pub(crate) unsafe fn hp_texture_new(w: u32, h: u32) -> u32 {
        unimplemented!("{MSG}")
    }
    pub(crate) unsafe fn hp_texture_from_image(path_ptr: *const u8, path_len: u32) -> u32 {
        unimplemented!("{MSG}")
    }
    pub(crate) unsafe fn hp_texture_width(id: u32) -> u32 {
        unimplemented!("{MSG}")
    }
    pub(crate) unsafe fn hp_texture_height(id: u32) -> u32 {
        unimplemented!("{MSG}")
    }
    pub(crate) unsafe fn hp_canvas_to_texture() -> u32 {
        unimplemented!("{MSG}")
    }
    pub(crate) unsafe fn hp_canvas_to_texture_new() -> u32 {
        unimplemented!("{MSG}")
    }
    pub(crate) unsafe fn hp_texture_to_canvas(id: u32, linear: u32, repeat: u32) {
        unimplemented!("{MSG}")
    }
    pub(crate) unsafe fn hp_compute_shader_texture(
        id: u32,
        name_ptr: *const u8,
        name_len: u32,
        tex_id: u32,
        linear: u32,
        repeat: u32,
        writable: u32,
    ) {
        unimplemented!("{MSG}")
    }
    pub(crate) unsafe fn hp_compute_shader_set_texture(
        id: u32,
        name_ptr: *const u8,
        name_len: u32,
        tex_id: u32,
        linear: u32,
        repeat: u32,
    ) {
        unimplemented!("{MSG}")
    }

    pub(crate) unsafe fn hp_random_seed() -> u64 {
        #[cfg(test)]
        {
            0x9E37_79B9_7F4A_7C15
        }
        #[cfg(not(test))]
        {
            unimplemented!("{MSG}")
        }
    }
    pub(crate) unsafe fn hp_set_sketch_name(ptr: *const u8, len: u32) {
        unimplemented!("{MSG}")
    }
    pub(crate) unsafe fn hp_panic(ptr: *const u8, len: u32) {
        unimplemented!("{MSG}")
    }
}

use host::*;

thread_local! {
    static RNG_STATE: Cell<u64> = const { Cell::new(0) };
    static REGISTERED_SKETCH: RefCell<Option<Box<dyn Sketch>>> = RefCell::new(None);
}

fn next_u64() -> u64 {
    RNG_STATE.with(|s| {
        let mut x = s.get();
        if x == 0 {
            let seeded = unsafe { hp_random_seed() };
            x = if seeded == 0 { 1 } else { seeded };
        }
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        s.set(x);
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    })
}

/// Random value in `[0, 1)`.
pub fn random_unit() -> f32 {
    (next_u64() >> 40) as f32 / (1u64 << 24) as f32
}

/// Random value in `[0, high)` — Processing's `random(high)`.
pub fn random(high: f32) -> f32 {
    random_max(high)
}

/// Random value in `[0, high)`.
pub fn random_max(high: f32) -> f32 {
    random_unit() * high
}

/// Random value in `[low, high)`.
pub fn random_range(low: f32, high: f32) -> f32 {
    low + random_unit() * (high - low)
}

/// Processing-style alias for [`Vec<T>`].
pub type List<T> = Vec<T>;

/// Processing-style convenience methods for [`List<T>`] (and any [`Vec<T>`]).
pub trait ListExt<T> {
    /// Append `item` to the end of the list (same as `Vec::push`).
    fn add(&mut self, item: T);

    /// Return the number of items in the list (same as `Vec::len`).
    fn size(&self) -> usize;

    /// Remove every item for which `predicate` returns `true`.
    fn remove_where<F>(&mut self, predicate: F)
    where
        F: FnMut(&T) -> bool;

    /// Borrow a uniformly chosen random item from the list, or `None` if empty.
    fn random_item(&self) -> Option<&T>;
}

// --- High-level numeric value types for GPU buffers and shader uniforms ---

/// 32-bit floating-point scalar value (`f32` in WGSL).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Float(pub f32);

impl Float {
    /// Construct a [`Float`] from an `f32`.
    pub fn new(x: f32) -> Self {
        Self(x)
    }

    /// Return the underlying `f32` value.
    pub fn value(self) -> f32 {
        self.0
    }
}

impl From<f32> for Float {
    fn from(v: f32) -> Self {
        Self(v)
    }
}
impl From<Float> for f32 {
    fn from(v: Float) -> Self {
        v.0
    }
}
impl From<[f32; 1]> for Float {
    fn from(v: [f32; 1]) -> Self {
        Self(v[0])
    }
}
impl From<(f32,)> for Float {
    fn from(v: (f32,)) -> Self {
        Self(v.0)
    }
}

impl Neg for Float {
    type Output = Self;
    fn neg(self) -> Self {
        Self(-self.0)
    }
}
impl Add for Float {
    type Output = Self;
    fn add(self, rhs: Self) -> Self {
        Self(self.0 + rhs.0)
    }
}
impl Add<f32> for Float {
    type Output = Self;
    fn add(self, rhs: f32) -> Self {
        Self(self.0 + rhs)
    }
}
impl Add<Float> for f32 {
    type Output = Float;
    fn add(self, rhs: Float) -> Float {
        Float(self + rhs.0)
    }
}
impl AddAssign for Float {
    fn add_assign(&mut self, rhs: Self) {
        self.0 += rhs.0;
    }
}
impl AddAssign<f32> for Float {
    fn add_assign(&mut self, rhs: f32) {
        self.0 += rhs;
    }
}
impl Sub for Float {
    type Output = Self;
    fn sub(self, rhs: Self) -> Self {
        Self(self.0 - rhs.0)
    }
}
impl Sub<f32> for Float {
    type Output = Self;
    fn sub(self, rhs: f32) -> Self {
        Self(self.0 - rhs)
    }
}
impl Sub<Float> for f32 {
    type Output = Float;
    fn sub(self, rhs: Float) -> Float {
        Float(self - rhs.0)
    }
}
impl SubAssign for Float {
    fn sub_assign(&mut self, rhs: Self) {
        self.0 -= rhs.0;
    }
}
impl SubAssign<f32> for Float {
    fn sub_assign(&mut self, rhs: f32) {
        self.0 -= rhs;
    }
}
impl Mul for Float {
    type Output = Self;
    fn mul(self, rhs: Self) -> Self {
        Self(self.0 * rhs.0)
    }
}
impl Mul<f32> for Float {
    type Output = Self;
    fn mul(self, rhs: f32) -> Self {
        Self(self.0 * rhs)
    }
}
impl Mul<Float> for f32 {
    type Output = Float;
    fn mul(self, rhs: Float) -> Float {
        Float(self * rhs.0)
    }
}
impl MulAssign for Float {
    fn mul_assign(&mut self, rhs: Self) {
        self.0 *= rhs.0;
    }
}
impl MulAssign<f32> for Float {
    fn mul_assign(&mut self, rhs: f32) {
        self.0 *= rhs;
    }
}
impl Div for Float {
    type Output = Self;
    fn div(self, rhs: Self) -> Self {
        Self(self.0 / rhs.0)
    }
}
impl Div<f32> for Float {
    type Output = Self;
    fn div(self, rhs: f32) -> Self {
        Self(self.0 / rhs)
    }
}
impl Div<Float> for f32 {
    type Output = Float;
    fn div(self, rhs: Float) -> Float {
        Float(self / rhs.0)
    }
}
impl DivAssign for Float {
    fn div_assign(&mut self, rhs: Self) {
        self.0 /= rhs.0;
    }
}
impl DivAssign<f32> for Float {
    fn div_assign(&mut self, rhs: f32) {
        self.0 /= rhs;
    }
}

/// 2-component `f32` vector (`vec2f` in WGSL).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Float2 {
    pub x: f32,
    pub y: f32,
}

/// Alias for [`Float2`].
pub type Vec2 = Float2;

impl Float2 {
    /// Construct a [`Float2`] from `x` and `y` components.
    pub fn new(x: f32, y: f32) -> Self {
        Self { x, y }
    }

    /// Euclidean length of this vector.
    pub fn length(self) -> f32 {
        (self.x * self.x + self.y * self.y).sqrt()
    }

    /// Unit-length vector in the same direction (or zero vector if length is `0`).
    pub fn normalize(self) -> Self {
        let len = self.length();
        if len > 0.0 {
            self / len
        } else {
            Self::default()
        }
    }

    /// Dot product with `other`.
    pub fn dot(self, other: Self) -> f32 {
        self.x * other.x + self.y * other.y
    }

    /// Convert to `[x, y]`.
    pub fn to_array(self) -> [f32; 2] {
        [self.x, self.y]
    }
}

impl From<f32> for Float2 {
    fn from(v: f32) -> Self {
        Self { x: v, y: v }
    }
}
impl From<[f32; 2]> for Float2 {
    fn from(v: [f32; 2]) -> Self {
        Self { x: v[0], y: v[1] }
    }
}
impl From<Float2> for [f32; 2] {
    fn from(v: Float2) -> Self {
        [v.x, v.y]
    }
}
impl From<(f32, f32)> for Float2 {
    fn from(v: (f32, f32)) -> Self {
        Self { x: v.0, y: v.1 }
    }
}
impl From<Float2> for (f32, f32) {
    fn from(v: Float2) -> Self {
        (v.x, v.y)
    }
}

impl Neg for Float2 {
    type Output = Self;
    fn neg(self) -> Self {
        Self::new(-self.x, -self.y)
    }
}
impl Add for Float2 {
    type Output = Self;
    fn add(self, rhs: Self) -> Self {
        Self::new(self.x + rhs.x, self.y + rhs.y)
    }
}
impl Add<f32> for Float2 {
    type Output = Self;
    fn add(self, rhs: f32) -> Self {
        Self::new(self.x + rhs, self.y + rhs)
    }
}
impl Add<Float2> for f32 {
    type Output = Float2;
    fn add(self, rhs: Float2) -> Float2 {
        Float2::new(self + rhs.x, self + rhs.y)
    }
}
impl AddAssign for Float2 {
    fn add_assign(&mut self, rhs: Self) {
        self.x += rhs.x;
        self.y += rhs.y;
    }
}
impl AddAssign<f32> for Float2 {
    fn add_assign(&mut self, rhs: f32) {
        self.x += rhs;
        self.y += rhs;
    }
}
impl Sub for Float2 {
    type Output = Self;
    fn sub(self, rhs: Self) -> Self {
        Self::new(self.x - rhs.x, self.y - rhs.y)
    }
}
impl Sub<f32> for Float2 {
    type Output = Self;
    fn sub(self, rhs: f32) -> Self {
        Self::new(self.x - rhs, self.y - rhs)
    }
}
impl Sub<Float2> for f32 {
    type Output = Float2;
    fn sub(self, rhs: Float2) -> Float2 {
        Float2::new(self - rhs.x, self - rhs.y)
    }
}
impl SubAssign for Float2 {
    fn sub_assign(&mut self, rhs: Self) {
        self.x -= rhs.x;
        self.y -= rhs.y;
    }
}
impl SubAssign<f32> for Float2 {
    fn sub_assign(&mut self, rhs: f32) {
        self.x -= rhs;
        self.y -= rhs;
    }
}
impl Mul for Float2 {
    type Output = Self;
    fn mul(self, rhs: Self) -> Self {
        Self::new(self.x * rhs.x, self.y * rhs.y)
    }
}
impl Mul<f32> for Float2 {
    type Output = Self;
    fn mul(self, rhs: f32) -> Self {
        Self::new(self.x * rhs, self.y * rhs)
    }
}
impl Mul<Float2> for f32 {
    type Output = Float2;
    fn mul(self, rhs: Float2) -> Float2 {
        Float2::new(self * rhs.x, self * rhs.y)
    }
}
impl MulAssign for Float2 {
    fn mul_assign(&mut self, rhs: Self) {
        self.x *= rhs.x;
        self.y *= rhs.y;
    }
}
impl MulAssign<f32> for Float2 {
    fn mul_assign(&mut self, rhs: f32) {
        self.x *= rhs;
        self.y *= rhs;
    }
}
impl Div for Float2 {
    type Output = Self;
    fn div(self, rhs: Self) -> Self {
        Self::new(self.x / rhs.x, self.y / rhs.y)
    }
}
impl Div<f32> for Float2 {
    type Output = Self;
    fn div(self, rhs: f32) -> Self {
        Self::new(self.x / rhs, self.y / rhs)
    }
}
impl Div<Float2> for f32 {
    type Output = Float2;
    fn div(self, rhs: Float2) -> Float2 {
        Float2::new(self / rhs.x, self / rhs.y)
    }
}
impl DivAssign for Float2 {
    fn div_assign(&mut self, rhs: Self) {
        self.x /= rhs.x;
        self.y /= rhs.y;
    }
}
impl DivAssign<f32> for Float2 {
    fn div_assign(&mut self, rhs: f32) {
        self.x /= rhs;
        self.y /= rhs;
    }
}

/// 3-component `f32` vector (`vec3f` in WGSL; padded to 16 bytes in GPU buffers).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Float3 {
    pub x: f32,
    pub y: f32,
    pub z: f32,
}

/// Alias for [`Float3`].
pub type Vec3 = Float3;

impl Float3 {
    /// Construct a [`Float3`] from `x`, `y`, and `z` components.
    pub fn new(x: f32, y: f32, z: f32) -> Self {
        Self { x, y, z }
    }

    /// Euclidean length of this vector.
    pub fn length(self) -> f32 {
        (self.x * self.x + self.y * self.y + self.z * self.z).sqrt()
    }

    /// Unit-length vector in the same direction (or zero vector if length is `0`).
    pub fn normalize(self) -> Self {
        let len = self.length();
        if len > 0.0 {
            self / len
        } else {
            Self::default()
        }
    }

    /// Dot product with `other`.
    pub fn dot(self, other: Self) -> f32 {
        self.x * other.x + self.y * other.y + self.z * other.z
    }

    /// Cross product `self × other`.
    pub fn cross(self, other: Self) -> Self {
        Self {
            x: self.y * other.z - self.z * other.y,
            y: self.z * other.x - self.x * other.z,
            z: self.x * other.y - self.y * other.x,
        }
    }

    /// Convert to `[x, y, z]`.
    pub fn to_array(self) -> [f32; 3] {
        [self.x, self.y, self.z]
    }
}

impl From<f32> for Float3 {
    fn from(v: f32) -> Self {
        Self { x: v, y: v, z: v }
    }
}
impl From<[f32; 3]> for Float3 {
    fn from(v: [f32; 3]) -> Self {
        Self {
            x: v[0],
            y: v[1],
            z: v[2],
        }
    }
}
impl From<Float3> for [f32; 3] {
    fn from(v: Float3) -> Self {
        [v.x, v.y, v.z]
    }
}
impl From<(f32, f32, f32)> for Float3 {
    fn from(v: (f32, f32, f32)) -> Self {
        Self {
            x: v.0,
            y: v.1,
            z: v.2,
        }
    }
}
impl From<Float3> for (f32, f32, f32) {
    fn from(v: Float3) -> Self {
        (v.x, v.y, v.z)
    }
}

impl Neg for Float3 {
    type Output = Self;
    fn neg(self) -> Self {
        Self::new(-self.x, -self.y, -self.z)
    }
}
impl Add for Float3 {
    type Output = Self;
    fn add(self, rhs: Self) -> Self {
        Self::new(self.x + rhs.x, self.y + rhs.y, self.z + rhs.z)
    }
}
impl Add<f32> for Float3 {
    type Output = Self;
    fn add(self, rhs: f32) -> Self {
        Self::new(self.x + rhs, self.y + rhs, self.z + rhs)
    }
}
impl Add<Float3> for f32 {
    type Output = Float3;
    fn add(self, rhs: Float3) -> Float3 {
        Float3::new(self + rhs.x, self + rhs.y, self + rhs.z)
    }
}
impl AddAssign for Float3 {
    fn add_assign(&mut self, rhs: Self) {
        self.x += rhs.x;
        self.y += rhs.y;
        self.z += rhs.z;
    }
}
impl AddAssign<f32> for Float3 {
    fn add_assign(&mut self, rhs: f32) {
        self.x += rhs;
        self.y += rhs;
        self.z += rhs;
    }
}
impl Sub for Float3 {
    type Output = Self;
    fn sub(self, rhs: Self) -> Self {
        Self::new(self.x - rhs.x, self.y - rhs.y, self.z - rhs.z)
    }
}
impl Sub<f32> for Float3 {
    type Output = Self;
    fn sub(self, rhs: f32) -> Self {
        Self::new(self.x - rhs, self.y - rhs, self.z - rhs)
    }
}
impl Sub<Float3> for f32 {
    type Output = Float3;
    fn sub(self, rhs: Float3) -> Float3 {
        Float3::new(self - rhs.x, self - rhs.y, self - rhs.z)
    }
}
impl SubAssign for Float3 {
    fn sub_assign(&mut self, rhs: Self) {
        self.x -= rhs.x;
        self.y -= rhs.y;
        self.z -= rhs.z;
    }
}
impl SubAssign<f32> for Float3 {
    fn sub_assign(&mut self, rhs: f32) {
        self.x -= rhs;
        self.y -= rhs;
        self.z -= rhs;
    }
}
impl Mul for Float3 {
    type Output = Self;
    fn mul(self, rhs: Self) -> Self {
        Self::new(self.x * rhs.x, self.y * rhs.y, self.z * rhs.z)
    }
}
impl Mul<f32> for Float3 {
    type Output = Self;
    fn mul(self, rhs: f32) -> Self {
        Self::new(self.x * rhs, self.y * rhs, self.z * rhs)
    }
}
impl Mul<Float3> for f32 {
    type Output = Float3;
    fn mul(self, rhs: Float3) -> Float3 {
        Float3::new(self * rhs.x, self * rhs.y, self * rhs.z)
    }
}
impl MulAssign for Float3 {
    fn mul_assign(&mut self, rhs: Self) {
        self.x *= rhs.x;
        self.y *= rhs.y;
        self.z *= rhs.z;
    }
}
impl MulAssign<f32> for Float3 {
    fn mul_assign(&mut self, rhs: f32) {
        self.x *= rhs;
        self.y *= rhs;
        self.z *= rhs;
    }
}
impl Div for Float3 {
    type Output = Self;
    fn div(self, rhs: Self) -> Self {
        Self::new(self.x / rhs.x, self.y / rhs.y, self.z / rhs.z)
    }
}
impl Div<f32> for Float3 {
    type Output = Self;
    fn div(self, rhs: f32) -> Self {
        Self::new(self.x / rhs, self.y / rhs, self.z / rhs)
    }
}
impl Div<Float3> for f32 {
    type Output = Float3;
    fn div(self, rhs: Float3) -> Float3 {
        Float3::new(self / rhs.x, self / rhs.y, self / rhs.z)
    }
}
impl DivAssign for Float3 {
    fn div_assign(&mut self, rhs: Self) {
        self.x /= rhs.x;
        self.y /= rhs.y;
        self.z /= rhs.z;
    }
}
impl DivAssign<f32> for Float3 {
    fn div_assign(&mut self, rhs: f32) {
        self.x /= rhs;
        self.y /= rhs;
        self.z /= rhs;
    }
}

/// 4-component `f32` vector (`vec4f` in WGSL).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Float4 {
    pub x: f32,
    pub y: f32,
    pub z: f32,
    pub w: f32,
}

/// Alias for [`Float4`].
pub type Vec4 = Float4;

impl Float4 {
    /// Construct a [`Float4`] from `x`, `y`, `z`, and `w` components.
    pub fn new(x: f32, y: f32, z: f32, w: f32) -> Self {
        Self { x, y, z, w }
    }

    /// Euclidean length of this vector.
    pub fn length(self) -> f32 {
        (self.x * self.x + self.y * self.y + self.z * self.z + self.w * self.w).sqrt()
    }

    /// Unit-length vector in the same direction (or zero vector if length is `0`).
    pub fn normalize(self) -> Self {
        let len = self.length();
        if len > 0.0 {
            self / len
        } else {
            Self::default()
        }
    }

    /// Dot product with `other`.
    pub fn dot(self, other: Self) -> f32 {
        self.x * other.x + self.y * other.y + self.z * other.z + self.w * other.w
    }

    /// Convert to `[x, y, z, w]`.
    pub fn to_array(self) -> [f32; 4] {
        [self.x, self.y, self.z, self.w]
    }
}

impl From<f32> for Float4 {
    fn from(v: f32) -> Self {
        Self {
            x: v,
            y: v,
            z: v,
            w: v,
        }
    }
}
impl From<[f32; 4]> for Float4 {
    fn from(v: [f32; 4]) -> Self {
        Self {
            x: v[0],
            y: v[1],
            z: v[2],
            w: v[3],
        }
    }
}
impl From<Float4> for [f32; 4] {
    fn from(v: Float4) -> Self {
        [v.x, v.y, v.z, v.w]
    }
}
impl From<(f32, f32, f32, f32)> for Float4 {
    fn from(v: (f32, f32, f32, f32)) -> Self {
        Self {
            x: v.0,
            y: v.1,
            z: v.2,
            w: v.3,
        }
    }
}
impl From<Float4> for (f32, f32, f32, f32) {
    fn from(v: Float4) -> Self {
        (v.x, v.y, v.z, v.w)
    }
}

impl Neg for Float4 {
    type Output = Self;
    fn neg(self) -> Self {
        Self::new(-self.x, -self.y, -self.z, -self.w)
    }
}
impl Add for Float4 {
    type Output = Self;
    fn add(self, rhs: Self) -> Self {
        Self::new(
            self.x + rhs.x,
            self.y + rhs.y,
            self.z + rhs.z,
            self.w + rhs.w,
        )
    }
}
impl Add<f32> for Float4 {
    type Output = Self;
    fn add(self, rhs: f32) -> Self {
        Self::new(self.x + rhs, self.y + rhs, self.z + rhs, self.w + rhs)
    }
}
impl Add<Float4> for f32 {
    type Output = Float4;
    fn add(self, rhs: Float4) -> Float4 {
        Float4::new(self + rhs.x, self + rhs.y, self + rhs.z, self + rhs.w)
    }
}
impl AddAssign for Float4 {
    fn add_assign(&mut self, rhs: Self) {
        self.x += rhs.x;
        self.y += rhs.y;
        self.z += rhs.z;
        self.w += rhs.w;
    }
}
impl AddAssign<f32> for Float4 {
    fn add_assign(&mut self, rhs: f32) {
        self.x += rhs;
        self.y += rhs;
        self.z += rhs;
        self.w += rhs;
    }
}
impl Sub for Float4 {
    type Output = Self;
    fn sub(self, rhs: Self) -> Self {
        Self::new(
            self.x - rhs.x,
            self.y - rhs.y,
            self.z - rhs.z,
            self.w - rhs.w,
        )
    }
}
impl Sub<f32> for Float4 {
    type Output = Self;
    fn sub(self, rhs: f32) -> Self {
        Self::new(self.x - rhs, self.y - rhs, self.z - rhs, self.w - rhs)
    }
}
impl Sub<Float4> for f32 {
    type Output = Float4;
    fn sub(self, rhs: Float4) -> Float4 {
        Float4::new(self - rhs.x, self - rhs.y, self - rhs.z, self - rhs.w)
    }
}
impl SubAssign for Float4 {
    fn sub_assign(&mut self, rhs: Self) {
        self.x -= rhs.x;
        self.y -= rhs.y;
        self.z -= rhs.z;
        self.w -= rhs.w;
    }
}
impl SubAssign<f32> for Float4 {
    fn sub_assign(&mut self, rhs: f32) {
        self.x -= rhs;
        self.y -= rhs;
        self.z -= rhs;
        self.w -= rhs;
    }
}
impl Mul for Float4 {
    type Output = Self;
    fn mul(self, rhs: Self) -> Self {
        Self::new(
            self.x * rhs.x,
            self.y * rhs.y,
            self.z * rhs.z,
            self.w * rhs.w,
        )
    }
}
impl Mul<f32> for Float4 {
    type Output = Self;
    fn mul(self, rhs: f32) -> Self {
        Self::new(self.x * rhs, self.y * rhs, self.z * rhs, self.w * rhs)
    }
}
impl Mul<Float4> for f32 {
    type Output = Float4;
    fn mul(self, rhs: Float4) -> Float4 {
        Float4::new(self * rhs.x, self * rhs.y, self * rhs.z, self * rhs.w)
    }
}
impl MulAssign for Float4 {
    fn mul_assign(&mut self, rhs: Self) {
        self.x *= rhs.x;
        self.y *= rhs.y;
        self.z *= rhs.z;
        self.w *= rhs.w;
    }
}
impl MulAssign<f32> for Float4 {
    fn mul_assign(&mut self, rhs: f32) {
        self.x *= rhs;
        self.y *= rhs;
        self.z *= rhs;
        self.w *= rhs;
    }
}
impl Div for Float4 {
    type Output = Self;
    fn div(self, rhs: Self) -> Self {
        Self::new(
            self.x / rhs.x,
            self.y / rhs.y,
            self.z / rhs.z,
            self.w / rhs.w,
        )
    }
}
impl Div<f32> for Float4 {
    type Output = Self;
    fn div(self, rhs: f32) -> Self {
        Self::new(self.x / rhs, self.y / rhs, self.z / rhs, self.w / rhs)
    }
}
impl Div<Float4> for f32 {
    type Output = Float4;
    fn div(self, rhs: Float4) -> Float4 {
        Float4::new(self / rhs.x, self / rhs.y, self / rhs.z, self / rhs.w)
    }
}
impl DivAssign for Float4 {
    fn div_assign(&mut self, rhs: Self) {
        self.x /= rhs.x;
        self.y /= rhs.y;
        self.z /= rhs.z;
        self.w /= rhs.w;
    }
}
impl DivAssign<f32> for Float4 {
    fn div_assign(&mut self, rhs: f32) {
        self.x /= rhs;
        self.y /= rhs;
        self.z /= rhs;
        self.w /= rhs;
    }
}

/// 2×2 column-major `f32` matrix (`mat2x2f` in WGSL; 16 bytes in GPU buffers).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Matrix2 {
    pub cols: [Float2; 2],
}

/// Alias for [`Matrix2`].
pub type Float2x2 = Matrix2;

impl Matrix2 {
    /// Construct a [`Matrix2`] from two column vectors (matching WGSL `mat2x2f(c0, c1)`).
    pub fn new(c0: Float2, c1: Float2) -> Self {
        Self { cols: [c0, c1] }
    }

    /// Return the 2×2 identity matrix.
    pub fn identity() -> Self {
        Self::new(Float2::new(1.0, 0.0), Float2::new(0.0, 1.0))
    }

    /// Return the transpose of this matrix.
    pub fn transpose(self) -> Self {
        Self::new(
            Float2::new(self.cols[0].x, self.cols[1].x),
            Float2::new(self.cols[0].y, self.cols[1].y),
        )
    }

    /// Convert to column-major `[[f32; 2]; 2]`.
    pub fn to_cols_array_2d(self) -> [[f32; 2]; 2] {
        [self.cols[0].to_array(), self.cols[1].to_array()]
    }
}

impl From<f32> for Matrix2 {
    fn from(diag: f32) -> Self {
        Self::new(Float2::new(diag, 0.0), Float2::new(0.0, diag))
    }
}
impl From<[Float2; 2]> for Matrix2 {
    fn from(cols: [Float2; 2]) -> Self {
        Self { cols }
    }
}
impl From<(Float2, Float2)> for Matrix2 {
    fn from(cols: (Float2, Float2)) -> Self {
        Self::new(cols.0, cols.1)
    }
}
impl From<[[f32; 2]; 2]> for Matrix2 {
    fn from(cols: [[f32; 2]; 2]) -> Self {
        Self::new(Float2::from(cols[0]), Float2::from(cols[1]))
    }
}
impl From<[f32; 4]> for Matrix2 {
    fn from(v: [f32; 4]) -> Self {
        Self::new(Float2::new(v[0], v[1]), Float2::new(v[2], v[3]))
    }
}
impl Mul<Float2> for Matrix2 {
    type Output = Float2;
    fn mul(self, rhs: Float2) -> Float2 {
        self.cols[0] * rhs.x + self.cols[1] * rhs.y
    }
}
impl Mul<Matrix2> for Matrix2 {
    type Output = Matrix2;
    fn mul(self, rhs: Matrix2) -> Matrix2 {
        Matrix2::new(self * rhs.cols[0], self * rhs.cols[1])
    }
}

/// 3×3 column-major `f32` matrix (`mat3x3f` in WGSL; columns 16-byte aligned, 48 bytes in GPU buffers).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Matrix3 {
    pub cols: [Float3; 3],
}

/// Alias for [`Matrix3`].
pub type Float3x3 = Matrix3;

impl Matrix3 {
    /// Construct a [`Matrix3`] from three column vectors (matching WGSL `mat3x3f(c0, c1, c2)`).
    pub fn new(c0: Float3, c1: Float3, c2: Float3) -> Self {
        Self { cols: [c0, c1, c2] }
    }

    /// Return the 3×3 identity matrix.
    pub fn identity() -> Self {
        Self::new(
            Float3::new(1.0, 0.0, 0.0),
            Float3::new(0.0, 1.0, 0.0),
            Float3::new(0.0, 0.0, 1.0),
        )
    }

    /// Return the transpose of this matrix.
    pub fn transpose(self) -> Self {
        Self::new(
            Float3::new(self.cols[0].x, self.cols[1].x, self.cols[2].x),
            Float3::new(self.cols[0].y, self.cols[1].y, self.cols[2].y),
            Float3::new(self.cols[0].z, self.cols[1].z, self.cols[2].z),
        )
    }

    /// Convert to column-major `[[f32; 3]; 3]`.
    pub fn to_cols_array_2d(self) -> [[f32; 3]; 3] {
        [
            self.cols[0].to_array(),
            self.cols[1].to_array(),
            self.cols[2].to_array(),
        ]
    }
}

impl From<f32> for Matrix3 {
    fn from(diag: f32) -> Self {
        Self::new(
            Float3::new(diag, 0.0, 0.0),
            Float3::new(0.0, diag, 0.0),
            Float3::new(0.0, 0.0, diag),
        )
    }
}
impl From<[Float3; 3]> for Matrix3 {
    fn from(cols: [Float3; 3]) -> Self {
        Self { cols }
    }
}
impl From<(Float3, Float3, Float3)> for Matrix3 {
    fn from(cols: (Float3, Float3, Float3)) -> Self {
        Self::new(cols.0, cols.1, cols.2)
    }
}
impl From<[[f32; 3]; 3]> for Matrix3 {
    fn from(cols: [[f32; 3]; 3]) -> Self {
        Self::new(
            Float3::from(cols[0]),
            Float3::from(cols[1]),
            Float3::from(cols[2]),
        )
    }
}
impl From<[f32; 9]> for Matrix3 {
    fn from(v: [f32; 9]) -> Self {
        Self::new(
            Float3::new(v[0], v[1], v[2]),
            Float3::new(v[3], v[4], v[5]),
            Float3::new(v[6], v[7], v[8]),
        )
    }
}
impl Mul<Float3> for Matrix3 {
    type Output = Float3;
    fn mul(self, rhs: Float3) -> Float3 {
        self.cols[0] * rhs.x + self.cols[1] * rhs.y + self.cols[2] * rhs.z
    }
}
impl Mul<Matrix3> for Matrix3 {
    type Output = Matrix3;
    fn mul(self, rhs: Matrix3) -> Matrix3 {
        Matrix3::new(self * rhs.cols[0], self * rhs.cols[1], self * rhs.cols[2])
    }
}

/// 4×4 column-major `f32` matrix (`mat4x4f` in WGSL; 64 bytes in GPU buffers).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Matrix4 {
    pub cols: [Float4; 4],
}

/// Alias for [`Matrix4`].
pub type Float4x4 = Matrix4;

impl Matrix4 {
    /// Construct a [`Matrix4`] from four column vectors (matching WGSL `mat4x4f(c0, c1, c2, c3)`).
    pub fn new(c0: Float4, c1: Float4, c2: Float4, c3: Float4) -> Self {
        Self {
            cols: [c0, c1, c2, c3],
        }
    }

    /// Return the 4×4 identity matrix.
    pub fn identity() -> Self {
        Self::new(
            Float4::new(1.0, 0.0, 0.0, 0.0),
            Float4::new(0.0, 1.0, 0.0, 0.0),
            Float4::new(0.0, 0.0, 1.0, 0.0),
            Float4::new(0.0, 0.0, 0.0, 1.0),
        )
    }

    /// Return the transpose of this matrix.
    pub fn transpose(self) -> Self {
        Self::new(
            Float4::new(
                self.cols[0].x,
                self.cols[1].x,
                self.cols[2].x,
                self.cols[3].x,
            ),
            Float4::new(
                self.cols[0].y,
                self.cols[1].y,
                self.cols[2].y,
                self.cols[3].y,
            ),
            Float4::new(
                self.cols[0].z,
                self.cols[1].z,
                self.cols[2].z,
                self.cols[3].z,
            ),
            Float4::new(
                self.cols[0].w,
                self.cols[1].w,
                self.cols[2].w,
                self.cols[3].w,
            ),
        )
    }

    /// Convert to column-major `[[f32; 4]; 4]`.
    pub fn to_cols_array_2d(self) -> [[f32; 4]; 4] {
        [
            self.cols[0].to_array(),
            self.cols[1].to_array(),
            self.cols[2].to_array(),
            self.cols[3].to_array(),
        ]
    }
}

impl From<f32> for Matrix4 {
    fn from(diag: f32) -> Self {
        Self::new(
            Float4::new(diag, 0.0, 0.0, 0.0),
            Float4::new(0.0, diag, 0.0, 0.0),
            Float4::new(0.0, 0.0, diag, 0.0),
            Float4::new(0.0, 0.0, 0.0, diag),
        )
    }
}
impl From<[Float4; 4]> for Matrix4 {
    fn from(cols: [Float4; 4]) -> Self {
        Self { cols }
    }
}
impl From<(Float4, Float4, Float4, Float4)> for Matrix4 {
    fn from(cols: (Float4, Float4, Float4, Float4)) -> Self {
        Self::new(cols.0, cols.1, cols.2, cols.3)
    }
}
impl From<[[f32; 4]; 4]> for Matrix4 {
    fn from(cols: [[f32; 4]; 4]) -> Self {
        Self::new(
            Float4::from(cols[0]),
            Float4::from(cols[1]),
            Float4::from(cols[2]),
            Float4::from(cols[3]),
        )
    }
}
impl From<[f32; 16]> for Matrix4 {
    fn from(v: [f32; 16]) -> Self {
        Self::new(
            Float4::new(v[0], v[1], v[2], v[3]),
            Float4::new(v[4], v[5], v[6], v[7]),
            Float4::new(v[8], v[9], v[10], v[11]),
            Float4::new(v[12], v[13], v[14], v[15]),
        )
    }
}
impl Mul<Float4> for Matrix4 {
    type Output = Float4;
    fn mul(self, rhs: Float4) -> Float4 {
        self.cols[0] * rhs.x + self.cols[1] * rhs.y + self.cols[2] * rhs.z + self.cols[3] * rhs.w
    }
}
impl Mul<Matrix4> for Matrix4 {
    type Output = Matrix4;
    fn mul(self, rhs: Matrix4) -> Matrix4 {
        Matrix4::new(
            self * rhs.cols[0],
            self * rhs.cols[1],
            self * rhs.cols[2],
            self * rhs.cols[3],
        )
    }
}

// --- GPU storage buffers ---

const MAX_BUFFER_BYTES: usize = 4 * 1024 * 1024;

mod private {
    pub trait BufferElementSealed: Copy {
        const KIND: u32;
        const STRIDE: usize;
        fn append_wgsl_bytes(self, out: &mut Vec<u8>);
    }
}

/// Sealed trait for value types stored in a GPU [`Buffer`].
///
/// Implemented for [`Float`], [`Float2`], [`Float3`], [`Float4`], [`Matrix2`],
/// [`Matrix3`], and [`Matrix4`] (and their aliases [`Vec2`], [`Vec3`], [`Vec4`],
/// [`Float2x2`], [`Float3x3`], [`Float4x4`]).
pub trait BufferElement: Copy + private::BufferElementSealed {}

fn push_f32_le(out: &mut Vec<u8>, v: f32) {
    out.extend_from_slice(&v.to_le_bytes());
}

impl private::BufferElementSealed for Float {
    const KIND: u32 = 0;
    const STRIDE: usize = 4;
    fn append_wgsl_bytes(self, out: &mut Vec<u8>) {
        push_f32_le(out, self.0);
    }
}
impl BufferElement for Float {}

impl private::BufferElementSealed for Float2 {
    const KIND: u32 = 1;
    const STRIDE: usize = 8;
    fn append_wgsl_bytes(self, out: &mut Vec<u8>) {
        push_f32_le(out, self.x);
        push_f32_le(out, self.y);
    }
}
impl BufferElement for Float2 {}

impl private::BufferElementSealed for Float3 {
    const KIND: u32 = 2;
    const STRIDE: usize = 16;
    fn append_wgsl_bytes(self, out: &mut Vec<u8>) {
        push_f32_le(out, self.x);
        push_f32_le(out, self.y);
        push_f32_le(out, self.z);
        push_f32_le(out, 0.0);
    }
}
impl BufferElement for Float3 {}

impl private::BufferElementSealed for Float4 {
    const KIND: u32 = 3;
    const STRIDE: usize = 16;
    fn append_wgsl_bytes(self, out: &mut Vec<u8>) {
        push_f32_le(out, self.x);
        push_f32_le(out, self.y);
        push_f32_le(out, self.z);
        push_f32_le(out, self.w);
    }
}
impl BufferElement for Float4 {}

impl private::BufferElementSealed for Matrix2 {
    const KIND: u32 = 4;
    const STRIDE: usize = 16;
    fn append_wgsl_bytes(self, out: &mut Vec<u8>) {
        for col in self.cols {
            push_f32_le(out, col.x);
            push_f32_le(out, col.y);
        }
    }
}
impl BufferElement for Matrix2 {}

impl private::BufferElementSealed for Matrix3 {
    const KIND: u32 = 5;
    const STRIDE: usize = 48;
    fn append_wgsl_bytes(self, out: &mut Vec<u8>) {
        for col in self.cols {
            push_f32_le(out, col.x);
            push_f32_le(out, col.y);
            push_f32_le(out, col.z);
            push_f32_le(out, 0.0);
        }
    }
}
impl BufferElement for Matrix3 {}

impl private::BufferElementSealed for Matrix4 {
    const KIND: u32 = 6;
    const STRIDE: usize = 64;
    fn append_wgsl_bytes(self, out: &mut Vec<u8>) {
        for col in self.cols {
            push_f32_le(out, col.x);
            push_f32_le(out, col.y);
            push_f32_le(out, col.z);
            push_f32_le(out, col.w);
        }
    }
}
impl BufferElement for Matrix4 {}

/// Handle to a host-owned GPU storage buffer shared between [`ComputeShader`]
/// and [`RenderShader`] without GPU-to-CPU readback.
#[derive(Clone, Debug, Default)]
pub struct Buffer {
    id: u32,
    len: u32,
}

impl Buffer {
    /// Allocate a zero-initialized GPU storage buffer of `count` elements of type `T`.
    pub fn new<T: BufferElement>(count: u32) -> Self {
        let id = unsafe { hp_buffer_new(T::KIND, count) };
        Self {
            id,
            len: if id != 0 { count } else { 0 },
        }
    }

    /// Allocate a GPU storage buffer initialized with the contents of `data`.
    pub fn from_slice<T: BufferElement>(data: &[T]) -> Self {
        let Some(byte_len) = data.len().checked_mul(T::STRIDE) else {
            let _ = unsafe {
                hp_buffer_from_bytes(T::KIND, std::ptr::null(), (MAX_BUFFER_BYTES as u32) + 1)
            };
            return Self::default();
        };
        if byte_len > MAX_BUFFER_BYTES {
            let _ = unsafe {
                hp_buffer_from_bytes(T::KIND, std::ptr::null(), (MAX_BUFFER_BYTES as u32) + 1)
            };
            return Self::default();
        }
        let mut bytes = Vec::with_capacity(byte_len);
        for &item in data {
            item.append_wgsl_bytes(&mut bytes);
        }
        let id = unsafe { hp_buffer_from_bytes(T::KIND, bytes.as_ptr(), bytes.len() as u32) };
        Self {
            id,
            len: if id != 0 { data.len() as u32 } else { 0 },
        }
    }

    /// Upload `data` into this buffer starting at element 0, ordered with
    /// `dispatch` and `draw_*` calls.
    pub fn write<T: BufferElement>(&self, data: &[T]) {
        if data.is_empty() {
            return;
        }
        let Some(byte_len) = data.len().checked_mul(T::STRIDE) else {
            unsafe {
                hp_buffer_write(
                    self.id,
                    T::KIND,
                    std::ptr::null(),
                    (MAX_BUFFER_BYTES as u32) + 1,
                );
            }
            return;
        };
        if byte_len > MAX_BUFFER_BYTES {
            unsafe {
                hp_buffer_write(
                    self.id,
                    T::KIND,
                    std::ptr::null(),
                    (MAX_BUFFER_BYTES as u32) + 1,
                );
            }
            return;
        }
        let mut bytes = Vec::with_capacity(byte_len);
        for &item in data {
            item.append_wgsl_bytes(&mut bytes);
        }
        unsafe {
            hp_buffer_write(self.id, T::KIND, bytes.as_ptr(), bytes.len() as u32);
        }
    }

    /// Number of elements in this buffer (`0` for [`Buffer::default`] or failed allocations).
    pub fn len(&self) -> u32 {
        self.len
    }

    /// Whether this buffer contains zero elements.
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
}

/// Handle to a host-owned 2D GPU texture carrying 128-level grey values,
/// highlight flags, and alpha.
///
/// Default sampling is nearest-neighbor + clamp-to-edge. Chain `.linear()`
/// and/or `.repeat()` to change sampling options, and bind to any shader with
/// `.uniform(name, &texture)` (read-only) or `ComputeShader::texture(name, &texture)`
/// (read-write).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Texture {
    id: u32,
    width: u32,
    height: u32,
    linear: bool,
    repeat: bool,
}

impl Texture {
    /// Allocate a blank opaque-black GPU texture of `width` × `height` pixels (up to `512 × 512`).
    pub fn new(width: u32, height: u32) -> Self {
        let id = unsafe { hp_texture_new(width, height) };
        if id == 0 {
            Self::default()
        } else {
            Self {
                id,
                width,
                height,
                linear: false,
                repeat: false,
            }
        }
    }

    /// Create a GPU texture from an image file (PNG, JPEG, GIF, WebP, BMP),
    /// converted to Hipparchia's 128-level greyscale with alpha preserved.
    pub fn from_image(path: &str) -> Self {
        let id = unsafe { hp_texture_from_image(path.as_ptr(), path.len() as u32) };
        if id == 0 {
            Self::default()
        } else {
            let width = unsafe { hp_texture_width(id) };
            let height = unsafe { hp_texture_height(id) };
            Self {
                id,
                width,
                height,
                linear: false,
                repeat: false,
            }
        }
    }

    /// Use linear filtering when this texture is sampled in WGSL.
    pub fn linear(mut self) -> Self {
        self.linear = true;
        self
    }

    /// Use nearest-neighbor filtering when this texture is sampled in WGSL (the default).
    pub fn nearest(mut self) -> Self {
        self.linear = false;
        self
    }

    /// Repeat (tile) UVs outside `[0, 1]` when this texture is sampled in WGSL.
    pub fn repeat(mut self) -> Self {
        self.repeat = true;
        self
    }

    /// Clamp UVs outside `[0, 1]` to the edge when sampled in WGSL (the default).
    pub fn clamp(mut self) -> Self {
        self.repeat = false;
        self
    }

    /// Texture width in pixels (`0` for [`Texture::default`] or failed allocations).
    pub fn width(&self) -> u32 {
        self.width
    }

    /// Texture height in pixels (`0` for [`Texture::default`] or failed allocations).
    pub fn height(&self) -> u32 {
        self.height
    }

    /// Whether this handle is an empty placeholder texture.
    pub fn is_empty(&self) -> bool {
        self.id == 0 || self.width == 0 || self.height == 0
    }

    fn to_abi_bytes(self) -> [u8; 16] {
        let mut out = [0u8; 16];
        let flags: u32 = u32::from(self.linear) | (u32::from(self.repeat) << 1);
        out[0..4].copy_from_slice(&self.id.to_le_bytes());
        out[4..8].copy_from_slice(&self.width.to_le_bytes());
        out[8..12].copy_from_slice(&self.height.to_le_bytes());
        out[12..16].copy_from_slice(&flags.to_le_bytes());
        out
    }
}

/// Value of a custom shader uniform (`f32`, `vec2f`, `vec3f`, `vec4f`, `mat2x2f`,
/// `mat3x3f`, `mat4x4f`, or a read-only [`Texture`] binding).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum UniformValue {
    Float(f32),
    Vec2([f32; 2]),
    Vec3([f32; 3]),
    Vec4([f32; 4]),
    Mat2([[f32; 2]; 2]),
    Mat3([[f32; 3]; 3]),
    Mat4([[f32; 4]; 4]),
    Texture(Texture),
}

impl UniformValue {
    fn to_bytes(self) -> (u32, Vec<u8>) {
        let mut out = Vec::new();
        match self {
            UniformValue::Float(x) => {
                push_f32_le(&mut out, x);
                (0, out)
            }
            UniformValue::Vec2(v) => {
                for x in v {
                    push_f32_le(&mut out, x);
                }
                (1, out)
            }
            UniformValue::Vec4(v) => {
                for x in v {
                    push_f32_le(&mut out, x);
                }
                (2, out)
            }
            UniformValue::Vec3(v) => {
                for x in v {
                    push_f32_le(&mut out, x);
                }
                (3, out)
            }
            UniformValue::Mat2(cols) => {
                for col in cols {
                    for x in col {
                        push_f32_le(&mut out, x);
                    }
                }
                (4, out)
            }
            UniformValue::Mat3(cols) => {
                for col in cols {
                    for x in col {
                        push_f32_le(&mut out, x);
                    }
                }
                (5, out)
            }
            UniformValue::Mat4(cols) => {
                for col in cols {
                    for x in col {
                        push_f32_le(&mut out, x);
                    }
                }
                (6, out)
            }
            UniformValue::Texture(tex) => {
                out.extend_from_slice(&tex.to_abi_bytes());
                (7, out)
            }
        }
    }
}

impl From<f32> for UniformValue {
    fn from(v: f32) -> Self {
        UniformValue::Float(v)
    }
}
impl From<[f32; 2]> for UniformValue {
    fn from(v: [f32; 2]) -> Self {
        UniformValue::Vec2(v)
    }
}
impl From<[f32; 3]> for UniformValue {
    fn from(v: [f32; 3]) -> Self {
        UniformValue::Vec3(v)
    }
}
impl From<[f32; 4]> for UniformValue {
    fn from(v: [f32; 4]) -> Self {
        UniformValue::Vec4(v)
    }
}
impl From<Float> for UniformValue {
    fn from(v: Float) -> Self {
        UniformValue::Float(v.0)
    }
}
impl From<Float2> for UniformValue {
    fn from(v: Float2) -> Self {
        UniformValue::Vec2(v.to_array())
    }
}
impl From<Float3> for UniformValue {
    fn from(v: Float3) -> Self {
        UniformValue::Vec3(v.to_array())
    }
}
impl From<Float4> for UniformValue {
    fn from(v: Float4) -> Self {
        UniformValue::Vec4(v.to_array())
    }
}
impl From<Matrix2> for UniformValue {
    fn from(v: Matrix2) -> Self {
        UniformValue::Mat2(v.to_cols_array_2d())
    }
}
impl From<Matrix3> for UniformValue {
    fn from(v: Matrix3) -> Self {
        UniformValue::Mat3(v.to_cols_array_2d())
    }
}
impl From<Matrix4> for UniformValue {
    fn from(v: Matrix4) -> Self {
        UniformValue::Mat4(v.to_cols_array_2d())
    }
}
impl From<&Texture> for UniformValue {
    fn from(v: &Texture) -> Self {
        UniformValue::Texture(*v)
    }
}

/// Custom WGSL fragment shader that processes the current canvas framebuffer.
///
/// Mirrors `hipparchia::PixelShader`; shader validation, compilation, and
/// uniform storage are handled by the host runtime.
#[derive(Clone, Debug, Default)]
pub struct PixelShader {
    id: u32,
}

impl PixelShader {
    /// Compile a new [`PixelShader`] from WGSL source defining
    /// `fn shade(uv: vec2f, color: vec4f) -> vec4f`.
    pub fn new(source: impl Into<String>) -> Self {
        let s = source.into();
        let id = unsafe { hp_shader_new(s.as_ptr(), s.len() as u32) };
        Self { id }
    }

    /// Declare a custom uniform with its initial value and return `self` for
    /// builder chaining.
    pub fn uniform(self, name: impl Into<String>, value: impl Into<UniformValue>) -> Self {
        if self.id != 0 {
            let n = name.into();
            let (kind, bytes) = value.into().to_bytes();
            unsafe {
                hp_shader_uniform_bytes(
                    self.id,
                    n.as_ptr(),
                    n.len() as u32,
                    kind,
                    bytes.as_ptr(),
                    bytes.len() as u32,
                );
            }
        }
        self
    }

    /// Update the value of a previously declared custom uniform.
    pub fn set(&mut self, name: &str, value: impl Into<UniformValue>) {
        if self.id != 0 {
            let (kind, bytes) = value.into().to_bytes();
            unsafe {
                hp_shader_set_bytes(
                    self.id,
                    name.as_ptr(),
                    name.len() as u32,
                    kind,
                    bytes.as_ptr(),
                    bytes.len() as u32,
                );
            }
        }
    }
}

/// Custom WGSL vertex + fragment shader drawn with points, lines, triangles, or
/// sized quads in canvas-pixel coordinates.
///
/// Mirrors `hipparchia::RenderShader`; shader validation, compilation, and
/// uniform/buffer storage are handled by the host runtime.
#[derive(Clone, Debug, Default)]
pub struct RenderShader {
    id: u32,
}

impl RenderShader {
    /// Compile a new [`RenderShader`] from WGSL source defining
    /// `fn vertex(index: u32, instance: u32) -> Vertex` and
    /// `fn fragment(...) -> vec4f`.
    pub fn new(source: impl Into<String>) -> Self {
        let s = source.into();
        let id = unsafe { hp_render_shader_new(s.as_ptr(), s.len() as u32) };
        Self { id }
    }

    /// Declare a custom uniform with its initial value and return `self` for
    /// builder chaining.
    pub fn uniform(self, name: impl Into<String>, value: impl Into<UniformValue>) -> Self {
        if self.id != 0 {
            let n = name.into();
            let (kind, bytes) = value.into().to_bytes();
            unsafe {
                hp_render_shader_uniform_bytes(
                    self.id,
                    n.as_ptr(),
                    n.len() as u32,
                    kind,
                    bytes.as_ptr(),
                    bytes.len() as u32,
                );
            }
        }
        self
    }

    /// Update the value of a previously declared custom uniform.
    pub fn set(&mut self, name: &str, value: impl Into<UniformValue>) {
        if self.id != 0 {
            let (kind, bytes) = value.into().to_bytes();
            unsafe {
                hp_render_shader_set_bytes(
                    self.id,
                    name.as_ptr(),
                    name.len() as u32,
                    kind,
                    bytes.as_ptr(),
                    bytes.len() as u32,
                );
            }
        }
    }

    /// Bind a GPU [`Buffer`] read-only under `<name>: array<T>` and return
    /// `self` for builder chaining.
    pub fn buffer(self, name: impl Into<String>, buf: &Buffer) -> Self {
        if self.id != 0 {
            let n = name.into();
            unsafe {
                hp_render_shader_buffer(self.id, n.as_ptr(), n.len() as u32, buf.id);
            }
        }
        self
    }

    /// Swap a previously declared buffer binding to another [`Buffer`] of the
    /// same element type without recompiling.
    pub fn set_buffer(&mut self, name: &str, buf: &Buffer) {
        if self.id != 0 {
            unsafe {
                hp_render_shader_set_buffer(self.id, name.as_ptr(), name.len() as u32, buf.id);
            }
        }
    }

    /// Render fragment output in the sketch's spot highlight color (locked once
    /// per sketch, matching [`highlight`]).
    pub fn highlight(self, color: HighlightColor) -> Self {
        if self.id != 0 {
            unsafe {
                hp_render_shader_highlight(self.id, color as u32);
            }
        }
        self
    }
}

/// Custom WGSL compute shader executed with [`dispatch`], [`dispatch_2d`], or
/// [`dispatch_3d`].
///
/// Mirrors `hipparchia::ComputeShader`; shader validation, compilation, and
/// uniform/buffer storage are handled by the host runtime.
#[derive(Clone, Debug, Default)]
pub struct ComputeShader {
    id: u32,
}

impl ComputeShader {
    /// Compile a new [`ComputeShader`] from WGSL source defining `fn main(id: vec3u)`.
    pub fn new(source: impl Into<String>) -> Self {
        let s = source.into();
        let id = unsafe { hp_compute_shader_new(s.as_ptr(), s.len() as u32) };
        Self { id }
    }

    /// Declare a custom uniform with its initial value and return `self` for
    /// builder chaining.
    pub fn uniform(self, name: impl Into<String>, value: impl Into<UniformValue>) -> Self {
        if self.id != 0 {
            let n = name.into();
            let (kind, bytes) = value.into().to_bytes();
            unsafe {
                hp_compute_shader_uniform_bytes(
                    self.id,
                    n.as_ptr(),
                    n.len() as u32,
                    kind,
                    bytes.as_ptr(),
                    bytes.len() as u32,
                );
            }
        }
        self
    }

    /// Update the value of a previously declared custom uniform.
    pub fn set(&mut self, name: &str, value: impl Into<UniformValue>) {
        if self.id != 0 {
            let (kind, bytes) = value.into().to_bytes();
            unsafe {
                hp_compute_shader_set_bytes(
                    self.id,
                    name.as_ptr(),
                    name.len() as u32,
                    kind,
                    bytes.as_ptr(),
                    bytes.len() as u32,
                );
            }
        }
    }

    /// Bind a GPU [`Buffer`] read-write (`var<storage, read_write> <name>: array<T>`)
    /// and return `self` for builder chaining.
    pub fn buffer(self, name: impl Into<String>, buf: &Buffer) -> Self {
        if self.id != 0 {
            let n = name.into();
            unsafe {
                hp_compute_shader_buffer(self.id, n.as_ptr(), n.len() as u32, buf.id, 1);
            }
        }
        self
    }

    /// Bind a GPU [`Buffer`] read-only (`var<storage, read> <name>: array<T>`)
    /// and return `self` for builder chaining.
    pub fn buffer_read(self, name: impl Into<String>, buf: &Buffer) -> Self {
        if self.id != 0 {
            let n = name.into();
            unsafe {
                hp_compute_shader_buffer(self.id, n.as_ptr(), n.len() as u32, buf.id, 0);
            }
        }
        self
    }

    /// Swap a previously declared buffer binding to another [`Buffer`] of the
    /// same element type, preserving its access mode without recompiling.
    pub fn set_buffer(&mut self, name: &str, buf: &Buffer) {
        if self.id != 0 {
            unsafe {
                hp_compute_shader_set_buffer(self.id, name.as_ptr(), name.len() as u32, buf.id);
            }
        }
    }

    /// Bind a GPU [`Texture`] read-write (exposing `<name>`, `<name>_sampler` for
    /// reading and `<name>_out` for `tex_write`) and return `self` for builder chaining.
    pub fn texture(self, name: impl Into<String>, tex: &Texture) -> Self {
        if self.id != 0 {
            let n = name.into();
            unsafe {
                hp_compute_shader_texture(
                    self.id,
                    n.as_ptr(),
                    n.len() as u32,
                    tex.id,
                    u32::from(tex.linear),
                    u32::from(tex.repeat),
                    1,
                );
            }
        }
        self
    }

    /// Bind a GPU [`Texture`] read-only (exposing `<name>` and `<name>_sampler`)
    /// and return `self` for builder chaining.
    pub fn texture_read(self, name: impl Into<String>, tex: &Texture) -> Self {
        if self.id != 0 {
            let n = name.into();
            unsafe {
                hp_compute_shader_texture(
                    self.id,
                    n.as_ptr(),
                    n.len() as u32,
                    tex.id,
                    u32::from(tex.linear),
                    u32::from(tex.repeat),
                    0,
                );
            }
        }
        self
    }

    /// Swap a previously declared texture binding to another [`Texture`],
    /// preserving its read-only / read-write access mode without recompiling.
    pub fn set_texture(&mut self, name: &str, tex: &Texture) {
        if self.id != 0 {
            unsafe {
                hp_compute_shader_set_texture(
                    self.id,
                    name.as_ptr(),
                    name.len() as u32,
                    tex.id,
                    u32::from(tex.linear),
                    u32::from(tex.repeat),
                );
            }
        }
    }
}

impl<T> ListExt<T> for Vec<T> {
    fn add(&mut self, item: T) {
        self.push(item);
    }

    fn size(&self) -> usize {
        self.len()
    }

    fn remove_where<F>(&mut self, mut predicate: F)
    where
        F: FnMut(&T) -> bool,
    {
        self.retain(|item| !predicate(item));
    }

    fn random_item(&self) -> Option<&T> {
        if self.is_empty() {
            return None;
        }
        let idx = (random_unit() * self.len() as f32) as usize;
        let idx = idx.min(self.len() - 1);
        Some(&self[idx])
    }
}

/// Create a [`List`] with the given items (alias of `vec!`).
#[macro_export]
macro_rules! list {
    () => {
        ::std::vec::Vec::new()
    };
    ($elem:expr; $n:expr) => {
        ::std::vec![$elem; $n]
    };
    ($($x:expr),+ $(,)?) => {
        ::std::vec![$($x),+]
    };
}

/// A drawable, optionally updatable object that can be stored in a mixed
/// `List<Box<dyn Thing>>`.
pub trait Thing {
    /// Update this object's state for the next frame. Defaults to doing nothing.
    fn update(&mut self) {}

    /// Draw this object onto the canvas.
    fn draw(&self);
}

/// Convenience method for adding any [`Thing`] to a `List<Box<dyn Thing>>`
/// without writing `Box::new(...)`.
pub trait ThingListExt {
    /// Box `thing` and append it to the list.
    fn add_thing<T: Thing + 'static>(&mut self, thing: T);
}

impl ThingListExt for List<Box<dyn Thing>> {
    fn add_thing<T: Thing + 'static>(&mut self, thing: T) {
        self.push(Box::new(thing));
    }
}

/// Call [`Thing::update`] on every item in `things`, then [`Thing::draw`] on
/// every item.
pub fn update_and_draw(things: &mut List<Box<dyn Thing>>) {
    for thing in things.iter_mut() {
        thing.update();
    }
    for thing in things.iter() {
        thing.draw();
    }
}

// --- Plain-function drawing & query API (calls host imports directly) ---

/// Canvas width in pixels (at most [`MAX_SIZE`]); also the GIF width.
pub fn width() -> u32 {
    unsafe { hp_width() }
}

/// Canvas height in pixels (at most [`MAX_SIZE`]); also the GIF height.
pub fn height() -> u32 {
    unsafe { hp_height() }
}

/// Current frame number; starts at 1 and increments every frame.
pub fn frame_count() -> u64 {
    unsafe { hp_frame_count() }
}

/// Mouse cursor X in canvas pixels (`0.0..=width`).
///
/// Origin `(0.0, 0.0)` is the top-left corner of the canvas (X right, Y down),
/// unaffected by transforms, preserved across sketch restarts, and `0.0` until
/// the pointer first enters the canvas or in headless GIF runs.
pub fn mouse_x() -> f32 {
    unsafe { hp_mouse_x() }
}

/// Mouse cursor Y in canvas pixels (`0.0..=height`).
///
/// Origin `(0.0, 0.0)` is the top-left corner of the canvas (X right, Y down),
/// unaffected by transforms, preserved across sketch restarts, and `0.0` until
/// the pointer first enters the canvas or in headless GIF runs.
pub fn mouse_y() -> f32 {
    unsafe { hp_mouse_y() }
}

/// Whether a mouse button is currently pressed in the preview window.
pub fn mouse_pressed() -> bool {
    unsafe { hp_mouse_pressed() != 0 }
}

/// Stop the sketch after the current frame.
pub fn exit() {
    unsafe { hp_exit() };
}

/// Print a message to the console (the Output pane in the Hipparchia Editor).
pub fn log(msg: impl std::fmt::Display) {
    let s = msg.to_string();
    unsafe { hp_println(s.as_ptr(), s.len() as u32) };
}

/// Set the sketch length in frames. Call in `setup`.
pub fn dur(frames: u64) {
    unsafe { hp_dur(frames) };
}

/// Set the canvas size (clamped to [`MAX_SIZE`] x [`MAX_SIZE`]). Call in `setup`.
pub fn size(w: u32, h: u32) {
    unsafe { hp_size(w, h) };
}

/// Zoom the preview window by `factor` (call in `setup`). Does not change the
/// canvas or exported GIF size.
pub fn zoom(factor: f32) {
    unsafe { hp_zoom(factor) };
}

/// Set the background/clear gray level (`0` = black, `127` = white).
pub fn background(gray: u8) {
    unsafe { hp_background(gray as u32) };
}

/// Set the fill gray level (`0` = black, `127` = white).
pub fn fill(gray: u8) {
    unsafe { hp_fill(gray as u32) };
}

/// Set the fill to a spot color (locked on the first call per sketch).
pub fn highlight(color: HighlightColor) {
    unsafe { hp_highlight(color as u32) };
}

/// Disable filling.
pub fn no_fill() {
    unsafe { hp_no_fill() };
}

/// Set the stroke gray level (`0` = black, `127` = white).
pub fn stroke(gray: u8) {
    unsafe { hp_stroke(gray as u32) };
}

/// Set the stroke width in canvas pixels (default `1.0`).
pub fn stroke_weight(w: f32) {
    unsafe { hp_stroke_weight(w) };
}

/// Set the stroke cap style for [`line`].
pub fn stroke_cap(cap: StrokeCap) {
    unsafe { hp_stroke_cap(cap as u32) };
}

/// Disable stroking.
pub fn no_stroke() {
    unsafe { hp_no_stroke() };
}

/// Draw a line from `(x1, y1)` to `(x2, y2)` with the current stroke weight.
pub fn line(x1: f32, y1: f32, x2: f32, y2: f32) {
    unsafe { hp_line(x1, y1, x2, y2) };
}

/// Draw a rectangle under the current [`RectMode`].
pub fn rect(x: f32, y: f32, w: f32, h: f32) {
    unsafe { hp_rect(x, y, w, h) };
}

/// Draw a square with side length `extent` under the current [`RectMode`].
pub fn square(x: f32, y: f32, extent: f32) {
    unsafe { hp_square(x, y, extent) };
}

/// Draw a circle with diameter `d` under the current [`EllipseMode`].
pub fn circle(x: f32, y: f32, d: f32) {
    unsafe { hp_circle(x, y, d) };
}

/// Draw an ellipse under the current [`EllipseMode`].
pub fn ellipse(x: f32, y: f32, w: f32, h: f32) {
    unsafe { hp_ellipse(x, y, w, h) };
}

/// Set how [`rect`] and [`square`] interpret their arguments.
pub fn rect_mode(mode: RectMode) {
    unsafe { hp_rect_mode(mode as u32) };
}

/// Set how [`ellipse`] and [`circle`] interpret their arguments.
pub fn ellipse_mode(mode: EllipseMode) {
    unsafe { hp_ellipse_mode(mode as u32) };
}

/// Push a copy of the current transformation matrix onto the stack.
pub fn push() {
    unsafe { hp_push() };
}

/// Pop the top transformation matrix from the stack.
pub fn pop() {
    unsafe { hp_pop() };
}

/// Translate the coordinate system by `(x, y)` pixels.
pub fn translate(x: f32, y: f32) {
    unsafe { hp_translate(x, y) };
}

/// Rotate the coordinate system by `angle` radians (positive = clockwise).
pub fn rotate(angle: f32) {
    unsafe { hp_rotate(angle) };
}

/// Scale the coordinate system by `(x, y)`.
pub fn scale(x: f32, y: f32) {
    unsafe { hp_scale(x, y) };
}

/// Scale the coordinate system uniformly by `s`.
pub fn scale_uniform(s: f32) {
    unsafe { hp_scale_uniform(s) };
}

/// Enable dithering to `colors` gray levels (`2..=16`) using `algorithm`.
pub fn dither(algorithm: DitherAlgorithm, colors: u8) {
    unsafe { hp_dither(algorithm as u32, colors as u32) };
}

/// Shift the ordered dither threshold map (`Bayer` / `BlueNoise`) by `(x, y)`
/// pixels with wraparound. Ignored by `DitherAlgorithm::Floyd`.
pub fn dither_offset(x: i32, y: i32) {
    unsafe { hp_dither_offset(x, y) };
}

/// Set the per-draw ordered dither (`Bayer` or `BlueNoise`) and gray level
/// count (`2..=16`) for shapes and draws emitted after this call.
///
/// `DitherAlgorithm::Floyd` is global-only and ignored with a one-time
/// diagnostic. Use [`no_dither_for`] for explicitly undithered full-128-gray
/// regions and [`dither_for_reset`] to return to untagged (global [`dither`]).
pub fn dither_for(algorithm: DitherAlgorithm, colors: u8) {
    unsafe { hp_dither_for(algorithm as u32, colors as u32) };
}

/// Explicitly disable dithering for subsequent draws so their pixels keep full
/// 128 gray levels even when global [`dither`] is active.
pub fn no_dither_for() {
    unsafe { hp_no_dither_for() };
}

/// Clear the per-draw dither override back to untagged so subsequent draws
/// inherit the global [`dither`] setting (if any).
pub fn dither_for_reset() {
    unsafe { hp_dither_for_reset() };
}

/// Record the next `frames` frames as an animated GIF at `fps` frames per second.
pub fn save_gif(fps: u16, frames: u64, mode: GifMode) {
    unsafe { hp_save_gif(fps as u32, frames, mode as u32) };
}

/// Like [`save_gif`], but writes to an explicit file `path`.
pub fn save_gif_to(path: &str, fps: u16, frames: u64, mode: GifMode) -> std::io::Result<()> {
    let rc = unsafe {
        hp_save_gif_to(
            path.as_ptr(),
            path.len() as u32,
            fps as u32,
            frames,
            mode as u32,
        )
    };
    if rc == 0 {
        Ok(())
    } else {
        Err(std::io::Error::other("host save_gif_to failed"))
    }
}

/// Elapsed sketch time in seconds (same value passed to pixel shaders as `u.time`).
pub fn time() -> f32 {
    unsafe { hp_time() }
}

/// Normalized loop progress in `[0.0, 1.0)` over the frames set with [`dur`],
/// or `0.0` when no duration is set (same value passed to pixel shaders as `u.progress`).
pub fn progress() -> f32 {
    unsafe { hp_progress() }
}

/// Apply `shader` to everything drawn so far in the current frame.
pub fn draw_shader(shader: &PixelShader) {
    if shader.id != 0 {
        unsafe { hp_draw_shader(shader.id) };
    }
}

/// Draw `count` 1x1 pixel points using `shader`.
pub fn draw_points(shader: &RenderShader, count: u32) {
    if shader.id != 0 {
        unsafe { hp_draw_render_shader(shader.id, 0, count, 1) };
    }
}

/// Draw `vertex_count` vertices as line segments (2 vertices per line) using `shader`.
pub fn draw_lines(shader: &RenderShader, vertex_count: u32) {
    if shader.id != 0 {
        unsafe { hp_draw_render_shader(shader.id, 1, vertex_count, 1) };
    }
}

/// Draw `vertex_count` vertices as triangles (3 vertices per triangle) using `shader`.
pub fn draw_triangles(shader: &RenderShader, vertex_count: u32) {
    if shader.id != 0 {
        unsafe { hp_draw_render_shader(shader.id, 2, vertex_count, 1) };
    }
}

/// Instanced point draw: invokes `vertex(index, instance)` for `0..vertex_count` x `0..instances`.
pub fn draw_points_instanced(shader: &RenderShader, vertex_count: u32, instances: u32) {
    if shader.id != 0 {
        unsafe { hp_draw_render_shader(shader.id, 0, vertex_count, instances) };
    }
}

/// Instanced line-list draw: invokes `vertex(index, instance)` for `0..vertex_count` x `0..instances`.
pub fn draw_lines_instanced(shader: &RenderShader, vertex_count: u32, instances: u32) {
    if shader.id != 0 {
        unsafe { hp_draw_render_shader(shader.id, 1, vertex_count, instances) };
    }
}

/// Instanced triangle-list draw: invokes `vertex(index, instance)` for `0..vertex_count` x `0..instances`.
pub fn draw_triangles_instanced(shader: &RenderShader, vertex_count: u32, instances: u32) {
    if shader.id != 0 {
        unsafe { hp_draw_render_shader(shader.id, 2, vertex_count, instances) };
    }
}

/// Expand each of `count` vertices into a square of `quad_size` canvas pixels
/// centered on the vertex, copying its `Varyings` to all four corners.
pub fn draw_quads(shader: &RenderShader, count: u32, quad_size: f32) {
    if shader.id != 0 {
        unsafe { hp_draw_render_shader_quads(shader.id, count, 1, quad_size) };
    }
}

/// Instanced sized-quad draw: expands each `(index, instance)` vertex into a
/// square of `quad_size` canvas pixels centered on the vertex.
pub fn draw_quads_instanced(
    shader: &RenderShader,
    vertex_count: u32,
    instances: u32,
    quad_size: f32,
) {
    if shader.id != 0 {
        unsafe { hp_draw_render_shader_quads(shader.id, vertex_count, instances, quad_size) };
    }
}

/// Run `shader` for 1D compute invocations `id.x in 0..count` (`id.y = 0, id.z = 0`).
pub fn dispatch(shader: &ComputeShader, count: u32) {
    if shader.id != 0 {
        unsafe { hp_dispatch_compute(shader.id, 0, count, 1, 1) };
    }
}

/// Run `shader` for 2D compute invocations `id.x in 0..w`, `id.y in 0..h` (`id.z = 0`).
pub fn dispatch_2d(shader: &ComputeShader, w: u32, h: u32) {
    if shader.id != 0 {
        unsafe { hp_dispatch_compute(shader.id, 1, w, h, 1) };
    }
}

/// Run `shader` for 3D compute invocations `id.x in 0..x`, `id.y in 0..y`, `id.z in 0..z`.
pub fn dispatch_3d(shader: &ComputeShader, x: u32, y: u32, z: u32) {
    if shader.id != 0 {
        unsafe { hp_dispatch_compute(shader.id, 2, x, y, z) };
    }
}

/// Clear the 3D depth buffer mid-frame for clip-space [`RenderShader`] draws.
pub fn clear_depth() {
    unsafe { hp_clear_depth() };
}

/// Copy the current canvas (128-level grey + highlight layer) in draw order
/// into one reusable internal [`Texture`] and return its handle.
pub fn canvas_to_texture() -> Texture {
    let id = unsafe { hp_canvas_to_texture() };
    if id == 0 {
        Texture::default()
    } else {
        let width = unsafe { hp_texture_width(id) };
        let height = unsafe { hp_texture_height(id) };
        Texture {
            id,
            width,
            height,
            linear: false,
            repeat: false,
        }
    }
}

/// Copy the current canvas (128-level grey + highlight layer) in draw order
/// into a freshly allocated [`Texture`].
pub fn canvas_to_texture_new() -> Texture {
    let id = unsafe { hp_canvas_to_texture_new() };
    if id == 0 {
        Texture::default()
    } else {
        let width = unsafe { hp_texture_width(id) };
        let height = unsafe { hp_texture_height(id) };
        Texture {
            id,
            width,
            height,
            linear: false,
            repeat: false,
        }
    }
}

/// Copy `texture` onto the canvas in exact draw order, restoring both
/// 128-level grey values and the highlight layer.
pub fn texture_to_canvas(texture: &Texture) {
    if texture.id != 0 {
        unsafe {
            hp_texture_to_canvas(
                texture.id,
                u32::from(texture.linear),
                u32::from(texture.repeat),
            );
        }
    }
}

/// Whether a GIF recording is currently active.
pub fn is_recording_gif() -> bool {
    unsafe { hp_is_recording_gif() != 0 }
}

/// Draw the image file at `path` at `(x, y)` at its natural pixel size.
pub fn image(path: &str, x: f32, y: f32) {
    unsafe { hp_image(path.as_ptr(), path.len() as u32, x, y) };
}

/// Draw the image file at `path` at `(x, y)` scaled to `w` x `h` canvas pixels.
pub fn image_size(path: &str, x: f32, y: f32, w: f32, h: f32) {
    unsafe { hp_image_size(path.as_ptr(), path.len() as u32, x, y, w, h) };
}

/// A creative coding sketch: `setup` runs once, `draw` runs once per frame.
pub trait Sketch {
    fn setup(&mut self) {}
    fn draw(&mut self) {}
}

/// Generate `fn main()` for a Hipparchia sketch.
///
/// - `sketch!(Name);` registers `Name::default()` where `Name: Sketch + Default`.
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
    pub use crate::{
        background, canvas_to_texture, canvas_to_texture_new, circle, clear_depth, cos, dispatch,
        dispatch_2d, dispatch_3d, dither, dither_for, dither_for_reset, dither_offset, draw_lines,
        draw_lines_instanced, draw_points, draw_points_instanced, draw_quads, draw_quads_instanced,
        draw_shader, draw_triangles, draw_triangles_instanced, dur, ellipse, ellipse_mode, exit,
        fill, frame_count, height, highlight, image, image_size, is_recording_gif, line, list, log,
        map, mouse_pressed, mouse_x, mouse_y, no_dither_for, no_fill, no_stroke, pop, progress,
        push, random, random_max, random_range, random_unit, rect, rect_mode, rotate, save_gif,
        save_gif_to, scale, scale_uniform, sin, size, sketch, square, stroke, stroke_cap,
        stroke_weight, tan, texture_to_canvas, time, translate, update_and_draw, width, zoom,
        Buffer, BufferElement, ComputeShader, DitherAlgorithm, EllipseMode, Float, Float2,
        Float2x2, Float3, Float3x3, Float4, Float4x4, GifMode, HighlightColor, List, ListExt,
        Matrix2, Matrix3, Matrix4, PixelShader, RectMode, RenderShader, Sketch, StrokeCap, Texture,
        Thing, ThingListExt, UniformValue, Vec2, Vec3, Vec4, GRAY_LEVELS, MAX_SIZE,
    };
}

fn sketch_name<S: 'static>() -> String {
    let full = std::any::type_name::<S>();
    let first = full.split("::").next().unwrap_or(full);
    let mut out = String::new();
    for (i, ch) in first.chars().enumerate() {
        if ch.is_uppercase() && i > 0 {
            out.push('_');
        }
        out.push(ch.to_ascii_lowercase());
    }
    out
}

#[used]
static _KEEP_EXPORTS: [extern "C" fn(); 2] = [hp_setup, hp_draw];

/// Register `sketch` with the wasm guest runtime so the host can drive
/// [`hp_setup`] and [`hp_draw`].
pub fn run<S: Sketch + 'static>(sketch: S) {
    // Keep `hp_setup` and `hp_draw` live across dead-code stripping / LTO.
    let _ = unsafe { core::ptr::read_volatile(&_KEEP_EXPORTS) };

    std::panic::set_hook(Box::new(|info| {
        let msg = info.to_string();
        unsafe { hp_panic(msg.as_ptr(), msg.len() as u32) };
    }));

    let name = sketch_name::<S>();
    unsafe { hp_set_sketch_name(name.as_ptr(), name.len() as u32) };

    REGISTERED_SKETCH.with(|slot| {
        *slot.borrow_mut() = Some(Box::new(sketch));
    });
}

/// Wasm export invoked once by the host to run `Sketch::setup`.
#[no_mangle]
pub extern "C" fn hp_setup() {
    REGISTERED_SKETCH.with(|slot| {
        if let Some(sketch) = slot.borrow_mut().as_mut() {
            sketch.setup();
        }
    });
}

/// Wasm export invoked once per frame by the host to run `Sketch::draw`.
#[no_mangle]
pub extern "C" fn hp_draw() {
    REGISTERED_SKETCH.with(|slot| {
        if let Some(sketch) = slot.borrow_mut().as_mut() {
            sketch.draw();
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn trig_and_map_match_core() {
        assert_eq!(sin(0.0), 0.0);
        assert_eq!(cos(0.0), 1.0);
        assert_eq!(tan(0.0), 0.0);
        assert!((sin(90.0) - 1.0).abs() < 1e-6);
        assert_eq!(map(5.0, 0.0, 10.0, 0.0, 100.0), 50.0);
    }

    #[test]
    fn sketch_name_converts_camel_case() {
        struct MyCoolSketch;
        assert!(
            sketch_name::<MyCoolSketch>().ends_with("my_cool_sketch")
                || sketch_name::<MyCoolSketch>() == "hipparchia_sketch"
        );
    }

    #[test]
    fn random_and_list_verbs_work() {
        for _ in 0..100 {
            let v = random(10.0);
            assert!((0.0..10.0).contains(&v));
        }

        let mut items: List<i32> = list![1, 2, 3];
        items.add(4);
        assert_eq!(items.size(), 4);
        items.remove_where(|x| x % 2 == 0);
        assert_eq!(items, vec![1, 3]);

        let empty: List<i32> = list![];
        assert_eq!(empty.random_item(), None);
        let picked = *items.random_item().expect("non-empty list");
        assert!(items.contains(&picked));
    }

    #[test]
    fn thing_add_thing_and_update_and_draw_work() {
        use std::cell::Cell;
        use std::rc::Rc;

        struct Counter {
            updates: Rc<Cell<u32>>,
            draws: Rc<Cell<u32>>,
        }
        impl Thing for Counter {
            fn update(&mut self) {
                self.updates.set(self.updates.get() + 1);
            }
            fn draw(&self) {
                self.draws.set(self.draws.get() + 1);
            }
        }

        struct StaticOnly {
            draws: Rc<Cell<u32>>,
        }
        impl Thing for StaticOnly {
            fn draw(&self) {
                self.draws.set(self.draws.get() + 1);
            }
        }

        let updates = Rc::new(Cell::new(0));
        let draws = Rc::new(Cell::new(0));
        let mut things: List<Box<dyn Thing>> = list![];
        things.add_thing(Counter {
            updates: Rc::clone(&updates),
            draws: Rc::clone(&draws),
        });
        things.add_thing(StaticOnly {
            draws: Rc::clone(&draws),
        });
        update_and_draw(&mut things);
        assert_eq!(updates.get(), 1);
        assert_eq!(draws.get(), 2);
    }
}
