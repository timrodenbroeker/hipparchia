//! **hipparchia-core** — window-free core of the Hipparchia creative coding framework.
//!
//! Contains the [`Context`] drawing state and API, offscreen WebGPU rasterization
//! ([`renderer`]), CPU post-process dithering ([`dither`]), image loading, and
//! animated GIF recording — with no `winit` or windowing dependencies.

mod api;
pub mod buffer;
mod color;
mod context;
pub mod dither;
mod dither_blue_noise;
mod gif;
pub mod gif_optimize;
pub mod image;
mod list;
mod math;
mod modes;
mod random;
pub mod renderer;
pub mod shader;
mod shader_compute;
mod shader_render;
mod shapes;
pub mod texture;
mod transform;
mod values;

pub use api::{
    background, canvas_to_texture, canvas_to_texture_new, circle, clear_depth, dispatch,
    dispatch_2d, dispatch_3d, dither, dither_for, dither_for_reset, dither_offset, draw_lines,
    draw_lines_instanced, draw_points, draw_points_instanced, draw_quads, draw_quads_instanced,
    draw_shader, draw_triangles, draw_triangles_instanced, dur, ellipse, ellipse_mode, exit, fill,
    frame_count, height, highlight, image, image_size, is_recording_gif, line, log, mouse_pressed,
    mouse_x, mouse_y, no_dither_for, no_fill, no_stroke, pop, progress, push, rect, rect_mode,
    rotate, save_gif, save_gif_to, scale, scale_uniform, size, square, stroke, stroke_cap,
    stroke_weight, texture_to_canvas, time, translate, width, with_context, zoom,
};
pub use buffer::{
    Buffer, BufferElement, BufferElementKind, BufferStageVisibility, HostBuffer,
    MAX_BUFFERS_PER_CONTEXT, MAX_BUFFERS_PER_SHADER, MAX_BUFFER_BYTES, MAX_TOTAL_BUFFER_BYTES,
};
pub use color::{HighlightColor, StrokeCap};
pub use context::Context;
pub use dither::{DitherAlgorithm, DitherTag};
pub use gif::{GifConfig, GifMode, MemoryGifEncoder};
pub use gif_optimize::{
    default_delay_cs, encode_gif_optimized, fit_gif_to_target_size, scale_delay_for_frame_skip,
    GifDither, GifLoop, GifOptimizeOptions, RecordedGifFrames, TargetSizeResult,
};
pub use list::{update_and_draw, List, ListExt, Thing, ThingListExt};
pub use math::{cos, map, sin, tan};
pub use modes::{EllipseMode, RectMode};
pub use random::{next_seed, random, random_max, random_range, random_unit, seed_random};
pub use shader::{
    pixel_to_clip, validate_compute_wgsl, validate_compute_wgsl_with_textures,
    validate_render_wgsl, validate_render_wgsl_with_buffers, validate_wgsl, ComputeShader,
    DispatchDims, PixelShader, PrimitiveTopology, RenderShader, ShaderError, UniformValue,
    VertexMode,
};
pub use texture::{
    GpuTexture, HostTexture, Texture, TextureBinding, MAX_TEXTURES_PER_CONTEXT,
    MAX_TEXTURES_PER_SHADER, MAX_TEXTURE_DIM,
};
pub use values::{
    Float, Float2, Float2x2, Float3, Float3x3, Float4, Float4x4, Matrix2, Matrix3, Matrix4, Vec2,
    Vec3, Vec4,
};

/// Convenience import for sketches: `use hipparchia_core::prelude::*;`
pub mod prelude {
    pub use crate::api::{
        background, canvas_to_texture, canvas_to_texture_new, circle, clear_depth, dispatch,
        dispatch_2d, dispatch_3d, dither, dither_for, dither_for_reset, dither_offset, draw_lines,
        draw_lines_instanced, draw_points, draw_points_instanced, draw_quads, draw_quads_instanced,
        draw_shader, draw_triangles, draw_triangles_instanced, dur, ellipse, ellipse_mode, exit,
        fill, frame_count, height, highlight, image, image_size, is_recording_gif, line, log,
        mouse_pressed, mouse_x, mouse_y, no_dither_for, no_fill, no_stroke, pop, progress, push,
        rect, rect_mode, rotate, save_gif, save_gif_to, scale, scale_uniform, size, square, stroke,
        stroke_cap, stroke_weight, texture_to_canvas, time, translate, width, zoom,
    };
    pub use crate::buffer::{Buffer, BufferElement};
    pub use crate::color::{HighlightColor, StrokeCap};
    pub use crate::dither::DitherAlgorithm;
    pub use crate::gif::GifMode;
    pub use crate::list;
    pub use crate::list::{update_and_draw, List, ListExt, Thing, ThingListExt};
    pub use crate::math::{cos, map, sin, tan};
    pub use crate::modes::{EllipseMode, RectMode};
    pub use crate::random::{random, random_max, random_range, random_unit};
    pub use crate::shader::{ComputeShader, PixelShader, RenderShader, UniformValue};
    pub use crate::texture::Texture;
    pub use crate::values::{
        Float, Float2, Float2x2, Float3, Float3x3, Float4, Float4x4, Matrix2, Matrix3, Matrix4,
        Vec2, Vec3, Vec4,
    };
    pub use crate::{Sketch, GRAY_LEVELS, MAX_SIZE};
}

/// Derive a snake_case sketch name from the type name — for examples this is
/// the binary/module name (e.g. `random_lines::RandomLines` -> `random_lines`).
/// Used to name exported GIFs (`<name>-1.gif`, `<name>-2.gif`, ...).
pub fn sketch_name<S: 'static>() -> String {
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

/// Maximum canvas width and height in pixels.
pub const MAX_SIZE: u32 = 128;

/// Number of gray levels: 0 (black) ..= 127 (white).
pub const GRAY_LEVELS: u8 = 128;

/// A creative coding sketch: `setup` runs once, `draw` runs once per frame.
pub trait Sketch {
    fn setup(&mut self) {}
    fn draw(&mut self) {}
}

/// Run the sketch **headless** (no window) and record it as an animated GIF —
/// for CI/tests/export-only runs. If the sketch calls [`Context::save_gif_to`]
/// in `setup`, that configuration wins over the `default_*` arguments;
/// otherwise `default_path`/`default_fps`/`default_frames` are used.
#[cfg(not(target_arch = "wasm32"))]
pub fn run_headless<S: Sketch + 'static>(
    mut sketch: S,
    default_path: &str,
    default_fps: u16,
    default_frames: u64,
) -> Result<(), String> {
    let (device, queue) = renderer::create_device()?;

    let mut h = Context::new(MAX_SIZE, MAX_SIZE);
    h.set_sketch_name(sketch_name::<S>());
    h.set_gpu(device.clone(), queue.clone());
    with_context(&mut h, || sketch.setup());
    // apply a size requested in setup (already clamped by `size()`)
    h.apply_pending_size();
    // if the sketch did not start a recording in setup, use the defaults
    if !h.is_recording_gif() {
        h.save_gif_to(
            default_path,
            default_fps,
            default_frames,
            GifMode::EveryFrame,
        )
        .map_err(|e| e.to_string())?;
    }

    // rendering/export always happens at the canvas size (max MAX_SIZE),
    // never at the zoomed view size
    let (cw, ch) = h.canvas();
    let mut renderer = renderer::Renderer::new(&device, wgpu::TextureFormat::Rgba8Unorm);
    loop {
        // one frame: count up, stop if dur() length is reached, let the sketch
        // record geometry, render offscreen, encode into the GIF; stop when
        // the recording is finished
        h.frame_count += 1;
        h.check_duration();
        with_context(&mut h, || sketch.draw());
        let frame = h.take_frame_commands();
        let rgba = renderer::render_frame_to_rgba(
            &device,
            &queue,
            &mut renderer,
            (cw, ch),
            &frame,
            h.images(),
            h.buffers(),
            h.textures(),
        )?;
        let path = h.gif_path().unwrap_or_default();
        if h.record_gif_frame(cw, ch, &rgba) {
            println!("GIF saved: {path} ({cw}x{ch}, {} frames)", h.frame_count);
            return Ok(());
        }
        if h.should_exit() {
            break;
        }
    }
    // early exit via h.exit(): finalize a still-running recording (the
    // encoder is dropped with the context and writes the GIF trailer)
    if h.is_recording_gif() {
        let path = h.gif_path().unwrap_or_default();
        println!("GIF saved (exit after {} frames): {path}", h.frame_count);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    struct TinySketch;

    impl Sketch for TinySketch {
        fn setup(&mut self) {
            size(64, 32); // clamped fine, under MAX_SIZE
        }
        fn draw(&mut self) {
            background(12);
            no_stroke();
            fill(100);
            rect(10.0, 10.0, 20.0, 10.0);
        }
    }

    #[test]
    fn headless_run_records_gif() {
        let _gpu = renderer::gpu_test_lock();
        let dir = std::env::temp_dir().join(format!("hipparchia-test-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("test.gif");
        // no save_gif in setup -> run_headless defaults are used
        run_headless(TinySketch, path.to_str().unwrap(), 10, 3).expect("headless run failed");
        let bytes = std::fs::read(&path).unwrap();
        assert_eq!(&bytes[0..6], b"GIF89a"); // GIF magic
        assert!(bytes.len() > 100);
        std::fs::remove_dir_all(&dir).ok();
    }

    static LAST_FRAME: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

    struct DurSketch;

    impl Sketch for DurSketch {
        fn setup(&mut self) {
            size(32, 32);
            dur(3); // sketch length: 3 frames, less than the 100 default frames
        }
        fn draw(&mut self) {
            background(12);
            LAST_FRAME.store(frame_count(), std::sync::atomic::Ordering::SeqCst);
        }
    }

    #[test]
    fn dur_stops_headless_run_after_n_frames() {
        let _gpu = renderer::gpu_test_lock();
        let dir = std::env::temp_dir().join(format!("hipparchia-dur-test-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("dur.gif");
        run_headless(DurSketch, path.to_str().unwrap(), 10, 100).expect("headless run failed");
        // dur(3) won over the 100 recording frames: stopped after frame 3
        assert_eq!(LAST_FRAME.load(std::sync::atomic::Ordering::SeqCst), 3);
        let bytes = std::fs::read(&path).unwrap();
        assert_eq!(&bytes[0..6], b"GIF89a"); // GIF finalized early, still valid
        std::fs::remove_dir_all(&dir).ok();
    }

    struct GreenSketch;

    impl Sketch for GreenSketch {
        fn setup(&mut self) {
            size(32, 32);
        }
        fn draw(&mut self) {
            background(0);
            no_stroke();
            highlight(HighlightColor::Green);
            rect(8.0, 8.0, 16.0, 16.0);
        }
    }

    #[test]
    fn highlight_renders_as_pure_00ff00() {
        renderer::with_test_device(|device, queue| {
            let mut h = Context::new(32, 32);
            let mut sketch = GreenSketch;
            with_context(&mut h, || sketch.setup());
            h.apply_pending_size();
            let (cw, ch) = h.canvas();
            let renderer = renderer::Renderer::new(device, wgpu::TextureFormat::Rgba8Unorm);
            h.frame_count = 1;
            with_context(&mut h, || sketch.draw());
            let (clear, fills, strokes, image_draws) = h.take_commands();
            let rgba = renderer::render_to_rgba(
                device,
                queue,
                &renderer,
                (cw, ch),
                clear,
                &fills,
                &strokes,
                &image_draws,
                h.images(),
            )
            .expect("render failed");
            // pixel inside the green rect -> #00ff00
            let i = (16 * cw + 16) as usize * 4;
            assert_eq!(&rgba[i..i + 4], &[0, 255, 0, 255]);
            // background pixel -> black
            assert_eq!(&rgba[0..4], &[0, 0, 0, 255]);
        });
    }

    struct ImageSketch {
        png: String,
    }

    impl Sketch for ImageSketch {
        fn setup(&mut self) {
            size(32, 32);
        }
        fn draw(&mut self) {
            background(0);
            image(&self.png, 8.0, 8.0); // 4x4 image at natural size
        }
    }

    #[test]
    fn image_renders_file_pixels() {
        // write a 4x4 PNG of a known color
        let dir = std::env::temp_dir().join(format!("hipparchia-e2e-img-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let png = dir.join("px.png");
        let mut buf = ::image::RgbaImage::new(4, 4);
        for p in buf.pixels_mut() {
            *p = ::image::Rgba([10, 200, 30, 255]);
        }
        buf.save(&png).unwrap();

        renderer::with_test_device(|device, queue| {
            let mut h = Context::new(32, 32);
            let mut sketch = ImageSketch {
                png: png.to_str().unwrap().to_string(),
            };
            h.set_gpu(device.clone(), queue.clone());
            with_context(&mut h, || sketch.setup());
            h.apply_pending_size();
            let (cw, ch) = h.canvas();
            let renderer = renderer::Renderer::new(device, wgpu::TextureFormat::Rgba8Unorm);
            h.frame_count = 1;
            with_context(&mut h, || sketch.draw());
            let (clear, fills, strokes, image_draws) = h.take_commands();
            let rgba = renderer::render_to_rgba(
                device,
                queue,
                &renderer,
                (cw, ch),
                clear,
                &fills,
                &strokes,
                &image_draws,
                h.images(),
            )
            .expect("render failed");
            // pixel inside the drawn image (8..12) -> the PNG converted to gray:
            // luma(10,200,30) = 123.81 -> level 62 -> byte 124, achromatic
            let i = (10 * cw + 10) as usize * 4;
            assert_eq!(&rgba[i..i + 4], &[124, 124, 124, 255]);
            // background pixel -> black
            assert_eq!(&rgba[0..4], &[0, 0, 0, 255]);
        });
        std::fs::remove_dir_all(&dir).ok();
    }
}
