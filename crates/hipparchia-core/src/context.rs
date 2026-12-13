//! Core of the drawing [`Context`]: canvas state, frame counter, recorded
//! geometry and the transform stack. The API itself is split by category:
//! `crate::color` (gray levels/fill-stroke state), `crate::shapes` (geometry),
//! `crate::transform` (matrix stack), `crate::gif` (GIF recording).
//!
//! Two sizes matter: the **canvas** (`width`/`height`, at most [`MAX_SIZE`]) is
//! the sketch coordinate space and the GIF export size; [`Context::zoom`]
//! only scales the preview **window** (`window_size`), never the canvas/GIF.

use std::collections::HashSet;
use std::path::PathBuf;

use crate::buffer::HostBuffer;
use crate::color::HighlightColor;
use crate::dither::{DitherAlgorithm, DitherTag};
use crate::gif::{GifConfig, GifRecording};
use crate::modes::{EllipseMode, RectMode};
use crate::renderer::{self, FrameCommands, RenderStep};
use crate::shader::{
    ComputeDispatch, ComputeShader, PixelShader, RenderShader, RenderShaderDraw, ShaderCacheKey,
    ShaderDraw, ShaderLimitKind,
};
use crate::texture::HostTexture;
use crate::transform::{Mat3, IDENTITY};
use crate::MAX_SIZE;

const MAX_CAPTURED_LOGS: usize = 1024;

/// Unresolved per-frame render step recorded in draw order (flushed whenever
/// `draw_shader` or a mid-frame `background` splits the current geometry batch).
pub(crate) enum PendingRenderStep {
    Clear(wgpu::Color),
    Geometry {
        fills: Vec<renderer::Vertex>,
        strokes: Vec<renderer::Vertex>,
        images: Vec<crate::image::ImageDraw>,
    },
    Shader(ShaderDraw),
    Render(RenderShaderDraw),
    Compute(ComputeDispatch),
    BufferWrite {
        buffer_idx: usize,
        bytes: Vec<u8>,
    },
    ClearDepth,
    CanvasToTexture {
        texture_idx: usize,
    },
    TextureToCanvas {
        texture_idx: usize,
        linear: bool,
        repeat: bool,
        dither_tag: u8,
    },
}

/// Per-frame drawing context handed to [`Sketch::setup`](crate::Sketch::setup)
/// and [`Sketch::draw`](crate::Sketch::draw): canvas size, frame counter,
/// gray fill/stroke state and the 2D drawing API.
pub struct Context {
    /// Canvas width in pixels (at most [`MAX_SIZE`]); also the GIF width.
    pub width: u32,
    /// Canvas height in pixels (at most [`MAX_SIZE`]); also the GIF height.
    pub height: u32,
    /// Number of the current frame, starts at 1 and counts up every frame.
    pub frame_count: u64,
    /// Mouse cursor X in canvas coordinates (0..=width), updated from window
    /// cursor movement. Starts at 0.0; in headless runs (no window) it stays 0.0.
    pub mouse_x: f32,
    /// Mouse cursor Y in canvas coordinates (0..=height), updated from window
    /// cursor movement. Starts at 0.0; in headless runs (no window) it stays 0.0.
    pub mouse_y: f32,
    /// Whether a mouse button is currently pressed in the window. Starts at
    /// `false`; in headless runs (no window) it stays `false`.
    pub mouse_pressed: bool,

    /// Current fill color (linear RGBA, achromatic — see `color`).
    pub(crate) fill: [f32; 4],
    /// Current stroke color (linear RGBA, achromatic).
    pub(crate) stroke: [f32; 4],
    /// Current stroke width in canvas pixels (default 1.0).
    pub(crate) stroke_weight: f32,
    /// Whether shapes are filled (`fill` sets this, `no_fill` clears it).
    pub(crate) do_fill: bool,
    /// Whether shapes are stroked (`stroke` sets this, `no_stroke` clears it).
    pub(crate) do_stroke: bool,
    /// Whether the current fill color comes from `highlight()` (spot color).
    pub(crate) fill_is_highlight: bool,
    /// Spot color locked by the first `highlight` call (None = not chosen yet).
    pub(crate) highlight_color: Option<crate::color::HighlightColor>,
    /// Whether the "spot color already locked" warning was already printed.
    pub(crate) highlight_color_warned: bool,
    /// How rect()/square() interpret their arguments (set by `rect_mode`).
    pub(crate) rect_mode: RectMode,
    /// How ellipse()/circle() interpret their arguments (set by `ellipse_mode`).
    pub(crate) ellipse_mode: EllipseMode,
    /// Export size requested via `size()`, applied by the runner.
    pub(crate) pending_size: Option<(u32, u32)>,

    /// Clear color for the next frame (`background` sets this).
    pub(crate) clear: wgpu::Color,
    /// Filled triangles recorded for the current frame.
    pub(crate) fills: Vec<renderer::Vertex>,
    /// Stroke quads (as triangles) recorded for the current frame.
    pub(crate) strokes: Vec<renderer::Vertex>,
    /// Active GIF recording, if any (see `gif`).
    pub(crate) gif: Option<GifRecording>,
    /// Whether sketch calls to `save_gif`/`save_gif_to` open files directly.
    /// Native runners leave this `true`; sandboxed hosts disable it so live
    /// previews do not write files to disk until explicit export.
    pub(crate) gif_io_enabled: bool,
    /// Most recent GIF configuration requested by the sketch (`save_gif` / `save_gif_to`).
    pub(crate) requested_gif: Option<GifConfig>,
    /// Transform stack; the bottom entry is the identity matrix (see `transform`).
    pub(crate) matrices: Vec<Mat3>,
    /// Canvas size in pixels (at most [`MAX_SIZE`]); identical to
    /// `width`/`height` and the GIF size.
    pub(crate) canvas: (u32, u32),
    /// Window zoom factor (1.0 = window shows the canvas 1:1).
    pub(crate) zoom_factor: f32,
    /// Sketch name (derived from the type name); used to name exported GIFs.
    pub(crate) sketch_name: String,
    /// Set by `exit()`: the runner stops after the current frame.
    pub(crate) should_exit: bool,
    /// Sketch length in frames, set by `dur()`: the runner stops
    /// automatically once `frame_count` reaches it.
    pub(crate) duration: Option<u64>,
    /// Active dithering (algorithm + color count 2..=16), set by `dither()`.
    pub(crate) dither: Option<(DitherAlgorithm, u8)>,
    /// Ordered dither pattern offset in pixels, set by `dither_offset()`.
    pub(crate) dither_offset: (i32, i32),
    /// Per-draw dither tag applied to subsequent shapes/draws (`dither_for()`,
    /// `no_dither_for()`, `dither_for_reset()`). Persists across frames and is
    /// unaffected by `push()`/`pop()`, mirroring `fill()`/`highlight()`.
    pub(crate) dither_for: DitherTag,
    /// Whether the "Floyd is global-only" diagnostic was already emitted.
    pub(crate) dither_for_floyd_warned: bool,
    /// True if any draw recorded in the current frame carried a non-zero dither tag.
    pub(crate) frame_has_dither_tags: bool,
    /// Set by the window runner when "s" is pressed: record the next frame
    /// into an active [`crate::gif::GifMode::OnKey`] GIF recording.
    pub(crate) gif_frame_requested: bool,
    /// Optional base directory for resolving image paths (sandboxed host mode).
    pub(crate) assets_dir: Option<PathBuf>,
    /// Optional captured log buffer for `println()` (when `None`, prints to stdout).
    pub(crate) captured_logs: Option<Vec<String>>,
    /// Image draws recorded this frame (`image`/`image_size`), path unresolved.
    pub(crate) image_draws: Vec<crate::image::ImageDraw>,
    /// Loaded image textures, indexed via `image_paths`.
    pub(crate) images: Vec<crate::image::Image>,
    /// path -> index into `images`.
    pub(crate) image_paths: std::collections::HashMap<String, usize>,
    /// path -> decoded pixel dimensions (None if unreadable), cached.
    pub(crate) image_dims: std::collections::HashMap<String, Option<(u32, u32)>>,
    /// GPU device/queue, set by the runner once available (for texture upload).
    pub(crate) gpu: Option<(wgpu::Device, wgpu::Queue)>,
    /// Ordered render steps flushed before/between `draw_shader` calls.
    pub(crate) render_steps: Vec<PendingRenderStep>,
    /// Host-managed pixel shaders created via wasm host imports (1-based handle IDs).
    pub(crate) host_shaders: Vec<PixelShader>,
    /// Host-managed render shaders created via wasm host imports (1-based handle IDs).
    pub(crate) host_render_shaders: Vec<RenderShader>,
    /// Host-managed compute shaders created via wasm host imports (1-based handle IDs).
    pub(crate) host_compute_shaders: Vec<ComputeShader>,
    /// Host-owned GPU storage buffers (1-based handle IDs, lazily materialized).
    pub(crate) host_buffers: Vec<HostBuffer>,
    /// Combined byte size of all allocated GPU storage buffers on this context.
    pub(crate) total_buffer_bytes: u64,
    /// Host-owned 2D GPU textures (1-based handle IDs, lazily materialized).
    pub(crate) host_textures: Vec<HostTexture>,
    /// Reusable 1-based texture ID backing `canvas_to_texture()` (allocated once).
    pub(crate) canvas_snapshot_texture_id: Option<u32>,
    /// Shader errors already reported on this context (prevents per-frame spam).
    pub(crate) reported_shader_errors: HashSet<ShaderCacheKey>,
    /// Runtime shader limit notices already reported on this context (prevents per-frame spam).
    pub(crate) reported_limit_errors: HashSet<(ShaderLimitKind, ShaderCacheKey)>,
    /// Runtime buffer limit/error notices already reported on this context (prevents per-frame spam).
    pub(crate) reported_buffer_errors: HashSet<(ShaderLimitKind, u32)>,
    /// Runtime texture limit/error notices already reported on this context (prevents per-frame spam).
    pub(crate) reported_texture_errors: HashSet<(ShaderLimitKind, u32)>,
    /// Number of GPU shader passes recorded so far in the current frame.
    pub(crate) frame_gpu_passes: u32,
    /// Total RenderShader vertex invocations recorded so far in the current frame.
    pub(crate) frame_vertex_invocations: u64,
    /// Total ComputeShader invocations recorded so far in the current frame.
    pub(crate) frame_compute_invocations: u64,
    /// Whether the CPU-fallback shader skip notice was already reported.
    pub(crate) cpu_shader_notice_emitted: bool,
    /// Optional explicit elapsed time override in seconds (live window runner).
    pub(crate) time_override: Option<f32>,
}

impl Context {
    /// New context with defaults: white fill, black 1 px stroke, white
    /// background, no zoom. Size is clamped to [`MAX_SIZE`].
    pub fn new(width: u32, height: u32) -> Self {
        let canvas = (width.min(MAX_SIZE), height.min(MAX_SIZE));
        Context {
            width: canvas.0,
            height: canvas.1,
            frame_count: 0,
            mouse_x: 0.0,
            mouse_y: 0.0,
            mouse_pressed: false,
            fill: crate::color::gray_color(crate::GRAY_LEVELS - 1),
            stroke: crate::color::gray_color(0),
            stroke_weight: 1.0,
            do_fill: true,
            do_stroke: true,
            fill_is_highlight: false,
            highlight_color: None,
            highlight_color_warned: false,
            rect_mode: RectMode::Corner,       // Processing default
            ellipse_mode: EllipseMode::Center, // Processing default
            pending_size: None,
            clear: wgpu::Color::WHITE,
            fills: Vec::new(),
            strokes: Vec::new(),
            gif: None,
            gif_io_enabled: true,
            requested_gif: None,
            matrices: vec![IDENTITY],
            canvas,
            zoom_factor: 1.0,
            sketch_name: "sketch".to_string(),
            should_exit: false,
            duration: None,
            dither: None,
            dither_offset: (0, 0),
            dither_for: DitherTag::Untagged,
            dither_for_floyd_warned: false,
            frame_has_dither_tags: false,
            gif_frame_requested: false,
            assets_dir: None,
            captured_logs: None,
            image_draws: Vec::new(),
            images: Vec::new(),
            image_paths: std::collections::HashMap::new(),
            image_dims: std::collections::HashMap::new(),
            gpu: None,
            render_steps: Vec::new(),
            host_shaders: Vec::new(),
            host_render_shaders: Vec::new(),
            host_compute_shaders: Vec::new(),
            host_buffers: Vec::new(),
            total_buffer_bytes: 0,
            host_textures: Vec::new(),
            canvas_snapshot_texture_id: None,
            reported_shader_errors: HashSet::new(),
            reported_limit_errors: HashSet::new(),
            reported_buffer_errors: HashSet::new(),
            reported_texture_errors: HashSet::new(),
            frame_gpu_passes: 0,
            frame_vertex_invocations: 0,
            frame_compute_invocations: 0,
            cpu_shader_notice_emitted: false,
            time_override: None,
        }
    }

    /// Zero-allocation empty placeholder swapped in while the real [`Context`]
    /// is temporarily moved into thread-local storage by `with_context`.
    pub(crate) fn placeholder() -> Self {
        Context {
            width: 0,
            height: 0,
            frame_count: 0,
            mouse_x: 0.0,
            mouse_y: 0.0,
            mouse_pressed: false,
            fill: [0.0; 4],
            stroke: [0.0; 4],
            stroke_weight: 0.0,
            do_fill: false,
            do_stroke: false,
            fill_is_highlight: false,
            highlight_color: None,
            highlight_color_warned: false,
            rect_mode: RectMode::Corner,
            ellipse_mode: EllipseMode::Center,
            pending_size: None,
            clear: wgpu::Color::BLACK,
            fills: Vec::new(),
            strokes: Vec::new(),
            gif: None,
            gif_io_enabled: false,
            requested_gif: None,
            matrices: Vec::new(),
            canvas: (0, 0),
            zoom_factor: 1.0,
            sketch_name: String::new(),
            should_exit: false,
            duration: None,
            dither: None,
            dither_offset: (0, 0),
            dither_for: DitherTag::Untagged,
            dither_for_floyd_warned: false,
            frame_has_dither_tags: false,
            gif_frame_requested: false,
            assets_dir: None,
            captured_logs: None,
            image_draws: Vec::new(),
            images: Vec::new(),
            image_paths: std::collections::HashMap::new(),
            image_dims: std::collections::HashMap::new(),
            gpu: None,
            render_steps: Vec::new(),
            host_shaders: Vec::new(),
            host_render_shaders: Vec::new(),
            host_compute_shaders: Vec::new(),
            host_buffers: Vec::new(),
            total_buffer_bytes: 0,
            host_textures: Vec::new(),
            canvas_snapshot_texture_id: None,
            reported_shader_errors: HashSet::new(),
            reported_limit_errors: HashSet::new(),
            reported_buffer_errors: HashSet::new(),
            reported_texture_errors: HashSet::new(),
            frame_gpu_passes: 0,
            frame_vertex_invocations: 0,
            frame_compute_invocations: 0,
            cpu_shader_notice_emitted: false,
            time_override: None,
        }
    }

    /// Stop the sketch after the current frame: the window closes (or the
    /// headless loop ends) and a running GIF recording is finalized.
    pub fn exit(&mut self) {
        self.should_exit = true;
    }

    /// Print a message to stdout, like Processing's `println`. Called from
    /// `draw` it prints once per frame — call it in `setup` or guard it with
    /// `frame_count`.
    pub fn println(&mut self, msg: impl std::fmt::Display) {
        if let Some(logs) = &mut self.captured_logs {
            if logs.len() >= MAX_CAPTURED_LOGS {
                logs.remove(0);
            }
            logs.push(msg.to_string());
        } else {
            println!("{msg}");
        }
    }

    /// Set the sketch length in frames. Once `frame_count` reaches `frames`,
    /// the runner stops automatically after that frame — as if `exit()` had
    /// been called in `draw`. Call in `setup`.
    pub fn dur(&mut self, frames: u64) {
        self.duration = Some(frames);
    }

    /// Called by the runners after each frame count increment: if `dur()` was
    /// set and the length is reached, stop after the current frame.
    pub fn check_duration(&mut self) {
        if let Some(n) = self.duration {
            if self.frame_count >= n {
                self.should_exit = true;
            }
        }
    }

    /// Set the export canvas size. Values are clamped to [`MAX_SIZE`] x
    /// [`MAX_SIZE`] — the GIF is never larger than that. Call in `setup`.
    pub fn size(&mut self, w: u32, h: u32) {
        self.pending_size = Some((w.min(MAX_SIZE), h.min(MAX_SIZE)));
    }

    /// Zoom the preview **window** by `factor` (call in `setup`). The window
    /// is shown at `canvas * factor` pixels (pixelated upscale), while the
    /// canvas — and therefore the exported GIF — stays at its size (at most
    /// [`MAX_SIZE`]). Example: `size(128, 128)` + `zoom(4.0)` shows a 512x512
    /// window; the GIF remains 128x128.
    pub fn zoom(&mut self, factor: f32) {
        self.zoom_factor = factor.clamp(0.25, 64.0);
    }

    /// Current canvas size in pixels (at most [`MAX_SIZE`] x [`MAX_SIZE`]).
    pub fn canvas(&self) -> (u32, u32) {
        self.canvas
    }

    /// Preview zoom factor set via [`Context::zoom`] (default 1.0).
    pub fn zoom_factor(&self) -> f32 {
        self.zoom_factor
    }

    /// Whether the sketch requested exit via [`Context::exit`] or reached [`Context::dur`].
    pub fn should_exit(&self) -> bool {
        self.should_exit
    }

    /// Configured sketch duration in frames (set via [`Context::dur`]), if any.
    pub fn duration(&self) -> Option<u64> {
        self.duration
    }

    /// Effective frame rate used for deterministic time progression (`u.time`).
    pub(crate) fn effective_fps(&self) -> u16 {
        self.gif
            .as_ref()
            .map(|g| g.fps)
            .or_else(|| self.requested_gif.map(|g| g.fps))
            .unwrap_or(60)
            .max(1)
    }

    /// Elapsed sketch time in seconds (passed to pixel shaders as `u.time`).
    /// Deterministic (`(frame_count - 1) / fps`) during headless/GIF runs and
    /// host execution; windowed live preview may override with wall-clock time.
    pub fn time(&self) -> f32 {
        if let Some(t) = self.time_override {
            return t;
        }
        self.frame_count.saturating_sub(1) as f32 / self.effective_fps() as f32
    }

    /// Override the elapsed time reported by [`Context::time`] (and `u.time` in
    /// pixel shaders). Pass a non-finite value to clear the override.
    pub fn set_time(&mut self, seconds: f32) {
        self.time_override = seconds.is_finite().then_some(seconds.max(0.0));
    }

    /// Normalized loop progress in `[0.0, 1.0)` over the frame count configured
    /// with [`Context::dur`] (passed to pixel shaders as `u.progress`). Returns
    /// `0.0` when no duration is set.
    pub fn progress(&self) -> f32 {
        match self.duration {
            Some(n) if n > 0 => (self.frame_count.saturating_sub(1) % n) as f32 / n as f32,
            _ => 0.0,
        }
    }

    /// Configured dithering algorithm and color count (set via [`Context::dither`]), if any.
    pub fn dither_config(&self) -> Option<(DitherAlgorithm, u8)> {
        self.dither
    }

    /// Configured ordered dither pattern offset in pixels (set via [`Context::dither_offset`]).
    pub fn dither_offset_config(&self) -> (i32, i32) {
        self.dither_offset
    }

    /// Configured per-draw dither tag (set via [`Context::dither_for`],
    /// [`Context::no_dither_for`], or [`Context::dither_for_reset`]).
    pub fn dither_for_config(&self) -> DitherTag {
        self.dither_for
    }

    /// Return the encoded 8-bit dither tag for a newly emitted draw, marking
    /// the current frame as having per-pixel tags whenever the tag is non-zero.
    pub(crate) fn active_dither_tag(&mut self) -> u8 {
        let byte = self.dither_for.encode();
        if byte != DitherTag::UNTAGGED_BYTE {
            self.frame_has_dither_tags = true;
        }
        byte
    }

    /// Set the sketch name used for auto-named GIF exports (`<name>-1.gif`, ...).
    pub fn set_sketch_name(&mut self, name: impl Into<String>) {
        self.sketch_name = name.into();
    }

    /// Configure a sandboxed base directory for resolving image paths.
    pub fn set_assets_dir(&mut self, dir: impl Into<PathBuf>) {
        self.assets_dir = Some(dir.into());
    }

    /// Enable or disable direct filesystem GIF writes from sketch `save_gif` /
    /// `save_gif_to` calls. When disabled, calls still record [`Context::requested_gif`].
    pub fn set_gif_io_enabled(&mut self, enabled: bool) {
        self.gif_io_enabled = enabled;
    }

    /// Capture [`Context::println`] messages into an internal buffer instead of
    /// writing directly to stdout.
    pub fn enable_log_capture(&mut self) {
        if self.captured_logs.is_none() {
            self.captured_logs = Some(Vec::new());
        }
    }

    /// Drain all captured [`Context::println`] messages (if log capture is enabled).
    pub fn take_logs(&mut self) -> Vec<String> {
        self.captured_logs
            .as_mut()
            .map(std::mem::take)
            .unwrap_or_default()
    }

    /// Window size in physical pixels: canvas scaled by the zoom factor.
    pub fn window_size(&self) -> (u32, u32) {
        (
            (self.canvas.0 as f32 * self.zoom_factor).round() as u32,
            (self.canvas.1 as f32 * self.zoom_factor).round() as u32,
        )
    }

    /// Apply a size requested via `size()` (called by the runner after `setup`).
    pub fn set_canvas(&mut self, w: u32, h: u32) {
        self.canvas = (w.min(MAX_SIZE), h.min(MAX_SIZE));
        self.width = self.canvas.0;
        self.height = self.canvas.1;
        self.matrices = vec![IDENTITY];
    }

    /// Take the size requested via `size()`, if any.
    pub fn take_pending_size(&mut self) -> Option<(u32, u32)> {
        self.pending_size.take()
    }

    /// Apply any pending size requested via `size()` and return the applied size.
    pub fn apply_pending_size(&mut self) -> Option<(u32, u32)> {
        let size = self.take_pending_size()?;
        self.set_canvas(size.0, size.1);
        Some(self.canvas)
    }

    /// Store a physical window cursor position as canvas coordinates in
    /// `mouse_x`/`mouse_y` (called by the window runner on cursor movement).
    /// `win_w`/`win_h` is the window's inner size in physical pixels; scaling
    /// by the actual window size (not the zoom factor) keeps the mapping
    /// correct on HiDPI displays. Values outside the window are clamped to
    /// `0.0..=width` and `0.0..=height`.
    pub fn set_mouse_physical(&mut self, px: f64, py: f64, win_w: u32, win_h: u32) {
        if win_w == 0 || win_h == 0 || !px.is_finite() || !py.is_finite() {
            return;
        }
        let nx = (px / win_w as f64).clamp(0.0, 1.0);
        let ny = (py / win_h as f64).clamp(0.0, 1.0);
        self.mouse_x = (nx * self.canvas.0 as f64) as f32;
        self.mouse_y = (ny * self.canvas.1 as f64) as f32;
    }

    /// Loaded image textures cached on this context.
    pub fn images(&self) -> &[crate::image::Image] {
        &self.images
    }

    /// Flush any currently accumulated geometry into `render_steps`.
    pub(crate) fn flush_geometry_step(&mut self) {
        if !self.fills.is_empty() || !self.strokes.is_empty() || !self.image_draws.is_empty() {
            let fills = std::mem::take(&mut self.fills);
            let strokes = std::mem::take(&mut self.strokes);
            let images = std::mem::take(&mut self.image_draws);
            self.render_steps.push(PendingRenderStep::Geometry {
                fills,
                strokes,
                images,
            });
        }
    }

    /// Hand the ordered frame commands (geometry batches + shader/compute passes)
    /// to the renderer and reset for the next frame.
    pub fn take_frame_commands(&mut self) -> FrameCommands {
        let clear = self.clear;
        self.clear = wgpu::Color::WHITE;
        self.flush_geometry_step();
        self.materialize_buffers();
        self.materialize_textures();
        let highlight_rgba = self.highlight_color.unwrap_or(HighlightColor::Red).rgba();
        let pending = std::mem::take(&mut self.render_steps);
        let mut steps = Vec::with_capacity(pending.len());
        for step in pending {
            match step {
                PendingRenderStep::Clear(c) => steps.push(RenderStep::Clear(c)),
                PendingRenderStep::Geometry {
                    fills,
                    strokes,
                    images,
                } => {
                    let resolved = self.resolve_image_draws_vec(images);
                    steps.push(RenderStep::Geometry {
                        fills,
                        strokes,
                        images: resolved,
                    });
                }
                PendingRenderStep::Shader(draw) => steps.push(RenderStep::Shader(draw)),
                PendingRenderStep::Render(draw) => steps.push(RenderStep::Render(draw)),
                PendingRenderStep::Compute(dispatch) => steps.push(RenderStep::Compute(dispatch)),
                PendingRenderStep::BufferWrite { buffer_idx, bytes } => {
                    steps.push(RenderStep::BufferWrite { buffer_idx, bytes });
                }
                PendingRenderStep::ClearDepth => steps.push(RenderStep::ClearDepth),
                PendingRenderStep::CanvasToTexture { texture_idx } => {
                    steps.push(RenderStep::CanvasToTexture { texture_idx });
                }
                PendingRenderStep::TextureToCanvas {
                    texture_idx,
                    linear,
                    repeat,
                    dither_tag,
                } => {
                    steps.push(RenderStep::TextureToCanvas {
                        texture_idx,
                        linear,
                        repeat,
                        highlight_rgba,
                        dither_tag,
                    });
                }
            }
        }
        self.frame_gpu_passes = 0;
        self.frame_vertex_invocations = 0;
        self.frame_compute_invocations = 0;
        let has_dither_tags = self.frame_has_dither_tags;
        self.frame_has_dither_tags = false;
        FrameCommands {
            clear,
            steps,
            dither: self.dither,
            dither_offset: self.dither_offset,
            has_dither_tags,
        }
    }

    /// Hand the recorded geometry to the renderer and reset for the next frame.
    /// Image draws are resolved to loaded textures here (lazy upload, needs the
    /// GPU device set by the runner).
    pub fn take_commands(
        &mut self,
    ) -> (
        wgpu::Color,
        Vec<renderer::Vertex>,
        Vec<renderer::Vertex>,
        Vec<crate::image::ResolvedImageDraw>,
    ) {
        let clear = self.clear;
        self.clear = wgpu::Color::WHITE;
        self.render_steps.clear();
        self.frame_gpu_passes = 0;
        self.frame_vertex_invocations = 0;
        self.frame_compute_invocations = 0;
        self.frame_has_dither_tags = false;
        let draws = self.resolve_image_draws();
        (
            clear,
            std::mem::take(&mut self.fills),
            std::mem::take(&mut self.strokes),
            draws,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn canvas_is_clamped_to_max_size() {
        let mut h = Context::new(800, 600);
        assert_eq!(h.canvas, (MAX_SIZE, MAX_SIZE));
        h.size(640, 360);
        assert_eq!(h.take_pending_size(), Some((MAX_SIZE, MAX_SIZE)));
        h.size(64, 100);
        assert_eq!(h.take_pending_size(), Some((64, 100)));
    }

    #[test]
    fn zoom_scales_window_only() {
        let mut h = Context::new(128, 128);
        h.zoom(2.0);
        // canvas/coordinates unchanged ...
        assert_eq!((h.width, h.height), (128, 128));
        assert_eq!(h.canvas, (128, 128));
        assert_eq!(h.transform_point(64.0, 64.0), (64.0, 64.0));
        // ... only the window grows
        assert_eq!(h.window_size(), (256, 256));
    }

    #[test]
    fn mouse_maps_window_to_canvas_coords() {
        let mut h = Context::new(128, 128);
        // defaults: no cursor movement yet, no button pressed (headless case too)
        assert_eq!((h.mouse_x, h.mouse_y), (0.0, 0.0));
        assert!(!h.mouse_pressed);
        h.set_canvas(64, 32);
        // top-left origin
        h.set_mouse_physical(0.0, 0.0, 128, 64);
        assert_eq!((h.mouse_x, h.mouse_y), (0.0, 0.0));
        // middle of the first pixel (0, 0) at zoom(2): physical (1, 1) -> canvas (0.5, 0.5)
        h.set_mouse_physical(1.0, 1.0, 128, 64);
        assert_eq!((h.mouse_x, h.mouse_y), (0.5, 0.5));
        // window = canvas * zoom(2): 128x64 physical at scale 1.0
        h.set_mouse_physical(64.0, 16.0, 128, 64);
        assert_eq!((h.mouse_x, h.mouse_y), (32.0, 8.0));
        // HiDPI: same canvas, double-resolution window 256x128
        h.set_mouse_physical(2.0, 2.0, 256, 128);
        assert_eq!((h.mouse_x, h.mouse_y), (0.5, 0.5));
        h.set_mouse_physical(128.0, 32.0, 256, 128);
        assert_eq!((h.mouse_x, h.mouse_y), (32.0, 8.0));
        // window corner maps to the canvas corner
        h.set_mouse_physical(256.0, 128.0, 256, 128);
        assert_eq!((h.mouse_x, h.mouse_y), (64.0, 32.0));
        // out-of-bounds physical positions clamp to 0..=width and 0..=height
        h.set_mouse_physical(-20.0, 500.0, 256, 128);
        assert_eq!((h.mouse_x, h.mouse_y), (0.0, 32.0));
        h.set_mouse_physical(400.0, -5.0, 256, 128);
        assert_eq!((h.mouse_x, h.mouse_y), (64.0, 0.0));
        // zero window size is ignored without producing NaN/inf
        h.set_mouse_physical(10.0, 10.0, 0, 128);
        assert_eq!((h.mouse_x, h.mouse_y), (64.0, 0.0));
    }

    #[test]
    fn mouse_coords_match_drawing_origin_and_pixel_centers() {
        let mut h = Context::new(16, 16);
        // Middle of pixel (3, 5) in a 4x zoomed (64x64) window -> canvas (3.5, 5.5)
        h.set_mouse_physical(14.0, 22.0, 64, 64);
        assert_eq!((h.mouse_x, h.mouse_y), (3.5, 5.5));

        h.background(0);
        h.no_stroke();
        h.fill(127);
        // Top-left pixel (0, 0) spans [0, 1] x [0, 1]
        h.rect(0.0, 0.0, 1.0, 1.0);
        // Circle centered at mouse lands under the cursor
        let (mx, my) = (h.mouse_x, h.mouse_y);
        h.circle(mx, my, 3.0);

        let cmds = h.take_frame_commands();
        let (rgba, _) = renderer::render_frame_to_rgba_cpu((16, 16), &cmds, h.images());
        let px = |x: u32, y: u32| -> [u8; 4] {
            let i = ((y * 16 + x) * 4) as usize;
            [rgba[i], rgba[i + 1], rgba[i + 2], rgba[i + 3]]
        };
        assert_eq!(
            px(0, 0),
            [255, 255, 255, 255],
            "top-left rect(0,0,1,1) hits (0,0)"
        );
        assert_eq!(
            px(0, 15),
            [0, 0, 0, 255],
            "bottom-left stays background (y grows down)"
        );
        assert_eq!(
            px(3, 5),
            [255, 255, 255, 255],
            "circle at (mouse_x, mouse_y) hits (3,5)"
        );
        assert_eq!(px(15, 15), [0, 0, 0, 255]);
    }

    #[test]
    fn zoom_applies_after_size() {
        let mut h = Context::new(128, 128);
        h.size(64, 64);
        let (cw, ch) = h.take_pending_size().unwrap();
        h.set_canvas(cw, ch);
        h.zoom(4.0);
        assert_eq!(h.canvas, (64, 64));
        assert_eq!((h.width, h.height), (64, 64)); // sketch coords = canvas
        assert_eq!(h.window_size(), (256, 256)); // window = canvas * zoom
    }
}
