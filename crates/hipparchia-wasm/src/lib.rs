//! **hipparchia-wasm** — `wasm-bindgen` bindings encapsulating
//! [`hipparchia_core`] for browser hosts.
//!
//! Exposes [`HipparchiaCore`] (the full Hipparchia drawing context, WebGPU
//! offscreen rendering with automatic CPU raster fallback, post-process
//! dithering, and in-memory image registration) and [`GifRecorder`] (in-memory
//! GIF89a encoding) with generated TypeScript type definitions.
//!
//! Designed as the browser-side core runtime behind a TypeScript glue layer
//! that links compiled Rust sketch `.wasm` modules (built against
//! `hipparchia-sketch`) to these core functions via the `"hipparchia"` wasm
//! import namespace.

use hipparchia_core::renderer::{
    create_device_async, render_frame_to_rgba_cpu, Offscreen, Renderer,
};
use hipparchia_core::{
    default_delay_cs, encode_gif_optimized, fit_gif_to_target_size, validate_compute_wgsl,
    validate_compute_wgsl_with_textures, validate_render_wgsl, validate_render_wgsl_with_buffers,
    validate_wgsl, BufferElementKind, Context, DispatchDims, GifDither, GifLoop,
    GifOptimizeOptions, MemoryGifEncoder, PrimitiveTopology, RecordedGifFrames, TargetSizeResult,
    Texture, UniformValue, GRAY_LEVELS, MAX_SIZE,
};
use wasm_bindgen::prelude::*;

/// Maximum canvas width and height in pixels (`128`).
#[wasm_bindgen]
pub fn max_size() -> u32 {
    MAX_SIZE
}

/// Number of gray levels (`128`: `0` = black ..= `127` = white).
#[wasm_bindgen]
pub fn gray_levels() -> u8 {
    GRAY_LEVELS
}

/// Sine of `x` degrees (Processing/Hipparchia convention).
#[wasm_bindgen]
pub fn sin_deg(x: f32) -> f32 {
    hipparchia_core::sin(x)
}

/// Cosine of `x` degrees.
#[wasm_bindgen]
pub fn cos_deg(x: f32) -> f32 {
    hipparchia_core::cos(x)
}

/// Tangent of `x` degrees.
#[wasm_bindgen]
pub fn tan_deg(x: f32) -> f32 {
    hipparchia_core::tan(x)
}

/// Linearly remap `value` from `[from_min, from_max]` into `[to_min, to_max]`.
#[wasm_bindgen]
pub fn map_range(value: f32, from_min: f32, from_max: f32, to_min: f32, to_max: f32) -> f32 {
    hipparchia_core::map(value, from_min, from_max, to_min, to_max)
}

/// Return a fresh non-zero 64-bit PRNG seed for initializing a guest sketch's
/// `hp_random_seed` import.
#[wasm_bindgen]
pub fn next_random_seed() -> u64 {
    hipparchia_core::next_seed()
}

/// Stroke cap style (matches `hipparchia_core::StrokeCap`).
#[wasm_bindgen]
#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StrokeCap {
    Rect = 0,
}

/// Spot highlight colors (matches `hipparchia_core::HighlightColor`).
#[wasm_bindgen]
#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HighlightColor {
    Red = 0,
    Green = 1,
    Blue = 2,
    Yellow = 3,
    Magenta = 4,
    Cyan = 5,
}

impl From<HighlightColor> for hipparchia_core::HighlightColor {
    fn from(c: HighlightColor) -> Self {
        match c {
            HighlightColor::Red => Self::Red,
            HighlightColor::Green => Self::Green,
            HighlightColor::Blue => Self::Blue,
            HighlightColor::Yellow => Self::Yellow,
            HighlightColor::Magenta => Self::Magenta,
            HighlightColor::Cyan => Self::Cyan,
        }
    }
}

/// Post-process dithering algorithm (matches `hipparchia_core::DitherAlgorithm`).
#[wasm_bindgen]
#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DitherAlgorithm {
    Floyd = 0,
    Bayer = 1,
    BlueNoise = 2,
}

impl From<DitherAlgorithm> for hipparchia_core::DitherAlgorithm {
    fn from(a: DitherAlgorithm) -> Self {
        match a {
            DitherAlgorithm::Floyd => Self::Floyd,
            DitherAlgorithm::Bayer => Self::Bayer,
            DitherAlgorithm::BlueNoise => Self::BlueNoise,
        }
    }
}

/// GIF capture mode (matches `hipparchia_core::GifMode`).
#[wasm_bindgen]
#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GifMode {
    EveryFrame = 0,
    OnKey = 1,
}

impl From<GifMode> for hipparchia_core::GifMode {
    fn from(m: GifMode) -> Self {
        match m {
            GifMode::EveryFrame => Self::EveryFrame,
            GifMode::OnKey => Self::OnKey,
        }
    }
}

impl From<hipparchia_core::GifMode> for GifMode {
    fn from(m: hipparchia_core::GifMode) -> Self {
        match m {
            hipparchia_core::GifMode::EveryFrame => Self::EveryFrame,
            hipparchia_core::GifMode::OnKey => Self::OnKey,
        }
    }
}

/// Rectangle coordinate mode (matches `hipparchia_core::RectMode`).
#[wasm_bindgen]
#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RectMode {
    Corner = 0,
    Corners = 1,
    Center = 2,
    Radius = 3,
}

impl From<RectMode> for hipparchia_core::RectMode {
    fn from(m: RectMode) -> Self {
        match m {
            RectMode::Corner => Self::Corner,
            RectMode::Corners => Self::Corners,
            RectMode::Center => Self::Center,
            RectMode::Radius => Self::Radius,
        }
    }
}

/// Ellipse coordinate mode (matches `hipparchia_core::EllipseMode`).
#[wasm_bindgen]
#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EllipseMode {
    Center = 0,
    Radius = 1,
    Corner = 2,
    Corners = 3,
}

impl From<EllipseMode> for hipparchia_core::EllipseMode {
    fn from(m: EllipseMode) -> Self {
        match m {
            EllipseMode::Center => Self::Center,
            EllipseMode::Radius => Self::Radius,
            EllipseMode::Corner => Self::Corner,
            EllipseMode::Corners => Self::Corners,
        }
    }
}

struct GpuBackend {
    device: wgpu::Device,
    queue: wgpu::Queue,
    renderer: Renderer,
    offscreen: Option<Offscreen>,
}

/// Browser-side Hipparchia core runtime holding the drawing [`Context`],
/// optional WebGPU device/pipeline (with automatic CPU raster fallback), and
/// the most recently rendered RGBA8 frame buffer.
#[wasm_bindgen]
pub struct HipparchiaCore {
    ctx: Context,
    gpu: Option<GpuBackend>,
    last_rgba: Vec<u8>,
    last_width: u32,
    last_height: u32,
}

fn new_browser_context(width: u32, height: u32) -> Context {
    let mut ctx = Context::new(width, height);
    ctx.set_gif_io_enabled(false);
    ctx.enable_log_capture();
    ctx
}

#[wasm_bindgen]
impl HipparchiaCore {
    /// Create a core runtime initialized with the synchronous CPU rasterizer.
    #[wasm_bindgen(constructor)]
    pub fn new(width: u32, height: u32) -> Self {
        let ctx = new_browser_context(width, height);
        let (cw, ch) = ctx.canvas();
        Self {
            ctx,
            gpu: None,
            last_rgba: vec![0u8; (cw * ch * 4) as usize],
            last_width: cw,
            last_height: ch,
        }
    }

    /// Asynchronously create a core runtime. When `prefer_webgpu` is `true`,
    /// initializes `wgpu` on browser WebGPU (`navigator.gpu`) and falls back
    /// transparently to the CPU rasterizer if WebGPU is unavailable.
    pub async fn create(width: u32, height: u32, prefer_webgpu: bool) -> Self {
        let mut core = Self::new(width, height);
        if prefer_webgpu {
            if let Ok((device, queue)) = create_device_async().await {
                let renderer = Renderer::new(&device, wgpu::TextureFormat::Rgba8Unorm);
                core.ctx.set_gpu(device.clone(), queue.clone());
                core.gpu = Some(GpuBackend {
                    device,
                    queue,
                    renderer,
                    offscreen: None,
                });
            }
        }
        core
    }

    /// Active rasterization backend: `"webgpu"` or `"cpu"`.
    pub fn backend_name(&self) -> String {
        if self.gpu.is_some() {
            "webgpu".to_string()
        } else {
            "cpu".to_string()
        }
    }

    /// Whether the active rasterization backend is WebGPU.
    pub fn is_webgpu(&self) -> bool {
        self.gpu.is_some()
    }

    /// Reset all sketch drawing state (preserving any initialized WebGPU device).
    pub fn reset(&mut self, width: u32, height: u32) {
        let mut ctx = new_browser_context(width, height);
        if let Some(gpu) = &self.gpu {
            ctx.set_gpu(gpu.device.clone(), gpu.queue.clone());
        }
        let (cw, ch) = ctx.canvas();
        self.ctx = ctx;
        self.last_width = cw;
        self.last_height = ch;
        self.last_rgba = vec![0u8; (cw * ch * 4) as usize];
        if let Some(gpu) = &mut self.gpu {
            gpu.offscreen = None;
            gpu.renderer.clear_shader_caches();
        }
    }

    // --- Context state queries ---

    pub fn width(&self) -> u32 {
        self.ctx.width
    }

    pub fn height(&self) -> u32 {
        self.ctx.height
    }

    pub fn frame_count(&self) -> u64 {
        self.ctx.frame_count
    }

    pub fn mouse_x(&self) -> f32 {
        self.ctx.mouse_x
    }

    pub fn mouse_y(&self) -> f32 {
        self.ctx.mouse_y
    }

    pub fn mouse_pressed(&self) -> bool {
        self.ctx.mouse_pressed
    }

    pub fn set_mouse(&mut self, x: f32, y: f32, pressed: bool) {
        self.ctx.mouse_x = x;
        self.ctx.mouse_y = y;
        self.ctx.mouse_pressed = pressed;
    }

    pub fn zoom_factor(&self) -> f32 {
        self.ctx.zoom_factor()
    }

    pub fn should_exit(&self) -> bool {
        self.ctx.should_exit()
    }

    pub fn duration(&self) -> Option<u64> {
        self.ctx.duration()
    }

    pub fn is_recording_gif(&self) -> bool {
        self.ctx.is_recording_gif()
    }

    pub fn requested_gif_fps(&self) -> Option<u16> {
        self.ctx.requested_gif().map(|g| g.fps)
    }

    pub fn requested_gif_frames(&self) -> Option<u64> {
        self.ctx.requested_gif().map(|g| g.frames)
    }

    pub fn requested_gif_mode(&self) -> Option<GifMode> {
        self.ctx.requested_gif().map(|g| g.mode.into())
    }

    pub fn take_logs(&mut self) -> Vec<String> {
        self.ctx.take_logs()
    }

    pub fn set_sketch_name(&mut self, name: &str) {
        self.ctx.set_sketch_name(name);
    }

    // --- Lifecycle & canvas config ---

    pub fn exit(&mut self) {
        self.ctx.exit();
    }

    pub fn println(&mut self, msg: &str) {
        self.ctx.println(msg);
    }

    pub fn dur(&mut self, frames: u64) {
        self.ctx.dur(frames);
    }

    pub fn size(&mut self, w: u32, h: u32) {
        self.ctx.size(w, h);
    }

    pub fn apply_pending_size(&mut self) {
        self.ctx.apply_pending_size();
        let (cw, ch) = self.ctx.canvas();
        if (cw, ch) != (self.last_width, self.last_height) {
            self.last_width = cw;
            self.last_height = ch;
            self.last_rgba = vec![0u8; (cw * ch * 4) as usize];
            if let Some(gpu) = &mut self.gpu {
                gpu.offscreen = None;
            }
        }
    }

    pub fn zoom(&mut self, factor: f32) {
        if factor.is_finite() {
            self.ctx.zoom(factor);
        }
    }

    // --- Color / fill / stroke ---

    pub fn background(&mut self, gray: u8) {
        self.ctx.background(gray);
    }

    pub fn fill(&mut self, gray: u8) {
        self.ctx.fill(gray);
    }

    pub fn highlight(&mut self, color: HighlightColor) {
        self.ctx.highlight(color.into());
    }

    pub fn highlight_raw(&mut self, color: u32) {
        if let Some(hc) = hipparchia_core::HighlightColor::from_u32(color) {
            self.ctx.highlight(hc);
        }
    }

    pub fn no_fill(&mut self) {
        self.ctx.no_fill();
    }

    pub fn stroke(&mut self, gray: u8) {
        self.ctx.stroke(gray);
    }

    pub fn stroke_weight(&mut self, w: f32) {
        if w.is_finite() {
            self.ctx.stroke_weight(w);
        }
    }

    pub fn stroke_cap(&mut self, cap: StrokeCap) {
        let _ = cap;
        self.ctx.stroke_cap(hipparchia_core::StrokeCap::Rect);
    }

    pub fn stroke_cap_raw(&mut self, cap: u32) {
        if cap == hipparchia_core::StrokeCap::Rect as u32 {
            self.ctx.stroke_cap(hipparchia_core::StrokeCap::Rect);
        }
    }

    pub fn no_stroke(&mut self) {
        self.ctx.no_stroke();
    }

    // --- Shapes ---

    pub fn line(&mut self, x1: f32, y1: f32, x2: f32, y2: f32) {
        self.ctx.line(x1, y1, x2, y2);
    }

    pub fn rect(&mut self, x: f32, y: f32, w: f32, h: f32) {
        self.ctx.rect(x, y, w, h);
    }

    pub fn square(&mut self, x: f32, y: f32, extent: f32) {
        self.ctx.square(x, y, extent);
    }

    pub fn circle(&mut self, x: f32, y: f32, d: f32) {
        self.ctx.circle(x, y, d);
    }

    pub fn ellipse(&mut self, x: f32, y: f32, w: f32, h: f32) {
        self.ctx.ellipse(x, y, w, h);
    }

    // --- Drawing modes ---

    pub fn rect_mode(&mut self, mode: RectMode) {
        self.ctx.rect_mode(mode.into());
    }

    pub fn rect_mode_raw(&mut self, mode: u32) {
        if let Some(m) = hipparchia_core::RectMode::from_u32(mode) {
            self.ctx.rect_mode(m);
        }
    }

    pub fn ellipse_mode(&mut self, mode: EllipseMode) {
        self.ctx.ellipse_mode(mode.into());
    }

    pub fn ellipse_mode_raw(&mut self, mode: u32) {
        if let Some(m) = hipparchia_core::EllipseMode::from_u32(mode) {
            self.ctx.ellipse_mode(m);
        }
    }

    // --- Transform stack ---

    pub fn push(&mut self) {
        self.ctx.push();
    }

    pub fn pop(&mut self) {
        self.ctx.pop();
    }

    pub fn translate(&mut self, x: f32, y: f32) {
        self.ctx.translate(x, y);
    }

    pub fn rotate(&mut self, angle: f32) {
        self.ctx.rotate(angle);
    }

    pub fn scale(&mut self, x: f32, y: f32) {
        self.ctx.scale(x, y);
    }

    pub fn scale_uniform(&mut self, s: f32) {
        self.ctx.scale_uniform(s);
    }

    // --- Dither & GIF config ---

    pub fn dither(&mut self, algorithm: DitherAlgorithm, colors: u8) {
        self.ctx.dither(algorithm.into(), colors);
    }

    pub fn dither_raw(&mut self, algorithm: u32, colors: u32) {
        if let Some(algo) = hipparchia_core::DitherAlgorithm::from_u32(algorithm) {
            self.ctx.dither(algo, colors.min(u8::MAX as u32) as u8);
        }
    }

    pub fn dither_offset(&mut self, x: i32, y: i32) {
        self.ctx.dither_offset(x, y);
    }

    pub fn dither_for(&mut self, algorithm: DitherAlgorithm, colors: u8) {
        self.ctx.dither_for(algorithm.into(), colors);
    }

    pub fn dither_for_raw(&mut self, algorithm: u32, colors: u32) {
        if let Some(algo) = hipparchia_core::DitherAlgorithm::from_u32(algorithm) {
            self.ctx.dither_for(algo, colors.min(u8::MAX as u32) as u8);
        }
    }

    pub fn no_dither_for(&mut self) {
        self.ctx.no_dither_for();
    }

    pub fn dither_for_reset(&mut self) {
        self.ctx.dither_for_reset();
    }

    pub fn save_gif(&mut self, fps: u16, frames: u64, mode: GifMode) {
        self.ctx.save_gif(fps, frames, mode.into());
    }

    pub fn save_gif_raw(&mut self, fps: u32, frames: u64, mode: u32) {
        let mode = hipparchia_core::GifMode::from_u32(mode)
            .unwrap_or(hipparchia_core::GifMode::EveryFrame);
        self.ctx
            .save_gif(fps.min(u16::MAX as u32) as u16, frames, mode);
    }

    pub fn save_gif_to_raw(&mut self, path: &str, fps: u32, frames: u64, mode: u32) -> i32 {
        let mode = hipparchia_core::GifMode::from_u32(mode)
            .unwrap_or(hipparchia_core::GifMode::EveryFrame);
        let res = self
            .ctx
            .save_gif_to(path, fps.min(u16::MAX as u32) as u16, frames, mode);
        if res.is_ok() {
            0
        } else {
            -1
        }
    }

    // --- Images (registered in memory from fetched bytes) ---

    /// Register encoded image bytes (PNG, JPEG, GIF, WebP, BMP) under `path` so
    /// sketches calling `h.image(path, ...)` or `h.image_size(path, ...)` work
    /// in the browser without a filesystem. Returns `[width, height]`.
    pub fn register_image(&mut self, path: &str, bytes: &[u8]) -> Result<Vec<u32>, JsValue> {
        let (w, h) = self
            .ctx
            .register_image_bytes(path, bytes)
            .map_err(|e| JsValue::from_str(&e))?;
        Ok(vec![w, h])
    }

    pub fn image(&mut self, path: &str, x: f32, y: f32) {
        self.ctx.image(path, x, y);
    }

    pub fn image_size(&mut self, path: &str, x: f32, y: f32, w: f32, h: f32) {
        self.ctx.image_size(path, x, y, w, h);
    }

    // --- Time, progress & pixel shaders ---

    pub fn time(&self) -> f32 {
        self.ctx.time()
    }

    pub fn progress(&self) -> f32 {
        self.ctx.progress()
    }

    pub fn shader_new(&mut self, source: &str) -> u32 {
        self.ctx.shader_new(source)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn shader_uniform_raw(
        &mut self,
        id: u32,
        name: &str,
        kind: u32,
        x: f32,
        y: f32,
        z: f32,
        w: f32,
    ) {
        if let Some(val) = UniformValue::from_raw(kind, x, y, z, w) {
            self.ctx.shader_uniform(id, name, val);
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn shader_set_raw(
        &mut self,
        id: u32,
        name: &str,
        kind: u32,
        x: f32,
        y: f32,
        z: f32,
        w: f32,
    ) {
        if let Some(val) = UniformValue::from_raw(kind, x, y, z, w) {
            self.ctx.shader_set(id, name, val);
        }
    }

    pub fn shader_uniform_bytes(&mut self, id: u32, name: &str, kind: u32, bytes: &[u8]) {
        if let Some(val) = UniformValue::from_bytes(kind, bytes) {
            self.ctx.shader_uniform(id, name, val);
        }
    }

    pub fn shader_set_bytes(&mut self, id: u32, name: &str, kind: u32, bytes: &[u8]) {
        if let Some(val) = UniformValue::from_bytes(kind, bytes) {
            self.ctx.shader_set(id, name, val);
        }
    }

    pub fn draw_shader_id(&mut self, id: u32) {
        self.ctx.draw_shader_id(id);
    }

    pub fn render_shader_new(&mut self, source: &str) -> u32 {
        self.ctx.render_shader_new(source)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn render_shader_uniform_raw(
        &mut self,
        id: u32,
        name: &str,
        kind: u32,
        x: f32,
        y: f32,
        z: f32,
        w: f32,
    ) {
        if let Some(val) = UniformValue::from_raw(kind, x, y, z, w) {
            self.ctx.render_shader_uniform(id, name, val);
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn render_shader_set_raw(
        &mut self,
        id: u32,
        name: &str,
        kind: u32,
        x: f32,
        y: f32,
        z: f32,
        w: f32,
    ) {
        if let Some(val) = UniformValue::from_raw(kind, x, y, z, w) {
            self.ctx.render_shader_set(id, name, val);
        }
    }

    pub fn render_shader_uniform_bytes(&mut self, id: u32, name: &str, kind: u32, bytes: &[u8]) {
        if let Some(val) = UniformValue::from_bytes(kind, bytes) {
            self.ctx.render_shader_uniform(id, name, val);
        }
    }

    pub fn render_shader_set_bytes(&mut self, id: u32, name: &str, kind: u32, bytes: &[u8]) {
        if let Some(val) = UniformValue::from_bytes(kind, bytes) {
            self.ctx.render_shader_set(id, name, val);
        }
    }

    pub fn render_shader_buffer(&mut self, id: u32, name: &str, buf_id: u32) {
        self.ctx.render_shader_buffer(id, name, buf_id);
    }

    pub fn render_shader_set_buffer(&mut self, id: u32, name: &str, buf_id: u32) {
        self.ctx.render_shader_set_buffer(id, name, buf_id);
    }

    pub fn render_shader_highlight_raw(&mut self, id: u32, color: u32) {
        if let Some(hc) = hipparchia_core::HighlightColor::from_u32(color) {
            self.ctx.render_shader_highlight(id, hc);
        }
    }

    pub fn draw_render_shader_id(
        &mut self,
        id: u32,
        topology: u32,
        vertex_count: u32,
        instance_count: u32,
    ) {
        if let Some(topo) = PrimitiveTopology::from_u32(topology) {
            self.ctx
                .draw_render_shader_id(id, topo, vertex_count, instance_count);
        }
    }

    pub fn draw_render_shader_quads_id(
        &mut self,
        id: u32,
        vertex_count: u32,
        instance_count: u32,
        size: f32,
    ) {
        self.ctx
            .draw_render_shader_quads_id(id, vertex_count, instance_count, size);
    }

    // --- GPU storage buffers & compute shaders ---

    pub fn buffer_new(&mut self, elem_kind: u32, count: u32) -> u32 {
        let Some(kind) = BufferElementKind::from_u32(elem_kind) else {
            return 0;
        };
        let buf = self.ctx.buffer_new(kind, count);
        if buf.is_empty() {
            0
        } else {
            self.ctx.buffers().len() as u32
        }
    }

    pub fn buffer_from_bytes(&mut self, elem_kind: u32, bytes: &[u8]) -> u32 {
        let Some(kind) = BufferElementKind::from_u32(elem_kind) else {
            return 0;
        };
        let buf = self.ctx.buffer_from_bytes(kind, bytes.to_vec());
        if buf.is_empty() {
            0
        } else {
            self.ctx.buffers().len() as u32
        }
    }

    pub fn buffer_from_bytes_oversized(&mut self, elem_kind: u32, byte_len: u32) -> u32 {
        if let Some(kind) = BufferElementKind::from_u32(elem_kind) {
            let _ = self
                .ctx
                .buffer_from_bytes_oversized(kind, byte_len as usize);
        }
        0
    }

    pub fn buffer_write(&mut self, id: u32, elem_kind: u32, bytes: &[u8]) {
        if let Some(kind) = BufferElementKind::from_u32(elem_kind) {
            self.ctx.buffer_write(id, kind, bytes.to_vec());
        }
    }

    pub fn buffer_write_oversized(&mut self, id: u32, elem_kind: u32, byte_len: u32) {
        if let Some(kind) = BufferElementKind::from_u32(elem_kind) {
            let elem_count = (byte_len as usize) / kind.byte_stride();
            self.ctx.buffer_write_oversized(id, kind, elem_count);
        }
    }

    pub fn compute_shader_new(&mut self, source: &str) -> u32 {
        self.ctx.compute_shader_new(source)
    }

    pub fn compute_shader_uniform_bytes(&mut self, id: u32, name: &str, kind: u32, bytes: &[u8]) {
        if let Some(val) = UniformValue::from_bytes(kind, bytes) {
            self.ctx.compute_shader_uniform(id, name, val);
        }
    }

    pub fn compute_shader_set_bytes(&mut self, id: u32, name: &str, kind: u32, bytes: &[u8]) {
        if let Some(val) = UniformValue::from_bytes(kind, bytes) {
            self.ctx.compute_shader_set(id, name, val);
        }
    }

    pub fn compute_shader_buffer(&mut self, id: u32, name: &str, buf_id: u32, writable: bool) {
        self.ctx.compute_shader_buffer(id, name, buf_id, writable);
    }

    pub fn compute_shader_set_buffer(&mut self, id: u32, name: &str, buf_id: u32) {
        self.ctx.compute_shader_set_buffer(id, name, buf_id);
    }

    pub fn dispatch_compute_id(&mut self, id: u32, dims: u32, x: u32, y: u32, z: u32) {
        if let Some(d) = DispatchDims::from_u32(dims) {
            self.ctx.dispatch_compute_id(id, d, [x, y, z]);
        }
    }

    // --- Depth & GPU textures ---

    pub fn clear_depth(&mut self) {
        self.ctx.clear_depth();
    }

    pub fn texture_new(&mut self, w: u32, h: u32) -> u32 {
        let tex = self.ctx.texture_new(w, h);
        if tex.is_empty() {
            0
        } else {
            self.ctx.textures().len() as u32
        }
    }

    pub fn texture_from_image(&mut self, path: &str) -> u32 {
        let tex = self.ctx.texture_from_image(path);
        if tex.is_empty() {
            0
        } else {
            self.ctx.textures().len() as u32
        }
    }

    pub fn texture_width(&self, id: u32) -> u32 {
        self.ctx.texture_dims(id).0
    }

    pub fn texture_height(&self, id: u32) -> u32 {
        self.ctx.texture_dims(id).1
    }

    pub fn canvas_to_texture(&mut self) -> u32 {
        let tex = self.ctx.canvas_to_texture();
        if tex.is_empty() {
            0
        } else {
            let (_, bytes) = UniformValue::from(&tex).to_bytes();
            u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]])
        }
    }

    pub fn canvas_to_texture_new(&mut self) -> u32 {
        let tex = self.ctx.canvas_to_texture_new();
        if tex.is_empty() {
            0
        } else {
            self.ctx.textures().len() as u32
        }
    }

    pub fn texture_to_canvas(&mut self, id: u32, linear: bool, repeat: bool) {
        self.ctx.texture_to_canvas_id(id, linear, repeat);
    }

    pub fn compute_shader_texture(
        &mut self,
        id: u32,
        name: &str,
        tex_id: u32,
        linear: bool,
        repeat: bool,
        writable: bool,
    ) {
        self.ctx
            .compute_shader_texture(id, name, tex_id, linear, repeat, writable);
    }

    pub fn compute_shader_set_texture(
        &mut self,
        id: u32,
        name: &str,
        tex_id: u32,
        linear: bool,
        repeat: bool,
    ) {
        self.ctx
            .compute_shader_set_texture(id, name, tex_id, linear, repeat);
    }

    pub fn report_pending_shader_errors(&mut self) {
        self.ctx.report_pending_shader_errors();
    }

    // --- Frame progression & rendering ---

    /// Advance the frame counter (`frame_count += 1`) and check `dur()`.
    /// Call immediately before invoking the sketch's `hp_draw()`.
    pub fn begin_frame(&mut self) {
        self.ctx.frame_count += 1;
        self.ctx.check_duration();
    }

    /// Consume recorded frame geometry, render to tightly packed RGBA8 using
    /// WebGPU (if available, including GPU dithering) or the CPU raster
    /// fallback (with CPU dithering), and return the frame bytes.
    pub async fn render_frame(&mut self) -> Result<Vec<u8>, JsValue> {
        let (cw, ch) = self.ctx.canvas();
        let frame_cmds = self.ctx.take_frame_commands();

        let rgba = if let Some(gpu) = &mut self.gpu {
            let needs_new = gpu
                .offscreen
                .as_ref()
                .map(|o| o.size() != (cw, ch))
                .unwrap_or(true);
            if needs_new {
                gpu.offscreen = Some(Offscreen::new(&gpu.device, (cw, ch)));
            }
            let offscreen = gpu.offscreen.as_ref().unwrap();
            let mut encoder = gpu
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("hipparchia-wasm-encoder"),
                });
            gpu.renderer.render_frame(
                &gpu.device,
                &gpu.queue,
                &mut encoder,
                &offscreen.texture,
                &offscreen.view,
                (cw, ch),
                &frame_cmds,
                self.ctx.images(),
                self.ctx.buffers(),
                self.ctx.textures(),
            );
            offscreen.encode_copy(&mut encoder);
            gpu.queue.submit([encoder.finish()]);
            offscreen
                .map_readback_async(&gpu.device)
                .await
                .map_err(|e| JsValue::from_str(&e))?
        } else {
            let (pixels, skipped_shaders) =
                render_frame_to_rgba_cpu((cw, ch), &frame_cmds, self.ctx.images());
            if skipped_shaders {
                self.ctx.report_cpu_shader_fallback_once();
            }
            pixels
        };

        self.last_width = cw;
        self.last_height = ch;
        self.last_rgba = rgba.clone();
        Ok(rgba)
    }

    /// Synchronous CPU rasterization of the current frame (works regardless of
    /// whether WebGPU was initialized).
    pub fn render_frame_cpu(&mut self) -> Vec<u8> {
        let (cw, ch) = self.ctx.canvas();
        let frame_cmds = self.ctx.take_frame_commands();

        let (rgba, skipped_shaders) =
            render_frame_to_rgba_cpu((cw, ch), &frame_cmds, self.ctx.images());
        if skipped_shaders {
            self.ctx.report_cpu_shader_fallback_once();
        }

        self.last_width = cw;
        self.last_height = ch;
        self.last_rgba = rgba.clone();
        rgba
    }

    /// Copy of the most recently rendered RGBA8 frame buffer.
    pub fn last_frame_rgba(&self) -> Vec<u8> {
        self.last_rgba.clone()
    }
}

/// In-memory animated GIF89a encoder exposed to JS/TS.
#[wasm_bindgen]
pub struct GifRecorder {
    encoder: Option<MemoryGifEncoder>,
}

#[wasm_bindgen]
impl GifRecorder {
    #[wasm_bindgen(constructor)]
    pub fn new(width: u32, height: u32, fps: u16) -> Result<GifRecorder, JsValue> {
        let encoder =
            MemoryGifEncoder::new(width, height, fps).map_err(|e| JsValue::from_str(&e))?;
        Ok(GifRecorder {
            encoder: Some(encoder),
        })
    }

    /// Append one tightly packed RGBA8 frame (`width * height * 4` bytes).
    pub fn add_frame(&mut self, rgba: &[u8]) -> Result<(), JsValue> {
        let enc = self
            .encoder
            .as_mut()
            .ok_or_else(|| JsValue::from_str("GIF recorder already finished"))?;
        enc.add_frame(rgba).map_err(|e| JsValue::from_str(&e))
    }

    /// Finalize the GIF stream and return the complete GIF89a bytes.
    pub fn finish(&mut self) -> Result<Vec<u8>, JsValue> {
        let enc = self
            .encoder
            .take()
            .ok_or_else(|| JsValue::from_str("GIF recorder already finished"))?;
        enc.finish().map_err(|e| JsValue::from_str(&e))
    }
}

/// Default GIF delay in centiseconds (10 ms units) for a given `fps`.
#[wasm_bindgen]
pub fn default_gif_delay_cs(fps: u16) -> u16 {
    default_delay_cs(fps)
}

#[allow(clippy::too_many_arguments)]
fn build_optimize_options(
    delay_cs: u16,
    frame_skip: u8,
    colors: u8,
    dither: u8,
    scale: u8,
    lossy: u8,
    frame_diff: bool,
    loop_count: i32,
) -> GifOptimizeOptions {
    GifOptimizeOptions {
        delay_cs,
        frame_skip,
        colors,
        dither: GifDither::from_u8(dither).unwrap_or(GifDither::None),
        scale,
        lossy,
        frame_diff,
        loop_count: GifLoop::from_i32(loop_count),
    }
    .normalized()
}

/// Result returned by [`GifOptimizeSession::fit_target_size`].
#[wasm_bindgen]
pub struct GifTargetSizeResult {
    inner: TargetSizeResult,
    output_width: u32,
    output_height: u32,
    output_frames: u32,
}

#[wasm_bindgen]
impl GifTargetSizeResult {
    pub fn bytes(&self) -> Vec<u8> {
        self.inner.bytes.clone()
    }

    #[wasm_bindgen(getter)]
    pub fn file_size(&self) -> u32 {
        self.inner.file_size as u32
    }

    #[wasm_bindgen(getter)]
    pub fn target_bytes(&self) -> u32 {
        self.inner.target_bytes as u32
    }

    #[wasm_bindgen(getter)]
    pub fn fits(&self) -> bool {
        self.inner.fits
    }

    #[wasm_bindgen(getter)]
    pub fn summary(&self) -> String {
        self.inner.summary.clone()
    }

    #[wasm_bindgen(getter)]
    pub fn delay_cs(&self) -> u16 {
        self.inner.options.delay_cs
    }

    #[wasm_bindgen(getter)]
    pub fn frame_skip(&self) -> u8 {
        self.inner.options.frame_skip
    }

    #[wasm_bindgen(getter)]
    pub fn colors(&self) -> u8 {
        self.inner.options.colors
    }

    #[wasm_bindgen(getter)]
    pub fn dither(&self) -> u8 {
        self.inner.options.dither.as_u8()
    }

    #[wasm_bindgen(getter)]
    pub fn scale(&self) -> u8 {
        self.inner.options.scale
    }

    #[wasm_bindgen(getter)]
    pub fn lossy(&self) -> u8 {
        self.inner.options.lossy
    }

    #[wasm_bindgen(getter)]
    pub fn frame_diff(&self) -> bool {
        self.inner.options.frame_diff
    }

    #[wasm_bindgen(getter)]
    pub fn loop_count(&self) -> i32 {
        self.inner.options.loop_count.to_i32()
    }

    #[wasm_bindgen(getter)]
    pub fn output_width(&self) -> u32 {
        self.output_width
    }

    #[wasm_bindgen(getter)]
    pub fn output_height(&self) -> u32 {
        self.output_height
    }

    #[wasm_bindgen(getter)]
    pub fn output_frames(&self) -> u32 {
        self.output_frames
    }
}

/// Holds raw recorded RGBA8 frames in Wasm memory so the browser Optimize tab
/// (or its Web Worker) can re-encode repeatedly with different optimization
/// settings without re-running the sketch or re-copying frame buffers.
#[wasm_bindgen]
pub struct GifOptimizeSession {
    recorded: RecordedGifFrames,
}

#[wasm_bindgen]
impl GifOptimizeSession {
    #[wasm_bindgen(constructor)]
    pub fn new(width: u32, height: u32, fps: u16) -> Result<GifOptimizeSession, JsValue> {
        let recorded =
            RecordedGifFrames::new(width, height, fps).map_err(|e| JsValue::from_str(&e))?;
        Ok(GifOptimizeSession { recorded })
    }

    /// Append one tightly packed RGBA8 frame (`width * height * 4` bytes).
    pub fn add_frame(&mut self, rgba: &[u8]) -> Result<(), JsValue> {
        self.recorded
            .push_frame(rgba.to_vec())
            .map_err(|e| JsValue::from_str(&e))
    }

    pub fn width(&self) -> u32 {
        self.recorded.width
    }

    pub fn height(&self) -> u32 {
        self.recorded.height
    }

    pub fn fps(&self) -> u16 {
        self.recorded.fps
    }

    pub fn frame_count(&self) -> u32 {
        self.recorded.frame_count() as u32
    }

    /// Encode the stored raw frames using the supplied optimization parameters.
    /// `dither`: `0` = Off, `1` = Floyd, `2` = Bayer, `3` = BlueNoise.
    #[allow(clippy::too_many_arguments)]
    pub fn encode(
        &self,
        delay_cs: u16,
        frame_skip: u8,
        colors: u8,
        dither: u8,
        scale: u8,
        lossy: u8,
        frame_diff: bool,
        loop_count: i32,
    ) -> Result<Vec<u8>, JsValue> {
        let opts = build_optimize_options(
            delay_cs, frame_skip, colors, dither, scale, lossy, frame_diff, loop_count,
        );
        encode_gif_optimized(&self.recorded, &opts).map_err(|e| JsValue::from_str(&e))
    }

    /// Search optimization settings starting from the current options to fit
    /// within `target_bytes`.
    #[allow(clippy::too_many_arguments)]
    pub fn fit_target_size(
        &self,
        target_bytes: u32,
        delay_cs: u16,
        frame_skip: u8,
        colors: u8,
        dither: u8,
        scale: u8,
        lossy: u8,
        frame_diff: bool,
        loop_count: i32,
    ) -> Result<GifTargetSizeResult, JsValue> {
        let base = build_optimize_options(
            delay_cs, frame_skip, colors, dither, scale, lossy, frame_diff, loop_count,
        );
        let res = fit_gif_to_target_size(&self.recorded, &base, target_bytes as usize)
            .map_err(|e| JsValue::from_str(&e))?;
        let (output_width, output_height) = res
            .options
            .output_dimensions(self.recorded.width, self.recorded.height);
        let output_frames = res.options.output_frame_count(self.recorded.frame_count()) as u32;
        Ok(GifTargetSizeResult {
            inner: res,
            output_width,
            output_height,
            output_frames,
        })
    }
}

/// Structured WGSL validation error returned by [`validate_wgsl_shader`], with
/// 1-based line and column numbers relative to the user's shader snippet.
#[wasm_bindgen]
pub struct WgslValidationError {
    message: String,
    line: Option<u32>,
    column: Option<u32>,
}

#[wasm_bindgen]
impl WgslValidationError {
    #[wasm_bindgen(getter)]
    pub fn message(&self) -> String {
        self.message.clone()
    }

    #[wasm_bindgen(getter)]
    pub fn line(&self) -> Option<u32> {
        self.line
    }

    #[wasm_bindgen(getter)]
    pub fn column(&self) -> Option<u32> {
        self.column
    }
}

/// Parse a newline-delimited uniform specification (`"name:f32\npos:vec2f"`)
/// into `UniformValue` placeholders for [`validate_wgsl`].
fn parse_uniforms_spec(spec: &str) -> Vec<(String, UniformValue)> {
    let mut out = Vec::new();
    for raw_line in spec.lines() {
        let line = raw_line.trim();
        if line.is_empty() {
            continue;
        }
        let (name, ty) = match line.split_once(':') {
            Some((n, t)) => (n.trim(), t.trim()),
            None => (line, "f32"),
        };
        if name.is_empty() {
            continue;
        }
        let val = match ty {
            "vec2f" => UniformValue::Vec2([0.0, 0.0]),
            "vec3f" => UniformValue::Vec3([0.0, 0.0, 0.0]),
            "vec4f" => UniformValue::Vec4([0.0, 0.0, 0.0, 0.0]),
            "mat2x2f" => UniformValue::Mat2([[0.0; 2]; 2]),
            "mat3x3f" => UniformValue::Mat3([[0.0; 3]; 3]),
            "mat4x4f" => UniformValue::Mat4([[0.0; 4]; 4]),
            "texture_2d<f32>" => UniformValue::Texture(Texture::default()),
            _ => UniformValue::Float(0.0),
        };
        out.push((name.to_string(), val));
    }
    out
}

/// Parse a newline-delimited storage buffer specification
/// (`"particles:vec4f:rw\nlookup:f32:r"`) into `(name, elem_kind, writable)` tuples.
fn parse_buffers_spec(
    spec: &str,
    default_writable: bool,
) -> Vec<(String, BufferElementKind, bool)> {
    let mut out = Vec::new();
    for raw_line in spec.lines() {
        let line = raw_line.trim();
        if line.is_empty() {
            continue;
        }
        let mut parts = line.split(':');
        let name = parts.next().unwrap_or("").trim();
        if name.is_empty() {
            continue;
        }
        let ty = parts.next().unwrap_or("f32").trim();
        let mode = parts.next().map(str::trim);
        let elem_kind = match ty {
            "vec2f" | "Float2" | "Vec2" => BufferElementKind::Float2,
            "vec3f" | "Float3" | "Vec3" => BufferElementKind::Float3,
            "vec4f" | "Float4" | "Vec4" => BufferElementKind::Float4,
            "mat2x2f" | "Matrix2" | "Float2x2" => BufferElementKind::Matrix2,
            "mat3x3f" | "Matrix3" | "Float3x3" => BufferElementKind::Matrix3,
            "mat4x4f" | "Matrix4" | "Float4x4" => BufferElementKind::Matrix4,
            _ => BufferElementKind::Float,
        };
        let writable = match mode {
            Some("rw") | Some("read_write") | Some("true") => true,
            Some("r") | Some("read") | Some("false") => false,
            _ => default_writable,
        };
        out.push((name.to_string(), elem_kind, writable));
    }
    out
}

/// Parse a newline-delimited texture binding specification
/// (`"trail:rw\nsnap:r"`) into `(name, writable)` tuples.
fn parse_textures_spec(spec: &str) -> Vec<(String, bool)> {
    let mut out = Vec::new();
    for raw_line in spec.lines() {
        let line = raw_line.trim();
        if line.is_empty() {
            continue;
        }
        let (name, writable) = match line.split_once(':') {
            Some((n, m)) => {
                let mode = m.trim();
                let w = matches!(mode, "rw" | "read_write" | "true");
                (n.trim(), w)
            }
            None => (line, false),
        };
        if name.is_empty() {
            continue;
        }
        out.push((name.to_string(), writable));
    }
    out
}

/// Validate a user WGSL `PixelShader` snippet with `naga` using the exact same
/// wrapping and built-in helper library as `PixelShader::new`.
///
/// `uniforms_spec` lists declared custom uniforms one per line as `name:f32`,
/// `name:vec2f`, or `name:vec4f`. Returns `undefined` when valid.
#[wasm_bindgen]
pub fn validate_wgsl_shader(source: &str, uniforms_spec: &str) -> Option<WgslValidationError> {
    let uniforms = parse_uniforms_spec(uniforms_spec);
    match validate_wgsl(source, &uniforms) {
        Ok(()) => None,
        Err(err) => Some(WgslValidationError {
            message: err.message,
            line: err.line.map(|n| n as u32),
            column: err.column.map(|n| n as u32),
        }),
    }
}

/// Validate a user WGSL `RenderShader` snippet with `naga` using the exact same
/// wrapping, `Varyings` flattening, and built-in helper library as `RenderShader::new`.
///
/// `uniforms_spec` lists declared custom uniforms one per line as `name:f32`,
/// `name:vec2f`, or `name:vec4f`. Returns `undefined` when valid.
#[wasm_bindgen]
pub fn validate_render_wgsl_shader(
    source: &str,
    uniforms_spec: &str,
) -> Option<WgslValidationError> {
    let uniforms = parse_uniforms_spec(uniforms_spec);
    match validate_render_wgsl(source, &uniforms) {
        Ok(()) => None,
        Err(err) => Some(WgslValidationError {
            message: err.message,
            line: err.line.map(|n| n as u32),
            column: err.column.map(|n| n as u32),
        }),
    }
}

/// Validate a user WGSL `RenderShader` snippet with custom uniforms and bound
/// storage buffers (`buffers_spec` lines formatted as `name:wgsl_type`).
#[wasm_bindgen]
pub fn validate_render_wgsl_shader_with_bindings(
    source: &str,
    uniforms_spec: &str,
    buffers_spec: &str,
) -> Option<WgslValidationError> {
    let uniforms = parse_uniforms_spec(uniforms_spec);
    let buffers: Vec<(String, BufferElementKind)> = parse_buffers_spec(buffers_spec, false)
        .into_iter()
        .map(|(name, kind, _)| (name, kind))
        .collect();
    match validate_render_wgsl_with_buffers(source, &uniforms, &buffers) {
        Ok(()) => None,
        Err(err) => Some(WgslValidationError {
            message: err.message,
            line: err.line.map(|n| n as u32),
            column: err.column.map(|n| n as u32),
        }),
    }
}

/// Validate a user WGSL `ComputeShader` snippet with `naga` using the exact same
/// wrapping and built-in helper library as `ComputeShader::new`.
#[wasm_bindgen]
pub fn validate_compute_wgsl_shader(
    source: &str,
    uniforms_spec: &str,
) -> Option<WgslValidationError> {
    let uniforms = parse_uniforms_spec(uniforms_spec);
    match validate_compute_wgsl(source, &uniforms, &[]) {
        Ok(()) => None,
        Err(err) => Some(WgslValidationError {
            message: err.message,
            line: err.line.map(|n| n as u32),
            column: err.column.map(|n| n as u32),
        }),
    }
}

/// Validate a user WGSL `ComputeShader` snippet with custom uniforms, bound
/// storage buffers (`name:wgsl_type:rw|r`), and bound textures (`name:rw|r`).
#[wasm_bindgen]
pub fn validate_compute_wgsl_shader_with_bindings(
    source: &str,
    uniforms_spec: &str,
    buffers_spec: &str,
    textures_spec: &str,
) -> Option<WgslValidationError> {
    let uniforms = parse_uniforms_spec(uniforms_spec);
    let buffers = parse_buffers_spec(buffers_spec, true);
    let textures = parse_textures_spec(textures_spec);
    match validate_compute_wgsl_with_textures(source, &uniforms, &buffers, &textures) {
        Ok(()) => None,
        Err(err) => Some(WgslValidationError {
            message: err.message,
            line: err.line.map(|n| n as u32),
            column: err.column.map(|n| n as u32),
        }),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cpu_core_renders_highlight_and_shapes() {
        let mut core = HipparchiaCore::new(32, 32);
        assert_eq!(core.backend_name(), "cpu");
        core.begin_frame();
        core.background(0);
        core.no_stroke();
        core.highlight(HighlightColor::Green);
        core.rect(8.0, 8.0, 16.0, 16.0);
        let rgba = core.render_frame_cpu();
        assert_eq!(rgba.len(), 32 * 32 * 4);
        let center = (16 * 32 + 16) * 4;
        assert_eq!(&rgba[center..center + 4], &[0, 255, 0, 255]);
        assert_eq!(&rgba[0..4], &[0, 0, 0, 255]);
    }

    #[test]
    fn core_captures_logs_and_gif_config() {
        let mut core = HipparchiaCore::new(128, 128);
        core.println("hello from browser");
        core.save_gif(15, 30, GifMode::EveryFrame);
        assert_eq!(core.take_logs(), vec!["hello from browser".to_string()]);
        assert_eq!(core.requested_gif_fps(), Some(15));
        assert_eq!(core.requested_gif_frames(), Some(30));
        assert_eq!(core.requested_gif_mode(), Some(GifMode::EveryFrame));
        assert!(!core.is_recording_gif());
    }

    #[test]
    fn cpu_core_skips_pixel_shader_with_single_notice_and_reports_invalid_wgsl() {
        let mut core = HipparchiaCore::new(16, 16);
        let id = core.shader_new(
            "fn shade(uv: vec2f, color: vec4f) -> vec4f { return vec4f(1.0 - color.rgb, 1.0); }",
        );
        assert!(id > 0);
        core.report_pending_shader_errors();
        assert!(core.take_logs().is_empty());

        for _ in 0..3 {
            core.begin_frame();
            core.background(0);
            core.draw_shader_id(id);
            let rgba = core.render_frame_cpu();
            // CPU fallback leaves canvas unchanged (still black, not inverted)
            assert_eq!(&rgba[0..4], &[0, 0, 0, 255]);
        }
        let logs = core.take_logs();
        assert_eq!(
            logs.len(),
            1,
            "CPU fallback notice must fire once, got: {logs:?}"
        );

        // Invalid WGSL surfaces once with user-relative line number
        let bad =
            core.shader_new("fn shade(uv: vec2f, color: vec4f) -> vec4f {\n    return nope;\n}\n");
        core.report_pending_shader_errors();
        let err_logs = core.take_logs();
        assert_eq!(err_logs.len(), 1);
        assert!(err_logs[0].contains("line 2"), "got: {}", err_logs[0]);
        core.draw_shader_id(bad);
        assert!(core.take_logs().is_empty());
    }

    #[test]
    fn cpu_core_dither_preserves_highlight_spot_color() {
        for algo in [
            DitherAlgorithm::Bayer,
            DitherAlgorithm::BlueNoise,
            DitherAlgorithm::Floyd,
        ] {
            let mut core = HipparchiaCore::new(32, 32);
            core.dither(algo, 2);
            core.begin_frame();
            core.background(64);
            core.no_stroke();
            core.highlight(HighlightColor::Magenta);
            core.rect(8.0, 8.0, 16.0, 16.0);
            let rgba = core.render_frame_cpu();
            let center = (16 * 32 + 16) * 4;
            assert_eq!(
                &rgba[center..center + 4],
                &[255, 0, 255, 255],
                "{algo:?} must preserve exact Magenta spot color"
            );
            // Corner gray pixel must be quantized to 0 or 255 and achromatic
            assert_eq!(rgba[0], rgba[1]);
            assert_eq!(rgba[1], rgba[2]);
            assert!(rgba[0] == 0 || rgba[0] == 255);
        }
    }

    #[test]
    fn cpu_core_dither_offset_shifts_ordered_pattern_and_wraps() {
        for algo in [DitherAlgorithm::Bayer, DitherAlgorithm::BlueNoise] {
            let render = |ox: i32, oy: i32| -> Vec<u8> {
                let mut core = HipparchiaCore::new(32, 32);
                core.dither(algo, 2);
                core.dither_offset(ox, oy);
                core.begin_frame();
                core.background(40);
                core.render_frame_cpu()
            };
            let base = render(0, 0);
            let shifted = render(5, -2);
            assert_ne!(
                base, shifted,
                "{algo:?} nonzero offset should shift pattern"
            );
            assert_eq!(
                render(128, -128),
                base,
                "{algo:?} tile-multiple offset should wrap to (0, 0)"
            );
        }
    }

    #[test]
    fn cpu_core_dither_for_mixes_bayer_blue_noise_off_and_untagged() {
        let mut core = HipparchiaCore::new(32, 16);
        core.dither(DitherAlgorithm::Floyd, 2);
        core.begin_frame();
        core.background(60);
        core.no_stroke();
        // Left third: Bayer(2)
        core.dither_for(DitherAlgorithm::Bayer, 2);
        core.fill(64);
        core.rect(0.0, 0.0, 12.0, 16.0);
        // Middle third: Off (full 128 grays)
        core.no_dither_for();
        core.fill(64);
        core.rect(12.0, 0.0, 10.0, 16.0);
        // Right third: reset to Untagged (uses global Floyd(2))
        core.dither_for_reset();
        core.fill(64);
        core.rect(22.0, 0.0, 10.0, 16.0);

        let rgba = core.render_frame_cpu();
        let expected_64 = ((64.0_f32 / 127.0) * 255.0 + 0.5).floor() as u8;
        // Left (Bayer 2): binary 0 or 255
        let left = rgba[(8 * 32 + 6) * 4];
        assert!(left == 0 || left == 255);
        // Middle (Off): exact mid-gray
        let mid = rgba[(8 * 32 + 16) * 4];
        assert_eq!(mid, expected_64);
        // Right (Untagged -> global Floyd 2): binary 0 or 255
        let right = rgba[(8 * 32 + 26) * 4];
        assert!(right == 0 || right == 255);
    }

    #[test]
    fn validate_wgsl_shader_accepts_custom_uniforms_and_reports_user_lines() {
        let ok = validate_wgsl_shader(
            "fn shade(uv: vec2f, color: vec4f) -> vec4f {\n    return vec4f(color.rgb * u.gain, 1.0) + vec4f(u.offset, 0.0, 0.0);\n}\n",
            "gain:f32\noffset:vec2f",
        );
        assert!(ok.is_none(), "expected valid shader with custom uniforms");

        let err = validate_wgsl_shader(
            "fn shade(uv: vec2f, color: vec4f) -> vec4f {\n    return missing_var;\n}\n",
            "",
        )
        .expect("expected WGSL error");
        assert_eq!(err.line(), Some(2));
        assert!(err.column().is_some());
        assert!(!err.message().is_empty());

        let ret_err = validate_wgsl_shader(
            "fn shade(uv: vec2f, color: vec4f) -> vec4f {\n    let g = uv.x;\n    return vec3f(g, g, g);\n}\n",
            "",
        )
        .expect("expected return-type mismatch WGSL error");
        assert_eq!(ret_err.line(), Some(3));
        let lower = ret_err.message().to_ascii_lowercase();
        assert!(
            lower.contains("return") && lower.contains("does not match"),
            "expected naga root cause in wasm WGSL error, got: {}",
            ret_err.message()
        );
    }

    #[test]
    fn cpu_core_skips_render_shader_with_single_notice_and_reports_invalid_wgsl() {
        let mut core = HipparchiaCore::new(16, 16);
        let id = core.render_shader_new(
            "fn vertex(index: u32, instance: u32) -> Vertex { return Vertex(vec2f(8.0, 8.0)); }\nfn fragment() -> vec4f { return vec4f(1.0); }\n",
        );
        assert!(id > 0);
        core.report_pending_shader_errors();
        assert!(core.take_logs().is_empty());

        for _ in 0..3 {
            core.begin_frame();
            core.background(0);
            core.draw_render_shader_id(id, 0, 1, 1);
            let rgba = core.render_frame_cpu();
            assert_eq!(&rgba[0..4], &[0, 0, 0, 255]);
        }
        let logs = core.take_logs();
        assert_eq!(
            logs.len(),
            1,
            "CPU fallback notice must fire once, got: {logs:?}"
        );

        let bad = core.render_shader_new(
            "fn vertex(index: u32, instance: u32) -> Vertex {\n    return Vertex(nope);\n}\nfn fragment() -> vec4f { return vec4f(1.0); }\n",
        );
        core.report_pending_shader_errors();
        let err_logs = core.take_logs();
        assert_eq!(err_logs.len(), 1);
        assert!(err_logs[0].contains("line 2"), "got: {}", err_logs[0]);
        core.draw_render_shader_id(bad, 0, 1, 1);
        assert!(core.take_logs().is_empty());
    }

    #[test]
    fn validate_render_wgsl_shader_accepts_varyings_and_reports_user_lines() {
        let ok = validate_render_wgsl_shader(
            "struct Varyings { bright: f32 }\nfn vertex(index: u32, instance: u32) -> Vertex { return Vertex(u.offset, Varyings(u.gain)); }\nfn fragment(v: Varyings) -> vec4f { return vec4f(vec3f(v.bright), 1.0); }\n",
            "gain:f32\noffset:vec2f",
        );
        assert!(
            ok.is_none(),
            "expected valid RenderShader with custom uniforms"
        );

        let err = validate_render_wgsl_shader(
            "fn vertex(index: u32, instance: u32) -> Vertex {\n    return Vertex(missing_var);\n}\nfn fragment() -> vec4f { return vec4f(1.0); }\n",
            "",
        )
        .expect("expected WGSL error");
        assert_eq!(err.line(), Some(2));
        assert!(err.column().is_some());
        assert!(!err.message().is_empty());
    }

    #[test]
    fn cpu_core_skips_compute_shader_once_and_validates_compute_wgsl() {
        let mut core = HipparchiaCore::new(16, 16);
        let buf = core.buffer_new(3, 8);
        assert!(buf > 0);
        let cs = core.compute_shader_new("fn main(id: vec3u) { pts[id.x] = vec4f(1.0); }\n");
        core.compute_shader_buffer(cs, "pts", buf, true);
        core.report_pending_shader_errors();
        assert!(core.take_logs().is_empty());

        for _ in 0..3 {
            core.begin_frame();
            core.background(0);
            core.dispatch_compute_id(cs, 0, 8, 1, 1);
            let rgba = core.render_frame_cpu();
            assert_eq!(&rgba[0..4], &[0, 0, 0, 255]);
        }
        let logs = core.take_logs();
        assert_eq!(
            logs.len(),
            1,
            "CPU fallback notice must fire once, got: {logs:?}"
        );
        assert!(logs[0].contains("ComputeShader"), "got: {}", logs[0]);

        assert!(validate_compute_wgsl_shader("fn main(id: vec3u) {}\n", "").is_none());
        let err =
            validate_compute_wgsl_shader("fn main(id: vec3u) {\n    workgroupBarrier();\n}\n", "")
                .expect("expected barrier error");
        assert_eq!(err.line(), Some(2));
    }

    #[test]
    fn cpu_core_skips_texture_steps_once_and_validates_clip_space_render_wgsl() {
        let mut core = HipparchiaCore::new(16, 16);
        let tex = core.texture_new(16, 16);
        assert!(tex > 0);
        assert_eq!(core.texture_width(tex), 16);
        assert_eq!(core.texture_height(tex), 16);

        for _ in 0..3 {
            core.begin_frame();
            core.background(0);
            let snap = core.canvas_to_texture();
            assert!(snap > 0);
            core.texture_to_canvas(tex, false, false);
            core.clear_depth();
            let rgba = core.render_frame_cpu();
            assert_eq!(&rgba[0..4], &[0, 0, 0, 255]);
        }
        let logs = core.take_logs();
        assert_eq!(
            logs.len(),
            1,
            "CPU fallback notice must fire once, got: {logs:?}"
        );

        let clip_ok = validate_render_wgsl_shader(
            "fn vertex(i: u32, inst: u32) -> Vertex { return Vertex(u.mvp * vec4f(0.0, 0.0, 0.5, 1.0)); }\nfn fragment() -> vec4f { return vec4f(1.0); }\n",
            "mvp:mat4x4f",
        );
        assert!(
            clip_ok.is_none(),
            "expected valid 3D clip-space RenderShader"
        );
    }

    #[test]
    fn build_optimize_options_decodes_blue_noise_dither() {
        let opts = build_optimize_options(7, 1, 16, 3, 1, 0, false, 0);
        assert_eq!(opts.dither, GifDither::BlueNoise);
        assert_eq!(opts.dither.as_u8(), 3);
        let fallback = build_optimize_options(7, 1, 16, 99, 1, 0, false, 0);
        assert_eq!(fallback.dither, GifDither::None);
    }
}
