//! **hipparchia-host** — Wasmtime host runtime that executes Hipparchia sketches
//! compiled against `hipparchia-sketch` (`wasm32-unknown-unknown`) and renders
//! them with [`hipparchia_core`].
//!
//! All sketch execution (`main`, `hp_setup`, `hp_draw`) is bounded with
//! wasmtime fuel so traps, panics, and runaway loops always surface as
//! [`SketchError`] and never crash or hang the host.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use hipparchia_core::renderer::{create_device, Offscreen, Renderer};
use hipparchia_core::{
    encode_gif_optimized, BufferElementKind, Context, DispatchDims, DitherAlgorithm, EllipseMode,
    GifConfig, GifMode, GifOptimizeOptions, HighlightColor, PrimitiveTopology, RecordedGifFrames,
    RectMode, StrokeCap, UniformValue, MAX_BUFFER_BYTES, MAX_SIZE,
};
use wasmtime::{Caller, Config, Engine, Extern, Instance, Linker, Module, Store, Trap};

/// Default per-call wasmtime fuel budget (`main`, `hp_setup`, and each `hp_draw`).
pub const DEFAULT_FUEL_LIMIT: u64 = 100_000_000;

/// Default target FPS when a sketch did not call `save_gif`/`save_gif_to`.
pub const DEFAULT_TARGET_FPS: u16 = 60;

const MAX_GUEST_STR_LEN: usize = 64 * 1024;
const MAX_GUEST_PATH_LEN: usize = 4 * 1024;

static SEED_COUNTER: AtomicU64 = AtomicU64::new(1);

/// Errors returned by [`SketchRunner`].
#[derive(Debug, thiserror::Error)]
pub enum SketchError {
    #[error("failed to compile wasm module: {0}")]
    Compile(String),
    #[error("failed to instantiate wasm module: {0}")]
    Instantiate(String),
    #[error("missing required wasm export: {0}")]
    MissingExport(&'static str),
    #[error("sketch trapped: {0}")]
    Trap(String),
    #[error("sketch exceeded execution fuel limit (possible infinite loop)")]
    OutOfFuel,
    #[error("renderer error: {0}")]
    Render(String),
    #[error("GIF export error: {0}")]
    Gif(String),
}

/// Borrowed view of the most recently rendered RGBA8 canvas frame.
#[derive(Clone, Copy, Debug)]
pub struct Frame<'a> {
    pub width: u32,
    pub height: u32,
    pub rgba: &'a [u8],
}

struct HostState {
    ctx: Context,
    last_panic: Option<String>,
}

impl HostState {
    fn new(assets_dir: PathBuf, device: wgpu::Device, queue: wgpu::Queue) -> Self {
        let mut ctx = Context::new(MAX_SIZE, MAX_SIZE);
        ctx.set_assets_dir(assets_dir);
        ctx.set_gif_io_enabled(false);
        ctx.enable_log_capture();
        ctx.set_gpu(device, queue);
        HostState {
            ctx,
            last_panic: None,
        }
    }
}

/// Loads, drives, and renders a Hipparchia wasm32 sketch inside Wasmtime.
pub struct SketchRunner {
    engine: Engine,
    module: Module,
    store: Store<HostState>,
    instance: Instance,
    assets_dir: PathBuf,
    device: wgpu::Device,
    queue: wgpu::Queue,
    renderer: Renderer,
    offscreen: Option<Offscreen>,
    frame_rgba: Vec<u8>,
    frame_width: u32,
    frame_height: u32,
    fuel_limit: u64,
}

impl SketchRunner {
    /// Compile and instantiate a wasm32 Hipparchia sketch.
    ///
    /// Image loads inside the sketch are resolved relative to `assets_dir`
    /// (path traversal outside `assets_dir` is rejected).
    pub fn new(wasm_bytes: &[u8], assets_dir: impl AsRef<Path>) -> Result<Self, SketchError> {
        let assets_dir = assets_dir.as_ref().to_path_buf();
        let (device, queue) = create_device().map_err(SketchError::Render)?;

        let mut config = Config::new();
        config.consume_fuel(true);
        let engine = Engine::new(&config).map_err(|e| SketchError::Compile(e.to_string()))?;
        let module =
            Module::new(&engine, wasm_bytes).map_err(|e| SketchError::Compile(e.to_string()))?;

        let fuel_limit = DEFAULT_FUEL_LIMIT;
        let (store, instance) = instantiate_sketch(
            &engine,
            &module,
            assets_dir.clone(),
            device.clone(),
            queue.clone(),
            fuel_limit,
        )?;

        let renderer = Renderer::new(&device, wgpu::TextureFormat::Rgba8Unorm);
        let (frame_width, frame_height) = store.data().ctx.canvas();
        let frame_rgba = vec![0u8; (frame_width * frame_height * 4) as usize];

        Ok(SketchRunner {
            engine,
            module,
            store,
            instance,
            assets_dir,
            device,
            queue,
            renderer,
            offscreen: None,
            frame_rgba,
            frame_width,
            frame_height,
            fuel_limit,
        })
    }

    /// Configure the per-call wasmtime fuel limit (`setup` and each `step`).
    pub fn set_fuel_limit(&mut self, fuel: u64) {
        self.fuel_limit = fuel.max(1);
    }

    /// Current per-call wasmtime fuel limit.
    pub fn fuel_limit(&self) -> u64 {
        self.fuel_limit
    }

    /// Update mouse cursor state (in canvas coordinates) for subsequent `step` calls.
    pub fn set_mouse(&mut self, x: f32, y: f32, pressed: bool) {
        let ctx = &mut self.store.data_mut().ctx;
        ctx.mouse_x = x;
        ctx.mouse_y = y;
        ctx.mouse_pressed = pressed;
    }

    /// Run the sketch's `setup()` once and apply any requested canvas `size()`.
    pub fn setup(&mut self) -> Result<(), SketchError> {
        call_export_void(&mut self.store, &self.instance, "hp_setup", self.fuel_limit)?;
        let ctx = &mut self.store.data_mut().ctx;
        ctx.apply_pending_size();
        ctx.report_pending_shader_errors();
        let (cw, ch) = ctx.canvas();
        if (cw, ch) != (self.frame_width, self.frame_height) {
            self.frame_width = cw;
            self.frame_height = ch;
            self.frame_rgba = vec![0u8; (cw * ch * 4) as usize];
            self.offscreen = None;
        }
        Ok(())
    }

    /// Re-instantiate the compiled wasm module cleanly (resetting all sketch
    /// state, `frame_count`, `duration`, and exit flags) while reusing the
    /// existing GPU device, renderer, and compiled Wasmtime module.
    ///
    /// Call [`SketchRunner::setup`] and [`SketchRunner::step`] after `reset`
    /// to render frame 1.
    pub fn reset(&mut self) -> Result<(), SketchError> {
        let (store, instance) = instantiate_sketch(
            &self.engine,
            &self.module,
            self.assets_dir.clone(),
            self.device.clone(),
            self.queue.clone(),
            self.fuel_limit,
        )?;
        let (cw, ch) = store.data().ctx.canvas();
        if (cw, ch) != (self.frame_width, self.frame_height) {
            self.frame_width = cw;
            self.frame_height = ch;
            self.frame_rgba = vec![0u8; (cw * ch * 4) as usize];
            self.offscreen = None;
        }
        self.store = store;
        self.instance = instance;
        self.renderer.clear_shader_caches();
        Ok(())
    }

    /// Advance the sketch by one frame (`draw()`), rasterize into RGBA8, and
    /// apply dithering if enabled. Inspect the output via [`SketchRunner::frame`].
    pub fn step(&mut self) -> Result<(), SketchError> {
        {
            let ctx = &mut self.store.data_mut().ctx;
            ctx.frame_count += 1;
            ctx.check_duration();
        }
        call_export_void(&mut self.store, &self.instance, "hp_draw", self.fuel_limit)?;

        let (cw, ch, frame_cmds) = {
            let ctx = &mut self.store.data_mut().ctx;
            let (cw, ch) = ctx.canvas();
            let frame_cmds = ctx.take_frame_commands();
            (cw, ch, frame_cmds)
        };

        let needs_new_offscreen = self
            .offscreen
            .as_ref()
            .map(|o| o.size() != (cw, ch))
            .unwrap_or(true);
        if needs_new_offscreen {
            self.offscreen = Some(Offscreen::new(&self.device, (cw, ch)));
        }
        let offscreen = self.offscreen.as_ref().unwrap();

        let rgba = {
            let mut encoder = self
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("hipparchia-host-encoder"),
                });
            self.renderer.render_frame(
                &self.device,
                &self.queue,
                &mut encoder,
                &offscreen.texture,
                &offscreen.view,
                (cw, ch),
                &frame_cmds,
                self.store.data().ctx.images(),
                self.store.data().ctx.buffers(),
                self.store.data().ctx.textures(),
            );
            offscreen.encode_copy(&mut encoder);
            self.queue.submit([encoder.finish()]);
            offscreen
                .map_readback(&self.device)
                .map_err(SketchError::Render)?
        };

        self.frame_width = cw;
        self.frame_height = ch;
        self.frame_rgba = rgba;
        Ok(())
    }

    /// Borrow the most recently rendered RGBA8 frame.
    pub fn frame(&self) -> Frame<'_> {
        Frame {
            width: self.frame_width,
            height: self.frame_height,
            rgba: &self.frame_rgba,
        }
    }

    /// Target playback FPS (from the sketch's `save_gif` call, or [`DEFAULT_TARGET_FPS`]).
    pub fn target_fps(&self) -> u16 {
        self.store
            .data()
            .ctx
            .requested_gif()
            .map(|g| g.fps)
            .unwrap_or(DEFAULT_TARGET_FPS)
    }

    /// Preview zoom factor set by the sketch via `zoom()` (default 1.0).
    pub fn zoom(&self) -> f32 {
        self.store.data().ctx.zoom_factor()
    }

    /// Current frame counter (0 before the first `step()`, 1 after the first `step()`, ...).
    pub fn frame_count(&self) -> u64 {
        self.store.data().ctx.frame_count
    }

    /// Whether the sketch requested exit via `exit()` or reached `dur()`.
    pub fn should_exit(&self) -> bool {
        self.store.data().ctx.should_exit()
    }

    /// Sketch duration configured via `dur()`, if any.
    pub fn duration(&self) -> Option<u64> {
        self.store.data().ctx.duration()
    }

    /// GIF configuration requested by the sketch via `save_gif`/`save_gif_to`, if any.
    pub fn gif_config(&self) -> Option<GifConfig> {
        self.store.data().ctx.requested_gif()
    }

    /// Drain any lines printed by the sketch via `h.println(...)`.
    pub fn take_logs(&mut self) -> Vec<String> {
        self.store.data_mut().ctx.take_logs()
    }

    /// Export an animated GIF starting cleanly from frame 1 using a fresh
    /// instance of the compiled wasm module (leaving live preview state intact).
    pub fn export_gif(
        &mut self,
        path: impl AsRef<Path>,
        fps: u16,
        frames: u64,
    ) -> Result<(), SketchError> {
        if frames == 0 {
            return Err(SketchError::Gif("frames must be at least 1".to_string()));
        }
        let path = path.as_ref();

        let (mut store, instance) = instantiate_sketch(
            &self.engine,
            &self.module,
            self.assets_dir.clone(),
            self.device.clone(),
            self.queue.clone(),
            self.fuel_limit,
        )?;

        call_export_void(&mut store, &instance, "hp_setup", self.fuel_limit)?;
        store.data_mut().ctx.apply_pending_size();
        store
            .data_mut()
            .ctx
            .start_gif_recording(path, fps.max(1), frames, GifMode::EveryFrame)
            .map_err(|e| SketchError::Gif(e.to_string()))?;

        let (cw, ch) = store.data().ctx.canvas();
        let offscreen = Offscreen::new(&self.device, (cw, ch));

        loop {
            {
                let ctx = &mut store.data_mut().ctx;
                ctx.frame_count += 1;
                ctx.check_duration();
            }
            call_export_void(&mut store, &instance, "hp_draw", self.fuel_limit)?;

            let frame_cmds = store.data_mut().ctx.take_frame_commands();

            let mut encoder = self
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("hipparchia-export-encoder"),
                });
            self.renderer.render_frame(
                &self.device,
                &self.queue,
                &mut encoder,
                &offscreen.texture,
                &offscreen.view,
                (cw, ch),
                &frame_cmds,
                store.data().ctx.images(),
                store.data().ctx.buffers(),
                store.data().ctx.textures(),
            );
            offscreen.encode_copy(&mut encoder);
            self.queue.submit([encoder.finish()]);
            let rgba = offscreen
                .map_readback(&self.device)
                .map_err(SketchError::Render)?;

            let finished = store.data_mut().ctx.record_gif_frame(cw, ch, &rgba);
            if finished || store.data().ctx.should_exit() {
                break;
            }
        }

        Ok(())
    }

    /// Record raw RGBA8 animation frames starting cleanly from frame 1 using a
    /// fresh instance of the compiled wasm module (leaving live preview state
    /// intact and performing no filesystem writes).
    ///
    /// Keeping the recorded raw frames allows the export preview modal to
    /// re-encode with different optimization settings without re-running the sketch.
    pub fn record_gif_frames(
        &mut self,
        fps: u16,
        frames: u64,
    ) -> Result<RecordedGifFrames, SketchError> {
        if frames == 0 {
            return Err(SketchError::Gif("frames must be at least 1".to_string()));
        }
        let fps = fps.max(1);

        let (mut store, instance) = instantiate_sketch(
            &self.engine,
            &self.module,
            self.assets_dir.clone(),
            self.device.clone(),
            self.queue.clone(),
            self.fuel_limit,
        )?;

        call_export_void(&mut store, &instance, "hp_setup", self.fuel_limit)?;
        store.data_mut().ctx.apply_pending_size();
        // Record export FPS in context metadata (gif_io_enabled is false, so no file I/O)
        // so deterministic `time()` matches the export frame rate even without `save_gif(...)`.
        store
            .data_mut()
            .ctx
            .save_gif(fps, frames, GifMode::EveryFrame);

        let (cw, ch) = store.data().ctx.canvas();
        let offscreen = Offscreen::new(&self.device, (cw, ch));
        let mut recorded = RecordedGifFrames::new(cw, ch, fps).map_err(SketchError::Gif)?;

        for _ in 0..frames {
            {
                let ctx = &mut store.data_mut().ctx;
                ctx.frame_count += 1;
                ctx.check_duration();
            }
            call_export_void(&mut store, &instance, "hp_draw", self.fuel_limit)?;

            let frame_cmds = store.data_mut().ctx.take_frame_commands();

            let mut encoder = self
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("hipparchia-export-encoder"),
                });
            self.renderer.render_frame(
                &self.device,
                &self.queue,
                &mut encoder,
                &offscreen.texture,
                &offscreen.view,
                (cw, ch),
                &frame_cmds,
                store.data().ctx.images(),
                store.data().ctx.buffers(),
                store.data().ctx.textures(),
            );
            offscreen.encode_copy(&mut encoder);
            self.queue.submit([encoder.finish()]);
            let rgba = offscreen
                .map_readback(&self.device)
                .map_err(SketchError::Render)?;

            recorded.push_frame(rgba).map_err(SketchError::Gif)?;
            if store.data().ctx.should_exit() {
                break;
            }
        }

        Ok(recorded)
    }

    /// Export an animated GIF in memory starting cleanly from frame 1 using a
    /// fresh instance of the compiled wasm module (leaving live preview state
    /// intact and performing no filesystem writes).
    pub fn export_gif_bytes(&mut self, fps: u16, frames: u64) -> Result<Vec<u8>, SketchError> {
        let recorded = self.record_gif_frames(fps, frames)?;
        let defaults = GifOptimizeOptions::default_for_fps(recorded.fps);
        encode_gif_optimized(&recorded, &defaults).map_err(SketchError::Gif)
    }
}

fn instantiate_sketch(
    engine: &Engine,
    module: &Module,
    assets_dir: PathBuf,
    device: wgpu::Device,
    queue: wgpu::Queue,
    fuel_limit: u64,
) -> Result<(Store<HostState>, Instance), SketchError> {
    let mut linker = Linker::new(engine);
    link_hipparchia_imports(&mut linker).map_err(|e| SketchError::Instantiate(e.to_string()))?;

    let mut store = Store::new(engine, HostState::new(assets_dir, device, queue));
    store
        .set_fuel(fuel_limit)
        .map_err(|e| SketchError::Instantiate(e.to_string()))?;

    let instance = linker
        .instantiate(&mut store, module)
        .map_err(|e| map_call_error(&mut store, e, true))?;

    // Invoke guest registration entrypoint (`main` or `_start`) if present.
    run_guest_entrypoint(&mut store, &instance, fuel_limit)?;

    // Verify required sketch lifecycle exports exist with expected signatures.
    instance
        .get_typed_func::<(), ()>(&mut store, "hp_setup")
        .map_err(|_| SketchError::MissingExport("hp_setup"))?;
    instance
        .get_typed_func::<(), ()>(&mut store, "hp_draw")
        .map_err(|_| SketchError::MissingExport("hp_draw"))?;

    Ok((store, instance))
}

fn run_guest_entrypoint(
    store: &mut Store<HostState>,
    instance: &Instance,
    fuel_limit: u64,
) -> Result<(), SketchError> {
    store.data_mut().last_panic = None;
    store
        .set_fuel(fuel_limit)
        .map_err(|e| SketchError::Instantiate(e.to_string()))?;

    if let Ok(main_c) = instance.get_typed_func::<(i32, i32), i32>(&mut *store, "main") {
        main_c
            .call(&mut *store, (0, 0))
            .map_err(|e| map_call_error(store, e, false))?;
        return Ok(());
    }
    if let Ok(main_void) = instance.get_typed_func::<(), ()>(&mut *store, "main") {
        main_void
            .call(&mut *store, ())
            .map_err(|e| map_call_error(store, e, false))?;
        return Ok(());
    }
    if let Ok(start) = instance.get_typed_func::<(), ()>(&mut *store, "_start") {
        start
            .call(&mut *store, ())
            .map_err(|e| map_call_error(store, e, false))?;
        return Ok(());
    }
    Ok(())
}

fn call_export_void(
    store: &mut Store<HostState>,
    instance: &Instance,
    name: &'static str,
    fuel_limit: u64,
) -> Result<(), SketchError> {
    let func = instance
        .get_typed_func::<(), ()>(&mut *store, name)
        .map_err(|_| SketchError::MissingExport(name))?;
    store.data_mut().last_panic = None;
    store
        .set_fuel(fuel_limit)
        .map_err(|e| SketchError::Trap(e.to_string()))?;
    func.call(&mut *store, ())
        .map_err(|e| map_call_error(store, e, false))
}

fn map_call_error(
    store: &mut Store<HostState>,
    err: wasmtime::Error,
    during_instantiate: bool,
) -> SketchError {
    if let Some(trap) = err.downcast_ref::<Trap>() {
        if *trap == Trap::OutOfFuel {
            return SketchError::OutOfFuel;
        }
    }
    if let Some(panic_msg) = store.data_mut().last_panic.take() {
        return SketchError::Trap(panic_msg);
    }
    if during_instantiate && err.downcast_ref::<Trap>().is_none() {
        SketchError::Instantiate(err.to_string())
    } else {
        SketchError::Trap(err.to_string())
    }
}

fn read_guest_str(
    caller: &mut Caller<'_, HostState>,
    ptr: u32,
    len: u32,
    max_len: usize,
) -> Result<String, wasmtime::Error> {
    let len = len as usize;
    if len > max_len {
        return Err(wasmtime::Error::msg(format!(
            "guest string length {len} exceeds maximum {max_len}"
        )));
    }
    let Some(Extern::Memory(memory)) = caller.get_export("memory") else {
        return Err(wasmtime::Error::msg("guest module does not export memory"));
    };
    let start = ptr as usize;
    let end = start
        .checked_add(len)
        .ok_or_else(|| wasmtime::Error::msg("guest pointer overflow"))?;
    let data = memory.data(&caller);
    let slice = data
        .get(start..end)
        .ok_or_else(|| wasmtime::Error::msg("guest string out of bounds"))?;
    let s = std::str::from_utf8(slice)
        .map_err(|_| wasmtime::Error::msg("guest string is not valid UTF-8"))?;
    Ok(s.to_owned())
}

fn read_guest_bytes(
    caller: &mut Caller<'_, HostState>,
    ptr: u32,
    len: u32,
    max_len: usize,
) -> Result<Vec<u8>, wasmtime::Error> {
    let len = len as usize;
    if len == 0 {
        return Ok(Vec::new());
    }
    if len > max_len {
        return Err(wasmtime::Error::msg(format!(
            "guest byte slice length {len} exceeds maximum {max_len}"
        )));
    }
    let Some(Extern::Memory(memory)) = caller.get_export("memory") else {
        return Err(wasmtime::Error::msg("guest module does not export memory"));
    };
    let start = ptr as usize;
    let end = start
        .checked_add(len)
        .ok_or_else(|| wasmtime::Error::msg("guest pointer overflow"))?;
    let data = memory.data(&caller);
    let slice = data
        .get(start..end)
        .ok_or_else(|| wasmtime::Error::msg("guest byte slice out of bounds"))?;
    Ok(slice.to_vec())
}

fn next_random_seed() -> u64 {
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos() as u64)
        .unwrap_or(0);
    let c = SEED_COUNTER.fetch_add(1, Ordering::Relaxed);
    let s = nanos ^ c.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0xD1B5_4A32_D192_ED03;
    if s == 0 {
        1
    } else {
        s
    }
}

fn link_hipparchia_imports(linker: &mut Linker<HostState>) -> Result<(), wasmtime::Error> {
    const M: &str = "hipparchia";

    // Context state queries
    linker.func_wrap(M, "hp_width", |c: Caller<'_, HostState>| c.data().ctx.width)?;
    linker.func_wrap(M, "hp_height", |c: Caller<'_, HostState>| {
        c.data().ctx.height
    })?;
    linker.func_wrap(M, "hp_frame_count", |c: Caller<'_, HostState>| {
        c.data().ctx.frame_count
    })?;
    linker.func_wrap(M, "hp_mouse_x", |c: Caller<'_, HostState>| {
        c.data().ctx.mouse_x
    })?;
    linker.func_wrap(M, "hp_mouse_y", |c: Caller<'_, HostState>| {
        c.data().ctx.mouse_y
    })?;
    linker.func_wrap(M, "hp_mouse_pressed", |c: Caller<'_, HostState>| -> u32 {
        u32::from(c.data().ctx.mouse_pressed)
    })?;

    // Lifecycle & canvas config
    linker.func_wrap(M, "hp_exit", |mut c: Caller<'_, HostState>| {
        c.data_mut().ctx.exit();
    })?;
    linker.func_wrap(
        M,
        "hp_println",
        |mut c: Caller<'_, HostState>, ptr: u32, len: u32| -> Result<(), wasmtime::Error> {
            let msg = read_guest_str(&mut c, ptr, len, MAX_GUEST_STR_LEN)?;
            c.data_mut().ctx.println(msg);
            Ok(())
        },
    )?;
    linker.func_wrap(M, "hp_dur", |mut c: Caller<'_, HostState>, frames: u64| {
        c.data_mut().ctx.dur(frames);
    })?;
    linker.func_wrap(
        M,
        "hp_size",
        |mut c: Caller<'_, HostState>, w: u32, h: u32| {
            c.data_mut().ctx.size(w, h);
        },
    )?;
    linker.func_wrap(M, "hp_zoom", |mut c: Caller<'_, HostState>, factor: f32| {
        if factor.is_finite() {
            c.data_mut().ctx.zoom(factor);
        }
    })?;

    // Color / fill / stroke
    linker.func_wrap(
        M,
        "hp_background",
        |mut c: Caller<'_, HostState>, gray: u32| {
            c.data_mut().ctx.background(gray.min(u8::MAX as u32) as u8);
        },
    )?;
    linker.func_wrap(M, "hp_fill", |mut c: Caller<'_, HostState>, gray: u32| {
        c.data_mut().ctx.fill(gray.min(u8::MAX as u32) as u8);
    })?;
    linker.func_wrap(
        M,
        "hp_highlight",
        |mut c: Caller<'_, HostState>, color: u32| {
            if let Some(hc) = HighlightColor::from_u32(color) {
                c.data_mut().ctx.highlight(hc);
            }
        },
    )?;
    linker.func_wrap(M, "hp_no_fill", |mut c: Caller<'_, HostState>| {
        c.data_mut().ctx.no_fill();
    })?;
    linker.func_wrap(M, "hp_stroke", |mut c: Caller<'_, HostState>, gray: u32| {
        c.data_mut().ctx.stroke(gray.min(u8::MAX as u32) as u8);
    })?;
    linker.func_wrap(
        M,
        "hp_stroke_weight",
        |mut c: Caller<'_, HostState>, w: f32| {
            if w.is_finite() {
                c.data_mut().ctx.stroke_weight(w);
            }
        },
    )?;
    linker.func_wrap(
        M,
        "hp_stroke_cap",
        |mut c: Caller<'_, HostState>, cap: u32| {
            if cap == StrokeCap::Rect as u32 {
                c.data_mut().ctx.stroke_cap(StrokeCap::Rect);
            }
        },
    )?;
    linker.func_wrap(M, "hp_no_stroke", |mut c: Caller<'_, HostState>| {
        c.data_mut().ctx.no_stroke();
    })?;

    // Shapes
    linker.func_wrap(
        M,
        "hp_line",
        |mut c: Caller<'_, HostState>, x1: f32, y1: f32, x2: f32, y2: f32| {
            c.data_mut().ctx.line(x1, y1, x2, y2);
        },
    )?;
    linker.func_wrap(
        M,
        "hp_rect",
        |mut c: Caller<'_, HostState>, x: f32, y: f32, w: f32, h: f32| {
            c.data_mut().ctx.rect(x, y, w, h);
        },
    )?;
    linker.func_wrap(
        M,
        "hp_square",
        |mut c: Caller<'_, HostState>, x: f32, y: f32, extent: f32| {
            c.data_mut().ctx.square(x, y, extent);
        },
    )?;
    linker.func_wrap(
        M,
        "hp_circle",
        |mut c: Caller<'_, HostState>, x: f32, y: f32, d: f32| {
            c.data_mut().ctx.circle(x, y, d);
        },
    )?;
    linker.func_wrap(
        M,
        "hp_ellipse",
        |mut c: Caller<'_, HostState>, x: f32, y: f32, w: f32, h: f32| {
            c.data_mut().ctx.ellipse(x, y, w, h);
        },
    )?;

    // Drawing modes
    linker.func_wrap(
        M,
        "hp_rect_mode",
        |mut c: Caller<'_, HostState>, mode: u32| {
            if let Some(m) = RectMode::from_u32(mode) {
                c.data_mut().ctx.rect_mode(m);
            }
        },
    )?;
    linker.func_wrap(
        M,
        "hp_ellipse_mode",
        |mut c: Caller<'_, HostState>, mode: u32| {
            if let Some(m) = EllipseMode::from_u32(mode) {
                c.data_mut().ctx.ellipse_mode(m);
            }
        },
    )?;

    // Transform stack
    linker.func_wrap(M, "hp_push", |mut c: Caller<'_, HostState>| {
        c.data_mut().ctx.push();
    })?;
    linker.func_wrap(M, "hp_pop", |mut c: Caller<'_, HostState>| {
        c.data_mut().ctx.pop();
    })?;
    linker.func_wrap(
        M,
        "hp_translate",
        |mut c: Caller<'_, HostState>, x: f32, y: f32| {
            c.data_mut().ctx.translate(x, y);
        },
    )?;
    linker.func_wrap(
        M,
        "hp_rotate",
        |mut c: Caller<'_, HostState>, angle: f32| {
            c.data_mut().ctx.rotate(angle);
        },
    )?;
    linker.func_wrap(
        M,
        "hp_scale",
        |mut c: Caller<'_, HostState>, x: f32, y: f32| {
            c.data_mut().ctx.scale(x, y);
        },
    )?;
    linker.func_wrap(
        M,
        "hp_scale_uniform",
        |mut c: Caller<'_, HostState>, s: f32| {
            c.data_mut().ctx.scale_uniform(s);
        },
    )?;

    // Dither & GIF
    linker.func_wrap(
        M,
        "hp_dither",
        |mut c: Caller<'_, HostState>, algorithm: u32, colors: u32| {
            if let Some(algo) = DitherAlgorithm::from_u32(algorithm) {
                c.data_mut()
                    .ctx
                    .dither(algo, colors.min(u8::MAX as u32) as u8);
            }
        },
    )?;
    linker.func_wrap(
        M,
        "hp_dither_offset",
        |mut c: Caller<'_, HostState>, x: i32, y: i32| {
            c.data_mut().ctx.dither_offset(x, y);
        },
    )?;
    linker.func_wrap(
        M,
        "hp_dither_for",
        |mut c: Caller<'_, HostState>, algorithm: u32, colors: u32| {
            if let Some(algo) = DitherAlgorithm::from_u32(algorithm) {
                c.data_mut()
                    .ctx
                    .dither_for(algo, colors.min(u8::MAX as u32) as u8);
            }
        },
    )?;
    linker.func_wrap(M, "hp_no_dither_for", |mut c: Caller<'_, HostState>| {
        c.data_mut().ctx.no_dither_for();
    })?;
    linker.func_wrap(M, "hp_dither_for_reset", |mut c: Caller<'_, HostState>| {
        c.data_mut().ctx.dither_for_reset();
    })?;
    linker.func_wrap(
        M,
        "hp_save_gif",
        |mut c: Caller<'_, HostState>, fps: u32, frames: u64, mode: u32| {
            let mode = GifMode::from_u32(mode).unwrap_or(GifMode::EveryFrame);
            c.data_mut()
                .ctx
                .save_gif(fps.min(u16::MAX as u32) as u16, frames, mode);
        },
    )?;
    linker.func_wrap(
        M,
        "hp_save_gif_to",
        |mut c: Caller<'_, HostState>,
         path_ptr: u32,
         path_len: u32,
         fps: u32,
         frames: u64,
         mode: u32|
         -> Result<i32, wasmtime::Error> {
            let path = read_guest_str(&mut c, path_ptr, path_len, MAX_GUEST_PATH_LEN)?;
            let mode = GifMode::from_u32(mode).unwrap_or(GifMode::EveryFrame);
            let res =
                c.data_mut()
                    .ctx
                    .save_gif_to(&path, fps.min(u16::MAX as u32) as u16, frames, mode);
            Ok(if res.is_ok() { 0 } else { -1 })
        },
    )?;
    linker.func_wrap(
        M,
        "hp_is_recording_gif",
        |c: Caller<'_, HostState>| -> u32 { u32::from(c.data().ctx.is_recording_gif()) },
    )?;

    // Images (resolved against assets_dir on the host)
    linker.func_wrap(
        M,
        "hp_image",
        |mut c: Caller<'_, HostState>,
         path_ptr: u32,
         path_len: u32,
         x: f32,
         y: f32|
         -> Result<(), wasmtime::Error> {
            let path = read_guest_str(&mut c, path_ptr, path_len, MAX_GUEST_PATH_LEN)?;
            c.data_mut().ctx.image(&path, x, y);
            Ok(())
        },
    )?;
    linker.func_wrap(
        M,
        "hp_image_size",
        |mut c: Caller<'_, HostState>,
         path_ptr: u32,
         path_len: u32,
         x: f32,
         y: f32,
         w: f32,
         h: f32|
         -> Result<(), wasmtime::Error> {
            let path = read_guest_str(&mut c, path_ptr, path_len, MAX_GUEST_PATH_LEN)?;
            c.data_mut().ctx.image_size(&path, x, y, w, h);
            Ok(())
        },
    )?;

    // Time, progress & pixel shaders
    linker.func_wrap(M, "hp_time", |c: Caller<'_, HostState>| c.data().ctx.time())?;
    linker.func_wrap(M, "hp_progress", |c: Caller<'_, HostState>| {
        c.data().ctx.progress()
    })?;
    linker.func_wrap(
        M,
        "hp_shader_new",
        |mut c: Caller<'_, HostState>, ptr: u32, len: u32| -> Result<u32, wasmtime::Error> {
            let src = read_guest_str(&mut c, ptr, len, MAX_GUEST_STR_LEN)?;
            Ok(c.data_mut().ctx.shader_new(&src))
        },
    )?;
    linker.func_wrap(
        M,
        "hp_shader_uniform",
        |mut c: Caller<'_, HostState>,
         id: u32,
         name_ptr: u32,
         name_len: u32,
         kind: u32,
         x: f32,
         y: f32,
         z: f32,
         w: f32|
         -> Result<(), wasmtime::Error> {
            let name = read_guest_str(&mut c, name_ptr, name_len, MAX_GUEST_PATH_LEN)?;
            if let Some(val) = UniformValue::from_raw(kind, x, y, z, w) {
                c.data_mut().ctx.shader_uniform(id, &name, val);
            }
            Ok(())
        },
    )?;
    linker.func_wrap(
        M,
        "hp_shader_set",
        |mut c: Caller<'_, HostState>,
         id: u32,
         name_ptr: u32,
         name_len: u32,
         kind: u32,
         x: f32,
         y: f32,
         z: f32,
         w: f32|
         -> Result<(), wasmtime::Error> {
            let name = read_guest_str(&mut c, name_ptr, name_len, MAX_GUEST_PATH_LEN)?;
            if let Some(val) = UniformValue::from_raw(kind, x, y, z, w) {
                c.data_mut().ctx.shader_set(id, &name, val);
            }
            Ok(())
        },
    )?;
    linker.func_wrap(
        M,
        "hp_shader_uniform_bytes",
        |mut c: Caller<'_, HostState>,
         id: u32,
         name_ptr: u32,
         name_len: u32,
         kind: u32,
         data_ptr: u32,
         data_len: u32|
         -> Result<(), wasmtime::Error> {
            let name = read_guest_str(&mut c, name_ptr, name_len, MAX_GUEST_PATH_LEN)?;
            let bytes = read_guest_bytes(&mut c, data_ptr, data_len, 64)?;
            if let Some(val) = UniformValue::from_bytes(kind, &bytes) {
                c.data_mut().ctx.shader_uniform(id, &name, val);
            }
            Ok(())
        },
    )?;
    linker.func_wrap(
        M,
        "hp_shader_set_bytes",
        |mut c: Caller<'_, HostState>,
         id: u32,
         name_ptr: u32,
         name_len: u32,
         kind: u32,
         data_ptr: u32,
         data_len: u32|
         -> Result<(), wasmtime::Error> {
            let name = read_guest_str(&mut c, name_ptr, name_len, MAX_GUEST_PATH_LEN)?;
            let bytes = read_guest_bytes(&mut c, data_ptr, data_len, 64)?;
            if let Some(val) = UniformValue::from_bytes(kind, &bytes) {
                c.data_mut().ctx.shader_set(id, &name, val);
            }
            Ok(())
        },
    )?;
    linker.func_wrap(
        M,
        "hp_draw_shader",
        |mut c: Caller<'_, HostState>, id: u32| {
            c.data_mut().ctx.draw_shader_id(id);
        },
    )?;

    // Render shaders
    linker.func_wrap(
        M,
        "hp_render_shader_new",
        |mut c: Caller<'_, HostState>, ptr: u32, len: u32| -> Result<u32, wasmtime::Error> {
            let src = read_guest_str(&mut c, ptr, len, MAX_GUEST_STR_LEN)?;
            Ok(c.data_mut().ctx.render_shader_new(&src))
        },
    )?;
    linker.func_wrap(
        M,
        "hp_render_shader_uniform",
        |mut c: Caller<'_, HostState>,
         id: u32,
         name_ptr: u32,
         name_len: u32,
         kind: u32,
         x: f32,
         y: f32,
         z: f32,
         w: f32|
         -> Result<(), wasmtime::Error> {
            let name = read_guest_str(&mut c, name_ptr, name_len, MAX_GUEST_PATH_LEN)?;
            if let Some(val) = UniformValue::from_raw(kind, x, y, z, w) {
                c.data_mut().ctx.render_shader_uniform(id, &name, val);
            }
            Ok(())
        },
    )?;
    linker.func_wrap(
        M,
        "hp_render_shader_set",
        |mut c: Caller<'_, HostState>,
         id: u32,
         name_ptr: u32,
         name_len: u32,
         kind: u32,
         x: f32,
         y: f32,
         z: f32,
         w: f32|
         -> Result<(), wasmtime::Error> {
            let name = read_guest_str(&mut c, name_ptr, name_len, MAX_GUEST_PATH_LEN)?;
            if let Some(val) = UniformValue::from_raw(kind, x, y, z, w) {
                c.data_mut().ctx.render_shader_set(id, &name, val);
            }
            Ok(())
        },
    )?;
    linker.func_wrap(
        M,
        "hp_render_shader_uniform_bytes",
        |mut c: Caller<'_, HostState>,
         id: u32,
         name_ptr: u32,
         name_len: u32,
         kind: u32,
         data_ptr: u32,
         data_len: u32|
         -> Result<(), wasmtime::Error> {
            let name = read_guest_str(&mut c, name_ptr, name_len, MAX_GUEST_PATH_LEN)?;
            let bytes = read_guest_bytes(&mut c, data_ptr, data_len, 64)?;
            if let Some(val) = UniformValue::from_bytes(kind, &bytes) {
                c.data_mut().ctx.render_shader_uniform(id, &name, val);
            }
            Ok(())
        },
    )?;
    linker.func_wrap(
        M,
        "hp_render_shader_set_bytes",
        |mut c: Caller<'_, HostState>,
         id: u32,
         name_ptr: u32,
         name_len: u32,
         kind: u32,
         data_ptr: u32,
         data_len: u32|
         -> Result<(), wasmtime::Error> {
            let name = read_guest_str(&mut c, name_ptr, name_len, MAX_GUEST_PATH_LEN)?;
            let bytes = read_guest_bytes(&mut c, data_ptr, data_len, 64)?;
            if let Some(val) = UniformValue::from_bytes(kind, &bytes) {
                c.data_mut().ctx.render_shader_set(id, &name, val);
            }
            Ok(())
        },
    )?;
    linker.func_wrap(
        M,
        "hp_render_shader_buffer",
        |mut c: Caller<'_, HostState>,
         id: u32,
         name_ptr: u32,
         name_len: u32,
         buf_id: u32|
         -> Result<(), wasmtime::Error> {
            let name = read_guest_str(&mut c, name_ptr, name_len, MAX_GUEST_PATH_LEN)?;
            c.data_mut().ctx.render_shader_buffer(id, &name, buf_id);
            Ok(())
        },
    )?;
    linker.func_wrap(
        M,
        "hp_render_shader_set_buffer",
        |mut c: Caller<'_, HostState>,
         id: u32,
         name_ptr: u32,
         name_len: u32,
         buf_id: u32|
         -> Result<(), wasmtime::Error> {
            let name = read_guest_str(&mut c, name_ptr, name_len, MAX_GUEST_PATH_LEN)?;
            c.data_mut().ctx.render_shader_set_buffer(id, &name, buf_id);
            Ok(())
        },
    )?;
    linker.func_wrap(
        M,
        "hp_render_shader_highlight",
        |mut c: Caller<'_, HostState>, id: u32, color: u32| {
            if let Some(hc) = HighlightColor::from_u32(color) {
                c.data_mut().ctx.render_shader_highlight(id, hc);
            }
        },
    )?;
    linker.func_wrap(
        M,
        "hp_draw_render_shader",
        |mut c: Caller<'_, HostState>,
         id: u32,
         topology: u32,
         vertex_count: u32,
         instance_count: u32| {
            if let Some(topo) = PrimitiveTopology::from_u32(topology) {
                c.data_mut()
                    .ctx
                    .draw_render_shader_id(id, topo, vertex_count, instance_count);
            }
        },
    )?;
    linker.func_wrap(
        M,
        "hp_draw_render_shader_quads",
        |mut c: Caller<'_, HostState>,
         id: u32,
         vertex_count: u32,
         instance_count: u32,
         size: f32| {
            c.data_mut()
                .ctx
                .draw_render_shader_quads_id(id, vertex_count, instance_count, size);
        },
    )?;

    // GPU storage buffers
    linker.func_wrap(
        M,
        "hp_buffer_new",
        |mut c: Caller<'_, HostState>, elem_kind: u32, count: u32| -> u32 {
            let Some(kind) = BufferElementKind::from_u32(elem_kind) else {
                return 0;
            };
            let buf = c.data_mut().ctx.buffer_new(kind, count);
            if buf.is_empty() {
                0
            } else {
                c.data().ctx.buffers().len() as u32
            }
        },
    )?;
    linker.func_wrap(
        M,
        "hp_buffer_from_bytes",
        |mut c: Caller<'_, HostState>,
         elem_kind: u32,
         ptr: u32,
         byte_len: u32|
         -> Result<u32, wasmtime::Error> {
            let Some(kind) = BufferElementKind::from_u32(elem_kind) else {
                return Ok(0);
            };
            if (byte_len as usize) > MAX_BUFFER_BYTES {
                let _ = c
                    .data_mut()
                    .ctx
                    .buffer_from_bytes_oversized(kind, byte_len as usize);
                return Ok(0);
            }
            let bytes = read_guest_bytes(&mut c, ptr, byte_len, MAX_BUFFER_BYTES)?;
            let buf = c.data_mut().ctx.buffer_from_bytes(kind, bytes);
            if buf.is_empty() {
                Ok(0)
            } else {
                Ok(c.data().ctx.buffers().len() as u32)
            }
        },
    )?;
    linker.func_wrap(
        M,
        "hp_buffer_write",
        |mut c: Caller<'_, HostState>,
         id: u32,
         elem_kind: u32,
         ptr: u32,
         byte_len: u32|
         -> Result<(), wasmtime::Error> {
            let Some(kind) = BufferElementKind::from_u32(elem_kind) else {
                return Ok(());
            };
            if (byte_len as usize) > MAX_BUFFER_BYTES {
                let elem_count = (byte_len as usize) / kind.byte_stride();
                c.data_mut()
                    .ctx
                    .buffer_write_oversized(id, kind, elem_count);
                return Ok(());
            }
            let bytes = read_guest_bytes(&mut c, ptr, byte_len, MAX_BUFFER_BYTES)?;
            c.data_mut().ctx.buffer_write(id, kind, bytes);
            Ok(())
        },
    )?;

    // Compute shaders
    linker.func_wrap(
        M,
        "hp_compute_shader_new",
        |mut c: Caller<'_, HostState>, ptr: u32, len: u32| -> Result<u32, wasmtime::Error> {
            let src = read_guest_str(&mut c, ptr, len, MAX_GUEST_STR_LEN)?;
            Ok(c.data_mut().ctx.compute_shader_new(&src))
        },
    )?;
    linker.func_wrap(
        M,
        "hp_compute_shader_uniform_bytes",
        |mut c: Caller<'_, HostState>,
         id: u32,
         name_ptr: u32,
         name_len: u32,
         kind: u32,
         data_ptr: u32,
         data_len: u32|
         -> Result<(), wasmtime::Error> {
            let name = read_guest_str(&mut c, name_ptr, name_len, MAX_GUEST_PATH_LEN)?;
            let bytes = read_guest_bytes(&mut c, data_ptr, data_len, 64)?;
            if let Some(val) = UniformValue::from_bytes(kind, &bytes) {
                c.data_mut().ctx.compute_shader_uniform(id, &name, val);
            }
            Ok(())
        },
    )?;
    linker.func_wrap(
        M,
        "hp_compute_shader_set_bytes",
        |mut c: Caller<'_, HostState>,
         id: u32,
         name_ptr: u32,
         name_len: u32,
         kind: u32,
         data_ptr: u32,
         data_len: u32|
         -> Result<(), wasmtime::Error> {
            let name = read_guest_str(&mut c, name_ptr, name_len, MAX_GUEST_PATH_LEN)?;
            let bytes = read_guest_bytes(&mut c, data_ptr, data_len, 64)?;
            if let Some(val) = UniformValue::from_bytes(kind, &bytes) {
                c.data_mut().ctx.compute_shader_set(id, &name, val);
            }
            Ok(())
        },
    )?;
    linker.func_wrap(
        M,
        "hp_compute_shader_buffer",
        |mut c: Caller<'_, HostState>,
         id: u32,
         name_ptr: u32,
         name_len: u32,
         buf_id: u32,
         writable: u32|
         -> Result<(), wasmtime::Error> {
            let name = read_guest_str(&mut c, name_ptr, name_len, MAX_GUEST_PATH_LEN)?;
            c.data_mut()
                .ctx
                .compute_shader_buffer(id, &name, buf_id, writable != 0);
            Ok(())
        },
    )?;
    linker.func_wrap(
        M,
        "hp_compute_shader_set_buffer",
        |mut c: Caller<'_, HostState>,
         id: u32,
         name_ptr: u32,
         name_len: u32,
         buf_id: u32|
         -> Result<(), wasmtime::Error> {
            let name = read_guest_str(&mut c, name_ptr, name_len, MAX_GUEST_PATH_LEN)?;
            c.data_mut()
                .ctx
                .compute_shader_set_buffer(id, &name, buf_id);
            Ok(())
        },
    )?;
    linker.func_wrap(
        M,
        "hp_dispatch_compute",
        |mut c: Caller<'_, HostState>, id: u32, dims: u32, x: u32, y: u32, z: u32| {
            if let Some(d) = DispatchDims::from_u32(dims) {
                c.data_mut().ctx.dispatch_compute_id(id, d, [x, y, z]);
            }
        },
    )?;

    // Depth & GPU textures
    linker.func_wrap(M, "hp_clear_depth", |mut c: Caller<'_, HostState>| {
        c.data_mut().ctx.clear_depth();
    })?;
    linker.func_wrap(
        M,
        "hp_texture_new",
        |mut c: Caller<'_, HostState>, w: u32, h: u32| -> u32 {
            let tex = c.data_mut().ctx.texture_new(w, h);
            if tex.is_empty() {
                0
            } else {
                c.data().ctx.textures().len() as u32
            }
        },
    )?;
    linker.func_wrap(
        M,
        "hp_texture_from_image",
        |mut c: Caller<'_, HostState>, ptr: u32, len: u32| -> Result<u32, wasmtime::Error> {
            let path = read_guest_str(&mut c, ptr, len, MAX_GUEST_PATH_LEN)?;
            let tex = c.data_mut().ctx.texture_from_image(&path);
            if tex.is_empty() {
                Ok(0)
            } else {
                Ok(c.data().ctx.textures().len() as u32)
            }
        },
    )?;
    linker.func_wrap(
        M,
        "hp_texture_width",
        |c: Caller<'_, HostState>, id: u32| -> u32 { c.data().ctx.texture_dims(id).0 },
    )?;
    linker.func_wrap(
        M,
        "hp_texture_height",
        |c: Caller<'_, HostState>, id: u32| -> u32 { c.data().ctx.texture_dims(id).1 },
    )?;
    linker.func_wrap(
        M,
        "hp_canvas_to_texture",
        |mut c: Caller<'_, HostState>| -> u32 {
            let tex = c.data_mut().ctx.canvas_to_texture();
            if tex.is_empty() {
                0
            } else {
                // Decode id via UniformValue::to_bytes (first 4 bytes) or helper
                let (_, bytes) = UniformValue::from(&tex).to_bytes();
                u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]])
            }
        },
    )?;
    linker.func_wrap(
        M,
        "hp_canvas_to_texture_new",
        |mut c: Caller<'_, HostState>| -> u32 {
            let tex = c.data_mut().ctx.canvas_to_texture_new();
            if tex.is_empty() {
                0
            } else {
                c.data().ctx.textures().len() as u32
            }
        },
    )?;
    linker.func_wrap(
        M,
        "hp_texture_to_canvas",
        |mut c: Caller<'_, HostState>, id: u32, linear: u32, repeat: u32| {
            c.data_mut()
                .ctx
                .texture_to_canvas_id(id, linear != 0, repeat != 0);
        },
    )?;
    linker.func_wrap(
        M,
        "hp_compute_shader_texture",
        |mut c: Caller<'_, HostState>,
         id: u32,
         name_ptr: u32,
         name_len: u32,
         tex_id: u32,
         linear: u32,
         repeat: u32,
         writable: u32|
         -> Result<(), wasmtime::Error> {
            let name = read_guest_str(&mut c, name_ptr, name_len, MAX_GUEST_PATH_LEN)?;
            c.data_mut().ctx.compute_shader_texture(
                id,
                &name,
                tex_id,
                linear != 0,
                repeat != 0,
                writable != 0,
            );
            Ok(())
        },
    )?;
    linker.func_wrap(
        M,
        "hp_compute_shader_set_texture",
        |mut c: Caller<'_, HostState>,
         id: u32,
         name_ptr: u32,
         name_len: u32,
         tex_id: u32,
         linear: u32,
         repeat: u32|
         -> Result<(), wasmtime::Error> {
            let name = read_guest_str(&mut c, name_ptr, name_len, MAX_GUEST_PATH_LEN)?;
            c.data_mut().ctx.compute_shader_set_texture(
                id,
                &name,
                tex_id,
                linear != 0,
                repeat != 0,
            );
            Ok(())
        },
    )?;

    // Random seed, sketch name & panic reporting
    linker.func_wrap(M, "hp_random_seed", || -> u64 { next_random_seed() })?;
    linker.func_wrap(
        M,
        "hp_set_sketch_name",
        |mut c: Caller<'_, HostState>, ptr: u32, len: u32| -> Result<(), wasmtime::Error> {
            let name = read_guest_str(&mut c, ptr, len, MAX_GUEST_PATH_LEN)?;
            c.data_mut().ctx.set_sketch_name(name);
            Ok(())
        },
    )?;
    linker.func_wrap(
        M,
        "hp_panic",
        |mut c: Caller<'_, HostState>, ptr: u32, len: u32| -> Result<(), wasmtime::Error> {
            let msg = read_guest_str(&mut c, ptr, len, MAX_GUEST_STR_LEN)?;
            c.data_mut().last_panic = Some(msg);
            Ok(())
        },
    )?;

    Ok(())
}
