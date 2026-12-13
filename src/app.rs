//! Sketch window: opens a winit window that shows the live sketch. The window
//! displays the canvas (at most 128x128) scaled by `zoom` via a pixelated blit;
//! if the sketch called `save_gif` in `setup`, the GIF is recorded in parallel
//! at the unscaled canvas size.

use std::sync::Arc;
use std::time::Instant;

use hipparchia_core::renderer::{install_error_handler, Offscreen, Renderer};
use hipparchia_core::{sketch_name, with_context, Context, GifMode, Sketch, MAX_SIZE};
use winit::application::ApplicationHandler;
use winit::dpi::LogicalSize;
use winit::event::WindowEvent;
use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop};
use winit::window::{Window, WindowId};

use crate::blit::Blit;

/// Run the sketch in a window. The window stays open until closed; if the
/// sketch called `save_gif`/`save_gif_to` in `setup`, the GIF is written in
/// parallel (at the canvas size, unaffected by `zoom`).
pub fn run_window<S: Sketch + 'static>(mut sketch: S) {
    let event_loop = EventLoop::builder()
        .build()
        .expect("failed to build event loop");
    event_loop.set_control_flow(ControlFlow::Poll);

    // setup runs before the window exists, so size()/zoom()/save_gif() apply
    let mut h = Context::new(MAX_SIZE, MAX_SIZE);
    h.set_sketch_name(sketch_name::<S>());
    with_context(&mut h, || sketch.setup());
    h.apply_pending_size();

    let mut app = App {
        sketch,
        h,
        window: None,
        surface: None,
        device: None,
        queue: None,
        config: None,
        scene: None,
        blit: None,
        offscreen: None,
        start_time: Instant::now(),
    };
    event_loop.run_app(&mut app).expect("event loop error");
}

struct App<S: Sketch> {
    sketch: S,
    h: Context,
    window: Option<Arc<Window>>,
    surface: Option<wgpu::Surface<'static>>,
    device: Option<wgpu::Device>,
    queue: Option<wgpu::Queue>,
    config: Option<wgpu::SurfaceConfiguration>,
    /// scene pipeline, rendering at the canvas size into the offscreen target
    scene: Option<Renderer>,
    /// blit pipeline, scaling the offscreen target onto the window surface
    blit: Option<Blit>,
    offscreen: Option<Offscreen>,
    start_time: Instant,
}

impl<S: Sketch> App<S> {
    fn init_gpu(&mut self, event_loop: &ActiveEventLoop) {
        // window size = canvas * zoom (zoom only affects the preview).
        // LogicalSize, not PhysicalSize: on HiDPI displays a physical request
        // would make the compositor downscale the window -> blurry pixels.
        // The surface is configured from window.inner_size() (physical), so
        // the nearest-neighbor blit always lands on exact device pixels.
        let (ww, wh) = self.h.window_size();
        let window = event_loop
            .create_window(
                Window::default_attributes()
                    .with_title("Hipparchia")
                    .with_inner_size(LogicalSize::new(ww as f64, wh as f64))
                    .with_resizable(false),
            )
            .expect("failed to create window");
        let window = Arc::new(window);

        let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor::default());
        let surface = instance
            .create_surface(window.clone())
            .expect("failed to create surface");
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: Some(&surface),
            force_fallback_adapter: false,
        }))
        .expect("no suitable GPU adapter found");
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("hipparchia-device"),
            required_features: wgpu::Features::empty(),
            required_limits: wgpu::Limits::default(),
            memory_hints: wgpu::MemoryHints::default(),
            trace: wgpu::Trace::Off,
        }))
        .expect("failed to create device");
        install_error_handler(&device);

        let caps = surface.get_capabilities(&adapter);
        let format = caps
            .formats
            .iter()
            .copied()
            .find(|f| !f.is_srgb())
            .unwrap_or(caps.formats[0]);
        let size = window.inner_size();
        let config = wgpu::SurfaceConfiguration {
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            format,
            width: size.width.max(1),
            height: size.height.max(1),
            present_mode: wgpu::PresentMode::Fifo,
            desired_maximum_frame_latency: 2,
            alpha_mode: caps.alpha_modes[0],
            view_formats: vec![],
        };
        surface.configure(&device, &config);

        self.scene = Some(Renderer::new(&device, wgpu::TextureFormat::Rgba8Unorm));
        self.blit = Some(Blit::new(&device, format));
        self.offscreen = Some(Offscreen::new(&device, self.h.canvas()));
        self.config = Some(config);
        // let the context upload image textures lazily (image/image_size)
        self.h.set_gpu(device.clone(), queue.clone());
        self.queue = Some(queue);
        self.device = Some(device);
        self.surface = Some(surface);
        self.window = Some(window);
    }

    fn render_frame(&mut self) {
        let (
            Some(window),
            Some(surface),
            Some(device),
            Some(queue),
            Some(config),
            Some(scene),
            Some(blit),
            Some(offscreen),
        ) = (
            &self.window,
            &self.surface,
            &self.device,
            &self.queue,
            &self.config,
            self.scene.as_mut(),
            &self.blit,
            &self.offscreen,
        )
        else {
            return;
        };

        // one frame: count up, stop if dur() length is reached, let the sketch
        // record geometry
        self.h.frame_count += 1;
        if !self.h.is_recording_gif() {
            self.h.set_time(self.start_time.elapsed().as_secs_f32());
        }
        self.h.check_duration();
        let sketch = &mut self.sketch;
        with_context(&mut self.h, || sketch.draw());
        let frame_cmds = self.h.take_frame_commands();
        let (cw, ch) = self.h.canvas();
        // record this frame if a recording is active and its mode allows it:
        // EveryFrame records always, OnKey only after an "s" key press
        let recording = self.h.is_recording_gif()
            && match self.h.gif_mode() {
                Some(GifMode::OnKey) => self.h.take_gif_frame_request(),
                _ => true,
            };

        let frame = match surface.get_current_texture() {
            Ok(frame) => frame,
            Err(e) => {
                // surface lost/outdated (e.g. during resize): log it, reconfigure, retry next frame
                eprintln!("surface: cannot acquire frame: {e} (reconfiguring)");
                surface.configure(device, config);
                window.request_redraw();
                return;
            }
        };
        let surface_view = frame
            .texture
            .create_view(&wgpu::TextureViewDescriptor::default());

        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("hipparchia-frame-encoder"),
        });
        // 1) scene + pixel shaders + GPU dithering at canvas size into the
        //    offscreen target (this is what the window blits and the GIF
        //    records — unaffected by zoom)
        scene.render_frame(
            device,
            queue,
            &mut encoder,
            &offscreen.texture,
            &offscreen.view,
            (cw, ch),
            &frame_cmds,
            self.h.images(),
            self.h.buffers(),
            self.h.textures(),
        );

        // 2) copy (only when recording a GIF) and blit in one submit — live
        //    preview skips GPU->CPU readback completely even when dithering is on
        if recording {
            offscreen.encode_copy(&mut encoder);
        }
        blit.render(device, &mut encoder, &offscreen.view, &surface_view);
        queue.submit([encoder.finish()]);

        if recording {
            match offscreen.map_readback(device) {
                Ok(rgba) => {
                    let path = self.h.gif_path().unwrap_or_default();
                    if self.h.record_gif_frame(cw, ch, &rgba) {
                        println!(
                            "GIF saved: {path} ({cw}x{ch}, {} frames)",
                            self.h.frame_count
                        );
                    }
                }
                Err(e) => eprintln!("save_gif: readback failed: {e}"),
            }
        }

        frame.present();
        window.request_redraw();
    }
}

impl<S: Sketch> ApplicationHandler for App<S> {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.window.is_none() {
            self.init_gpu(event_loop);
        }
    }

    fn window_event(&mut self, event_loop: &ActiveEventLoop, _id: WindowId, event: WindowEvent) {
        match event {
            WindowEvent::CloseRequested => event_loop.exit(),
            WindowEvent::Resized(new_size) => {
                // Keep the swapchain matched 1:1 to physical device pixels (e.g. when
                // moving across monitors with different DPI scale factors) so the OS
                // compositor never applies linear scaling over our nearest blit.
                if let (Some(surface), Some(device), Some(config)) =
                    (&self.surface, &self.device, &mut self.config)
                {
                    config.width = new_size.width.max(1);
                    config.height = new_size.height.max(1);
                    surface.configure(device, config);
                }
            }
            WindowEvent::MouseInput { state, .. } => {
                // any mouse button press/release updates h.mouse_pressed
                self.h.mouse_pressed = state == winit::event::ElementState::Pressed;
            }
            WindowEvent::KeyboardInput { event, .. } => {
                // "s" captures the current frame into an active OnKey GIF recording
                if event.state == winit::event::ElementState::Pressed
                    && event.logical_key == winit::keyboard::Key::Character("s".into())
                {
                    self.h.request_gif_frame();
                }
            }
            WindowEvent::CursorMoved { position, .. } => {
                // physical window pixels -> canvas coordinates (HiDPI-safe via
                // the real inner size); stored in h.mouse_x / h.mouse_y
                if let Some(window) = &self.window {
                    let size = window.inner_size();
                    self.h
                        .set_mouse_physical(position.x, position.y, size.width, size.height);
                }
            }
            WindowEvent::RedrawRequested => {
                self.render_frame();
                if self.h.should_exit() {
                    event_loop.exit();
                }
            }
            _ => {}
        }
    }
}
