//! Offscreen canvas target + readback: the scene is rendered into an RGBA8
//! texture at the canvas size (at most 128x128). The window blit samples this
//! texture (scaled by `zoom`); the GIF recorder reads the pixels back into a
//! tightly packed RGBA8 buffer.

use std::future::Future;
use std::pin::Pin;
use std::sync::{Arc, Mutex};
use std::task::{Context as TaskContext, Poll, Waker};

use super::pipeline::{FrameCommands, Renderer, Vertex};

struct MapState {
    result: Option<Result<(), wgpu::BufferAsyncError>>,
    waker: Option<Waker>,
}

struct BufferMapFuture {
    state: Arc<Mutex<MapState>>,
}

impl Future for BufferMapFuture {
    type Output = Result<(), wgpu::BufferAsyncError>;

    fn poll(self: Pin<&mut Self>, cx: &mut TaskContext<'_>) -> Poll<Self::Output> {
        let mut guard = self.state.lock().unwrap();
        if let Some(res) = guard.result.take() {
            Poll::Ready(res)
        } else {
            guard.waker = Some(cx.waker().clone());
            Poll::Pending
        }
    }
}

/// Offscreen canvas target: RGBA8 texture + view + readback buffer.
pub struct Offscreen {
    pub texture: wgpu::Texture,
    pub view: wgpu::TextureView,
    buffer: wgpu::Buffer,
    /// row stride of the readback buffer (256-byte aligned)
    pub bytes_per_row: u32,
    size: (u32, u32),
}

impl Offscreen {
    /// Create the offscreen target for a canvas of `size` pixels.
    pub fn new(device: &wgpu::Device, size: (u32, u32)) -> Self {
        let (width, height) = size;
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("hipparchia-offscreen-target"),
            size: wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                | wgpu::TextureUsages::COPY_SRC
                | wgpu::TextureUsages::COPY_DST // for writing dithered pixels back
                | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
        // texture-to-buffer copies require rows padded to 256-byte alignment
        let bytes_per_row = (width * 4).div_ceil(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT)
            * wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
        let buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("hipparchia-readback"),
            size: (bytes_per_row * height) as u64,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        Offscreen {
            texture,
            view,
            buffer,
            bytes_per_row,
            size,
        }
    }

    /// Canvas dimensions of this offscreen target.
    pub fn size(&self) -> (u32, u32) {
        self.size
    }

    /// Record the texture -> buffer copy into `encoder` (for readback / GIF recording).
    pub fn encode_copy(&self, encoder: &mut wgpu::CommandEncoder) {
        let (width, height) = self.size;
        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: &self.texture,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &self.buffer,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(self.bytes_per_row),
                    rows_per_image: Some(height),
                },
            },
            wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
        );
    }

    /// Map the readback buffer (after the encoder was submitted) and return
    /// the tightly packed RGBA8 pixels.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn map_readback(&self, device: &wgpu::Device) -> Result<Vec<u8>, String> {
        let (width, height) = self.size;
        // async callback + channel, then block the device until it fired
        let slice = self.buffer.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        device
            .poll(wgpu::PollType::Wait)
            .map_err(|e| format!("device poll failed: {e}"))?;
        rx.recv()
            .map_err(|e| format!("map channel closed: {e}"))?
            .map_err(|e| format!("buffer map failed: {e}"))?;

        Ok(self.copy_mapped_pixels(&slice, width, height))
    }

    /// Asynchronously map the readback buffer and return tightly packed RGBA8
    /// pixels. Works on both native targets and `wasm32-unknown-unknown` (WebGPU).
    pub async fn map_readback_async(&self, device: &wgpu::Device) -> Result<Vec<u8>, String> {
        let (width, height) = self.size;
        let slice = self.buffer.slice(..);
        let state = Arc::new(Mutex::new(MapState {
            result: None,
            waker: None,
        }));
        let state_cb = Arc::clone(&state);
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let mut guard = state_cb.lock().unwrap();
            guard.result = Some(res);
            if let Some(waker) = guard.waker.take() {
                waker.wake();
            }
        });
        #[cfg(not(target_arch = "wasm32"))]
        {
            device
                .poll(wgpu::PollType::Wait)
                .map_err(|e| format!("device poll failed: {e}"))?;
        }
        #[cfg(target_arch = "wasm32")]
        let _ = device;

        BufferMapFuture { state }
            .await
            .map_err(|e| format!("buffer map failed: {e}"))?;

        Ok(self.copy_mapped_pixels(&slice, width, height))
    }

    fn copy_mapped_pixels(
        &self,
        slice: &wgpu::BufferSlice<'_>,
        width: u32,
        height: u32,
    ) -> Vec<u8> {
        // copy row by row, dropping the 256-byte row padding
        let mapped = slice.get_mapped_range();
        let bpr = self.bytes_per_row as usize;
        let mut pixels = vec![0u8; (width * height * 4) as usize];
        for row in 0..height as usize {
            let src = &mapped[row * bpr..row * bpr + width as usize * 4];
            pixels[row * width as usize * 4..(row + 1) * width as usize * 4].copy_from_slice(src);
        }
        drop(mapped);
        self.buffer.unmap();
        pixels
    }
}

/// Render a complete ordered [`FrameCommands`] (geometry + shaders + compute)
/// into a fresh offscreen target and read the pixels back.
#[cfg(not(target_arch = "wasm32"))]
#[allow(clippy::too_many_arguments)]
pub fn render_frame_to_rgba(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    renderer: &mut Renderer,
    size: (u32, u32),
    frame: &FrameCommands,
    image_assets: &[crate::image::Image],
    buffers: &[crate::buffer::HostBuffer],
    textures: &[crate::texture::HostTexture],
) -> Result<Vec<u8>, String> {
    let offscreen = Offscreen::new(device, size);
    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("hipparchia-offscreen-encoder"),
    });
    renderer.render_frame(
        device,
        queue,
        &mut encoder,
        &offscreen.texture,
        &offscreen.view,
        size,
        frame,
        image_assets,
        buffers,
        textures,
    );
    offscreen.encode_copy(&mut encoder);
    queue.submit([encoder.finish()]);
    offscreen.map_readback(device)
}

/// Async version of [`render_frame_to_rgba`] for WebGPU in the browser and async hosts.
#[allow(clippy::too_many_arguments)]
pub async fn render_frame_to_rgba_async(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    renderer: &mut Renderer,
    size: (u32, u32),
    frame: &FrameCommands,
    image_assets: &[crate::image::Image],
    buffers: &[crate::buffer::HostBuffer],
    textures: &[crate::texture::HostTexture],
) -> Result<Vec<u8>, String> {
    let offscreen = Offscreen::new(device, size);
    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("hipparchia-offscreen-encoder"),
    });
    renderer.render_frame(
        device,
        queue,
        &mut encoder,
        &offscreen.texture,
        &offscreen.view,
        size,
        frame,
        image_assets,
        buffers,
        textures,
    );
    offscreen.encode_copy(&mut encoder);
    queue.submit([encoder.finish()]);
    offscreen.map_readback_async(device).await
}

/// Render one frame into a fresh offscreen target and read the pixels back.
/// Used by the headless runner (`run_headless`).
#[cfg(not(target_arch = "wasm32"))]
#[allow(clippy::too_many_arguments)]
pub fn render_to_rgba(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    renderer: &Renderer,
    size: (u32, u32),
    clear: wgpu::Color,
    fills: &[Vertex],
    strokes: &[Vertex],
    images: &[crate::image::ResolvedImageDraw],
    image_assets: &[crate::image::Image],
) -> Result<Vec<u8>, String> {
    let offscreen = Offscreen::new(device, size);
    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("hipparchia-offscreen-encoder"),
    });
    renderer.render(
        device,
        queue,
        &mut encoder,
        &offscreen.view,
        size,
        clear,
        fills,
        strokes,
        images,
        image_assets,
    );
    offscreen.encode_copy(&mut encoder);
    queue.submit([encoder.finish()]);
    offscreen.map_readback(device)
}

/// Async version of [`render_to_rgba`] for WebGPU in the browser and async hosts.
#[allow(clippy::too_many_arguments)]
pub async fn render_to_rgba_async(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    renderer: &Renderer,
    size: (u32, u32),
    clear: wgpu::Color,
    fills: &[Vertex],
    strokes: &[Vertex],
    images: &[crate::image::ResolvedImageDraw],
    image_assets: &[crate::image::Image],
) -> Result<Vec<u8>, String> {
    let offscreen = Offscreen::new(device, size);
    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("hipparchia-offscreen-encoder"),
    });
    renderer.render(
        device,
        queue,
        &mut encoder,
        &offscreen.view,
        size,
        clear,
        fills,
        strokes,
        images,
        image_assets,
    );
    offscreen.encode_copy(&mut encoder);
    queue.submit([encoder.finish()]);
    offscreen.map_readback_async(device).await
}
