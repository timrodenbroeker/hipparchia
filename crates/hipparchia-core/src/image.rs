//! Image drawing on the [`Context`]: `image`/`image_size` (Processing-style)
//! record a textured quad per call. The file is decoded once (via the `image`
//! crate), converted to **black & white** (luma quantized to the 128 gray
//! levels, alpha preserved), uploaded as a wgpu texture and cached by path;
//! the actual texture upload happens lazily in [`Context::take_commands`]
//! because the GPU device only exists once the runner has started. Images
//! render between fills and strokes, transformed by the current matrix like
//! any other shape.

use std::path::Path;
#[cfg(not(target_arch = "wasm32"))]
use std::path::{Component, PathBuf};

use crate::context::Context;

/// GPU texture resources for a loaded [`Image`], uploaded lazily when a GPU
/// device is attached to [`Context`].
pub struct GpuImage {
    #[allow(dead_code)]
    texture: wgpu::Texture,
    pub view: wgpu::TextureView,
    pub sampler: wgpu::Sampler,
}

/// A loaded image: decoded grayscale-quantized RGBA8 pixels (used by both CPU
/// fallback rendering and lazy GPU upload) plus optional GPU texture resources.
pub struct Image {
    pub width: u32,
    pub height: u32,
    pub rgba: Vec<u8>,
    pub gpu: Option<GpuImage>,
}

/// Convert RGBA8 pixels in place to black & white: Rec. 601 luma quantized to
/// the 128 gray levels, expanded back to a byte exactly like gray level `g`
/// renders (`g / 127`); alpha is preserved.
pub(crate) fn quantize_rgba_to_gray(rgba: &mut [u8]) {
    for p in rgba.as_chunks_mut::<4>().0 {
        let luma = 0.299 * p[0] as f32 + 0.587 * p[1] as f32 + 0.114 * p[2] as f32;
        let level = ((luma * 127.0 / 255.0).round() as u32).min(127);
        let v = ((level * 255 + 63) / 127) as u8;
        p[0] = v;
        p[1] = v;
        p[2] = v;
    }
}

pub(crate) fn image_sampler_descriptor() -> wgpu::SamplerDescriptor<'static> {
    wgpu::SamplerDescriptor {
        label: Some("hipparchia-image-sampler"),
        address_mode_u: wgpu::AddressMode::ClampToEdge,
        address_mode_v: wgpu::AddressMode::ClampToEdge,
        address_mode_w: wgpu::AddressMode::ClampToEdge,
        mag_filter: wgpu::FilterMode::Nearest,
        min_filter: wgpu::FilterMode::Nearest,
        mipmap_filter: wgpu::FilterMode::Nearest,
        ..Default::default()
    }
}

fn upload_gpu_image(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    w: u32,
    h: u32,
    rgba: &[u8],
) -> GpuImage {
    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("hipparchia-image"),
        size: wgpu::Extent3d {
            width: w,
            height: h,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8Unorm,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    queue.write_texture(
        wgpu::TexelCopyTextureInfo {
            texture: &texture,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        rgba,
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(w * 4),
            rows_per_image: Some(h),
        },
        wgpu::Extent3d {
            width: w,
            height: h,
            depth_or_array_layers: 1,
        },
    );
    let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
    let sampler = device.create_sampler(&image_sampler_descriptor());
    GpuImage {
        texture,
        view,
        sampler,
    }
}

/// One recorded image draw: source path + the four canvas-space corners
/// (already transformed by the current matrix at record time) + encoded
/// per-pixel dither tag.
pub(crate) struct ImageDraw {
    pub path: String,
    pub corners: [[f32; 2]; 4],
    pub dither_tag: u8,
}

/// A draw with its path resolved to a cached [`Image`] index — what the
/// renderer consumes.
pub struct ResolvedImageDraw {
    pub image: usize,
    pub corners: [[f32; 2]; 4],
    pub dither_tag: u8,
}

impl Context {
    /// Resolve `path` against `assets_dir` when sandboxed, or return it as-is
    /// when running natively (`assets_dir` is `None`).
    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) fn resolve_image_path(&self, path: &str) -> Option<PathBuf> {
        let Some(base) = &self.assets_dir else {
            return Some(PathBuf::from(path));
        };
        let req = Path::new(path);
        if req.is_absolute() {
            eprintln!("image: rejecting absolute path outside assets_dir: {path}");
            return None;
        }
        for comp in req.components() {
            if matches!(
                comp,
                Component::ParentDir | Component::RootDir | Component::Prefix(_)
            ) {
                eprintln!("image: rejecting path traversal outside assets_dir: {path}");
                return None;
            }
        }
        let direct = base.join(req);
        if direct.is_file() {
            return Some(direct);
        }
        if let Some(file_name) = req.file_name() {
            let fallback = base.join(file_name);
            if fallback.is_file() {
                return Some(fallback);
            }
        }
        Some(direct)
    }

    /// Draw the image file at `path` with its top-left corner at `(x, y)` in
    /// canvas coordinates, at its natural pixel size — Processing's
    /// `image(img, x, y)`. The file is decoded and cached on first use;
    /// missing/unreadable files print a warning and draw nothing. The current
    /// transform (translate/rotate/scale) applies, like for shapes.
    pub fn image(&mut self, path: &str, x: f32, y: f32) {
        let (w, h) = match self.image_dimensions(path) {
            Some(d) => d,
            None => return,
        };
        self.image_size(path, x, y, w as f32, h as f32);
    }

    /// Like [`Context::image`], but scaled to `w` x `h` canvas pixels —
    /// Processing's `image(img, x, y, w, h)`.
    pub fn image_size(&mut self, path: &str, x: f32, y: f32, w: f32, h: f32) {
        let corners = {
            let p = |x: f32, y: f32| {
                let (tx, ty) = self.transform_point(x, y);
                [tx, ty]
            };
            [p(x, y), p(x + w, y), p(x + w, y + h), p(x, y + h)]
        };
        let dither_tag = self.active_dither_tag();
        self.image_draws.push(ImageDraw {
            path: path.to_string(),
            corners,
            dither_tag,
        });
    }

    /// Pixel dimensions of an image file, cached per path. `None` (with a
    /// warning) if the file is missing or not a decodable image.
    fn image_dimensions(&mut self, path: &str) -> Option<(u32, u32)> {
        if let Some(d) = self.image_dims.get(path) {
            return *d;
        }
        #[cfg(target_arch = "wasm32")]
        {
            if let Some(name) = Path::new(path).file_name().and_then(|n| n.to_str()) {
                if let Some(&d) = self.image_dims.get(name) {
                    return d;
                }
            }
            eprintln!("image: {path} was not registered in memory");
            None
        }
        #[cfg(not(target_arch = "wasm32"))]
        {
            let d = match self.resolve_image_path(path) {
                Some(resolved) => match image::image_dimensions(&resolved) {
                    Ok(d) => Some(d),
                    Err(e) => {
                        eprintln!("image: cannot read {path}: {e}");
                        None
                    }
                },
                None => None,
            };
            self.image_dims.insert(path.to_string(), d);
            d
        }
    }

    /// Register an image from encoded bytes (PNG, JPEG, GIF, WebP, ...) under
    /// `path` so subsequent `image(path, ...)` / `image_size(path, ...)` calls
    /// resolve in memory without touching the filesystem (required in browser/wasm).
    /// Returns the decoded `(width, height)` in pixels.
    pub fn register_image_bytes(&mut self, path: &str, bytes: &[u8]) -> Result<(u32, u32), String> {
        let mut rgba = image::load_from_memory(bytes)
            .map_err(|e| format!("cannot decode image {path}: {e}"))?
            .to_rgba8();
        let (w, h) = (rgba.width(), rgba.height());
        quantize_rgba_to_gray(rgba.as_mut());
        let raw = rgba.into_raw();
        let gpu = self
            .gpu
            .as_ref()
            .map(|(device, queue)| upload_gpu_image(device, queue, w, h, &raw));
        let entry = Image {
            width: w,
            height: h,
            rgba: raw,
            gpu,
        };
        if let Some(&idx) = self.image_paths.get(path) {
            self.images[idx] = entry;
        } else {
            let idx = self.images.len();
            self.images.push(entry);
            self.image_paths.insert(path.to_string(), idx);
        }
        self.image_dims.insert(path.to_string(), Some((w, h)));
        Ok((w, h))
    }

    /// Called by the runners once the GPU device exists.
    pub fn set_gpu(&mut self, device: wgpu::Device, queue: wgpu::Queue) {
        self.gpu = Some((device, queue));
    }

    /// Decode + upload the image at `path` (once per path) and return its
    /// cache index. Called from `take_commands` when rendering.
    pub(crate) fn ensure_image(&mut self, path: &str) -> Option<usize> {
        if let Some(&i) = self.image_paths.get(path) {
            if self.images[i].gpu.is_none() {
                if let Some((device, queue)) = &self.gpu {
                    let img = &mut self.images[i];
                    img.gpu = Some(upload_gpu_image(
                        device, queue, img.width, img.height, &img.rgba,
                    ));
                }
            }
            return Some(i);
        }
        #[cfg(target_arch = "wasm32")]
        {
            if let Some(name) = Path::new(path).file_name().and_then(|n| n.to_str()) {
                if let Some(&i) = self.image_paths.get(name) {
                    if self.images[i].gpu.is_none() {
                        if let Some((device, queue)) = &self.gpu {
                            let img = &mut self.images[i];
                            img.gpu = Some(upload_gpu_image(
                                device, queue, img.width, img.height, &img.rgba,
                            ));
                        }
                    }
                    return Some(i);
                }
            }
            eprintln!("image: {path} was not registered in memory on wasm32");
            None
        }
        #[cfg(not(target_arch = "wasm32"))]
        {
            let resolved = self.resolve_image_path(path)?;
            let mut rgba = match image::open(&resolved) {
                Ok(img) => img.to_rgba8(),
                Err(e) => {
                    eprintln!("image: cannot decode {path}: {e}");
                    return None;
                }
            };
            quantize_rgba_to_gray(rgba.as_mut());
            let (w, h) = (rgba.width(), rgba.height());
            let raw = rgba.into_raw();
            let gpu = self
                .gpu
                .as_ref()
                .map(|(device, queue)| upload_gpu_image(device, queue, w, h, &raw));
            let idx = self.images.len();
            self.images.push(Image {
                width: w,
                height: h,
                rgba: raw,
                gpu,
            });
            self.image_paths.insert(path.to_string(), idx);
            Some(idx)
        }
    }

    /// Resolve all recorded image draws to cached images (loading textures on
    /// first use) and hand them to the renderer together with the geometry.
    pub(crate) fn resolve_image_draws(&mut self) -> Vec<ResolvedImageDraw> {
        let draws = std::mem::take(&mut self.image_draws);
        self.resolve_image_draws_vec(draws)
    }

    pub(crate) fn resolve_image_draws_vec(
        &mut self,
        draws: Vec<ImageDraw>,
    ) -> Vec<ResolvedImageDraw> {
        let mut out = Vec::with_capacity(draws.len());
        for d in draws {
            if let Some(i) = self.ensure_image(&d.path) {
                out.push(ResolvedImageDraw {
                    image: i,
                    corners: d.corners,
                    dither_tag: d.dither_tag,
                });
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Write a tiny 4x4 PNG of a known color into a temp dir, return its path.
    fn write_test_png() -> (PathBuf, String) {
        use std::sync::atomic::{AtomicUsize, Ordering};
        static NEXT_ID: AtomicUsize = AtomicUsize::new(0);
        let id = NEXT_ID.fetch_add(1, Ordering::Relaxed);
        let dir =
            std::env::temp_dir().join(format!("hipparchia-img-test-{}-{id}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("test.png");
        let mut buf = image::RgbaImage::new(4, 4);
        for p in buf.pixels_mut() {
            *p = image::Rgba([10, 200, 30, 255]);
        }
        buf.save(&path).unwrap();
        (dir, path.to_str().unwrap().to_string())
    }

    #[test]
    fn image_records_natural_size_and_caches_dimensions() {
        let (_dir, path) = write_test_png();
        let mut h = Context::new(128, 128);
        h.image(&path, 10.0, 20.0);
        assert_eq!(h.image_dims.get(&path), Some(&Some((4, 4))));
        assert_eq!(h.image_draws.len(), 1);
        let d = &h.image_draws[0];
        assert_eq!(d.corners[0], [10.0, 20.0]);
        assert_eq!(d.corners[2], [14.0, 24.0]); // natural size 4x4
    }

    #[test]
    fn image_size_scales_and_applies_transform() {
        let (_dir, path) = write_test_png();
        let mut h = Context::new(128, 128);
        h.translate(5.0, 5.0);
        h.image_size(&path, 0.0, 0.0, 8.0, 16.0);
        let d = &h.image_draws[0];
        assert_eq!(d.corners[0], [5.0, 5.0]);
        assert_eq!(d.corners[2], [13.0, 21.0]); // 8x16 + translate
    }

    #[test]
    fn missing_image_warns_and_records_nothing() {
        let mut h = Context::new(128, 128);
        h.image("/nonexistent/nope.png", 0.0, 0.0);
        assert!(h.image_draws.is_empty());
        assert_eq!(h.image_dims.get("/nonexistent/nope.png"), Some(&None));
    }

    #[test]
    fn resolve_loads_texture_once_device_is_set() {
        let (_dir, path) = write_test_png();
        crate::renderer::with_test_device(|device, queue| {
            let mut h = Context::new(128, 128);
            h.image(&path, 0.0, 0.0);
            h.image(&path, 32.0, 32.0); // same path twice
            h.set_gpu(device.clone(), queue.clone());
            let draws = h.resolve_image_draws();
            assert_eq!(draws.len(), 2);
            assert_eq!(draws[0].image, draws[1].image); // cached, same index
            assert_eq!(h.images.len(), 1);
            assert_eq!((h.images[0].width, h.images[0].height), (4, 4));
            assert!(h.image_draws.is_empty());
        });
    }

    #[test]
    fn assets_dir_resolves_relative_and_blocks_traversal() {
        let (dir, _path) = write_test_png();
        let mut h = Context::new(128, 128);
        h.set_assets_dir(&dir);
        h.image("test.png", 0.0, 0.0);
        assert_eq!(h.image_draws.len(), 1);
        h.image("../escape.png", 0.0, 0.0);
        assert_eq!(h.image_draws.len(), 1); // blocked
        h.image("/etc/passwd", 0.0, 0.0);
        assert_eq!(h.image_draws.len(), 1); // blocked
    }

    #[test]
    fn image_sampler_uses_nearest_filtering() {
        let desc = image_sampler_descriptor();
        assert_eq!(desc.mag_filter, wgpu::FilterMode::Nearest);
        assert_eq!(desc.min_filter, wgpu::FilterMode::Nearest);
        assert_eq!(desc.mipmap_filter, wgpu::FilterMode::Nearest);
    }
}
