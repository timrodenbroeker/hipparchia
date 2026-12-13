//! Host-owned 2D GPU textures ([`Texture`]) carrying both Hipparchia's
//! 128-level greyscale value and per-pixel highlight flag (plus alpha for
//! loaded images).
//!
//! Textures are owned lazily by [`Context`] (like [`Buffer`](crate::Buffer)) so
//! they are automatically freed on sketch reset/loop/recompile and completely
//! isolated during GIF export.

use crate::api::with_current_ctx;
use crate::buffer::{BufferStageVisibility, ShaderBufferSlot};
use crate::context::{Context, PendingRenderStep};
use crate::shader::{ShaderError, ShaderKind, ShaderLimitKind, BUILTIN_HELPER_NAMES};

/// Maximum width or height (in pixels) of a single [`Texture`].
pub const MAX_TEXTURE_DIM: u32 = 512;

/// Maximum number of [`Texture`]s allocated on one [`Context`].
pub const MAX_TEXTURES_PER_CONTEXT: usize = 16;

/// Maximum number of [`Texture`]s bound to a single shader.
pub const MAX_TEXTURES_PER_SHADER: usize = 4;

/// Reserved identifiers that cannot be used as texture binding names.
const RESERVED_TEXTURE_NAMES: &[&str] = &[
    "u", "Vertex", "Varyings", "vertex", "fragment", "main", "shade",
];

/// Handle to a host-owned 2D GPU texture carrying 128-level grey values,
/// highlight flags, and alpha.
///
/// Created from an image with [`Texture::from_image`], as a blank canvas for
/// compute passes with [`Texture::new`], or from the current canvas with
/// [`canvas_to_texture`](crate::canvas_to_texture) /
/// [`canvas_to_texture_new`](crate::canvas_to_texture_new).
///
/// Default sampling is nearest-neighbor + clamp-to-edge (preserving crisp pixel
/// edges). Chain [`.linear()`](Texture::linear) and/or
/// [`.repeat()`](Texture::repeat) to change sampling options.
///
/// Pass to any shader (`PixelShader`, `RenderShader`, `ComputeShader`) via
/// `.uniform(name, &texture)` (read-only), or bind read-write on a
/// `ComputeShader` with `.texture(name, &texture)`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Texture {
    pub(crate) id: u32,
    pub(crate) width: u32,
    pub(crate) height: u32,
    pub(crate) linear: bool,
    pub(crate) repeat: bool,
}

impl Texture {
    /// Allocate a blank opaque-black GPU texture of `width` × `height` pixels
    /// (up to `512 × 512`).
    ///
    /// Must be called inside `Sketch::setup` or `Sketch::draw`. Logs once and
    /// returns an empty texture if either dimension is `0`, exceeds `512`, or
    /// the sketch has already allocated `16` textures.
    pub fn new(width: u32, height: u32) -> Self {
        with_current_ctx(|ctx| ctx.texture_new(width, height))
    }

    /// Create a GPU texture from an image file (PNG, JPEG, GIF, WebP, BMP),
    /// converted to Hipparchia's 128-level greyscale with alpha preserved.
    ///
    /// Must be called inside `Sketch::setup` or `Sketch::draw`. Logs once and
    /// returns an empty texture if the image cannot be loaded, exceeds
    /// `512 × 512`, or the sketch has already allocated `16` textures.
    pub fn from_image(path: &str) -> Self {
        with_current_ctx(|ctx| ctx.texture_from_image(path))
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

    pub(crate) fn id(&self) -> u32 {
        self.id
    }

    pub(crate) fn is_linear(&self) -> bool {
        self.linear
    }

    pub(crate) fn is_repeat(&self) -> bool {
        self.repeat
    }

    pub(crate) fn from_parts(id: u32, width: u32, height: u32, linear: bool, repeat: bool) -> Self {
        Self {
            id,
            width,
            height,
            linear,
            repeat,
        }
    }

    /// Pack into 16 little-endian bytes for the wasm uniform byte ABI.
    pub(crate) fn to_abi_bytes(self) -> [u8; 16] {
        let mut out = [0u8; 16];
        let flags: u32 = u32::from(self.linear) | (u32::from(self.repeat) << 1);
        out[0..4].copy_from_slice(&self.id.to_le_bytes());
        out[4..8].copy_from_slice(&self.width.to_le_bytes());
        out[8..12].copy_from_slice(&self.height.to_le_bytes());
        out[12..16].copy_from_slice(&flags.to_le_bytes());
        out
    }

    /// Decode from 16 little-endian bytes from the wasm uniform byte ABI.
    pub(crate) fn from_abi_bytes(bytes: &[u8]) -> Option<Self> {
        if bytes.len() != 16 {
            return None;
        }
        let id = u32::from_le_bytes(bytes[0..4].try_into().ok()?);
        let width = u32::from_le_bytes(bytes[4..8].try_into().ok()?);
        let height = u32::from_le_bytes(bytes[8..12].try_into().ok()?);
        let flags = u32::from_le_bytes(bytes[12..16].try_into().ok()?);
        Some(Self {
            id,
            width,
            height,
            linear: (flags & 1) != 0,
            repeat: (flags & 2) != 0,
        })
    }
}

/// Lazily allocated GPU resources for a [`HostTexture`].
pub struct GpuTexture {
    pub texture: wgpu::Texture,
    pub view: wgpu::TextureView,
}

/// Host-side 2D texture owned by [`Context`] and lazily materialized on the GPU.
///
/// Pixel layout (`Rgba8Unorm`):
/// - `R`: 128-level grey value (`0.0..=1.0`)
/// - `G`: highlight flag (`1.0` = highlighted, `0.0` = normal gray)
/// - `B`: `0.0` (reserved)
/// - `A`: alpha (`1.0` for canvas snapshots and compute writes; PNG alpha for images)
pub struct HostTexture {
    pub width: u32,
    pub height: u32,
    /// Optional initial RGBA8 texels (`[gray, hl, 0, alpha]`) to upload on first
    /// GPU materialization. When `None`, initializes to opaque black `[0, 0, 0, 255]`.
    pub pending_rgba: Option<Vec<u8>>,
    /// Lazily allocated GPU texture (`TEXTURE_BINDING | STORAGE_BINDING | RENDER_ATTACHMENT | COPY_SRC | COPY_DST`).
    pub gpu: Option<GpuTexture>,
}

/// One resolved texture binding handed to the renderer in a shader/compute step.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct TextureBinding {
    /// 0-based index into `Context::host_textures`.
    pub texture_idx: usize,
    /// Whether to sample with linear filtering (false = nearest).
    pub linear: bool,
    /// Whether to wrap UVs with repeat (false = clamp to edge).
    pub repeat: bool,
    /// `true` for read-write compute texture (exposes `<name>_out` storage binding).
    pub writable: bool,
    /// Derived shader stage visibility.
    pub visibility: BufferStageVisibility,
}

/// Texture binding declaration stored on `PixelShader`, `RenderShader`, and `ComputeShader`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct ShaderTextureSlot {
    pub name: String,
    pub texture_id: u32,
    pub linear: bool,
    pub repeat: bool,
    pub writable: bool,
}

/// Validate a texture slot list against naming, collision, capacity, and aliasing rules.
pub(crate) fn validate_texture_slots(
    slots: &[ShaderTextureSlot],
    buffer_slots: &[ShaderBufferSlot],
    kind: ShaderKind,
) -> Result<(), ShaderError> {
    if slots.len() > MAX_TEXTURES_PER_SHADER {
        return Err(ShaderError {
            kind,
            message: format!(
                "too many textures bound ({}, maximum is {MAX_TEXTURES_PER_SHADER})",
                slots.len()
            ),
            line: None,
            column: None,
            snippet: None,
        });
    }
    let mut generated_names: Vec<String> = Vec::with_capacity(slots.len() * 3);
    for (i, slot) in slots.iter().enumerate() {
        validate_texture_name(&slot.name, kind)?;
        if slots[..i].iter().any(|prev| prev.name == slot.name) {
            return Err(ShaderError {
                kind,
                message: format!(
                    "duplicate texture binding name '{}' on the same shader",
                    slot.name
                ),
                line: None,
                column: None,
                snippet: None,
            });
        }
        let sampler_name = format!("{}_sampler", slot.name);
        let out_name = slot.writable.then(|| format!("{}_out", slot.name));
        let write_fn_name = slot.writable.then(|| format!("write_{}", slot.name));

        let candidates: Vec<&str> = std::iter::once(slot.name.as_str())
            .chain(std::iter::once(sampler_name.as_str()))
            .chain(out_name.as_deref())
            .chain(write_fn_name.as_deref())
            .collect();

        for &cand in &candidates {
            if buffer_slots.iter().any(|b| b.name == cand) {
                return Err(ShaderError {
                    kind,
                    message: format!(
                        "texture binding '{}' collides with buffer binding '{}'",
                        slot.name, cand
                    ),
                    line: None,
                    column: None,
                    snippet: None,
                });
            }
            if generated_names.iter().any(|prev| prev == cand) {
                return Err(ShaderError {
                    kind,
                    message: format!(
                        "texture binding '{}' collides with generated binding '{}'",
                        slot.name, cand
                    ),
                    line: None,
                    column: None,
                    snippet: None,
                });
            }
        }
        for &cand in &candidates {
            generated_names.push(cand.to_string());
        }
    }
    if kind == ShaderKind::Compute {
        check_compute_texture_aliasing(slots)?;
    }
    Ok(())
}

/// Verify that no non-empty GPU texture is bound twice when either binding is
/// writable on the same [`ComputeShader`](crate::ComputeShader).
pub(crate) fn check_compute_texture_aliasing(
    slots: &[ShaderTextureSlot],
) -> Result<(), ShaderError> {
    for (i, a) in slots.iter().enumerate() {
        if a.texture_id == 0 {
            continue;
        }
        for b in &slots[i + 1..] {
            if b.texture_id == a.texture_id && (a.writable || b.writable) {
                return Err(ShaderError {
                    kind: ShaderKind::Compute,
                    message: format!(
                        "texture bound to '{}' and '{}' cannot be bound twice when writable (use separate textures or bind read-only)",
                        a.name, b.name
                    ),
                    line: None,
                    column: None,
                    snippet: None,
                });
            }
        }
    }
    Ok(())
}

/// Validate one texture binding identifier.
pub(crate) fn validate_texture_name(name: &str, kind: ShaderKind) -> Result<(), ShaderError> {
    if name.is_empty() {
        return Err(ShaderError {
            kind,
            message: "texture name cannot be empty".to_string(),
            line: None,
            column: None,
            snippet: None,
        });
    }
    let mut chars = name.chars();
    let first = chars.next().unwrap();
    let valid_first = first.is_ascii_alphabetic() || first == '_';
    let valid_rest = chars.all(|c| c.is_ascii_alphanumeric() || c == '_');
    if !valid_first || !valid_rest || name == "_" {
        return Err(ShaderError {
            kind,
            message: format!("texture name '{name}' is not a valid WGSL identifier"),
            line: None,
            column: None,
            snippet: None,
        });
    }
    if name.starts_with("_hp_") {
        return Err(ShaderError {
            kind,
            message: format!("texture name '{name}' uses reserved internal prefix '_hp_'"),
            line: None,
            column: None,
            snippet: None,
        });
    }
    if RESERVED_TEXTURE_NAMES.contains(&name) {
        return Err(ShaderError {
            kind,
            message: format!("texture name '{name}' collides with reserved identifier '{name}'"),
            line: None,
            column: None,
            snippet: None,
        });
    }
    if BUILTIN_HELPER_NAMES.contains(&name) {
        return Err(ShaderError {
            kind,
            message: format!("texture name '{name}' collides with built-in WGSL helper '{name}'"),
            line: None,
            column: None,
            snippet: None,
        });
    }
    Ok(())
}

fn upload_gpu_texture(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    width: u32,
    height: u32,
    rgba: &[u8],
) -> GpuTexture {
    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("hipparchia-user-texture"),
        size: wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8Unorm,
        usage: wgpu::TextureUsages::TEXTURE_BINDING
            | wgpu::TextureUsages::STORAGE_BINDING
            | wgpu::TextureUsages::RENDER_ATTACHMENT
            | wgpu::TextureUsages::COPY_SRC
            | wgpu::TextureUsages::COPY_DST,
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
            bytes_per_row: Some(width * 4),
            rows_per_image: Some(height),
        },
        wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
    );
    let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
    GpuTexture { texture, view }
}

impl Context {
    pub(crate) fn report_texture_limit_once(
        &mut self,
        kind: ShaderLimitKind,
        texture_id: u32,
        msg: String,
    ) {
        if self.reported_texture_errors.insert((kind, texture_id)) {
            self.report_diagnostic(msg);
        }
    }

    /// Host-owned 2D textures allocated on this context.
    pub fn textures(&self) -> &[HostTexture] {
        &self.host_textures
    }

    /// Query `(width, height)` for a 1-based host texture ID (`(0, 0)` if invalid).
    pub fn texture_dims(&self, id: u32) -> (u32, u32) {
        let Some(ht) = id
            .checked_sub(1)
            .and_then(|idx| self.host_textures.get(idx as usize))
        else {
            return (0, 0);
        };
        (ht.width, ht.height)
    }

    /// Effective canvas dimensions (including a pending `size()` requested in `setup()`).
    pub(crate) fn effective_canvas_size(&self) -> (u32, u32) {
        self.pending_size.unwrap_or(self.canvas)
    }

    fn allocate_host_texture(
        &mut self,
        width: u32,
        height: u32,
        pending_rgba: Option<Vec<u8>>,
    ) -> Texture {
        if width == 0 || height == 0 {
            self.report_texture_limit_once(
                ShaderLimitKind::TextureSize,
                0,
                "texture limit: texture width and height must be at least 1; returning empty texture"
                    .to_string(),
            );
            return Texture::default();
        }
        if width > MAX_TEXTURE_DIM || height > MAX_TEXTURE_DIM {
            self.report_texture_limit_once(
                ShaderLimitKind::TextureSize,
                0,
                format!(
                    "texture limit exceeded: requested {width}x{height} exceeds maximum {MAX_TEXTURE_DIM}x{MAX_TEXTURE_DIM}; returning empty texture"
                ),
            );
            return Texture::default();
        }
        if self.host_textures.len() >= MAX_TEXTURES_PER_CONTEXT {
            self.report_texture_limit_once(
                ShaderLimitKind::TextureCount,
                0,
                format!(
                    "texture limit exceeded: maximum {MAX_TEXTURES_PER_CONTEXT} textures per sketch; returning empty texture"
                ),
            );
            return Texture::default();
        }
        self.host_textures.push(HostTexture {
            width,
            height,
            pending_rgba,
            gpu: None,
        });
        let id = self.host_textures.len() as u32;
        Texture::from_parts(id, width, height, false, false)
    }

    /// Allocate a blank opaque-black GPU texture of `width` × `height` pixels.
    pub fn texture_new(&mut self, width: u32, height: u32) -> Texture {
        self.allocate_host_texture(width, height, None)
    }

    /// Create a GPU texture from an image file (or registered in-memory image).
    pub fn texture_from_image(&mut self, path: &str) -> Texture {
        let Some(img_idx) = self.ensure_image(path) else {
            return Texture::default();
        };
        let (w, h, packed) = {
            let img = &self.images[img_idx];
            if img.width == 0
                || img.height == 0
                || img.width > MAX_TEXTURE_DIM
                || img.height > MAX_TEXTURE_DIM
            {
                let (iw, ih) = (img.width, img.height);
                self.report_texture_limit_once(
                    ShaderLimitKind::TextureSize,
                    0,
                    format!(
                        "texture limit exceeded: image '{path}' is {iw}x{ih}, maximum is {MAX_TEXTURE_DIM}x{MAX_TEXTURE_DIM}; returning empty texture"
                    ),
                );
                return Texture::default();
            }
            // Pack quantized grey (R) + highlight=0 (G) + reserved=0 (B) + alpha (A)
            let mut packed = vec![0u8; img.rgba.len()];
            for (src, dst) in img
                .rgba
                .as_chunks::<4>()
                .0
                .iter()
                .zip(packed.as_chunks_mut::<4>().0.iter_mut())
            {
                dst[0] = src[0];
                dst[1] = 0;
                dst[2] = 0;
                dst[3] = src[3];
            }
            (img.width, img.height, packed)
        };
        self.allocate_host_texture(w, h, Some(packed))
    }

    /// Copy the current canvas (128-level grey + highlight layer) in call order
    /// into ONE reusable internal texture and return its handle.
    pub fn canvas_to_texture(&mut self) -> Texture {
        let (w, h) = self.effective_canvas_size();
        let id = if let Some(existing_id) = self.canvas_snapshot_texture_id {
            let idx = (existing_id - 1) as usize;
            if let Some(ht) = self.host_textures.get_mut(idx) {
                if ht.width != w || ht.height != h {
                    ht.width = w;
                    ht.height = h;
                    ht.pending_rgba = None;
                    ht.gpu = None;
                }
            }
            existing_id
        } else {
            let tex = self.allocate_host_texture(w, h, None);
            if tex.is_empty() {
                return tex;
            }
            self.canvas_snapshot_texture_id = Some(tex.id);
            tex.id
        };

        let idx = (id - 1) as usize;
        let has_drawn = self.frame_count > 0
            || !self.fills.is_empty()
            || !self.strokes.is_empty()
            || !self.image_draws.is_empty()
            || !self.render_steps.is_empty();
        if has_drawn {
            self.flush_geometry_step();
            self.render_steps
                .push(PendingRenderStep::CanvasToTexture { texture_idx: idx });
        }
        Texture::from_parts(id, w, h, false, false)
    }

    /// Copy the current canvas (128-level grey + highlight layer) in call order
    /// into a freshly allocated [`Texture`].
    pub fn canvas_to_texture_new(&mut self) -> Texture {
        let (w, h) = self.effective_canvas_size();
        let tex = self.allocate_host_texture(w, h, None);
        if tex.is_empty() {
            return tex;
        }
        let idx = (tex.id - 1) as usize;
        let has_drawn = self.frame_count > 0
            || !self.fills.is_empty()
            || !self.strokes.is_empty()
            || !self.image_draws.is_empty()
            || !self.render_steps.is_empty();
        if has_drawn {
            self.flush_geometry_step();
            self.render_steps
                .push(PendingRenderStep::CanvasToTexture { texture_idx: idx });
        }
        tex
    }

    /// Copy `texture` onto the canvas in exact draw order, restoring both
    /// 128-level grey values and the highlight layer.
    pub fn texture_to_canvas(&mut self, texture: &Texture) {
        if texture.is_empty() {
            return;
        }
        let Some(idx) = texture.id.checked_sub(1).map(|i| i as usize) else {
            return;
        };
        if idx >= self.host_textures.len() {
            self.report_texture_limit_once(
                ShaderLimitKind::TextureUnbound,
                texture.id,
                "texture_to_canvas skipped: Texture does not exist on this context".to_string(),
            );
            return;
        }
        let dither_tag = self.active_dither_tag();
        self.flush_geometry_step();
        self.render_steps.push(PendingRenderStep::TextureToCanvas {
            texture_idx: idx,
            linear: texture.linear,
            repeat: texture.repeat,
            dither_tag,
        });
    }

    /// Host-side helper for wasm guests (`hp_texture_to_canvas`).
    pub fn texture_to_canvas_id(&mut self, id: u32, linear: bool, repeat: bool) {
        let (w, h) = self.texture_dims(id);
        let tex = Texture::from_parts(id, w, h, linear, repeat);
        self.texture_to_canvas(&tex);
    }

    /// Clear the 3D depth buffer mid-frame (for clip-space [`RenderShader`](crate::RenderShader)s).
    pub fn clear_depth(&mut self) {
        self.flush_geometry_step();
        self.render_steps.push(PendingRenderStep::ClearDepth);
    }

    /// Lazily allocate `wgpu::Texture` instances for all `HostTexture`s once a
    /// GPU device has been installed on this context.
    pub(crate) fn materialize_textures(&mut self) {
        let Some((device, queue)) = &self.gpu else {
            return;
        };
        for ht in &mut self.host_textures {
            if ht.gpu.is_some() || ht.width == 0 || ht.height == 0 {
                continue;
            }
            let init_rgba = ht.pending_rgba.take().unwrap_or_else(|| {
                let px_count = (ht.width as usize) * (ht.height as usize);
                let mut blank = vec![0u8; px_count * 4];
                for p in blank.as_chunks_mut::<4>().0 {
                    p[3] = 255; // opaque black (gray=0, hl=0, b=0, a=1)
                }
                blank
            });
            ht.gpu = Some(upload_gpu_texture(
                device, queue, ht.width, ht.height, &init_rgba,
            ));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::api::with_context;
    use crate::buffer::{Buffer, BufferStageVisibility};
    use crate::color::HighlightColor;
    use crate::dither::DitherAlgorithm;
    use crate::renderer::{
        render_frame_to_rgba, render_frame_to_rgba_cpu, with_test_device, RenderStep, Renderer,
    };
    use crate::shader::{
        ComputeShader, PixelShader, RenderShader, MAX_DRAW_INSTANCES, MAX_DRAW_VERTICES,
    };
    use crate::values::{Float, Matrix4};

    #[test]
    fn render_shader_detects_clip_space_vs_canvas_pixel_mode() {
        let pixel_shader = RenderShader::new(
            r#"
            fn vertex(index: u32, instance: u32) -> Vertex {
                return Vertex(vec2f(10.0, 20.0));
            }
            fn fragment() -> vec4f {
                return vec4f(1.0);
            }
            "#,
        );
        assert!(pixel_shader.is_valid(), "{:?}", pixel_shader.error());
        assert!(!pixel_shader.is_clip_space());

        let clip_no_varyings = RenderShader::new(
            r#"
            fn vertex(index: u32, instance: u32) -> Vertex {
                return Vertex(vec4f(0.0, 0.0, 0.5, 1.0));
            }
            fn fragment() -> vec4f {
                return vec4f(1.0);
            }
            "#,
        );
        assert!(
            clip_no_varyings.is_valid(),
            "{:?}",
            clip_no_varyings.error()
        );
        assert!(clip_no_varyings.is_clip_space());

        let clip_with_varyings = RenderShader::new(
            r#"
            struct Varyings {
                shade: f32,
                face_id: u32,
            }
            fn vertex(index: u32, instance: u32) -> Vertex {
                let p = u.mvp * vec4f(0.0, 0.0, 0.0, 1.0);
                return Vertex(p, Varyings(0.75, index));
            }
            fn fragment(v: Varyings) -> vec4f {
                return vec4f(vec3f(v.shade), 1.0);
            }
            "#,
        )
        .uniform("mvp", Matrix4::identity());
        assert!(
            clip_with_varyings.is_valid(),
            "{:?}",
            clip_with_varyings.error()
        );
        assert!(clip_with_varyings.is_clip_space());

        // Broken 3D shader with an error after Vertex(vec4f, ...) must report the real user line.
        let broken_clip = RenderShader::new(
            "fn vertex(index: u32, instance: u32) -> Vertex {\n    return Vertex(vec4f(0.0, 0.0, 0.5, 1.0));\n}\nfn fragment() -> vec4f {\n    return missing_symbol;\n}\n",
        );
        let err = broken_clip.error().expect("broken clip shader must error");
        assert_eq!(err.line, Some(5), "expected error on line 5, got: {err}");
    }

    #[test]
    fn texture_bindings_validate_across_all_three_shader_stages_and_enforce_rules() {
        let mut ctx = Context::new(32, 32);
        let (t1, t2, t3, t4, t5, buf) = with_context(&mut ctx, || {
            (
                Texture::new(16, 16),
                Texture::new(16, 16).linear(),
                Texture::new(16, 16).repeat(),
                Texture::new(16, 16).linear().repeat(),
                Texture::new(16, 16),
                Buffer::new::<Float>(8),
            )
        });

        // PixelShader reading a bound texture with all helpers
        let ps = PixelShader::new(
            r#"
            fn shade(uv: vec2f, color: vec4f) -> vec4f {
                let s = tex_sample(prev, prev_sampler, uv);
                let l = tex_load(prev, vec2u(0u, 0u));
                let sz = tex_size(prev);
                let g = select(tex_gray(s), tex_gray(l), tex_is_highlight(s));
                let a = tex_alpha(s) * clamp(sz.x, 0.0, 1.0);
                return vec4f(vec3f(g), a);
            }
            "#,
        )
        .uniform("prev", &t1);
        assert!(ps.is_valid(), "{:?}", ps.error());

        // RenderShader derives per-stage texture visibility automatically
        let rs = RenderShader::new(
            r#"
            struct Varyings { uv: vec2f }
            fn vertex(index: u32, instance: u32) -> Vertex {
                let h = tex_gray(tex_load(vtex, vec2u(index, 0u)));
                return Vertex(vec2f(h * 10.0, 8.0), Varyings(vec2f(0.5, 0.5)));
            }
            fn fragment(v: Varyings) -> vec4f {
                let p = tex_sample(ftex, ftex_sampler, v.uv);
                return vec4f(vec3f(tex_gray(p)), tex_alpha(p));
            }
            "#,
        )
        .uniform("vtex", &t1)
        .uniform("ftex", &t2);
        assert!(rs.is_valid(), "{:?}", rs.error());
        assert_eq!(
            rs.texture_visibility("vtex"),
            Some(BufferStageVisibility::VERTEX)
        );
        assert_eq!(
            rs.texture_visibility("ftex"),
            Some(BufferStageVisibility::FRAGMENT)
        );

        // ComputeShader with read-write + read-only textures
        let cs = ComputeShader::new(
            r#"
            fn main(id: vec3u) {
                let a = tex_load(src, id.xy);
                let b = tex_load(dst, id.xy);
                let g = max(tex_gray(a), tex_gray(b) * 0.5);
                write_dst(id.xy, g, tex_is_highlight(a));
            }
            "#,
        )
        .texture_read("src", &t1)
        .texture("dst", &t2);
        assert!(cs.is_valid(), "{:?}", cs.error());

        // Writable aliasing on ComputeShader is rejected
        let aliased = ComputeShader::new("fn main(id: vec3u) {}")
            .texture_read("a", &t1)
            .texture("b", &t1);
        assert!(!aliased.is_valid());
        assert!(
            aliased
                .error()
                .unwrap()
                .message
                .contains("cannot be bound twice"),
            "got: {:?}",
            aliased.error()
        );

        // Max 4 textures per shader enforced on PixelShader, RenderShader, ComputeShader
        let too_many_ps =
            PixelShader::new("fn shade(uv: vec2f, color: vec4f) -> vec4f { return color; }")
                .uniform("a", &t1)
                .uniform("b", &t2)
                .uniform("c", &t3)
                .uniform("d", &t4)
                .uniform("e", &t5);
        assert!(!too_many_ps.is_valid());
        assert!(too_many_ps
            .error()
            .unwrap()
            .message
            .contains("too many textures"));

        let too_many_rs = RenderShader::new(
            "fn vertex(i: u32, inst: u32) -> Vertex { return Vertex(vec2f(0.0, 0.0)); }\nfn fragment() -> vec4f { return vec4f(1.0); }",
        )
        .uniform("a", &t1)
        .uniform("b", &t2)
        .uniform("c", &t3)
        .uniform("d", &t4)
        .uniform("e", &t5);
        assert!(!too_many_rs.is_valid());

        let too_many_cs = ComputeShader::new("fn main(id: vec3u) {}")
            .texture_read("a", &t1)
            .texture_read("b", &t2)
            .texture_read("c", &t3)
            .texture_read("d", &t4)
            .texture_read("e", &t5);
        assert!(!too_many_cs.is_valid());

        // Texture name colliding with buffer name is rejected
        let buf_collision = ComputeShader::new("fn main(id: vec3u) {}")
            .buffer("shared", &buf)
            .texture_read("shared", &t1);
        assert!(!buf_collision.is_valid());
        assert!(buf_collision.error().unwrap().message.contains("collides"));

        // Invalid / reserved / _hp_ texture names rejected
        let bad_hp = PixelShader::new("fn shade(uv: vec2f, c: vec4f) -> vec4f { return c; }")
            .uniform("_hp_bad", &t1);
        assert!(!bad_hp.is_valid());
    }

    #[test]
    fn command_order_and_canvas_to_texture_reuse_vs_new() {
        let mut ctx = Context::new(32, 32);
        ctx.frame_count = 1;
        ctx.enable_log_capture();

        with_context(&mut ctx, || {
            let work = Texture::new(32, 32);
            let cs = ComputeShader::new("fn main(id: vec3u) { write_w(id.xy, 0.5, false); }")
                .texture("w", &work);
            let rs3d = RenderShader::new(
                "fn vertex(i: u32, inst: u32) -> Vertex { return Vertex(vec4f(0.0, 0.0, 0.5, 1.0)); }\nfn fragment() -> vec4f { return vec4f(1.0); }",
            );
            let ps =
                PixelShader::new("fn shade(uv: vec2f, color: vec4f) -> vec4f { return color; }");

            crate::background(10);
            crate::rect(0.0, 0.0, 8.0, 8.0);
            let s1 = crate::canvas_to_texture();
            let s2 = crate::canvas_to_texture();
            assert_eq!(
                s1.id(),
                s2.id(),
                "canvas_to_texture() must reuse one internal texture"
            );
            assert_eq!((s1.width(), s1.height()), (32, 32));

            let s_new = crate::canvas_to_texture_new();
            assert_ne!(
                s_new.id(),
                s1.id(),
                "canvas_to_texture_new() must allocate a fresh texture"
            );

            crate::dispatch_2d(&cs, 32, 32);
            crate::texture_to_canvas(&work);
            crate::draw_triangles(&rs3d, 3);
            crate::clear_depth();
            crate::draw_triangles(&rs3d, 3);
            crate::draw_shader(&ps);
        });

        let frame = ctx.take_frame_commands();
        let kinds: Vec<&str> = frame
            .steps
            .iter()
            .map(|s| match s {
                RenderStep::Clear(_) => "Clear",
                RenderStep::Geometry { .. } => "Geometry",
                RenderStep::Shader(_) => "Shader",
                RenderStep::Render(_) => "Render",
                RenderStep::Compute(_) => "Compute",
                RenderStep::BufferWrite { .. } => "BufferWrite",
                RenderStep::ClearDepth => "ClearDepth",
                RenderStep::CanvasToTexture { .. } => "CanvasToTexture",
                RenderStep::TextureToCanvas { .. } => "TextureToCanvas",
            })
            .collect();
        assert_eq!(
            kinds,
            vec![
                "Geometry",
                "CanvasToTexture",
                "CanvasToTexture",
                "CanvasToTexture",
                "Compute",
                "TextureToCanvas",
                "Render",
                "ClearDepth",
                "Render",
                "Shader",
            ]
        );
        assert!(ctx.take_logs().is_empty());
    }

    #[test]
    fn texture_and_clip_mode_limits_log_once_and_skip() {
        let mut ctx = Context::new(32, 32);
        ctx.frame_count = 1;
        ctx.enable_log_capture();

        with_context(&mut ctx, || {
            // Dimension caps (0 and > 512) log once and return empty
            assert!(Texture::new(0, 16).is_empty());
            assert!(Texture::new(MAX_TEXTURE_DIM + 1, 16).is_empty());
            assert!(Texture::new(16, MAX_TEXTURE_DIM + 1).is_empty());

            // Calling canvas_to_texture() 25 times uses only 1 slot (no leak!)
            let first = crate::canvas_to_texture();
            assert!(!first.is_empty());
            for _ in 0..24 {
                let next = crate::canvas_to_texture();
                assert_eq!(next.id(), first.id());
            }

            // Allocate remaining 15 textures (total 16), then 17th fails and logs once
            for _ in 1..MAX_TEXTURES_PER_CONTEXT {
                assert!(!Texture::new(16, 16).is_empty());
            }
            assert!(Texture::new(16, 16).is_empty());
            assert!(crate::canvas_to_texture_new().is_empty());

            // Clip-mode RenderShader enforces vertex/instance caps identically to 2D mode
            let clip_rs = RenderShader::new(
                "fn vertex(i: u32, inst: u32) -> Vertex { return Vertex(vec4f(0.0, 0.0, 0.5, 1.0)); }\nfn fragment() -> vec4f { return vec4f(1.0); }",
            );
            assert!(clip_rs.is_clip_space());
            crate::draw_triangles(&clip_rs, MAX_DRAW_VERTICES + 1);
            crate::draw_triangles(&clip_rs, MAX_DRAW_VERTICES + 1); // deduplicated
            crate::draw_triangles_instanced(&clip_rs, 3, MAX_DRAW_INSTANCES + 1);
        });

        let logs = ctx.take_logs();
        // Expect 1 size limit log, 1 count limit log, 1 draw vertex cap log, 1 draw instance cap log
        assert_eq!(
            logs.len(),
            4,
            "expected 4 deduplicated limit logs, got: {logs:?}"
        );
    }

    #[test]
    fn cpu_fallback_skips_textures_and_clip_shaders_leaving_2d_canvas_unchanged() {
        let mut ctx = Context::new(16, 16);
        ctx.frame_count = 1;
        ctx.enable_log_capture();

        with_context(&mut ctx, || {
            let tex = Texture::new(16, 16);
            let rs3d = RenderShader::new(
                "fn vertex(i: u32, inst: u32) -> Vertex { return Vertex(vec4f(0.0, 0.0, 0.5, 1.0)); }\nfn fragment() -> vec4f { return vec4f(1.0); }",
            );
            crate::background(0);
            crate::no_stroke();
            crate::fill(127);
            crate::rect(2.0, 2.0, 4.0, 4.0);
            let _snap = crate::canvas_to_texture();
            crate::texture_to_canvas(&tex);
            crate::clear_depth();
            crate::draw_triangles(&rs3d, 3);
        });

        let frame = ctx.take_frame_commands();
        let (rgba, skipped) = render_frame_to_rgba_cpu((16, 16), &frame, ctx.images());
        assert!(
            skipped,
            "CPU fallback must flag skipped_shaders for texture/3D steps"
        );
        let inside = (3 * 16 + 3) * 4;
        assert_eq!(&rgba[inside..inside + 4], &[255, 255, 255, 255]);
        assert_eq!(&rgba[0..4], &[0, 0, 0, 255]);
    }

    #[test]
    fn gpu_clip_space_depth_test_clear_depth_and_2d_overlay() {
        with_test_device(|device, queue| {
            let mut ctx = Context::new(32, 32);
            ctx.set_gpu(device.clone(), queue.clone());
            ctx.frame_count = 1;
            let mut renderer = Renderer::new(device, wgpu::TextureFormat::Rgba8Unorm);

            // Fullscreen clip-space quad at depth u.z with brightness u.lum
            let quad3d = RenderShader::new(
                r#"
                fn vertex(index: u32, instance: u32) -> Vertex {
                    var pts = array<vec2f, 6>(
                        vec2f(-0.8, -0.8), vec2f(0.8, -0.8), vec2f(0.8, 0.8),
                        vec2f(-0.8, -0.8), vec2f(0.8, 0.8), vec2f(-0.8, 0.8),
                    );
                    let p = pts[index];
                    return Vertex(vec4f(p.x, p.y, u.depth_z, 1.0));
                }
                fn fragment() -> vec4f {
                    return vec4f(vec3f(u.lum), 1.0);
                }
                "#,
            )
            .uniform("depth_z", 0.5_f32)
            .uniform("lum", 1.0_f32);
            assert!(quad3d.is_valid(), "{:?}", quad3d.error());
            assert!(quad3d.is_clip_space());

            // Frame 1: draw NEAR white quad (z = 0.2), then FAR dark quad (z = 0.8).
            // Depth test (LessEqual) must keep the NEAR white quad!
            let mut q = quad3d.clone();
            with_context(&mut ctx, || {
                crate::background(0);
                q.set("depth_z", 0.2_f32);
                q.set("lum", 1.0_f32);
                crate::draw_triangles(&q, 6);
                q.set("depth_z", 0.8_f32);
                q.set("lum", 0.25_f32);
                crate::draw_triangles(&q, 6);
                // 2D rect drawn AFTER 3D shader ignores depth and lands on top at (2..6, 2..6)
                crate::no_stroke();
                crate::highlight(HighlightColor::Green);
                crate::rect(2.0, 2.0, 6.0, 6.0);
            });
            let f1 = ctx.take_frame_commands();
            let rgba1 = render_frame_to_rgba(
                device,
                queue,
                &mut renderer,
                (32, 32),
                &f1,
                ctx.images(),
                ctx.buffers(),
                ctx.textures(),
            )
            .expect("frame 1 render");
            let center = (16 * 32 + 16) * 4;
            assert_eq!(
                &rgba1[center..center + 4],
                &[255, 255, 255, 255],
                "near quad (z=0.2) must occlude far quad (z=0.8)"
            );
            let hud = (4 * 32 + 4) * 4;
            assert_eq!(
                &rgba1[hud..hud + 4],
                &[0, 255, 0, 255],
                "2D rect after 3D pass must render on top without depth occlusion"
            );

            // Frame 2: same draws, but call clear_depth() between them -> far quad wins!
            ctx.frame_count = 2;
            with_context(&mut ctx, || {
                crate::background(0);
                q.set("depth_z", 0.2_f32);
                q.set("lum", 1.0_f32);
                crate::draw_triangles(&q, 6);
                crate::clear_depth();
                q.set("depth_z", 0.8_f32);
                q.set("lum", 0.25_f32);
                crate::draw_triangles(&q, 6);
            });
            let f2 = ctx.take_frame_commands();
            let rgba2 = render_frame_to_rgba(
                device,
                queue,
                &mut renderer,
                (32, 32),
                &f2,
                ctx.images(),
                ctx.buffers(),
                ctx.textures(),
            )
            .expect("frame 2 render");
            assert!(
                (rgba2[center] as i32 - 64).abs() <= 2,
                "after clear_depth(), far quad (~64) must overwrite near quad, got {}",
                rgba2[center]
            );
        });
    }

    #[test]
    fn gpu_canvas_snapshot_compute_texture_write_and_restore_grey_and_highlight() {
        with_test_device(|device, queue| {
            let mut ctx = Context::new(32, 32);
            ctx.set_gpu(device.clone(), queue.clone());
            ctx.frame_count = 1;
            let mut renderer = Renderer::new(device, wgpu::TextureFormat::Rgba8Unorm);

            with_context(&mut ctx, || {
                let out_tex = Texture::new(32, 32);
                // 1) Draw grey left half (~0.5) and highlighted Blue right half
                crate::background(0);
                crate::no_stroke();
                crate::fill(64);
                crate::rect(0.0, 0.0, 16.0, 32.0);
                crate::highlight(HighlightColor::Blue);
                crate::rect(16.0, 0.0, 16.0, 32.0);

                // 2) Snapshot canvas (both grey and highlight layer)
                let snap = crate::canvas_to_texture();

                // 3) ComputeShader reads snap, doubles grey for non-highlighted pixels,
                //    and preserves highlight flag when writing into out_tex
                let cs = ComputeShader::new(
                    r#"
                    fn main(id: vec3u) {
                        let px = tex_load(snap, id.xy);
                        if (tex_is_highlight(px)) {
                            write_out(id.xy, 0.0, true);
                        } else {
                            write_out(id.xy, min(tex_gray(px) * 1.5, 1.0), false);
                        }
                    }
                    "#,
                )
                .texture_read("snap", &snap)
                .texture("out", &out_tex);
                assert!(cs.is_valid(), "{:?}", cs.error());
                crate::dispatch_2d(&cs, 32, 32);

                // 4) Clear canvas to black, then restore out_tex via texture_to_canvas,
                //    with Bayer dithering enabled to prove highlight mask was restored too!
                crate::background(0);
                crate::texture_to_canvas(&out_tex);
                crate::dither(DitherAlgorithm::Bayer, 2);
            });

            let frame = ctx.take_frame_commands();
            let rgba = render_frame_to_rgba(
                device,
                queue,
                &mut renderer,
                (32, 32),
                &frame,
                ctx.images(),
                ctx.buffers(),
                ctx.textures(),
            )
            .expect("GPU texture round-trip failed");

            // Right half (x=24, y=16) must stay pure Blue highlight #0000ff even under 2-level dither!
            let hl_idx = (16 * 32 + 24) * 4;
            assert_eq!(
                &rgba[hl_idx..hl_idx + 4],
                &[0, 0, 255, 255],
                "texture_to_canvas must restore highlight mask & spot color"
            );

            // Left half had grey 64/127 * 1.5 ~= 0.756 -> Bayer 2-level produces bright achromatic pixels (mostly 255)
            let mut white_count = 0usize;
            for y in 4..28 {
                for x in 4..12 {
                    let i = (y * 32 + x) * 4;
                    assert_eq!(rgba[i], rgba[i + 1]);
                    assert_eq!(rgba[i + 1], rgba[i + 2]);
                    if rgba[i] == 255 {
                        white_count += 1;
                    }
                }
            }
            assert!(
                white_count > 100,
                "boosted grey half should be mostly white after Bayer dither, got {white_count}"
            );
        });
    }

    #[test]
    fn gpu_texture_from_image_nearest_vs_linear_and_repeat() {
        let mut png_bytes = Vec::new();
        {
            let mut img = ::image::RgbaImage::new(2, 1);
            img.put_pixel(0, 0, ::image::Rgba([0, 0, 0, 255]));
            img.put_pixel(1, 0, ::image::Rgba([255, 255, 255, 255]));
            let mut cursor = std::io::Cursor::new(&mut png_bytes);
            img.write_to(&mut cursor, ::image::ImageFormat::Png)
                .unwrap();
        }

        with_test_device(|device, queue| {
            let mut ctx = Context::new(8, 2);
            ctx.set_gpu(device.clone(), queue.clone());
            ctx.register_image_bytes("mem/stripe.png", &png_bytes)
                .unwrap();
            ctx.frame_count = 1;
            let mut renderer = Renderer::new(device, wgpu::TextureFormat::Rgba8Unorm);

            // 1) Nearest + repeat: sampling uv.x * 2.0 tiles [black, white, black, white] sharply
            with_context(&mut ctx, || {
                let tex = Texture::from_image("mem/stripe.png").repeat();
                assert_eq!((tex.width(), tex.height()), (2, 1));
                let ps = PixelShader::new(
                    r#"
                    fn shade(uv: vec2f, color: vec4f) -> vec4f {
                        let p = tex_sample(img, img_sampler, vec2f(uv.x * 2.0, uv.y));
                        return vec4f(vec3f(tex_gray(p)), 1.0);
                    }
                    "#,
                )
                .uniform("img", &tex);
                assert!(ps.is_valid(), "{:?}", ps.error());
                crate::background(0);
                crate::draw_shader(&ps);
            });
            let f1 = ctx.take_frame_commands();
            let rgba1 = render_frame_to_rgba(
                device,
                queue,
                &mut renderer,
                (8, 2),
                &f1,
                ctx.images(),
                ctx.buffers(),
                ctx.textures(),
            )
            .expect("nearest repeat render");
            let r1: Vec<u8> = (0..8).map(|x| rgba1[x * 4]).collect();
            assert_eq!(r1, vec![0, 0, 255, 255, 0, 0, 255, 255]);

            // 2) Linear + clamp: intermediate pixels smoothly blend between 0 and 255
            ctx.frame_count = 2;
            with_context(&mut ctx, || {
                let tex = Texture::from_image("mem/stripe.png").linear();
                let ps = PixelShader::new(
                    r#"
                    fn shade(uv: vec2f, color: vec4f) -> vec4f {
                        let p = tex_sample(img, img_sampler, uv);
                        return vec4f(vec3f(tex_gray(p)), 1.0);
                    }
                    "#,
                )
                .uniform("img", &tex);
                crate::background(0);
                crate::draw_shader(&ps);
            });
            let f2 = ctx.take_frame_commands();
            let rgba2 = render_frame_to_rgba(
                device,
                queue,
                &mut renderer,
                (8, 2),
                &f2,
                ctx.images(),
                ctx.buffers(),
                ctx.textures(),
            )
            .expect("linear clamp render");
            let mid = rgba2[3 * 4];
            assert!(
                mid > 30 && mid < 225,
                "linear filtering should produce intermediate grey at center, got {mid}"
            );
        });
    }

    #[test]
    fn post_new_texture_bindings_log_no_errors_while_unbound_typos_report_line_and_col() {
        let mut ctx = Context::new(32, 32);
        ctx.enable_log_capture();

        let prev_canvas = ctx.canvas_to_texture();
        let trail_tex = ctx.texture_new(32, 32);
        let pts_buf = ctx.buffer_new(crate::BufferElementKind::Float4, 4);
        let pts_buf_id = pts_buf.id();

        // PixelShader::new followed by .uniform("prev", &texture)
        let ps_id = ctx.shader_new(
            "fn shade(uv: vec2f, color: vec4f) -> vec4f {\n    let p = tex_sample(prev, prev_sampler, uv);\n    return vec4f(vec3f(tex_gray(p)), 1.0);\n}\n",
        );
        ctx.shader_uniform(ps_id, "prev", crate::UniformValue::from(&prev_canvas));

        // ComputeShader::new followed by .texture("trail", ...) and .texture_read("snap", ...)
        let cs_id = ctx.compute_shader_new(
            "fn main(id: vec3u) {\n    let a = tex_load(trail, id.xy);\n    let b = tex_load(snap, id.xy);\n    write_trail(id.xy, max(tex_gray(a), tex_gray(b)), false);\n}\n",
        );
        ctx.compute_shader_texture(cs_id, "trail", trail_tex.id(), false, false, true);
        ctx.compute_shader_texture(cs_id, "snap", prev_canvas.id(), false, false, false);

        // RenderShader::new followed by .uniform("tex", &texture) and .buffer("pts", &buf)
        let rs_id = ctx.render_shader_new(
            "fn vertex(index: u32, instance: u32) -> Vertex {\n    return Vertex(pts[index].xy);\n}\nfn fragment() -> vec4f {\n    return tex_sample(tex, tex_sampler, vec2f(0.5));\n}\n",
        );
        ctx.render_shader_uniform(rs_id, "tex", crate::UniformValue::from(&prev_canvas));
        ctx.render_shader_buffer(rs_id, "pts", pts_buf_id);

        ctx.report_pending_shader_errors();
        ctx.draw_shader_id(ps_id);
        ctx.dispatch_compute_id(cs_id, crate::DispatchDims::D2, [32, 32, 1]);
        ctx.draw_render_shader_id(rs_id, crate::PrimitiveTopology::Points, 4, 1);
        assert!(
            ctx.take_logs().is_empty(),
            "valid shaders with post-new texture/buffer bindings must log zero errors"
        );

        // A genuinely unbound identifier must still report its error with exact line and column
        let bad_id = ctx.shader_new(
            "fn shade(uv: vec2f, color: vec4f) -> vec4f {\n    let p = tex_sample(prev_typo, prev_sampler, uv);\n    return p;\n}\n",
        );
        ctx.shader_uniform(bad_id, "prev", crate::UniformValue::from(&prev_canvas));
        ctx.report_pending_shader_errors();
        let logs = ctx.take_logs();
        assert_eq!(logs.len(), 1, "expected 1 error log, got: {logs:?}");
        assert!(
            logs[0].contains("line 2, col 24") && logs[0].contains("prev_typo"),
            "expected exact line/col and identifier in error log, got: {}",
            logs[0]
        );
    }
}
