//! Fragment pixel shaders on the [`Context`]: [`PixelShader`] wraps a user
//! WGSL `fn shade(uv: vec2f, color: vec4f) -> vec4f` function with a fullscreen
//! pass, built-in uniforms (`u.resolution`, `u.mouse`, `u.time`, `u.frame`,
//! `u.mouse_pressed`, `u.progress`), custom uniforms (`f32`, `vec2f`, `vec4f`),
//! a `canvas(uv)` sampler helper, and the built-in WGSL noise/SDF/math helper
//! library.
//!
//! Shaders are validated on creation with `naga`, mapping errors back to line
//! numbers relative to the user's own WGSL source. Invalid shaders report their
//! error once without crashing the sketch or editor.

use std::fmt;
use std::sync::atomic::{AtomicU64, Ordering};

use crate::buffer::BufferStageVisibility;
use crate::context::Context;
use crate::texture::{validate_texture_slots, ShaderTextureSlot, Texture, TextureBinding};
use crate::values::{Float, Float2, Float3, Float4, Matrix2, Matrix3, Matrix4};

pub use crate::shader_compute::{
    validate_compute_wgsl, validate_compute_wgsl_with_textures, ComputeDispatch, ComputeShader,
    DispatchDims, MAX_COMPUTE_INVOCATIONS, MAX_FRAME_COMPUTE_INVOCATIONS,
};
pub use crate::shader_render::{
    pixel_to_clip, validate_render_wgsl, validate_render_wgsl_with_buffers, PrimitiveTopology,
    RenderShader, RenderShaderDraw, VertexMode, MAX_DRAW_INSTANCES, MAX_DRAW_TOTAL_VERTICES,
    MAX_DRAW_VERTICES, MAX_FRAME_VERTICES, MAX_GPU_PASSES_PER_FRAME, MAX_VARYING_FIELDS,
};

/// Default policy for issue #1: `draw_shader` leaves highlight pixels unchanged
/// (preserving their exact spot color and highlight mask). Flip to `false` to
/// let pixel shaders process highlight pixels into grayscale too.
pub const PRESERVE_HIGHLIGHTS_IN_SHADER: bool = true;

/// Built-in WGSL helper library automatically available inside every shader.
pub(crate) const SHADER_LIB_WGSL: &str = include_str!("shader_lib.wgsl");

/// Complete list of public built-in helper function names injected into every
/// [`PixelShader`]. Used both to detect user function name collisions and to
/// verify documentation/test coverage.
pub const BUILTIN_HELPER_NAMES: &[&str] = &[
    // Canvas sampling
    "canvas",
    // Per-cell hashes (0..1)
    "hash11",
    "hash21",
    "hash31",
    "hash12",
    "hash22",
    "hash32",
    "hash13",
    "hash23",
    "hash33",
    // Noise
    "simplex2d",
    "simplex3d",
    "simplex4d",
    "perlin2d",
    "perlin3d",
    "value_noise2d",
    "value_noise3d",
    "worley2d",
    "worley3d",
    // Fractal sums, domain warp, seamless loops
    "fbm2d",
    "fbm3d",
    "ridged2d",
    "turbulence2d",
    "domain_warp2d",
    "simplex_loop2d",
    "fbm_loop2d",
    // Math, coordinates, easing, greyscale
    "remap",
    "rotate2d",
    "to_polar",
    "from_polar",
    "pingpong",
    "luminance",
    "ease_in_quad",
    "ease_out_quad",
    "ease_in_out_quad",
    "ease_in_cubic",
    "ease_out_cubic",
    "ease_in_out_cubic",
    "ease_in_sine",
    "ease_out_sine",
    "ease_in_out_sine",
    "ease_in_expo",
    "ease_out_expo",
    "ease_in_out_expo",
    // 2D SDF primitives
    "sdf_circle",
    "sdf_box",
    "sdf_rounded_box",
    "sdf_segment",
    "sdf_ring",
    // SDF hard & smooth booleans
    "sdf_union",
    "sdf_intersect",
    "sdf_subtract",
    "sdf_xor",
    "sdf_smooth_union",
    "sdf_smooth_union_exp",
    "sdf_smooth_intersect",
    "sdf_smooth_subtract",
    // SDF shaping & edge rendering
    "sdf_round",
    "sdf_onion",
    "sdf_fill",
    // SDF 2D space operations
    "sdf_translate",
    "sdf_rotate",
    "sdf_scale_point",
    "sdf_scale_dist",
    "sdf_mirror_x",
    "sdf_mirror_y",
    "sdf_mirror",
    "sdf_repeat",
    "sdf_repeat_limited",
    // Texture sampling & channel helpers
    "tex_sample",
    "tex_load",
    "tex_gray",
    "tex_is_highlight",
    "tex_alpha",
    "tex_size",
    "tex_pixel",
];

/// Built-in WGSL helper function names from `shader_lib.wgsl` (shared across
/// `PixelShader` and `RenderShader`, excluding `PixelShader`-only `canvas`).
pub const BUILTIN_SHADER_LIB_NAMES: &[&str] = match BUILTIN_HELPER_NAMES.split_first() {
    Some((_, rest)) => rest,
    None => &[],
};

/// Maximum number of custom `.uniform(...)` fields per shader.
pub const MAX_CUSTOM_UNIFORMS: usize = 64;

/// Maximum WGSL source length in bytes (64 KiB) for any shader.
pub const MAX_WGSL_SOURCE_BYTES: usize = 64 * 1024;

const BUILTIN_UNIFORM_FIELDS: &[&str] = &[
    "resolution",
    "mouse",
    "time",
    "frame",
    "mouse_pressed",
    "progress",
];

/// Size in bytes of the built-in uniform header (`resolution`, `mouse`, `time`,
/// `frame`, `mouse_pressed`, `progress`). Naturally 16-byte aligned.
pub(crate) const BUILTIN_UNIFORM_HEADER_BYTES: usize = 32;

pub(crate) static NEXT_SHADER_ID: AtomicU64 = AtomicU64::new(1);

/// Shader stage kind used to format [`ShaderError`] diagnostics.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ShaderKind {
    Pixel,
    Render,
    Compute,
}

impl ShaderKind {
    pub(crate) fn error_prefix(self) -> &'static str {
        match self {
            ShaderKind::Pixel => "pixel shader error",
            ShaderKind::Render => "render shader error",
            ShaderKind::Compute => "compute shader error",
        }
    }
}

/// Deduplicated runtime cap category for shader draw, compute, and buffer limits.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum ShaderLimitKind {
    DrawVertices,
    DrawInstances,
    DrawTotalVertices,
    FrameGpuPasses,
    FrameVertices,
    ComputeInvocations,
    FrameComputeInvocations,
    BufferSize,
    BufferTotalBytes,
    BufferCount,
    BufferZeroLength,
    BufferWriteType,
    BufferWriteBounds,
    BufferWriteEmpty,
    BufferAliasing,
    BufferUnbound,
    TextureSize,
    TextureCount,
    TextureUnbound,
    TextureAliasing,
}

/// Value of a custom shader uniform (`f32`, `vec2f`, `vec3f`, `vec4f`, `mat2x2f`,
/// `mat3x3f`, `mat4x4f`, or a read-only [`Texture`] binding).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum UniformValue {
    /// WGSL `f32`
    Float(f32),
    /// WGSL `vec2f`
    Vec2([f32; 2]),
    /// WGSL `vec3f`
    Vec3([f32; 3]),
    /// WGSL `vec4f`
    Vec4([f32; 4]),
    /// WGSL `mat2x2f` (column-major)
    Mat2([[f32; 2]; 2]),
    /// WGSL `mat3x3f` (column-major)
    Mat3([[f32; 3]; 3]),
    /// WGSL `mat4x4f` (column-major)
    Mat4([[f32; 4]; 4]),
    /// Bound 2D texture handle (exposed as `<name>: texture_2d<f32>` + `<name>_sampler: sampler`)
    Texture(Texture),
}

impl UniformValue {
    /// WGSL type name for struct field declaration.
    pub(crate) fn wgsl_type(self) -> &'static str {
        match self {
            UniformValue::Float(_) => "f32",
            UniformValue::Vec2(_) => "vec2f",
            UniformValue::Vec3(_) => "vec3f",
            UniformValue::Vec4(_) => "vec4f",
            UniformValue::Mat2(_) => "mat2x2f",
            UniformValue::Mat3(_) => "mat3x3f",
            UniformValue::Mat4(_) => "mat4x4f",
            UniformValue::Texture(_) => "texture_2d<f32>",
        }
    }

    /// WGSL uniform-buffer alignment in bytes.
    pub(crate) fn wgsl_align(self) -> usize {
        match self {
            UniformValue::Float(_) => 4,
            UniformValue::Vec2(_) => 8,
            UniformValue::Vec3(_) => 16,
            UniformValue::Vec4(_) => 16,
            UniformValue::Mat2(_) => 8,
            UniformValue::Mat3(_) => 16,
            UniformValue::Mat4(_) => 16,
            UniformValue::Texture(_) => 4,
        }
    }

    /// WGSL uniform-buffer size in bytes.
    pub(crate) fn wgsl_size(self) -> usize {
        match self {
            UniformValue::Float(_) => 4,
            UniformValue::Vec2(_) => 8,
            UniformValue::Vec3(_) => 12,
            UniformValue::Vec4(_) => 16,
            UniformValue::Mat2(_) => 16,
            UniformValue::Mat3(_) => 48,
            UniformValue::Mat4(_) => 64,
            UniformValue::Texture(_) => 0,
        }
    }

    /// Whether `self` and `other` have the same WGSL uniform type.
    pub(crate) fn same_kind(self, other: Self) -> bool {
        matches!(
            (self, other),
            (UniformValue::Float(_), UniformValue::Float(_))
                | (UniformValue::Vec2(_), UniformValue::Vec2(_))
                | (UniformValue::Vec3(_), UniformValue::Vec3(_))
                | (UniformValue::Vec4(_), UniformValue::Vec4(_))
                | (UniformValue::Mat2(_), UniformValue::Mat2(_))
                | (UniformValue::Mat3(_), UniformValue::Mat3(_))
                | (UniformValue::Mat4(_), UniformValue::Mat4(_))
                | (UniformValue::Texture(_), UniformValue::Texture(_))
        )
    }

    /// Decode from the legacy 4-float wasm ABI (`kind`: 0 = f32, 1 = vec2, 2 = vec4, 3 = vec3).
    pub fn from_raw(kind: u32, x: f32, y: f32, z: f32, w: f32) -> Option<Self> {
        match kind {
            0 => Some(UniformValue::Float(x)),
            1 => Some(UniformValue::Vec2([x, y])),
            2 => Some(UniformValue::Vec4([x, y, z, w])),
            3 => Some(UniformValue::Vec3([x, y, z])),
            _ => None,
        }
    }

    /// Encode scalar/vector variants into the legacy 4-float wasm ABI `(kind, x, y, z, w)`.
    pub fn to_raw(self) -> (u32, f32, f32, f32, f32) {
        match self {
            UniformValue::Float(x) => (0, x, 0.0, 0.0, 0.0),
            UniformValue::Vec2([x, y]) => (1, x, y, 0.0, 0.0),
            UniformValue::Vec4([x, y, z, w]) => (2, x, y, z, w),
            UniformValue::Vec3([x, y, z]) => (3, x, y, z, 0.0),
            UniformValue::Mat2(_)
            | UniformValue::Mat3(_)
            | UniformValue::Mat4(_)
            | UniformValue::Texture(_) => (self.kind_id(), 0.0, 0.0, 0.0, 0.0),
        }
    }

    /// Stable numeric kind tag for the wasm byte ABI.
    pub fn kind_id(self) -> u32 {
        match self {
            UniformValue::Float(_) => 0,
            UniformValue::Vec2(_) => 1,
            UniformValue::Vec4(_) => 2,
            UniformValue::Vec3(_) => 3,
            UniformValue::Mat2(_) => 4,
            UniformValue::Mat3(_) => 5,
            UniformValue::Mat4(_) => 6,
            UniformValue::Texture(_) => 7,
        }
    }

    /// Encode all 7 variants into tightly packed little-endian `f32` bytes for the wasm ABI.
    pub fn to_bytes(self) -> (u32, Vec<u8>) {
        let mut out = Vec::new();
        let mut push = |v: f32| out.extend_from_slice(&v.to_le_bytes());
        match self {
            UniformValue::Float(x) => push(x),
            UniformValue::Vec2(v) => {
                for x in v {
                    push(x);
                }
            }
            UniformValue::Vec3(v) => {
                for x in v {
                    push(x);
                }
            }
            UniformValue::Vec4(v) => {
                for x in v {
                    push(x);
                }
            }
            UniformValue::Mat2(cols) => {
                for col in cols {
                    for x in col {
                        push(x);
                    }
                }
            }
            UniformValue::Mat3(cols) => {
                for col in cols {
                    for x in col {
                        push(x);
                    }
                }
            }
            UniformValue::Mat4(cols) => {
                for col in cols {
                    for x in col {
                        push(x);
                    }
                }
            }
            UniformValue::Texture(tex) => {
                out.extend_from_slice(&tex.to_abi_bytes());
            }
        }
        (self.kind_id(), out)
    }

    /// Decode any of the 7 variants from `(kind, le_f32_bytes)`.
    pub fn from_bytes(kind: u32, bytes: &[u8]) -> Option<Self> {
        let read_f32 = |idx: usize| -> Option<f32> {
            let start = idx * 4;
            let arr: [u8; 4] = bytes.get(start..start + 4)?.try_into().ok()?;
            Some(f32::from_le_bytes(arr))
        };
        match kind {
            0 if bytes.len() == 4 => Some(UniformValue::Float(read_f32(0)?)),
            1 if bytes.len() == 8 => Some(UniformValue::Vec2([read_f32(0)?, read_f32(1)?])),
            2 if bytes.len() == 16 => Some(UniformValue::Vec4([
                read_f32(0)?,
                read_f32(1)?,
                read_f32(2)?,
                read_f32(3)?,
            ])),
            3 if bytes.len() == 12 => Some(UniformValue::Vec3([
                read_f32(0)?,
                read_f32(1)?,
                read_f32(2)?,
            ])),
            4 if bytes.len() == 16 => Some(UniformValue::Mat2([
                [read_f32(0)?, read_f32(1)?],
                [read_f32(2)?, read_f32(3)?],
            ])),
            5 if bytes.len() == 36 => Some(UniformValue::Mat3([
                [read_f32(0)?, read_f32(1)?, read_f32(2)?],
                [read_f32(3)?, read_f32(4)?, read_f32(5)?],
                [read_f32(6)?, read_f32(7)?, read_f32(8)?],
            ])),
            6 if bytes.len() == 64 => Some(UniformValue::Mat4([
                [read_f32(0)?, read_f32(1)?, read_f32(2)?, read_f32(3)?],
                [read_f32(4)?, read_f32(5)?, read_f32(6)?, read_f32(7)?],
                [read_f32(8)?, read_f32(9)?, read_f32(10)?, read_f32(11)?],
                [read_f32(12)?, read_f32(13)?, read_f32(14)?, read_f32(15)?],
            ])),
            7 if bytes.len() == 16 => Some(UniformValue::Texture(Texture::from_abi_bytes(bytes)?)),
            _ => None,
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

/// Validation or compilation error for a [`PixelShader`] or [`RenderShader`],
/// with line and column numbers relative to the user's own WGSL source text.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ShaderError {
    pub(crate) kind: ShaderKind,
    /// Human-readable error message.
    pub message: String,
    /// 1-indexed line number inside the user's shader text, if located there.
    pub line: Option<usize>,
    /// 1-indexed column (UTF-8 char offset) inside that line, if available.
    pub column: Option<usize>,
    /// Optional source line snippet + caret pointer for display.
    pub snippet: Option<String>,
}

impl fmt::Display for ShaderError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let prefix = self.kind.error_prefix();
        match (self.line, self.column) {
            (Some(line), Some(col)) => {
                write!(f, "{prefix} (line {line}, col {col}): {}", self.message)?;
            }
            (Some(line), None) => {
                write!(f, "{prefix} (line {line}): {}", self.message)?;
            }
            (None, _) => {
                write!(f, "{prefix}: {}", self.message)?;
            }
        }
        if let Some(snippet) = &self.snippet {
            write!(f, "\n{snippet}")?;
        }
        Ok(())
    }
}

impl std::error::Error for ShaderError {}

/// Built-in uniform values captured at the moment `draw_shader` is called.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct BuiltinUniforms {
    pub resolution: [f32; 2],
    pub mouse: [f32; 2],
    pub time: f32,
    pub frame: f32,
    pub mouse_pressed: f32,
    pub progress: f32,
}

/// Result of wrapping a user's WGSL snippet with Hipparchia's uniform block,
/// bindings, fullscreen pass, and built-in helper library.
#[derive(Clone, Debug)]
pub(crate) struct WrappedWgsl {
    pub code: String,
    pub user_byte_start: usize,
    pub user_byte_end: usize,
    pub postamble_shade_call_start: usize,
    pub postamble_shade_call_end: usize,
}

/// Cache key identifying a compiled shader pipeline (unique per shader instance
/// and uniform schema version).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ShaderCacheKey {
    pub id: u64,
    pub schema_version: u64,
}

/// One recorded shader pass handed to the renderer in exact draw order.
#[derive(Clone, Debug)]
pub struct ShaderDraw {
    pub key: ShaderCacheKey,
    pub wgsl: String,
    pub uniform_bytes: Vec<u8>,
    /// Bound read-only user textures (`@group(1)`).
    pub textures: Vec<TextureBinding>,
    /// Encoded per-draw [`crate::dither::DitherTag`] (`0` = untagged: preserve
    /// existing per-pixel tags when used as a post-effect; non-zero = tag the
    /// canvas with this dither choice).
    pub dither_tag: u8,
}

/// A custom WGSL fragment shader that processes the current canvas framebuffer.
///
/// Write only the `shade(uv: vec2f, color: vec4f) -> vec4f` function (plus any
/// helper functions you want). Hipparchia wraps it with:
/// - `u`: uniform block containing `resolution`, `mouse`, `time`, `frame`,
///   `mouse_pressed`, `progress`, and every custom uniform declared with
///   [`PixelShader::uniform`].
/// - `canvas(uv)`: sample any UV coordinate `(0..1, 0..1)` of the canvas as it
///   looks right before `draw_shader` runs.
/// - Built-in WGSL helpers for noise, looping noise, hashing, 2D SDFs, math,
///   and easing.
///
/// Output color is converted to Hipparchia's 128-level greyscale using Rec. 601
/// luminance (`0.299 R + 0.587 G + 0.114 B`).
#[derive(Clone, Debug)]
pub struct PixelShader {
    id: u64,
    schema_version: u64,
    source: String,
    uniforms: Vec<(String, UniformValue)>,
    textures: Vec<ShaderTextureSlot>,
    validation: Result<WrappedWgsl, ShaderError>,
    empty: bool,
}

impl Default for PixelShader {
    /// An empty pass-through placeholder shader (useful for initializing struct
    /// fields before replacing them in `setup`). Calling `draw_shader` on an
    /// empty default shader is a no-op.
    fn default() -> Self {
        Self {
            id: 0,
            schema_version: 0,
            source: String::new(),
            uniforms: Vec::new(),
            textures: Vec::new(),
            validation: Ok(WrappedWgsl {
                code: String::new(),
                user_byte_start: 0,
                user_byte_end: 0,
                postamble_shade_call_start: 0,
                postamble_shade_call_end: 0,
            }),
            empty: true,
        }
    }
}

impl PixelShader {
    /// Create a new [`PixelShader`] from WGSL source defining
    /// `fn shade(uv: vec2f, color: vec4f) -> vec4f`.
    ///
    /// Validates the WGSL immediately with `naga` (re-validating if custom
    /// uniforms are subsequently declared with [`PixelShader::uniform`]).
    /// Never panics on invalid WGSL; inspect [`PixelShader::error`] or let
    /// [`Context::draw_shader`] report the error cleanly.
    pub fn new(source: impl Into<String>) -> Self {
        let mut shader = Self {
            id: NEXT_SHADER_ID.fetch_add(1, Ordering::Relaxed),
            schema_version: 1,
            source: source.into(),
            uniforms: Vec::new(),
            textures: Vec::new(),
            validation: Err(ShaderError {
                kind: ShaderKind::Pixel,
                message: "uninitialized".to_string(),
                line: None,
                column: None,
                snippet: None,
            }),
            empty: false,
        };
        shader.revalidate();
        shader
    }

    /// Declare a custom uniform with its initial value (`f32`, `[f32; 2]`,
    /// `[f32; 4]`, `Float*`, `Matrix*`, or `&Texture`) and return `self` for
    /// builder chaining.
    ///
    /// Numeric/matrix uniforms are accessed as `u.<name>`. Passing a `&Texture`
    /// exposes `<name>: texture_2d<f32>` and `<name>_sampler: sampler` in WGSL.
    pub fn uniform(mut self, name: impl Into<String>, value: impl Into<UniformValue>) -> Self {
        self.add_uniform(name, value);
        self
    }

    /// Declare (or replace) a custom uniform or texture binding in place and
    /// re-validate the WGSL.
    pub fn add_uniform(&mut self, name: impl Into<String>, value: impl Into<UniformValue>) {
        if self.empty {
            return;
        }
        let name = name.into();
        let value = value.into();
        if let UniformValue::Texture(tex) = value {
            if let Some(slot) = self.textures.iter_mut().find(|s| s.name == name) {
                slot.texture_id = tex.id();
                slot.linear = tex.is_linear();
                slot.repeat = tex.is_repeat();
            } else {
                self.textures.push(ShaderTextureSlot {
                    name,
                    texture_id: tex.id(),
                    linear: tex.is_linear(),
                    repeat: tex.is_repeat(),
                    writable: false,
                });
                self.schema_version = self.schema_version.wrapping_add(1);
                self.revalidate();
            }
            return;
        }
        if let Some((_, existing)) = self.uniforms.iter_mut().find(|(n, _)| n == &name) {
            let kind_changed = !existing.same_kind(value);
            *existing = value;
            if kind_changed {
                self.schema_version = self.schema_version.wrapping_add(1);
                self.revalidate();
            }
        } else {
            self.uniforms.push((name, value));
            self.schema_version = self.schema_version.wrapping_add(1);
            self.revalidate();
        }
    }

    /// Update the value of a previously declared custom uniform or texture binding.
    ///
    /// If `name` was not declared with [`PixelShader::uniform`] or the value's
    /// type does not match its declaration, the call is ignored without panicking.
    pub fn set(&mut self, name: &str, value: impl Into<UniformValue>) {
        if self.empty {
            return;
        }
        let value = value.into();
        if let UniformValue::Texture(tex) = value {
            if let Some(slot) = self.textures.iter_mut().find(|s| s.name == name) {
                slot.texture_id = tex.id();
                slot.linear = tex.is_linear();
                slot.repeat = tex.is_repeat();
            }
            return;
        }
        if let Some((_, existing)) = self.uniforms.iter_mut().find(|(n, _)| n == name) {
            if existing.same_kind(value) {
                *existing = value;
            }
        }
    }

    /// Re-run validation and return `Ok(())` if valid or the [`ShaderError`].
    pub fn validate(&self) -> Result<(), ShaderError> {
        match &self.validation {
            Ok(_) => Ok(()),
            Err(e) => Err(e.clone()),
        }
    }

    /// Return the validation error, if the shader is invalid.
    pub fn error(&self) -> Option<&ShaderError> {
        self.validation.as_ref().err()
    }

    /// Whether the shader passed WGSL validation.
    pub fn is_valid(&self) -> bool {
        self.validation.is_ok()
    }

    /// Whether this is an empty [`PixelShader::default`] placeholder.
    pub fn is_empty(&self) -> bool {
        self.empty
    }

    /// The user's original WGSL source text.
    pub fn source(&self) -> &str {
        &self.source
    }

    /// Pack the built-in uniforms and all custom uniforms into a WGSL-aligned
    /// byte buffer ready for `queue.write_buffer` / `create_buffer_init`.
    pub(crate) fn pack_uniforms(&self, builtins: BuiltinUniforms) -> Vec<u8> {
        pack_uniform_buffer(builtins, &self.uniforms)
    }

    pub(crate) fn cache_key(&self) -> ShaderCacheKey {
        ShaderCacheKey {
            id: self.id,
            schema_version: self.schema_version,
        }
    }

    pub(crate) fn wrapped_wgsl(&self) -> Option<&str> {
        self.validation.as_ref().ok().map(|w| w.code.as_str())
    }

    fn revalidate(&mut self) {
        self.validation =
            wrap_and_validate_with_textures(&self.source, &self.uniforms, &self.textures);
    }
}

/// Align `offset` upward to a multiple of `align` (power of two).
#[inline]
pub(crate) fn align_up(offset: usize, align: usize) -> usize {
    debug_assert!(align.is_power_of_two());
    (offset + align - 1) & !(align - 1)
}

/// Compute the byte offset of each custom uniform field and the total padded
/// buffer size (multiple of 16 bytes) matching WGSL uniform address space rules.
pub(crate) fn compute_uniform_layout(uniforms: &[(String, UniformValue)]) -> (Vec<usize>, usize) {
    let mut offsets = Vec::with_capacity(uniforms.len());
    let mut cursor = BUILTIN_UNIFORM_HEADER_BYTES;
    for (_, val) in uniforms {
        cursor = align_up(cursor, val.wgsl_align());
        offsets.push(cursor);
        cursor += val.wgsl_size();
    }
    let total = align_up(cursor, 16);
    (offsets, total)
}

/// Pack built-in and custom uniforms into a little-endian byte buffer matching
/// the generated `_HpUniforms` WGSL struct layout.
pub(crate) fn pack_uniform_buffer(
    builtins: BuiltinUniforms,
    uniforms: &[(String, UniformValue)],
) -> Vec<u8> {
    let (offsets, total_size) = compute_uniform_layout(uniforms);
    let mut buf = vec![0u8; total_size];

    let write_f32 = |buf: &mut [u8], off: usize, v: f32| {
        let safe = if v.is_finite() { v } else { 0.0 };
        buf[off..off + 4].copy_from_slice(&safe.to_le_bytes());
    };

    // Built-in header (32 bytes)
    write_f32(&mut buf, 0, builtins.resolution[0]);
    write_f32(&mut buf, 4, builtins.resolution[1]);
    write_f32(&mut buf, 8, builtins.mouse[0]);
    write_f32(&mut buf, 12, builtins.mouse[1]);
    write_f32(&mut buf, 16, builtins.time);
    write_f32(&mut buf, 20, builtins.frame);
    write_f32(&mut buf, 24, builtins.mouse_pressed);
    write_f32(&mut buf, 28, builtins.progress);

    // Custom uniforms
    for ((_, val), off) in uniforms.iter().zip(offsets) {
        match *val {
            UniformValue::Float(x) => {
                write_f32(&mut buf, off, x);
            }
            UniformValue::Vec2([x, y]) => {
                write_f32(&mut buf, off, x);
                write_f32(&mut buf, off + 4, y);
            }
            UniformValue::Vec3([x, y, z]) => {
                write_f32(&mut buf, off, x);
                write_f32(&mut buf, off + 4, y);
                write_f32(&mut buf, off + 8, z);
            }
            UniformValue::Vec4([x, y, z, w]) => {
                write_f32(&mut buf, off, x);
                write_f32(&mut buf, off + 4, y);
                write_f32(&mut buf, off + 8, z);
                write_f32(&mut buf, off + 12, w);
            }
            UniformValue::Mat2(cols) => {
                for (c, col) in cols.iter().enumerate() {
                    let base = off + c * 8;
                    write_f32(&mut buf, base, col[0]);
                    write_f32(&mut buf, base + 4, col[1]);
                }
            }
            UniformValue::Mat3(cols) => {
                for (c, col) in cols.iter().enumerate() {
                    let base = off + c * 16;
                    write_f32(&mut buf, base, col[0]);
                    write_f32(&mut buf, base + 4, col[1]);
                    write_f32(&mut buf, base + 8, col[2]);
                    // 4 bytes padding at base + 12 (already zeroed)
                }
            }
            UniformValue::Mat4(cols) => {
                for (c, col) in cols.iter().enumerate() {
                    let base = off + c * 16;
                    write_f32(&mut buf, base, col[0]);
                    write_f32(&mut buf, base + 4, col[1]);
                    write_f32(&mut buf, base + 8, col[2]);
                    write_f32(&mut buf, base + 12, col[3]);
                }
            }
            UniformValue::Texture(_) => {}
        }
    }

    buf
}

pub(crate) fn validate_source_length(
    user_source: &str,
    kind: ShaderKind,
) -> Result<(), ShaderError> {
    if user_source.len() > MAX_WGSL_SOURCE_BYTES {
        return Err(ShaderError {
            kind,
            message: format!(
                "WGSL source length ({} bytes) exceeds maximum {MAX_WGSL_SOURCE_BYTES} bytes (64 KiB)",
                user_source.len()
            ),
            line: None,
            column: None,
            snippet: None,
        });
    }
    Ok(())
}

pub(crate) fn validate_uniforms(
    uniforms: &[(String, UniformValue)],
    kind: ShaderKind,
) -> Result<(), ShaderError> {
    if uniforms.len() > MAX_CUSTOM_UNIFORMS {
        return Err(ShaderError {
            kind,
            message: format!(
                "too many custom uniforms ({}, maximum is {MAX_CUSTOM_UNIFORMS})",
                uniforms.len()
            ),
            line: None,
            column: None,
            snippet: None,
        });
    }
    for (name, _) in uniforms {
        validate_uniform_name(name, kind)?;
    }
    Ok(())
}

pub(crate) fn validate_uniform_name(name: &str, kind: ShaderKind) -> Result<(), ShaderError> {
    if name.is_empty() {
        return Err(ShaderError {
            kind,
            message: "uniform name cannot be empty".to_string(),
            line: None,
            column: None,
            snippet: None,
        });
    }
    let mut chars = name.chars();
    let first = chars.next().unwrap();
    let valid_first = first.is_ascii_alphabetic() || first == '_';
    let valid_rest = chars.all(|c| c.is_ascii_alphanumeric() || c == '_');
    if !valid_first || !valid_rest {
        return Err(ShaderError {
            kind,
            message: format!("uniform name '{name}' is not a valid WGSL identifier"),
            line: None,
            column: None,
            snippet: None,
        });
    }
    if BUILTIN_UNIFORM_FIELDS.contains(&name) {
        return Err(ShaderError {
            kind,
            message: format!("uniform name '{name}' collides with built-in uniform 'u.{name}'"),
            line: None,
            column: None,
            snippet: None,
        });
    }
    if name.starts_with("_hp_") {
        return Err(ShaderError {
            kind,
            message: format!("uniform name '{name}' uses reserved internal prefix '_hp_'"),
            line: None,
            column: None,
            snippet: None,
        });
    }
    Ok(())
}

/// Build the wrapped WGSL program for `user_source` and `uniforms`, recording
/// exact byte offsets for error line mapping.
#[cfg(test)]
pub(crate) fn wrap_wgsl(user_source: &str, uniforms: &[(String, UniformValue)]) -> WrappedWgsl {
    wrap_wgsl_with_textures(user_source, uniforms, &[])
}

pub(crate) fn wrap_wgsl_with_textures(
    user_source: &str,
    uniforms: &[(String, UniformValue)],
    textures: &[ShaderTextureSlot],
) -> WrappedWgsl {
    let mut code = String::with_capacity(user_source.len() + SHADER_LIB_WGSL.len() + 1024);
    code.push_str("struct _HpUniforms {\n");
    code.push_str("    resolution: vec2f,\n");
    code.push_str("    mouse: vec2f,\n");
    code.push_str("    time: f32,\n");
    code.push_str("    frame: f32,\n");
    code.push_str("    mouse_pressed: f32,\n");
    code.push_str("    progress: f32,\n");
    for (name, val) in uniforms {
        if matches!(val, UniformValue::Texture(_)) {
            continue;
        }
        code.push_str("    ");
        code.push_str(name);
        code.push_str(": ");
        code.push_str(val.wgsl_type());
        code.push_str(",\n");
    }
    code.push_str("};\n\n");
    code.push_str("@group(0) @binding(0) var _hp_tex: texture_2d<f32>;\n");
    code.push_str("@group(0) @binding(1) var _hp_samp: sampler;\n");
    code.push_str("@group(0) @binding(2) var<uniform> u: _HpUniforms;\n");
    code.push_str("@group(0) @binding(3) var _hp_mask: texture_2d<f32>;\n");
    for (idx, tex) in textures.iter().enumerate() {
        let tb = idx * 2;
        let sb = tb + 1;
        code.push_str(&format!(
            "@group(1) @binding({tb}) var {}: texture_2d<f32>;\n",
            tex.name
        ));
        code.push_str(&format!(
            "@group(1) @binding({sb}) var {}_sampler: sampler;\n",
            tex.name
        ));
    }
    code.push('\n');
    code.push_str("fn canvas(uv: vec2f) -> vec4f {\n");
    code.push_str("    return textureSampleLevel(_hp_tex, _hp_samp, uv, 0.0);\n");
    code.push_str("}\n\n");

    let user_byte_start = code.len();
    code.push_str(user_source);
    let user_byte_end = code.len();
    if !user_source.ends_with('\n') {
        code.push('\n');
    }
    code.push('\n');

    code.push_str("struct _HpVsOut {\n");
    code.push_str("    @builtin(position) pos: vec4f,\n");
    code.push_str("    @location(0) uv: vec2f,\n");
    code.push_str("};\n\n");
    code.push_str("@vertex\n");
    code.push_str("fn _hp_vs_main(@builtin(vertex_index) i: u32) -> _HpVsOut {\n");
    code.push_str("    var pos = array<vec2f, 3>(\n");
    code.push_str("        vec2f(-1.0, 1.0),\n");
    code.push_str("        vec2f(3.0, 1.0),\n");
    code.push_str("        vec2f(-1.0, -3.0),\n");
    code.push_str("    );\n");
    code.push_str("    let p = pos[i];\n");
    code.push_str("    var out: _HpVsOut;\n");
    code.push_str("    out.pos = vec4f(p, 0.0, 1.0);\n");
    code.push_str("    out.uv = vec2f((p.x + 1.0) * 0.5, (1.0 - p.y) * 0.5);\n");
    code.push_str("    return out;\n");
    code.push_str("}\n\n");
    code.push_str("@fragment\n");
    code.push_str("fn _hp_fs_main(in: _HpVsOut) -> @location(0) vec4f {\n");
    code.push_str("    let current = canvas(in.uv);\n");
    let postamble_shade_call_start = code.len();
    code.push_str("    let shaded: vec4f = shade(in.uv, current);\n");
    let postamble_shade_call_end = code.len();
    if PRESERVE_HIGHLIGHTS_IN_SHADER {
        code.push_str("    let _hp_pix = vec2<i32>(in.pos.xy);\n");
        code.push_str("    if (textureLoad(_hp_mask, _hp_pix, 0).r >= 0.5) {\n");
        code.push_str("        return textureLoad(_hp_tex, _hp_pix, 0);\n");
        code.push_str("    }\n");
    }
    code.push_str("    let rgb = clamp(shaded.rgb, vec3f(0.0), vec3f(1.0));\n");
    code.push_str("    let luma = dot(rgb, vec3f(0.299, 0.587, 0.114));\n");
    code.push_str("    let gray = round(luma * 127.0) / 127.0;\n");
    code.push_str("    return vec4f(gray, gray, gray, 1.0);\n");
    code.push_str("}\n\n");
    code.push_str(SHADER_LIB_WGSL);

    WrappedWgsl {
        code,
        user_byte_start,
        user_byte_end,
        postamble_shade_call_start,
        postamble_shade_call_end,
    }
}

/// Convert a byte offset inside `source` into 1-indexed `(line, column)` and an
/// optional formatted snippet pointing to that column.
pub(crate) fn byte_offset_to_line_col(
    source: &str,
    byte_offset: usize,
) -> (usize, usize, Option<String>) {
    let clamped = byte_offset.min(source.len());
    // Ensure we land on a UTF-8 char boundary.
    let mut offset = clamped;
    while offset > 0 && !source.is_char_boundary(offset) {
        offset -= 1;
    }
    let before = &source[..offset];
    let line_idx = before.bytes().filter(|&b| b == b'\n').count();
    let line_start = before.rfind('\n').map(|i| i + 1).unwrap_or(0);
    let col = before[line_start..].chars().count() + 1;
    let line_end = source[line_start..]
        .find('\n')
        .map(|rel| line_start + rel)
        .unwrap_or(source.len());
    let line_text = source[line_start..line_end].trim_end_matches('\r');
    let line_num = line_idx + 1;
    let snippet = if line_text.is_empty() {
        None
    } else {
        let prefix = format!("{line_num:>4} | ");
        let pad = " ".repeat(prefix.len() + col.saturating_sub(1));
        Some(format!("{prefix}{line_text}\n{pad}^"))
    };
    (line_num, col, snippet)
}

/// Advance `pos` past ASCII whitespace, `//` line comments, and nested `/* */`
/// block comments in WGSL `bytes`.
pub(crate) fn skip_ws_and_comments(bytes: &[u8], mut pos: usize) -> usize {
    let len = bytes.len();
    while pos < len {
        if bytes[pos].is_ascii_whitespace() {
            pos += 1;
        } else if pos + 1 < len && bytes[pos] == b'/' && bytes[pos + 1] == b'/' {
            pos += 2;
            while pos < len && bytes[pos] != b'\n' {
                pos += 1;
            }
        } else if pos + 1 < len && bytes[pos] == b'/' && bytes[pos + 1] == b'*' {
            pos += 2;
            let mut depth = 1usize;
            while pos + 1 < len && depth > 0 {
                if bytes[pos] == b'/' && bytes[pos + 1] == b'*' {
                    depth += 1;
                    pos += 2;
                } else if bytes[pos] == b'*' && bytes[pos + 1] == b'/' {
                    depth -= 1;
                    pos += 2;
                } else {
                    pos += 1;
                }
            }
            if depth > 0 {
                pos = len;
            }
        } else {
            break;
        }
    }
    pos
}

/// Scan `user_source` (skipping `//` and nested `/* */` comments) for top-level
/// `fn <name>` declarations that collide with any built-in helper name.
fn find_builtin_helper_collision(user_source: &str) -> Option<(&'static str, usize)> {
    let bytes = user_source.as_bytes();
    let len = bytes.len();
    let mut i = 0;
    let mut brace_depth: usize = 0;

    let is_ident_start = |b: u8| b.is_ascii_alphabetic() || b == b'_';
    let is_ident_cont = |b: u8| b.is_ascii_alphanumeric() || b == b'_';

    while i < len {
        i = skip_ws_and_comments(bytes, i);
        if i >= len {
            break;
        }
        match bytes[i] {
            b'{' => {
                brace_depth += 1;
                i += 1;
            }
            b'}' => {
                brace_depth = brace_depth.saturating_sub(1);
                i += 1;
            }
            b if is_ident_start(b) => {
                let start = i;
                i += 1;
                while i < len && is_ident_cont(bytes[i]) {
                    i += 1;
                }
                if brace_depth == 0 && &user_source[start..i] == "fn" {
                    let name_start = skip_ws_and_comments(bytes, i);
                    if name_start < len && is_ident_start(bytes[name_start]) {
                        let mut name_end = name_start + 1;
                        while name_end < len && is_ident_cont(bytes[name_end]) {
                            name_end += 1;
                        }
                        let name = &user_source[name_start..name_end];
                        if let Some(&builtin) = BUILTIN_HELPER_NAMES.iter().find(|&&b| b == name) {
                            return Some((builtin, name_start));
                        }
                        i = name_end;
                    }
                }
            }
            _ => {
                i += 1;
            }
        }
    }
    None
}

fn map_span_to_error(
    user_source: &str,
    wrapped: &WrappedWgsl,
    span_start: Option<usize>,
    raw_message: String,
) -> ShaderError {
    if let Some(pos) = span_start {
        if pos >= wrapped.user_byte_start && pos <= wrapped.user_byte_end {
            let rel = pos - wrapped.user_byte_start;
            let (line, col, snippet) = byte_offset_to_line_col(user_source, rel);
            return ShaderError {
                kind: ShaderKind::Pixel,
                message: raw_message,
                line: Some(line),
                column: Some(col),
                snippet,
            };
        }
        if pos >= wrapped.postamble_shade_call_start && pos <= wrapped.postamble_shade_call_end {
            let msg = if raw_message.contains("shade")
                && (raw_message.contains("no definition") || raw_message.contains("not found"))
            {
                "missing required function 'fn shade(uv: vec2f, color: vec4f) -> vec4f'".to_string()
            } else {
                format!("expected 'fn shade(uv: vec2f, color: vec4f) -> vec4f' ({raw_message})")
            };
            return ShaderError {
                kind: ShaderKind::Pixel,
                message: msg,
                line: None,
                column: None,
                snippet: None,
            };
        }
    }
    ShaderError {
        kind: ShaderKind::Pixel,
        message: raw_message,
        line: None,
        column: None,
        snippet: None,
    }
}

/// Validate WGSL shader source and declared custom uniforms with `naga` using
/// the exact same wrapping, built-in helper library, and error mapping as
/// [`PixelShader::new`].
pub fn validate_wgsl(
    user_source: &str,
    uniforms: &[(String, UniformValue)],
) -> Result<(), ShaderError> {
    wrap_and_validate(user_source, uniforms).map(|_| ())
}

/// Wrap `user_source` with `uniforms` and the built-in helper library, then
/// parse and validate with `naga`.
pub(crate) fn wrap_and_validate(
    user_source: &str,
    uniforms: &[(String, UniformValue)],
) -> Result<WrappedWgsl, ShaderError> {
    let mut scalar_uniforms = Vec::new();
    let mut textures = Vec::new();
    for (name, val) in uniforms {
        if let UniformValue::Texture(tex) = val {
            textures.push(ShaderTextureSlot {
                name: name.clone(),
                texture_id: tex.id(),
                linear: tex.is_linear(),
                repeat: tex.is_repeat(),
                writable: false,
            });
        } else {
            scalar_uniforms.push((name.clone(), *val));
        }
    }
    wrap_and_validate_with_textures(user_source, &scalar_uniforms, &textures)
}

pub(crate) fn wrap_and_validate_with_textures(
    user_source: &str,
    uniforms: &[(String, UniformValue)],
    textures: &[ShaderTextureSlot],
) -> Result<WrappedWgsl, ShaderError> {
    validate_source_length(user_source, ShaderKind::Pixel)?;
    validate_uniforms(uniforms, ShaderKind::Pixel)?;
    validate_texture_slots(textures, &[], ShaderKind::Pixel)?;
    if let Some((builtin, byte_pos)) = find_builtin_helper_collision(user_source) {
        let (line, col, snippet) = byte_offset_to_line_col(user_source, byte_pos);
        return Err(ShaderError {
            kind: ShaderKind::Pixel,
            message: format!(
                "function '{builtin}' collides with a built-in helper of the same name"
            ),
            line: Some(line),
            column: Some(col),
            snippet,
        });
    }

    let wrapped = wrap_wgsl_with_textures(user_source, uniforms, textures);

    let module = match naga::front::wgsl::parse_str(&wrapped.code) {
        Ok(m) => m,
        Err(err) => {
            // Prefer a label span inside the user's code if any label points there.
            let mut best_pos: Option<usize> = None;
            let mut label_note: Option<String> = None;
            for (span, label) in err.labels() {
                if let Some(range) = span.to_range() {
                    let in_user = range.start >= wrapped.user_byte_start
                        && range.start <= wrapped.user_byte_end;
                    if best_pos.is_none() || in_user {
                        best_pos = Some(range.start);
                        if !label.is_empty() {
                            label_note = Some(label.to_string());
                        }
                        if in_user {
                            break;
                        }
                    }
                }
            }
            let base_msg = err.message().to_string();
            let full_msg = match label_note {
                Some(note) if !base_msg.contains(&note) => format!("{base_msg} ({note})"),
                _ => base_msg,
            };
            return Err(map_span_to_error(user_source, &wrapped, best_pos, full_msg));
        }
    };

    let mut validator = naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::empty(),
    );
    if let Err(err) = validator.validate(&module) {
        let mut best_pos: Option<usize> = None;
        let mut best_user_len: Option<usize> = None;
        for (span, _) in err.spans() {
            if let Some(range) = span.to_range() {
                let in_user =
                    range.start >= wrapped.user_byte_start && range.start <= wrapped.user_byte_end;
                if in_user {
                    let span_len = range.end.saturating_sub(range.start);
                    if best_user_len.is_none_or(|prev| span_len <= prev) {
                        best_pos = Some(range.start);
                        best_user_len = Some(span_len);
                    }
                } else if best_pos.is_none() {
                    best_pos = Some(range.start);
                }
            }
        }
        return Err(map_span_to_error(
            user_source,
            &wrapped,
            best_pos,
            format_validation_error(err.as_inner()),
        ));
    }

    Ok(wrapped)
}

pub(crate) fn format_validation_error(err: &naga::valid::ValidationError) -> String {
    use std::error::Error as _;
    let mut parts = vec![err.to_string()];
    let mut current: Option<&dyn std::error::Error> = err.source();
    while let Some(cause) = current {
        let msg = cause.to_string();
        if !msg.is_empty() && parts.last().is_none_or(|prev| prev != &msg) {
            parts.push(msg);
        }
        current = cause.source();
    }
    parts.join(": ")
}

impl Context {
    /// Emit a runtime notice or shader error message once into the captured log
    /// buffer (in desktop/web editors) or `stderr` (in native runs).
    pub(crate) fn report_diagnostic(&mut self, msg: String) {
        if self.captured_logs.is_some() {
            self.println(msg);
        } else {
            eprintln!("{msg}");
        }
    }

    pub(crate) fn report_shader_error_once(&mut self, key: ShaderCacheKey, err: &ShaderError) {
        if self.reported_shader_errors.insert(key) {
            self.report_diagnostic(err.to_string());
        }
    }

    pub(crate) fn report_limit_once(
        &mut self,
        kind: ShaderLimitKind,
        key: ShaderCacheKey,
        msg: String,
    ) {
        if self.reported_limit_errors.insert((kind, key)) {
            self.report_diagnostic(msg);
        }
    }

    pub(crate) fn capture_builtin_uniforms(&self) -> BuiltinUniforms {
        BuiltinUniforms {
            resolution: [self.canvas.0 as f32, self.canvas.1 as f32],
            mouse: [self.mouse_x, self.mouse_y],
            time: self.time(),
            frame: self.frame_count as f32,
            mouse_pressed: if self.mouse_pressed { 1.0 } else { 0.0 },
            progress: self.progress(),
        }
    }

    /// Apply `shader` to everything drawn so far in the current frame.
    ///
    /// Anything drawn after `draw_shader` lands on top of the shaded result,
    /// and multiple `draw_shader` calls chain in order. Output colors are
    /// converted to Hipparchia's 128-level greyscale via Rec. 601 luminance
    /// before any subsequent draws or dithering.
    ///
    /// If `shader` has a WGSL validation error, the error is reported once
    /// (with line numbers relative to the user's shader text) and the canvas is
    /// left unchanged.
    pub fn draw_shader(&mut self, shader: &PixelShader) {
        if shader.is_empty() {
            return;
        }
        let key = shader.cache_key();
        let wgsl = match shader.wrapped_wgsl() {
            Some(code) => code.to_string(),
            None => {
                if let Some(err) = shader.error() {
                    self.report_shader_error_once(key, err);
                }
                return;
            }
        };

        // Resolve bound user textures
        let mut resolved_textures = Vec::with_capacity(shader.textures.len());
        for slot in &shader.textures {
            let Some(idx) = slot.texture_id.checked_sub(1).map(|i| i as usize) else {
                self.report_limit_once(
                    ShaderLimitKind::TextureUnbound,
                    key,
                    format!(
                        "pixel shader skipped: texture '{}' is empty or uninitialized",
                        slot.name
                    ),
                );
                return;
            };
            if idx >= self.host_textures.len() {
                self.report_limit_once(
                    ShaderLimitKind::TextureUnbound,
                    key,
                    format!(
                        "pixel shader skipped: texture '{}' does not exist on this context",
                        slot.name
                    ),
                );
                return;
            }
            resolved_textures.push(TextureBinding {
                texture_idx: idx,
                linear: slot.linear,
                repeat: slot.repeat,
                writable: false,
                visibility: BufferStageVisibility::FRAGMENT,
            });
        }

        if self.frame_gpu_passes >= crate::shader_render::MAX_GPU_PASSES_PER_FRAME {
            self.report_limit_once(
                ShaderLimitKind::FrameGpuPasses,
                key,
                format!(
                    "shader limit exceeded: maximum {} GPU shader passes per frame; skipping draw",
                    crate::shader_render::MAX_GPU_PASSES_PER_FRAME
                ),
            );
            return;
        }
        self.frame_gpu_passes += 1;

        let builtins = self.capture_builtin_uniforms();
        let uniform_bytes = shader.pack_uniforms(builtins);
        let dither_tag = self.active_dither_tag();

        self.flush_geometry_step();
        self.render_steps
            .push(crate::context::PendingRenderStep::Shader(ShaderDraw {
                key,
                wgsl,
                uniform_bytes,
                textures: resolved_textures,
                dither_tag,
            }));
    }

    /// Host-side helper for wasm guests (`hp_shader_new`): create a shader from
    /// WGSL source and return its 1-based handle (`0` is reserved for empty).
    pub fn shader_new(&mut self, source: &str) -> u32 {
        let shader = PixelShader::new(source);
        self.host_shaders.push(shader);
        self.host_shaders.len() as u32
    }

    /// Host-side helper for wasm guests (`hp_shader_uniform`): declare a custom
    /// uniform with its initial value on the shader identified by `id`.
    pub fn shader_uniform(&mut self, id: u32, name: &str, value: UniformValue) {
        if let Some(shader) = id
            .checked_sub(1)
            .and_then(|idx| self.host_shaders.get_mut(idx as usize))
        {
            shader.add_uniform(name, value);
        }
    }

    /// Host-side helper for wasm guests (`hp_shader_set`): update an existing
    /// custom uniform on the shader identified by `id`.
    pub fn shader_set(&mut self, id: u32, name: &str, value: UniformValue) {
        if let Some(shader) = id
            .checked_sub(1)
            .and_then(|idx| self.host_shaders.get_mut(idx as usize))
        {
            shader.set(name, value);
        }
    }

    /// Host-side helper for wasm guests (`hp_draw_shader`): apply the shader
    /// identified by `id` to the current framebuffer.
    pub fn draw_shader_id(&mut self, id: u32) {
        let Some(shader) = id
            .checked_sub(1)
            .and_then(|idx| self.host_shaders.get(idx as usize))
            .cloned()
        else {
            return;
        };
        self.draw_shader(&shader);
    }

    /// Report validation errors for any invalid host-registered shaders (called
    /// by wasm hosts right after `setup()` so broken shaders surface immediately).
    pub fn report_pending_shader_errors(&mut self) {
        let mut errors: Vec<(ShaderCacheKey, ShaderError)> = self
            .host_shaders
            .iter()
            .filter_map(|s| s.error().map(|e| (s.cache_key(), e.clone())))
            .collect();
        errors.extend(
            self.host_render_shaders
                .iter()
                .filter_map(|s| s.error().map(|e| (s.cache_key(), e.clone()))),
        );
        errors.extend(
            self.host_compute_shaders
                .iter()
                .filter_map(|s| s.error().map(|e| (s.cache_key(), e.clone()))),
        );
        for (key, err) in errors {
            self.report_shader_error_once(key, &err);
        }
    }

    /// Emit a single notice when running on the CPU software fallback and a
    /// sketch attempts to use WGSL shaders or GPU textures.
    pub fn report_cpu_shader_fallback_once(&mut self) {
        if !self.cpu_shader_notice_emitted {
            self.cpu_shader_notice_emitted = true;
            self.report_diagnostic(
                "shader notice: WebGPU is unavailable (running on CPU software fallback); WGSL shaders (PixelShader, RenderShader, ComputeShader) and GPU textures are skipped and the canvas is left unchanged."
                    .to_string(),
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::renderer::{
        render_frame_to_rgba, render_frame_to_rgba_cpu, with_test_device, Renderer,
    };

    const IDENTITY_SRC: &str = r#"
fn shade(uv: vec2f, color: vec4f) -> vec4f {
    return color;
}
"#;

    #[test]
    fn uniform_layout_matches_naga_layouter_and_packs_bytes() {
        let uniforms = vec![
            ("a".to_string(), UniformValue::Float(1.5)),
            ("b".to_string(), UniformValue::Vec2([2.0, -3.0])),
            ("c".to_string(), UniformValue::Float(4.25)),
            ("d".to_string(), UniformValue::Vec4([5.0, 6.0, 7.0, 8.0])),
            ("e".to_string(), UniformValue::Float(9.0)),
        ];
        let wrapped = wrap_wgsl(IDENTITY_SRC, &uniforms);
        let module = naga::front::wgsl::parse_str(&wrapped.code).expect("wgsl parse");
        let mut layouter = naga::proc::Layouter::default();
        layouter
            .update(module.to_ctx())
            .expect("naga layouter update");

        // Locate `_HpUniforms` in the parsed naga module and verify every member offset
        let (handle, ty) = module
            .types
            .iter()
            .find(|(_, t)| t.name.as_deref() == Some("_HpUniforms"))
            .expect("_HpUniforms type must exist");
        let naga::TypeInner::Struct { members, span } = &ty.inner else {
            panic!("_HpUniforms must be a struct");
        };
        let (offsets, total_size) = compute_uniform_layout(&uniforms);

        // Built-in header offsets
        assert_eq!(members[0].name.as_deref(), Some("resolution"));
        assert_eq!(members[0].offset, 0);
        assert_eq!(members[1].name.as_deref(), Some("mouse"));
        assert_eq!(members[1].offset, 8);
        assert_eq!(members[2].name.as_deref(), Some("time"));
        assert_eq!(members[2].offset, 16);
        assert_eq!(members[3].name.as_deref(), Some("frame"));
        assert_eq!(members[3].offset, 20);
        assert_eq!(members[4].name.as_deref(), Some("mouse_pressed"));
        assert_eq!(members[4].offset, 24);
        assert_eq!(members[5].name.as_deref(), Some("progress"));
        assert_eq!(members[5].offset, 28);

        // Custom field offsets match naga's computed offsets exactly
        for (idx, (name, _)) in uniforms.iter().enumerate() {
            let member = &members[6 + idx];
            assert_eq!(member.name.as_deref(), Some(name.as_str()));
            assert_eq!(
                member.offset as usize, offsets[idx],
                "offset mismatch for uniform '{name}'"
            );
        }
        assert!(
            total_size >= *span as usize && total_size >= layouter[handle].size as usize,
            "packed buffer size {total_size} must cover WGSL struct span {span}"
        );
        assert_eq!(total_size % 16, 0, "uniform buffer must be 16-byte aligned");

        // Verify exact little-endian packed float values
        let builtins = BuiltinUniforms {
            resolution: [128.0, 64.0],
            mouse: [32.0, 16.0],
            time: 2.5,
            frame: 15.0,
            mouse_pressed: 1.0,
            progress: 0.75,
        };
        let bytes = pack_uniform_buffer(builtins, &uniforms);
        assert_eq!(bytes.len(), total_size);
        let read_f32 = |off: usize| f32::from_le_bytes(bytes[off..off + 4].try_into().unwrap());
        assert_eq!(read_f32(0), 128.0);
        assert_eq!(read_f32(4), 64.0);
        assert_eq!(read_f32(8), 32.0);
        assert_eq!(read_f32(12), 16.0);
        assert_eq!(read_f32(16), 2.5);
        assert_eq!(read_f32(20), 15.0);
        assert_eq!(read_f32(24), 1.0);
        assert_eq!(read_f32(28), 0.75);
        assert_eq!(read_f32(offsets[0]), 1.5);
        assert_eq!(read_f32(offsets[1]), 2.0);
        assert_eq!(read_f32(offsets[1] + 4), -3.0);
        assert_eq!(read_f32(offsets[2]), 4.25);
        assert_eq!(read_f32(offsets[3]), 5.0);
        assert_eq!(read_f32(offsets[3] + 4), 6.0);
        assert_eq!(read_f32(offsets[3] + 8), 7.0);
        assert_eq!(read_f32(offsets[3] + 12), 8.0);
        assert_eq!(read_f32(offsets[4]), 9.0);
    }

    #[test]
    fn wgsl_error_reports_user_relative_line_numbers() {
        // Line 1: empty
        // Line 2: fn shade...
        // Line 3: let x = missing_var;
        // Line 4: return color;
        // Line 5: }
        let src = "\nfn shade(uv: vec2f, color: vec4f) -> vec4f {\n    let x = missing_var;\n    return color;\n}\n";
        let shader = PixelShader::new(src);
        let err = shader.error().expect("broken shader must report error");
        assert_eq!(
            err.line,
            Some(3),
            "error should point to user line 3, got: {err}"
        );
        assert!(err.column.is_some());
        assert!(
            err.to_string().contains("line 3"),
            "Display should include user line 3: {err}"
        );

        // Syntax error on line 2
        let syntax_src = "fn shade(uv: vec2f, color: vec4f) -> vec4f {\n    return @@@;\n}\n";
        let syntax_shader = PixelShader::new(syntax_src);
        let err2 = syntax_shader.error().expect("syntax error must fail");
        assert_eq!(
            err2.line,
            Some(2),
            "syntax error should point to line 2, got: {err2}"
        );

        // Missing shade function
        let missing_src = "fn helper(x: f32) -> f32 { return x; }\n";
        let missing_shader = PixelShader::new(missing_src);
        let err3 = missing_shader.error().expect("missing shade must fail");
        assert!(
            err3.message.contains("shade"),
            "missing shade error should mention 'shade', got: {err3}"
        );
    }

    #[test]
    fn validate_wgsl_preserves_naga_validation_root_cause() {
        let src = "fn shade(uv: vec2f, color: vec4f) -> vec4f {\n    let g = uv.x;\n    return vec3f(g, g, g);\n}\n";
        let err = validate_wgsl(src, &[]).expect_err("vec3f return in vec4f fn must fail");
        let lower = err.message.to_ascii_lowercase();
        assert!(
            lower.contains("return") && lower.contains("does not match"),
            "expected naga root cause in message, got: {}",
            err.message
        );
        assert_eq!(
            err.line,
            Some(3),
            "expected error line to point to return statement (line 3), got: {err}"
        );
    }

    #[test]
    fn builtin_helper_collision_reports_clear_error_with_name_and_line() {
        for helper in [
            "simplex2d",
            "sdf_circle",
            "sdf_smooth_union",
            "canvas",
            "hash21",
            "remap",
            "fbm_loop2d",
        ] {
            let src = format!(
                "// line 1 comment mentioning fn {helper}\n/* nested /* fn {helper} */ comment */\nfn {helper}(x: f32) -> f32 {{ return x; }}\nfn shade(uv: vec2f, color: vec4f) -> vec4f {{ return color; }}\n"
            );
            let shader = PixelShader::new(src);
            let err = shader
                .error()
                .unwrap_or_else(|| panic!("expected collision error for '{helper}'"));
            assert_eq!(
                err.line,
                Some(3),
                "collision for '{helper}' must report line 3: {err}"
            );
            assert!(
                err.message.contains("built-in helper") && err.message.contains(helper),
                "collision message for '{helper}' must name helper and say it collides: {err}"
            );
        }

        // Comment-only mention must NOT trigger false positive
        let comment_only = "// fn simplex2d() {}\n/* fn sdf_circle() {} */\nfn shade(uv: vec2f, color: vec4f) -> vec4f { return color; }\n";
        assert!(
            PixelShader::new(comment_only).is_valid(),
            "comments must not trigger helper collision"
        );
    }

    #[test]
    fn all_builtin_helpers_exist_and_validate_fast() {
        let start = std::time::Instant::now();
        let shader = PixelShader::new(IDENTITY_SRC);
        let elapsed = start.elapsed();
        assert!(
            shader.is_valid(),
            "identity shader failed: {:?}",
            shader.error()
        );

        // Verify every documented helper name appears as a `fn <name>(` in the wrapped WGSL
        let wrapped = shader.wrapped_wgsl().unwrap();
        for &name in BUILTIN_HELPER_NAMES {
            let sig = format!("fn {name}(");
            assert!(
                wrapped.contains(&sig),
                "declared built-in helper '{name}' is missing from wrapped WGSL"
            );
        }
        // Keep creation time reasonable even in unoptimized debug builds
        assert!(
            elapsed.as_millis() < 500,
            "PixelShader::new took unexpectedly long: {elapsed:?}"
        );
    }

    #[test]
    fn uniform_name_validation_rejects_invalid_and_reserved_names() {
        assert!(PixelShader::new(IDENTITY_SRC)
            .uniform("", 1.0)
            .error()
            .is_some());
        assert!(PixelShader::new(IDENTITY_SRC)
            .uniform("1bad", 1.0)
            .error()
            .is_some());
        assert!(PixelShader::new(IDENTITY_SRC)
            .uniform("time", 1.0)
            .error()
            .is_some());
        assert!(PixelShader::new(IDENTITY_SRC)
            .uniform("progress", 1.0)
            .error()
            .is_some());
        assert!(PixelShader::new(IDENTITY_SRC)
            .uniform("_hp_x", 1.0)
            .error()
            .is_some());
        assert!(PixelShader::new(IDENTITY_SRC)
            .uniform("radius", 0.5)
            .is_valid());
    }

    #[test]
    fn context_time_and_progress_are_deterministic() {
        let mut h = Context::new(32, 32);
        assert_eq!(h.progress(), 0.0);
        h.dur(10);
        h.frame_count = 1;
        assert!((h.progress() - 0.0).abs() < 1e-6);
        assert!((h.time() - 0.0).abs() < 1e-6);
        h.frame_count = 6;
        assert!((h.progress() - 0.5).abs() < 1e-6);
        h.frame_count = 10;
        assert!((h.progress() - 0.9).abs() < 1e-6);
        h.frame_count = 11;
        assert!((h.progress() - 0.0).abs() < 1e-6);

        // save_gif fps controls deterministic time step
        h.set_gif_io_enabled(false);
        h.save_gif(20, 60, crate::GifMode::EveryFrame);
        h.frame_count = 21;
        assert!((h.time() - 1.0).abs() < 1e-6);
    }

    #[test]
    fn cpu_fallback_skips_shaders_and_notices_once() {
        let mut h = Context::new(16, 16);
        h.enable_log_capture();
        let shader = PixelShader::new(
            "fn shade(uv: vec2f, color: vec4f) -> vec4f { return vec4f(1.0) - color; }",
        );
        h.background(0);
        h.no_stroke();
        h.fill(127);
        h.rect(0.0, 0.0, 8.0, 16.0);
        h.draw_shader(&shader);

        let frame = h.take_frame_commands();
        let (rgba, skipped) = render_frame_to_rgba_cpu((16, 16), &frame, h.images());
        assert!(skipped, "CPU fallback must report skipped shaders");
        // Left pixel stays white (uninverted), right pixel stays black
        assert_eq!(&rgba[0..4], &[255, 255, 255, 255]);
        let right = (8 * 16 + 12) * 4;
        assert_eq!(&rgba[right..right + 4], &[0, 0, 0, 255]);

        // Notice emitted once, not per frame
        h.report_cpu_shader_fallback_once();
        h.report_cpu_shader_fallback_once();
        h.report_cpu_shader_fallback_once();
        let logs = h.take_logs();
        assert_eq!(logs.len(), 1);
        assert!(logs[0].contains("CPU") || logs[0].contains("WebGPU"));
    }

    #[test]
    fn gpu_pixel_shader_transforms_pixels_mid_frame_and_chains() {
        with_test_device(|device, queue| {
            let mut h = Context::new(32, 32);
            h.set_gpu(device.clone(), queue.clone());
            let mut renderer = Renderer::new(device, wgpu::TextureFormat::Rgba8Unorm);

            let invert = PixelShader::new(
                "fn shade(uv: vec2f, color: vec4f) -> vec4f { return vec4f(1.0 - color.rgb, 1.0); }",
            );
            let scale = PixelShader::new(
                "fn shade(uv: vec2f, color: vec4f) -> vec4f { return vec4f(color.rgb * u.factor, 1.0); }",
            )
            .uniform("factor", 0.5);

            // Frame 1: draw black bg + white left rect -> invert -> scale(0.5) -> draw white top-right rect on top
            h.frame_count = 1;
            h.background(0);
            h.no_stroke();
            h.fill(127);
            h.rect(0.0, 0.0, 16.0, 32.0);
            h.draw_shader(&invert); // left becomes 0, right becomes 127
            h.draw_shader(&scale); // left stays 0, right becomes ~64 (byte ~128)
                                   // Drawn AFTER shaders: lands on top untouched (pure white 255)
            h.fill(127);
            h.rect(20.0, 4.0, 8.0, 8.0);

            let frame = h.take_frame_commands();
            let rgba = render_frame_to_rgba(
                device,
                queue,
                &mut renderer,
                (32, 32),
                &frame,
                h.images(),
                h.buffers(),
                h.textures(),
            )
            .expect("render failed");

            let px = |x: u32, y: u32| -> [u8; 4] {
                let i = ((y * 32 + x) * 4) as usize;
                [rgba[i], rgba[i + 1], rgba[i + 2], rgba[i + 3]]
            };
            // Left half: white -> inverted to black -> scaled -> black
            assert_eq!(px(4, 16), [0, 0, 0, 255]);
            // Right half (outside overlay): black -> inverted to white -> scaled 0.5 -> ~128 gray
            let mid = px(24, 24);
            assert_eq!(mid[0], mid[1]);
            assert_eq!(mid[1], mid[2]);
            assert!(
                (mid[0] as i32 - 128).abs() <= 2,
                "expected ~128 gray, got {mid:?}"
            );
            // Top-right overlay drawn AFTER shaders: pure white untouched
            assert_eq!(px(24, 8), [255, 255, 255, 255]);
        });
    }

    #[test]
    fn gpu_canvas_sampling_uniforms_and_greyscale_conversion() {
        with_test_device(|device, queue| {
            let mut h = Context::new(32, 32);
            h.set_gpu(device.clone(), queue.clone());
            let mut renderer = Renderer::new(device, wgpu::TextureFormat::Rgba8Unorm);

            // 1) Horizontal flip via canvas(uv) inside non-uniform control flow
            let flip = PixelShader::new(
                r#"
                fn shade(uv: vec2f, color: vec4f) -> vec4f {
                    if (uv.x < 0.5) {
                        return canvas(vec2f(1.0 - uv.x, uv.y));
                    }
                    return canvas(vec2f(1.0 - uv.x, uv.y));
                }
                "#,
            );
            h.frame_count = 1;
            h.background(0);
            h.no_stroke();
            h.fill(127);
            h.rect(0.0, 0.0, 16.0, 32.0);
            h.draw_shader(&flip);
            let frame = h.take_frame_commands();
            let rgba = render_frame_to_rgba(
                device,
                queue,
                &mut renderer,
                (32, 32),
                &frame,
                h.images(),
                h.buffers(),
                h.textures(),
            )
            .expect("flip render");
            let left = ((16 * 32 + 4) * 4) as usize;
            let right = ((16 * 32 + 28) * 4) as usize;
            assert_eq!(&rgba[left..left + 4], &[0, 0, 0, 255]);
            assert_eq!(&rgba[right..right + 4], &[255, 255, 255, 255]);

            // 2) Color -> Rec. 601 greyscale quantization + custom vec4 uniform + built-ins
            let mut color_shader = PixelShader::new(
                r#"
                fn shade(uv: vec2f, color: vec4f) -> vec4f {
                    let ok_res = abs(u.resolution.x - 32.0) < 0.01 && abs(u.resolution.y - 32.0) < 0.01;
                    let ok_mouse = abs(u.mouse.x - 10.0) < 0.01 && abs(u.mouse.y - 20.0) < 0.01;
                    let ok_pressed = abs(u.mouse_pressed - 1.0) < 0.01;
                    let ok_frame = abs(u.frame - 5.0) < 0.01;
                    let ok_progress = abs(u.progress - 0.4) < 0.01;
                    let ok_v2 = abs(u.offset.x - 0.25) < 0.01 && abs(u.offset.y - 0.75) < 0.01;
                    if (ok_res && ok_mouse && ok_pressed && ok_frame && ok_progress && ok_v2) {
                        return u.tint;
                    }
                    return vec4f(0.0, 0.0, 0.0, 1.0);
                }
                "#,
            )
            .uniform("offset", [0.25, 0.75])
            .uniform("tint", [1.0, 0.0, 0.0, 1.0]); // pure red -> luma 0.299 -> level 38 -> byte 76

            color_shader.set("tint", [1.0, 0.0, 0.0, 1.0]);
            h.dur(10);
            h.frame_count = 5; // progress = 4/10 = 0.4
            h.mouse_x = 10.0;
            h.mouse_y = 20.0;
            h.mouse_pressed = true;
            h.background(0);
            h.draw_shader(&color_shader);
            let frame = h.take_frame_commands();
            let rgba = render_frame_to_rgba(
                device,
                queue,
                &mut renderer,
                (32, 32),
                &frame,
                h.images(),
                h.buffers(),
                h.textures(),
            )
            .expect("uniforms render");
            // 0.299 * 127 = 37.973 -> round = 38 -> 38/127 * 255 = 76.299 -> 76
            let p = &rgba[0..4];
            assert_eq!(p[0], p[1]);
            assert_eq!(p[1], p[2]);
            assert_eq!(p[3], 255);
            assert!(
                (p[0] as i32 - 76).abs() <= 1,
                "pure red should convert via Rec. 601 luma to ~76 gray, got {p:?}"
            );
        });
    }

    #[test]
    fn gpu_broken_shader_logs_once_and_preserves_canvas() {
        with_test_device(|device, queue| {
            let mut h = Context::new(16, 16);
            h.enable_log_capture();
            h.set_gpu(device.clone(), queue.clone());
            let mut renderer = Renderer::new(device, wgpu::TextureFormat::Rgba8Unorm);

            let broken =
                PixelShader::new("fn shade(uv: vec2f, color: vec4f) -> vec4f { return nope; }");
            assert!(!broken.is_valid());

            for f in 1..=3 {
                h.frame_count = f;
                h.background(100);
                h.draw_shader(&broken);
                let frame = h.take_frame_commands();
                let rgba = render_frame_to_rgba(
                    device,
                    queue,
                    &mut renderer,
                    (16, 16),
                    &frame,
                    h.images(),
                    h.buffers(),
                    h.textures(),
                )
                .expect("render with broken shader must not fail");
                // Canvas still has background(100) (~201)
                assert!((rgba[0] as i32 - 201).abs() <= 1);
            }
            let logs = h.take_logs();
            assert_eq!(
                logs.len(),
                1,
                "broken shader error must only be logged once: {logs:?}"
            );
            assert!(logs[0].contains("line 1"));
        });
    }

    #[test]
    fn gpu_builtin_noise_hash_and_loop_helpers_invariants() {
        // Evaluates every hash, noise, fractal, warp, and seamless-loop helper
        // across all 32x32 pixels: outputs white (255) if EVERY invariant holds
        // at that pixel, black (0) if any invariant fails.
        let shader = PixelShader::new(
            r#"
            fn in01(v: f32) -> bool { return v >= -1e-4 && v <= 1.0 + 1e-4; }
            fn in11(v: f32) -> bool { return v >= -1.0 - 1e-4 && v <= 1.0 + 1e-4; }

            fn shade(uv: vec2f, color: vec4f) -> vec4f {
                let p2 = uv * 7.3 + vec2f(1.2, 3.4);
                let p3 = vec3f(p2, 2.7);
                let p4 = vec4f(p3, 0.9);
                var ok = true;

                // Hashes in [0, 1]
                ok = ok && in01(hash11(p2.x));
                ok = ok && in01(hash21(p2));
                ok = ok && in01(hash31(p3));
                let h12 = hash12(p2.x);
                ok = ok && in01(h12.x) && in01(h12.y);
                let h22 = hash22(p2);
                ok = ok && in01(h22.x) && in01(h22.y);
                let h32 = hash32(p3);
                ok = ok && in01(h32.x) && in01(h32.y);
                let h13 = hash13(p2.x);
                ok = ok && in01(h13.x) && in01(h13.y) && in01(h13.z);
                let h23 = hash23(p2);
                ok = ok && in01(h23.x) && in01(h23.y) && in01(h23.z);
                let h33 = hash33(p3);
                ok = ok && in01(h33.x) && in01(h33.y) && in01(h33.z);

                // Noise ranges
                ok = ok && in11(simplex2d(p2));
                ok = ok && in11(simplex3d(p3));
                ok = ok && in11(simplex4d(p4));
                ok = ok && in11(perlin2d(p2));
                ok = ok && in11(perlin3d(p3));
                ok = ok && in01(value_noise2d(p2));
                ok = ok && in01(value_noise3d(p3));

                // Worley F1 <= F2 and >= 0
                let w2 = worley2d(p2);
                ok = ok && w2.x >= 0.0 && w2.y >= w2.x;
                let w3 = worley3d(p3);
                ok = ok && w3.x >= 0.0 && w3.y >= w3.x;

                // Fractals & domain warp ranges
                ok = ok && in11(fbm2d(p2, 4, 2.0, 0.5));
                ok = ok && in11(fbm3d(p3, 3, 2.0, 0.5));
                ok = ok && in01(ridged2d(p2, 4, 2.0, 0.5));
                ok = ok && in01(turbulence2d(p2, 4, 2.0, 0.5));
                ok = ok && in11(domain_warp2d(p2, 1.5, 3, 2.0, 0.5));

                // Seamless loop equality at progress 0.0 and 1.0
                let sl0 = simplex_loop2d(p2, 0.0, 0.8);
                let sl1 = simplex_loop2d(p2, 1.0, 0.8);
                ok = ok && in11(sl0) && abs(sl0 - sl1) < 1e-4;

                let fl0 = fbm_loop2d(p2, 0.0, 0.8, 3, 2.0, 0.5);
                let fl1 = fbm_loop2d(p2, 1.0, 0.8, 3, 2.0, 0.5);
                ok = ok && in11(fl0) && abs(fl0 - fl1) < 1e-4;

                return select(vec4f(0.0, 0.0, 0.0, 1.0), vec4f(1.0, 1.0, 1.0, 1.0), ok);
            }
            "#,
        );
        assert!(
            shader.is_valid(),
            "noise test shader invalid: {:?}",
            shader.error()
        );

        with_test_device(|device, queue| {
            let mut h = Context::new(32, 32);
            h.set_gpu(device.clone(), queue.clone());
            let mut renderer = Renderer::new(device, wgpu::TextureFormat::Rgba8Unorm);
            h.frame_count = 1;
            h.background(0);
            h.draw_shader(&shader);
            let frame = h.take_frame_commands();
            let rgba = render_frame_to_rgba(
                device,
                queue,
                &mut renderer,
                (32, 32),
                &frame,
                h.images(),
                h.buffers(),
                h.textures(),
            )
            .expect("noise helper render");
            for (i, px) in rgba.as_chunks::<4>().0.iter().enumerate() {
                assert_eq!(
                    px,
                    &[255, 255, 255, 255],
                    "noise/hash/loop invariant failed at pixel {i}"
                );
            }

            // Also confirm simplex_loop2d actually varies spatially and across progress
            let vis = PixelShader::new(
                "fn shade(uv: vec2f, color: vec4f) -> vec4f { let v = 0.5 + 0.5 * fbm_loop2d(uv * 4.0, u.progress, 0.8, 3, 2.0, 0.5); return vec4f(v, v, v, 1.0); }",
            );
            h.dur(4);
            h.frame_count = 1; // progress = 0.0
            h.draw_shader(&vis);
            let f0 = h.take_frame_commands();
            let r0 = render_frame_to_rgba(
                device,
                queue,
                &mut renderer,
                (32, 32),
                &f0,
                h.images(),
                h.buffers(),
                h.textures(),
            )
            .unwrap();

            h.frame_count = 2; // progress = 0.25
            h.draw_shader(&vis);
            let f1 = h.take_frame_commands();
            let r1 = render_frame_to_rgba(
                device,
                queue,
                &mut renderer,
                (32, 32),
                &f1,
                h.images(),
                h.buffers(),
                h.textures(),
            )
            .unwrap();

            h.frame_count = 5; // progress = 0.0 again (wraps modulo dur)
            h.draw_shader(&vis);
            let f4 = h.take_frame_commands();
            let r4 = render_frame_to_rgba(
                device,
                queue,
                &mut renderer,
                (32, 32),
                &f4,
                h.images(),
                h.buffers(),
                h.textures(),
            )
            .unwrap();

            assert_ne!(
                r0, r1,
                "looping fbm should animate between progress 0.0 and 0.25"
            );
            assert_eq!(
                r0, r4,
                "looping fbm must match identically after one full dur cycle"
            );
        });
    }

    #[test]
    fn gpu_builtin_sdf_and_math_helpers_invariants() {
        let shader = PixelShader::new(
            r#"
            fn near(a: f32, b: f32, eps: f32) -> bool { return abs(a - b) <= eps; }

            fn shade(uv: vec2f, color: vec4f) -> vec4f {
                var ok = true;

                // Two overlapping circles at (-0.2, 0) and (+0.2, 0), radius 0.3
                let p_left = vec2f(-0.35, 0.0);    // inside c1 only
                let p_mid  = vec2f( 0.00, 0.0);    // inside both
                let p_right = vec2f(0.35, 0.0);    // inside c2 only
                let p_out  = vec2f( 0.80, 0.0);    // outside both

                let c1_l = sdf_circle(sdf_translate(p_left,  vec2f(-0.2, 0.0)), 0.3);
                let c2_l = sdf_circle(sdf_translate(p_left,  vec2f( 0.2, 0.0)), 0.3);
                let c1_m = sdf_circle(sdf_translate(p_mid,   vec2f(-0.2, 0.0)), 0.3);
                let c2_m = sdf_circle(sdf_translate(p_mid,   vec2f( 0.2, 0.0)), 0.3);
                let c1_r = sdf_circle(sdf_translate(p_right, vec2f(-0.2, 0.0)), 0.3);
                let c2_r = sdf_circle(sdf_translate(p_right, vec2f( 0.2, 0.0)), 0.3);
                let c1_o = sdf_circle(sdf_translate(p_out,   vec2f(-0.2, 0.0)), 0.3);
                let c2_o = sdf_circle(sdf_translate(p_out,   vec2f( 0.2, 0.0)), 0.3);

                // Union: negative on left, mid, right; positive outside
                ok = ok && sdf_union(c1_l, c2_l) < 0.0 && sdf_union(c1_m, c2_m) < 0.0
                        && sdf_union(c1_r, c2_r) < 0.0 && sdf_union(c1_o, c2_o) > 0.0;

                // Intersection: negative only at mid; positive elsewhere
                ok = ok && sdf_intersect(c1_l, c2_l) > 0.0 && sdf_intersect(c1_m, c2_m) < 0.0
                        && sdf_intersect(c1_r, c2_r) > 0.0 && sdf_intersect(c1_o, c2_o) > 0.0;

                // Subtraction (carve c1 out of c2): negative only at right
                ok = ok && sdf_subtract(c1_l, c2_l) > 0.0 && sdf_subtract(c1_m, c2_m) > 0.0
                        && sdf_subtract(c1_r, c2_r) < 0.0 && sdf_subtract(c1_o, c2_o) > 0.0;

                // XOR: negative at left & right, positive at mid & outside
                ok = ok && sdf_xor(c1_l, c2_l) < 0.0 && sdf_xor(c1_m, c2_m) > 0.0
                        && sdf_xor(c1_r, c2_r) < 0.0 && sdf_xor(c1_o, c2_o) > 0.0;

                // Smooth union (polynomial & exponential): k=0 == min, and always <= min for k > 0
                let a = (uv.x - 0.5) * 2.0;
                let b = (uv.y - 0.5) * 2.0;
                let hard_min = min(a, b);
                let hard_max = max(a, b);
                ok = ok && near(sdf_smooth_union(a, b, 0.0), hard_min, 1e-5);
                ok = ok && sdf_smooth_union(a, b, 0.3) <= hard_min + 1e-5;
                ok = ok && near(sdf_smooth_union_exp(a, b, 0.0), hard_min, 1e-5);
                ok = ok && sdf_smooth_union_exp(a, b, 0.3) <= hard_min + 1e-5;
                ok = ok && near(sdf_smooth_intersect(a, b, 0.0), hard_max, 1e-5);
                ok = ok && sdf_smooth_intersect(a, b, 0.3) >= hard_max - 1e-5;
                ok = ok && near(sdf_smooth_subtract(a, b, 0.0), max(-a, b), 1e-5);
                ok = ok && sdf_smooth_subtract(a, b, 0.3) >= max(-a, b) - 1e-5;

                // Other primitives, shaping, edge helper, space ops
                ok = ok && near(sdf_box(vec2f(0.0, 0.0), vec2f(0.5, 0.25)), -0.25, 1e-5);
                ok = ok && sdf_rounded_box(vec2f(0.49, 0.49), vec2f(0.5, 0.5), 0.2) > 0.0;
                ok = ok && near(sdf_segment(vec2f(0.5, 0.3), vec2f(0.0, 0.0), vec2f(1.0, 0.0)), 0.3, 1e-5);
                ok = ok && near(sdf_ring(vec2f(0.5, 0.0), 0.5, 0.1), -0.05, 1e-5);
                ok = ok && near(sdf_round(0.2, 0.05), 0.15, 1e-5);
                ok = ok && near(sdf_onion(0.0, 0.05), -0.05, 1e-5);
                ok = ok && near(sdf_fill(-0.1, 0.0), 1.0, 1e-5) && near(sdf_fill(0.1, 0.0), 0.0, 1e-5);
                ok = ok && sdf_fill(0.0, 0.05) > 0.45 && sdf_fill(0.0, 0.05) < 0.55;

                // Scale with distance correction
                let scaled_d = sdf_scale_dist(sdf_circle(sdf_scale_point(vec2f(0.5, 0.0), 2.0), 0.1), 2.0);
                ok = ok && near(scaled_d, 0.3, 1e-5); // radius 0.1 * 2 = 0.2; dist from 0.5 is 0.3

                // Mirror & rotate
                let rot_p = sdf_rotate(vec2f(0.0, 1.0), 1.5707963); // shape rotated +90deg -> sample rotated -90deg -> (1, 0)
                ok = ok && near(rot_p.x, 1.0, 1e-4) && near(rot_p.y, 0.0, 1e-4);
                ok = ok && near(sdf_mirror_x(vec2f(-0.3, -0.4)).x, 0.3, 1e-5);
                ok = ok && near(sdf_mirror_y(vec2f(-0.3, -0.4)).y, 0.4, 1e-5);
                ok = ok && near(sdf_mirror(vec2f(-0.3, -0.4)).x, 0.3, 1e-5)
                        && near(sdf_mirror(vec2f(-0.3, -0.4)).y, 0.4, 1e-5);

                // Infinite repetition is strictly periodic
                let spacing = vec2f(0.25, 0.5);
                let rp0 = sdf_repeat(uv, spacing);
                let rp1 = sdf_repeat(uv + spacing, spacing);
                let rp2 = sdf_repeat(uv - vec2f(0.5, 1.0), spacing);
                ok = ok && length(rp0 - rp1) < 1e-4 && length(rp0 - rp2) < 1e-4;
                // Limited repetition repeats inside -limit..=limit and stops outside
                let rl_in = sdf_repeat_limited(vec2f(0.25, 0.0), vec2f(0.25, 0.0), vec2f(1.0, 0.0));
                let rl_out = sdf_repeat_limited(vec2f(0.75, 0.0), vec2f(0.25, 0.0), vec2f(1.0, 0.0));
                ok = ok && near(rl_in.x, 0.0, 1e-5) && near(rl_out.x, 0.5, 1e-5);

                // Math, polar, pingpong, luminance, easing
                ok = ok && near(remap(5.0, 0.0, 10.0, -1.0, 1.0), 0.0, 1e-5);
                let r90 = rotate2d(vec2f(1.0, 0.0), 1.5707963);
                ok = ok && near(r90.x, 0.0, 1e-4) && near(r90.y, 1.0, 1e-4);
                let pt = vec2f(0.3, -0.4);
                let rt = from_polar(to_polar(pt));
                ok = ok && length(rt - pt) < 1e-4;
                ok = ok && near(pingpong(0.0, 1.0), 0.0, 1e-5)
                        && near(pingpong(0.5, 1.0), 0.5, 1e-5)
                        && near(pingpong(1.5, 1.0), 0.5, 1e-5)
                        && near(pingpong(2.0, 1.0), 0.0, 1e-5);
                ok = ok && near(luminance(vec3f(1.0, 0.0, 0.0)), 0.299, 1e-4);

                // Easing endpoints & monotonicity at 0.0, 0.5, 1.0
                ok = ok && near(ease_in_quad(0.0), 0.0, 1e-5) && near(ease_in_quad(1.0), 1.0, 1e-5) && near(ease_in_quad(0.5), 0.25, 1e-5);
                ok = ok && near(ease_out_quad(0.0), 0.0, 1e-5) && near(ease_out_quad(1.0), 1.0, 1e-5) && near(ease_out_quad(0.5), 0.75, 1e-5);
                ok = ok && near(ease_in_out_quad(0.0), 0.0, 1e-5) && near(ease_in_out_quad(0.5), 0.5, 1e-5) && near(ease_in_out_quad(1.0), 1.0, 1e-5);
                ok = ok && near(ease_in_cubic(0.0), 0.0, 1e-5) && near(ease_in_cubic(0.5), 0.125, 1e-5) && near(ease_in_cubic(1.0), 1.0, 1e-5);
                ok = ok && near(ease_out_cubic(0.0), 0.0, 1e-5) && near(ease_out_cubic(0.5), 0.875, 1e-5) && near(ease_out_cubic(1.0), 1.0, 1e-5);
                ok = ok && near(ease_in_out_cubic(0.0), 0.0, 1e-5) && near(ease_in_out_cubic(0.5), 0.5, 1e-5) && near(ease_in_out_cubic(1.0), 1.0, 1e-5);
                ok = ok && near(ease_in_sine(0.0), 0.0, 1e-5) && near(ease_in_sine(1.0), 1.0, 1e-5);
                ok = ok && near(ease_out_sine(0.0), 0.0, 1e-5) && near(ease_out_sine(1.0), 1.0, 1e-5);
                ok = ok && near(ease_in_out_sine(0.0), 0.0, 1e-5) && near(ease_in_out_sine(0.5), 0.5, 1e-5) && near(ease_in_out_sine(1.0), 1.0, 1e-5);
                ok = ok && near(ease_in_expo(0.0), 0.0, 1e-5) && near(ease_in_expo(1.0), 1.0, 1e-5);
                ok = ok && near(ease_out_expo(0.0), 0.0, 1e-5) && near(ease_out_expo(1.0), 1.0, 1e-5);
                ok = ok && near(ease_in_out_expo(0.0), 0.0, 1e-5) && near(ease_in_out_expo(0.5), 0.5, 1e-5) && near(ease_in_out_expo(1.0), 1.0, 1e-5);

                return select(vec4f(0.0, 0.0, 0.0, 1.0), vec4f(1.0, 1.0, 1.0, 1.0), ok);
            }
            "#,
        );
        assert!(
            shader.is_valid(),
            "sdf/math test shader invalid: {:?}",
            shader.error()
        );

        with_test_device(|device, queue| {
            let mut h = Context::new(16, 16);
            h.set_gpu(device.clone(), queue.clone());
            let mut renderer = Renderer::new(device, wgpu::TextureFormat::Rgba8Unorm);
            h.frame_count = 1;
            h.background(0);
            h.draw_shader(&shader);
            let frame = h.take_frame_commands();
            let rgba = render_frame_to_rgba(
                device,
                queue,
                &mut renderer,
                (16, 16),
                &frame,
                h.images(),
                h.buffers(),
                h.textures(),
            )
            .expect("sdf/math helper render");
            for (i, px) in rgba.as_chunks::<4>().0.iter().enumerate() {
                assert_eq!(
                    px,
                    &[255, 255, 255, 255],
                    "sdf/math invariant failed at pixel {i}"
                );
            }
        });
    }

    #[test]
    fn gpu_draw_shader_preserves_highlight_pixels_and_mask_through_dither() {
        use crate::{DitherAlgorithm, HighlightColor};

        let invert = PixelShader::new(
            "fn shade(uv: vec2f, color: vec4f) -> vec4f { return vec4f(1.0 - color.rgb, 1.0); }",
        );
        assert!(invert.is_valid());

        with_test_device(|device, queue| {
            let mut renderer = Renderer::new(device, wgpu::TextureFormat::Rgba8Unorm);

            for dither_opt in [
                None,
                Some((DitherAlgorithm::Bayer, 2)),
                Some((DitherAlgorithm::Floyd, 2)),
            ] {
                let mut h = Context::new(32, 32);
                h.set_gpu(device.clone(), queue.clone());
                if let Some((algo, colors)) = dither_opt {
                    h.dither(algo, colors);
                }
                h.frame_count = 1;
                h.background(0); // black -> inverted by shader to white (255)
                h.no_stroke();
                h.highlight(HighlightColor::Blue); // #0000ff -> must stay exact Blue
                h.rect(8.0, 8.0, 16.0, 16.0);
                h.draw_shader(&invert);
                // Gray rect drawn AFTER draw_shader over part of the highlight -> clears mask!
                h.fill(64);
                h.rect(18.0, 18.0, 6.0, 6.0);

                let frame = h.take_frame_commands();
                let rgba = render_frame_to_rgba(
                    device,
                    queue,
                    &mut renderer,
                    (32, 32),
                    &frame,
                    h.images(),
                    h.buffers(),
                    h.textures(),
                )
                .expect("shader+highlight render failed");

                let px = |x: usize, y: usize| -> &[u8] {
                    let i = (y * 32 + x) * 4;
                    &rgba[i..i + 4]
                };
                // Background was black -> inverted by shader to white
                assert_eq!(
                    px(2, 2),
                    &[255, 255, 255, 255],
                    "gray background should be inverted by shader (dither={dither_opt:?})"
                );
                // Uncovered highlight pixel (12, 12) stays exact Blue #0000ff
                assert_eq!(
                    px(12, 12),
                    &[0, 0, 255, 255],
                    "highlight pixel must remain untouched by draw_shader and dither (dither={dither_opt:?})"
                );
                // Post-shader gray overlay on (20, 20) cleared mask and is achromatic gray
                let ov = px(20, 20);
                assert_eq!(ov[0], ov[1], "post-shader gray overlay must be achromatic");
                assert_eq!(ov[1], ov[2], "post-shader gray overlay must be achromatic");
            }
        });
    }

    #[test]
    fn gpu_canvas_sampler_uses_nearest_with_no_intermediate_colors() {
        // Sample the top-left 2x2 black/white checkerboard at 2x magnification
        // via `canvas(uv * 0.5)`. Linear filtering would blend across texel
        // boundaries into intermediate grays; nearest filtering yields only
        // pure black (0) or pure white (255).
        let zoom2x = PixelShader::new(
            "fn shade(uv: vec2f, color: vec4f) -> vec4f { return canvas(uv * 0.5); }",
        );
        assert!(zoom2x.is_valid(), "shader invalid: {:?}", zoom2x.error());

        with_test_device(|device, queue| {
            let mut h = Context::new(4, 4);
            h.set_gpu(device.clone(), queue.clone());
            let mut renderer = Renderer::new(device, wgpu::TextureFormat::Rgba8Unorm);

            h.frame_count = 1;
            h.background(0);
            h.no_stroke();
            h.fill(127);
            h.rect(1.0, 0.0, 1.0, 1.0); // (1, 0) = white
            h.rect(0.0, 1.0, 1.0, 1.0); // (0, 1) = white
            h.draw_shader(&zoom2x);

            let frame = h.take_frame_commands();
            let rgba = render_frame_to_rgba(
                device,
                queue,
                &mut renderer,
                (4, 4),
                &frame,
                h.images(),
                h.buffers(),
                h.textures(),
            )
            .expect("nearest canvas() render failed");

            let black = [0u8, 0, 0, 255];
            let white = [255u8, 255, 255, 255];
            for y in 0..4usize {
                for x in 0..4usize {
                    let i = (y * 4 + x) * 4;
                    let px = &rgba[i..i + 4];
                    let expected = if (x < 2) == (y < 2) { &black } else { &white };
                    assert_eq!(
                        px, expected,
                        "canvas(uv) at ({x}, {y}) produced interpolated pixel {px:?} (expected {expected:?})"
                    );
                }
            }
        });
    }
}
